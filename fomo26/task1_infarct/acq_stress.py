#!/usr/bin/env python
"""Acquisition-shift stress test: does the pipeline survive a DIFFERENT SCANNER?

The problem this exists for. Every design choice in Task 1 was selected on 21
cases from India; the leaderboard evaluates on Denmark, and we hold no Danish
imaging at all (`FOMO300K-eval/Task_1` is the 21 finetuning cases and nothing
else). FOMO300K is not a usable proxy either -- its DWI is overwhelmingly
research-grade isotropic and 0 of 5,397 ADC-derivable sessions carry a
co-registered FLAIR. So the only honest way to ask "what happens off-domain" is
to MOVE the domain ourselves and re-run inference.

`readout_robustness.py` asked a weaker version of this by perturbing the model's
OUTPUT (a uniform logit shift) and found nothing: where the model detects, it
saturates at p~1, so no plausible confidence loss reaches the 0.5 threshold. That
result only rules out a calibration failure. It cannot see the failure we actually
suspect -- that on unfamiliar acquisitions the network produces no response at
all, or the physics proposer stops ranking the lesion into the top N.

So here the corruption is applied to the INPUT, in the preprocessed
0.5x0.5x1.0 mm frame, and then percentile-renormalized so it flows through the
same [-1, 1] scaling `prepare_case` applies. Each setting is a plausible
India-vs-Denmark acquisition difference, not a generic robustness benchmark.

What is measured is deliberately NOT case AUROC first: 21 cases are saturated at
1.000 and cannot rank anything. The informative quantities are

  * `prop_recall` -- was the GT lesion inside the top-N physics proposals? This is
    a hard ceiling: if the proposer drops it, nothing downstream can recover it.
  * `cases_det` / `components` / `max_in_gt` -- did the classifier still respond?

Comparing two models under the same corruptions is the point: nnU-Net-style
augmentation (`v13_aug`) exists to buy exactly this robustness, and the saturated
21-case AUROC on which it was dismissed is blind to that axis by construction.

Usage:
    PYTHONPATH=. ./env/bin/python -m fomo26.task1_infarct.acq_stress \\
        --run work_dir/fomo26_task1/cascade_v11_synth --device cuda:1
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from fomo26.common.backbone import load_backbone
from fomo26.common.io import percentile_norm, resize_to
from fomo26.common.metrics import lesion_detection
from fomo26.task1_infarct.cascade import extract, propose
from fomo26.task1_infarct.cascade_inference import CascadePredictor, roi_score
from fomo26.task1_infarct.data import MODALITIES, load_all, labels_of
from fomo26.task1_infarct.model import MultiModalDenseLesionNet, load_slim
from fomo26.task1_infarct.oof_ensemble import fold_of_case, stitch


# ---- corruptions ------------------------------------------------------------- #
# All operate on (M, X, Y, Z) in the preprocessed frame: axes are (in-plane,
# in-plane, slice) at 0.5 x 0.5 x 1.0 mm, values already in [-1, 1].

def _resample_axis(vol, axis, factor):
    """Blur+decimate along one axis to `factor` x coarser, then restore the shape.

    Two-step on purpose: a straight resize would alias. Real thick-slice
    acquisition integrates over the slice profile first, which is what the
    gaussian stands in for.
    """
    if factor <= 1.0:
        return vol
    sig = [0.0, 0.0, 0.0]
    sig[axis] = 0.5 * (factor - 1.0)
    out = np.empty_like(vol)
    for m in range(vol.shape[0]):
        blurred = ndimage.gaussian_filter(vol[m], sigma=sig)
        shape = list(vol.shape[1:])
        shape[axis] = max(1, int(round(shape[axis] / factor)))
        small = resize_to(blurred, tuple(shape), "trilinear")
        out[m] = resize_to(small, tuple(vol.shape[1:]), "trilinear")
    return out


def _bias_field(vol, rng, amp=0.2):
    """Smooth multiplicative inhomogeneity -- coil/field differences between sites."""
    ctrl = rng.uniform(-1.0, 1.0, size=(4, 4, 4))
    field = resize_to(ctrl.astype(np.float32), vol.shape[1:], "trilinear")
    return vol * (1.0 + amp * field)[None]


def _gamma(vol, ch, g):
    """Gamma on selected channels, applied on the [0,1] rescaling of [-1,1]."""
    out = vol.copy()
    for m in ch:
        u = (out[m] + 1.0) / 2.0
        out[m] = np.clip(u, 0, 1) ** g * 2.0 - 1.0
    return out


def corrupt(images, modalities, setting, rng, seg=None):
    """-> corrupted (M, X, Y, Z), renormalized exactly as `prepare_case` would."""
    v = images.astype(np.float32)
    idx = {m: i for i, m in enumerate(modalities)}
    if setting == "none":
        return v
    elif setting == "mirror":
        # A FAIRER ablation than `ablate`. Filling with the brain median leaves a
        # smooth, sharp-edged hole that is itself an anomaly in all three contrasts
        # at once, so a permissive read-out can keep firing on the ablation artefact
        # and look like a confound reader. Filling from the mirrored contralateral
        # hemisphere substitutes PLAUSIBLE TISSUE instead, which removes the infarct
        # without leaving a detectable scar. Axis 0 is in-plane left-right in the
        # pretraining frame.
        if seg is None or not seg.any():
            return v
        m = seg > 0
        for c in range(v.shape[0]):
            v[c][m] = np.flip(v[c], axis=0)[m]
    elif setting == "ablate":
        # THE decisive test, not an acquisition shift: delete the infarct and fill
        # with the per-modality brain median, then ask whether the score still
        # separates. `probe_global.py` ran this on the whole-brain frozen probe and
        # it cost 0.005 AUROC -- i.e. that probe scored 0.918 while provably not
        # looking at the lesion. Any read-out we ship has to survive this.
        if seg is None or not seg.any():
            return v
        m = seg > 0
        for c in range(v.shape[0]):
            v[c][m] = float(np.median(v[c][~m])) if (~m).any() else 0.0
    elif setting == "slice6":            # 1.0 -> 6 mm slices (thicker than any of ours)
        v = _resample_axis(v, 2, 6.0)
    elif setting == "slice3":
        v = _resample_axis(v, 2, 3.0)
    elif setting == "inplane12":         # 0.5 -> 1.2 mm in-plane (coarser matrix)
        v = _resample_axis(_resample_axis(v, 0, 2.4), 1, 2.4)
    elif setting == "noise":
        v = v + rng.normal(0.0, 0.10, size=v.shape).astype(np.float32)
    elif setting == "bias":
        v = _bias_field(v, rng)
    elif setting == "gamma_dwi":         # different effective b-value / vendor contrast
        v = _gamma(v, [idx["dwi"]] if "dwi" in idx else [0], 1.6)
    elif setting == "gamma_adc":         # different ADC fitting convention
        v = _gamma(v, [idx["adc"]] if "adc" in idx else [0], 1.6)
    else:
        raise SystemExit(f"unknown setting {setting!r}")
    return np.stack([percentile_norm(v[m]) for m in range(v.shape[0])], 0)


SETTINGS = ["none", "slice3", "slice6", "inplane12", "noise", "bias",
            "gamma_dwi", "gamma_adc"]


def auroc(y, s):
    y, s = np.asarray(y, float), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="CV run dir holding fold*.pth")
    ap.add_argument("--settings", nargs="+", default=SETTINGS)
    ap.add_argument("--n_candidates", type=int, default=0)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run = Path(args.run)
    files = sorted(run.glob("fold*.pth"))
    if not files:
        raise SystemExit(f"no fold*.pth in {run}")
    ckpts, a0 = {}, None
    for f in files:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        ckpts[int(ck["fold"])] = ck["state_dict"]
        a0 = a0 or ck["args"]
    print(f"loaded {len(files)} folds from {run.name}", flush=True)

    spacing, roi = tuple(a0["spacing"]), tuple(a0["roi"])
    n_cand = int(args.n_candidates or a0["n_candidates"])
    recs, cases = load_all(target_spacing=spacing)
    y = labels_of(recs)
    keep = [MODALITIES.index(m) for m in a0["modalities"]]
    clean = []
    for c in cases:
        c.images = np.ascontiguousarray(c.images[keep])
        c.modalities = tuple(a0["modalities"])
        clean.append(c.images)
    fold = fold_of_case(run, a0, len(cases), y)
    print(f"{len(cases)} cases | {n_cand} proposals | folds {list(fold)}\n", flush=True)

    backbone, dtype = load_backbone(a0["config"], a0["ckpt"], args.device)
    depth = len(backbone.blocks)
    n_unfrozen = int(a0.get("unfreeze_last", 0))
    split = max(0, depth - n_unfrozen)
    meta = {"roi": list(roi), "stride": int(a0["stride"]), "n_candidates": n_cand,
            "n_unfrozen": n_unfrozen, "score_stat": "cc0.5_conf",
            "smooth_sigma": 1.0, "spacing": list(spacing)}
    voxel_mm3 = float(np.prod(spacing))

    results = {}
    for setting in args.settings:
        rng = np.random.default_rng(args.seed)
        t0 = time.time()
        scores, cls_scores = [], []
        det_cases, comps, tot_comps, in_gt, prop_hit, prop_tot = 0, 0, 0, [], 0, 0
        for i, case in enumerate(cases):
            case.images = corrupt(clean[i], a0["modalities"], setting, rng,
                                  seg=case.seg)

            net = MultiModalDenseLesionNet(
                backbone, n_modalities=len(a0["modalities"]), dec_ch=a0["dec_ch"],
                stride=a0["stride"], freeze_backbone=(n_unfrozen == 0),
                cls_head=a0["cls_head"], n_unfrozen=n_unfrozen,
                train_patch_embed=a0.get("train_patch_embed", False))
            load_slim(net, ckpts[int(fold[i])])
            tail = [copy.deepcopy(torch.nn.ModuleList(
                [backbone.blocks[b] for b in range(split, depth)])).to(args.device).eval()] \
                if n_unfrozen > 0 else None
            pred = CascadePredictor([backbone], [net.to(args.device).eval()], meta,
                                    args.device, dtype, n_cand, tails=tail)

            coords, _ = propose(case, n_cand)
            full = np.zeros(case.shape, dtype=np.float32)
            per_roi, per_logit = [], []
            for c in coords:
                img, _ = extract(case, c, roi)
                maps, lg = pred._roi_eval(img)
                p = maps[0]
                per_roi.append(roi_score(p, voxel_mm3, "cc0.5_conf", smooth_sigma=1.0))
                per_logit.append(float(np.mean([v for v in lg if v is not None])))
                stitch(full, p, c, roi, case.shape)
            full = np.where(case.mask, full, 0.0)
            scores.append(max(per_roi) if per_roi else 0.0)
            cls_scores.append(float(np.sort(per_logit)[-5:].mean()) if per_logit else 0.0)

            if case.seg is not None and case.seg.any():
                # proposer ceiling: does ANY proposal ROI contain GT lesion voxels?
                hit = False
                for c in coords:
                    _, s = extract(case, c, roi)
                    if s.any():
                        hit = True
                        break
                prop_hit += int(hit)
                prop_tot += 1
                in_gt.append(float(full[case.seg > 0].max()))
                d = lesion_detection(full > 0.5, case.seg)
                comps += int(d["detected"])
                tot_comps += int(d["n_lesions"])
                det_cases += int(d["detected"] > 0)

        results[setting] = {
            "auroc": auroc(y, scores),
            "auroc_cls_mean5": auroc(y, cls_scores),
            "cls_pos_mean": float(np.mean([c for c, yy in zip(cls_scores, y) if yy == 1])),
            "cls_neg_mean": float(np.mean([c for c, yy in zip(cls_scores, y) if yy == 0])),
            "prop_recall": f"{prop_hit}/{prop_tot}",
            "cases_det": f"{det_cases}/{prop_tot}",
            "components": f"{comps}/{tot_comps}",
            "mean_max_in_gt": float(np.mean(in_gt)),
            "sec": round(time.time() - t0, 1),
        }
        r = results[setting]
        print(f"{setting:11s} seg {r['auroc']:.3f} | CLS/mean5 {r['auroc_cls_mean5']:.3f} "
              f"(pos {r['cls_pos_mean']:+.2f} neg {r['cls_neg_mean']:+.2f}) | "
              f"prop {r['prop_recall']:>5s} | cases {r['cases_det']:>5s} | "
              f"comp {r['components']:>7s}  ({r['sec']}s)", flush=True)

    out = Path(args.out or f"work_dir/fomo26_task1/acq_stress_{run.name}.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
