"""Sweep cascade scoring rules offline from ONE inference pass.

The cascade's representation works (previously invisible lesions now respond) but its
scoring collapsed to AUROC 0.538: with `top_k=50` voxels out of a 442,368-voxel ROI --
the 99.99th percentile -- any stray blob reads 1.0, and a max over 20 proposals turns
every per-proposal false positive into a case-level false positive.

Rather than retrain per hypothesis, compute a BATTERY of per-ROI statistics in a single
pass and sweep offline over:

  * within-ROI pooling: loose top-k means vs cluster-based rules that require a
    spatially coherent blob (a real 48 mm^3 lesion is ~192 voxels at 0.5x0.5x1.0 mm,
    while a spurious activation is a handful),
  * case aggregation: max / 2nd / 3rd / mean-top-k over proposals,
  * number of proposals N -- proposal generation is independent of the model, so N can
    be raised at INFERENCE without retraining. sub-01 sits at physics rank 32 and was
    unreachable at N=20; this tests whether recovering it helps or just adds false
    positives.

Fold membership is reconstructed from the training seed, so every case is scored by a
model that never saw it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from sklearn.model_selection import StratifiedKFold

from fomo26.common.backbone import load_backbone
from fomo26.common.metrics import auroc_ci
from fomo26.task1_infarct.cascade import extract, propose, proposer_kw
from fomo26.task1_infarct.data import MODALITIES, load_all, labels_of
from fomo26.task1_infarct.model import MultiModalDenseLesionNet, load_slim


def roi_stats(p, voxel_mm3, smooth_sigma=1.0):
    """Battery of scalar summaries of one ROI probability map."""
    ps = ndimage.gaussian_filter(p, sigma=smooth_sigma) if smooth_sigma else p
    flat = np.sort(ps.ravel())
    out = {f"top{k}": float(flat[-k:].mean()) for k in (1, 10, 50, 200, 1000, 5000)}
    for thr in (0.5, 0.9):
        hot = ps >= thr
        lab, n = ndimage.label(hot)
        if n:
            sizes = np.bincount(lab.ravel())[1:]
            big = int(sizes.max())
            out[f"cc{thr}_mm3"] = float(big * voxel_mm3)
            # mean probability inside the largest cluster: high only when a coherent
            # blob is ALSO confident, which a few stray hot voxels cannot fake
            out[f"cc{thr}_conf"] = float(ps[lab == (1 + int(np.argmax(sizes)))].mean()
                                         * min(big * voxel_mm3, 2000.0) / 2000.0)
            out[f"ncc{thr}"] = float(n)
        else:
            out[f"cc{thr}_mm3"] = 0.0
            out[f"cc{thr}_conf"] = 0.0
            out[f"ncc{thr}"] = 0.0
    out["mass"] = float(ps[ps >= 0.5].sum() * voxel_mm3)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", default="work_dir/fomo26_task1/cascade_v1")
    ap.add_argument("--n_candidates", type=int, default=50)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--cache", default="")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cache = Path(args.cache or run_dir / f"sweep_stats_n{args.n_candidates}.json")
    ta = torch.load(run_dir / "fold0.pth", map_location="cpu", weights_only=False)["args"]

    recs, cases = load_all(target_spacing=tuple(ta["spacing"]))
    y = labels_of(recs)
    keep = [MODALITIES.index(m) for m in ta["modalities"]]
    for c in cases:
        c.images = np.ascontiguousarray(c.images[keep])
        c.modalities = tuple(ta["modalities"])
    if ta.get("prior"):
        # must mirror train_cascade exactly, and must come AFTER the modality subset --
        # `images[keep]` would otherwise drop the channel again
        from fomo26.task1_infarct.physics import mismatch_map
        for c in cases:
            sc, mk = mismatch_map(c, **proposer_kw(ta))
            pr = np.tanh(np.where(mk, np.nan_to_num(sc), 0.0) / 3.0).astype(np.float32)
            c.images = np.concatenate([c.images, pr[None]], 0)
        print(f"prior: appended as channel {cases[0].images.shape[0] - 1}", flush=True)
    roi = tuple(ta["roi"])
    zoom = int(ta.get("zoom", 1))
    # the ROI must be built exactly as in training, and the voxel volume must follow
    # the ZOOMED grid or every cluster-volume statistic is off by zoom^2
    voxel_mm3 = float(ta["spacing"][0] * ta["spacing"][1] * ta["spacing"][2]) / (zoom ** 2)

    if cache.is_file():
        per_case = json.loads(cache.read_text())
        print(f"[cache] {cache}")
    else:
        backbone, _ = load_backbone(ta["config"], ta["ckpt"], args.device)
        skf = StratifiedKFold(n_splits=ta["folds"], shuffle=True, random_state=ta["seed"])
        per_case = {}
        for fold, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
            ck = torch.load(run_dir / f"fold{fold}.pth", map_location="cpu", weights_only=False)
            net = MultiModalDenseLesionNet(
                backbone, n_modalities=len(ta["modalities"]), dec_ch=ta["dec_ch"],
                stride=ta["stride"], freeze_backbone=True, cls_head=ta["cls_head"],
                n_unfrozen=ta.get("unfreeze_last", 0),
                # must mirror TRAINING: without this the net reports
                # train_patch_embed=False, so load_slim's missing-patch-embed warning
                # cannot fire and a checkpoint that lost its trained conv looks healthy.
                # (Numerically inert here -- `full_grad` only picks a grad context, and
                # this runs under no_grad -- but the diagnostic matters.)
                train_patch_embed=ta.get("train_patch_embed", False),
                n_prior=int(bool(ta.get("prior", False))))
            load_slim(net, ck["state_dict"])
            net = net.to(args.device).eval()

            for i in va:
                c = cases[i]
                coords, pvals = propose(c, args.n_candidates, **proposer_kw(ta))
                rows = []
                for j, cc in enumerate(coords):
                    img, seg = extract(c, cc, roi, zoom)
                    x = torch.from_numpy(img)[None].to(args.device)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        out = net(x)
                    s = out["seg"]
                    s = s[0] if isinstance(s, list) else s
                    p = torch.sigmoid(s.float())[0, 0].cpu().numpy()
                    st = roi_stats(p, voxel_mm3)
                    st["logit"] = float(out["logit"].float().item()) if out["logit"] is not None else 0.0
                    st["rank"] = j
                    st["phys"] = float(pvals[j])
                    st["has_gt"] = bool(seg.sum() > 0)
                    rows.append(st)
                per_case[c.subject] = {"label": int(c.label), "rois": rows}
                print(f"  fold{fold} {c.subject} ({len(rows)} proposals)", flush=True)
            del net
            torch.cuda.empty_cache()
        cache.write_text(json.dumps(per_case))
        print(f"wrote {cache}")

    subs = [c.subject for c in cases]
    yv = np.array([per_case[s]["label"] for s in subs])
    stats = [k for k in per_case[subs[0]]["rois"][0] if k not in ("has_gt", "rank")]

    AGG = {"max": lambda v: v[0], "2nd": lambda v: v[1] if len(v) > 1 else v[0],
           "3rd": lambda v: v[2] if len(v) > 2 else v[-1],
           "mean5": lambda v: float(np.mean(v[:5])), "sum": lambda v: float(np.sum(v))}

    print(f"\n{'stat':12} {'N':>4} " + " ".join(f"{a:>7}" for a in AGG))
    print("-" * 60)
    best = []
    for stat in stats:
        for N in (5, 10, 20, 50):
            row = []
            for aname, afn in AGG.items():
                sc = []
                for s in subs:
                    v = sorted((r[stat] for r in per_case[s]["rois"][:N]), reverse=True)
                    sc.append(afn(v))
                sc = np.array(sc, dtype=float)
                a = 0.5 if np.allclose(sc, sc[0]) else auroc_ci(yv, sc, n_boot=400)[0]
                row.append(a)
                best.append((a, stat, N, aname))
            print(f"{stat:12} {N:4d} " + " ".join(f"{v:7.3f}" for v in row))

    best.sort(reverse=True)
    print("\ntop 8 (21 cases -- the argmax over this grid is selection-inflated):")
    for a, stat, N, agg in best[:8]:
        print(f"  {a:.3f}  {stat} / N={N} / {agg}")
    print(f"\ngrid median {np.median([b[0] for b in best]):.3f}")


if __name__ == "__main__":
    main()
