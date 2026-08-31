"""Out-of-fold case scores from the CLASSIFICATION head, not the segmentation map.

The shipped cascade checkpoints were trained with `cls_head=True, cls_weight=0.5`,
so every fold already carries an attention-pooled per-ROI logit that we have never
scored at case level. This measures it, out-of-fold, alongside the segmentation
rule we do ship -- same weights, same folds, same proposals, so the comparison
isolates the read-out.

The question is not which number is larger on 21 cases (that is noise: CI ~+-0.12).
It is whether the classification read-out is measuring the infarct at all. On the
1 mm whole-brain model the analogous logit scored 0.928 vs the seg rule's 0.817
while its correlation with per-case Dice was -0.17, so it wins by reading
something else. Here we can check the same thing per PROPOSAL: if the logit's
argmax ROI is not the ROI containing the lesion, the read-out is not localizing.

Aggregations reported (all max/mean over the 50 proposals, then across the K
out-of-fold members by score-averaging, matching the shipped `score_agg`):
    cls_max     max logit over proposals            -- "any ROI looks lesional"
    cls_mean    mean logit over proposals           -- a whole-brain summary
    cls_top5    mean of the 5 strongest proposals
    seg         the shipped cc0.5_conf rule, for reference
    seg+cls     rank-average of the two
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from fomo26.common.backbone import load_backbone
from fomo26.task1_infarct.cascade import extract, propose
from fomo26.task1_infarct.cascade_inference import CascadePredictor, roi_score
from fomo26.task1_infarct.data import MODALITIES, load_all, labels_of
from fomo26.task1_infarct.model import MultiModalDenseLesionNet, load_slim
from fomo26.task1_infarct.oof_ensemble import fold_of_case


def boot_ci(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        out.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n_candidates", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="work_dir/fomo26_task1/oof_cls.json")
    args = ap.parse_args()

    runs = [Path(r) for r in args.runs]
    ckpts, run_args = {}, {}
    for rd in runs:
        for f in sorted(rd.glob("fold*.pth")):
            ck = torch.load(f, map_location="cpu", weights_only=False)
            ckpts[(rd.name, int(ck["fold"]))] = ck["state_dict"]
            run_args.setdefault(rd.name, ck["args"])
        print(f"loaded folds from {rd.name}", flush=True)

    a0 = run_args[runs[0].name]
    if not a0.get("cls_head"):
        raise SystemExit("these checkpoints were trained without a cls head")
    spacing, roi = tuple(a0["spacing"]), tuple(a0["roi"])
    n_cand = int(args.n_candidates or a0["n_candidates"])

    recs, cases = load_all(target_spacing=spacing)
    y = labels_of(recs)
    keep = [MODALITIES.index(m) for m in a0["modalities"]]
    for c in cases:
        c.images = np.ascontiguousarray(c.images[keep])
        c.modalities = tuple(a0["modalities"])

    folds = {rd.name: fold_of_case(rd, run_args[rd.name], len(cases), y) for rd in runs}
    backbone, dtype = load_backbone(a0["config"], a0["ckpt"], args.device)
    depth = len(backbone.blocks)
    n_unfrozen = int(a0.get("unfreeze_last", 0))
    split = max(0, depth - n_unfrozen)
    meta = {"roi": list(roi), "stride": int(a0["stride"]), "n_candidates": n_cand,
            "n_unfrozen": n_unfrozen, "score_stat": "cc0.5_conf",
            "smooth_sigma": 1.0, "spacing": list(spacing)}
    voxel_mm3 = float(np.prod(spacing))
    names = [rd.name for rd in runs]
    per_case, t0 = [], time.time()

    for i, case in enumerate(cases):
        nets, tails = [], []
        for name in names:
            sd = ckpts[(name, int(folds[name][i]))]
            net = MultiModalDenseLesionNet(
                backbone, n_modalities=len(a0["modalities"]), dec_ch=a0["dec_ch"],
                stride=a0["stride"], freeze_backbone=(n_unfrozen == 0),
                cls_head=True, n_unfrozen=n_unfrozen,
                train_patch_embed=a0.get("train_patch_embed", False))
            load_slim(net, sd)
            tails.append(copy.deepcopy(torch.nn.ModuleList(
                [backbone.blocks[b] for b in range(split, depth)])).to(device=args.device).eval()
                if n_unfrozen > 0 else None)
            nets.append(net.to(args.device).eval())
        pred = CascadePredictor([backbone], nets, meta, args.device, dtype, n_cand,
                                tails=tails if n_unfrozen > 0 else None)

        coords, _ = propose(case, n_cand)
        seg_roi, cls_roi, in_gt = [], [], []
        for c in coords:
            img, sub_seg = extract(case, c, roi)
            probs, logits = pred._roi_outputs(img)
            seg_roi.append(float(np.mean([roi_score(p, voxel_mm3, "cc0.5_conf",
                                                    smooth_sigma=1.0) for p in probs])))
            cls_roi.append(float(np.mean([l for l in logits if l is not None])))
            in_gt.append(bool(sub_seg is not None and np.sum(sub_seg) > 0))

        s, c_ = np.array(seg_roi), np.array(cls_roi)
        order = np.argsort(-c_)
        rec = {"subject": case.subject, "label": int(y[i]),
               "seg": float(s.max()), "cls_max": float(c_.max()),
               "cls_mean": float(c_.mean()), "cls_top5": float(np.sort(c_)[-5:].mean()),
               "n_roi_on_lesion": int(np.sum(in_gt)),
               "cls_argmax_on_lesion": bool(in_gt[int(order[0])]) if any(in_gt) else None,
               "seg_argmax_on_lesion": bool(in_gt[int(np.argmax(s))]) if any(in_gt) else None}
        per_case.append(rec)
        print(f"  [{i+1}/{len(cases)}] {case.subject} y={rec['label']} "
              f"seg={rec['seg']:.3f} cls_max={rec['cls_max']:7.2f} "
              f"cls@lesion={rec['cls_argmax_on_lesion']}", flush=True)
        del pred, nets, tails
        torch.cuda.empty_cache()

    y = np.array([r["label"] for r in per_case])
    res = {}
    for k in ("seg", "cls_max", "cls_mean", "cls_top5"):
        v = np.array([r[k] for r in per_case])
        res[k] = {"auroc": float(roc_auc_score(y, v)), "ci": boot_ci(y, v)}
    comb = 0.5 * rankdata([r["seg"] for r in per_case]) + \
           0.5 * rankdata([r["cls_max"] for r in per_case])
    res["seg+cls_rankavg"] = {"auroc": float(roc_auc_score(y, comb)), "ci": boot_ci(y, comb)}

    print(f"\n{'read-out':20}{'OOF AUROC':>11}{'95% CI':>22}")
    for k, v in res.items():
        print(f"{k:20}{v['auroc']:11.3f}{'[%.3f, %.3f]' % tuple(v['ci']):>22}")
    pos = [r for r in per_case if r["label"] == 1 and r["cls_argmax_on_lesion"] is not None]
    if pos:
        print(f"\nlocalization of the read-out's top proposal, over {len(pos)} positives "
              f"with a proposal on the lesion:")
        print(f"  cls argmax lands on the lesion: "
              f"{sum(r['cls_argmax_on_lesion'] for r in pos)}/{len(pos)}")
        print(f"  seg argmax lands on the lesion: "
              f"{sum(r['seg_argmax_on_lesion'] for r in pos)}/{len(pos)}")
    Path(args.out).write_text(json.dumps({"results": res, "per_case": per_case}, indent=2))
    print(f"\nwrote {args.out}   ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
