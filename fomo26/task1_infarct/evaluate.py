"""Re-score a finished CV run through the CONTAINER inference path, and ensemble.

Two jobs:

1. **Consistency check.** `train.py` validates through MONAI's sliding-window
   inferer; the container uses `inference.EnsemblePredictor` (shared-backbone,
   hand-rolled Gaussian blending). Those must agree, or the number we measure is
   not the number we submit. This script reproduces the out-of-fold predictions
   through the container path so the two can be compared directly.

2. **Pooling sweep + ensembling.** The saved probability maps let us sweep the
   map -> scalar pooling rule offline without retraining, and combine the model
   with the learning-free physics detector.

Fold membership is reconstructed from the same `StratifiedKFold(seed)` as
training, so a case is only ever scored by a model that never saw it.

The pooling sweep is reported as a full grid. With 21 cases, the argmax over a
grid is optimistically biased -- read the spread, not the best cell.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from fomo26.common.backbone import load_backbone
from fomo26.common.metrics import auroc_ci, dice, lesion_detection
from fomo26.task1_infarct.data import MODALITIES, load_all, labels_of
from fomo26.task1_infarct.inference import EnsemblePredictor
from fomo26.task1_infarct.model import MultiModalDenseLesionNet, load_slim, pool_score


def load_fold_net(backbone, path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    net = MultiModalDenseLesionNet(
        backbone, n_modalities=len(a["modalities"]), dec_ch=a["dec_ch"],
        stride=a["stride"], freeze_backbone=True, cls_head=a["cls_head"],
        n_unfrozen=a.get("unfreeze_last", 0))
    load_slim(net, ck["state_dict"])
    return net.to(device).eval(), a


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--maps_dir", default="")
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reuse_maps", action="store_true",
                    help="skip inference and re-sweep pooling on cached maps")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    maps_dir = Path(args.maps_dir or run_dir / "oof_maps")
    maps_dir.mkdir(parents=True, exist_ok=True)

    folds = sorted(run_dir.glob("fold*.pth"))
    ck0 = torch.load(folds[0], map_location="cpu", weights_only=False)
    ta = ck0["args"]

    recs, cases = load_all(target_spacing=ta["spacing"])
    y = labels_of(recs)
    keep = [MODALITIES.index(m) for m in ta["modalities"]]
    for c in cases:
        c.images = np.ascontiguousarray(c.images[keep])
        # MUST travel with the subset: physics.py resolves channels by
        # `case.modalities.index("adc")`, so a stale tuple silently hands it the
        # wrong volume (this bug made the mismatch detector compute z(DWI)-z(FLAIR)).
        c.modalities = tuple(ta["modalities"])

    if not args.reuse_maps:
        backbone, dtype = load_backbone(ta["config"], ta["ckpt"], args.device)
        skf = StratifiedKFold(n_splits=ta["folds"], shuffle=True, random_state=ta["seed"])
        for fold, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
            net, _ = load_fold_net(backbone, run_dir / f"fold{fold}.pth", args.device)
            pred = EnsemblePredictor(backbone, [net], roi=ta["roi"], overlap=args.overlap,
                                     device=args.device, dtype=dtype, tta_flips=args.tta)
            for i in va:
                prob, logit = pred.predict(cases[i].images, cases[i].mask)
                np.savez_compressed(maps_dir / f"{cases[i].subject}.npz",
                                    prob=prob.astype(np.float16),
                                    logit=np.array([np.nan if logit is None else logit]))
                print(f"  fold{fold} {cases[i].subject} done", flush=True)
            del net, pred
            torch.cuda.empty_cache()

    # ---- pooling sweep ------------------------------------------------------ #
    maps = {}
    for c in cases:
        z = np.load(maps_dir / f"{c.subject}.npz")
        maps[c.subject] = (z["prob"].astype(np.float32), float(z["logit"][0]))

    print("\n=== pooling sweep (out-of-fold, 21 cases) ===")
    print(f"{'smooth':>7} {'top_k':>7} {'AUROC':>7}  {'95% CI':>16}")
    best = None
    grid = {}
    for sigma in (0.0, 1.0, 2.0):
        for k in (1, 10, 50, 200, 1000):
            s = np.array([pool_score(maps[c.subject][0], c.mask, sigma, k) for c in cases])
            auc, lo, hi = auroc_ci(y, s)
            grid[f"s{sigma:g}_k{k}"] = {"auroc": auc, "ci": [lo, hi]}
            print(f"{sigma:7.1f} {k:7d} {auc:7.3f}  [{lo:.3f}, {hi:.3f}]")
            if best is None or auc > best[0]:
                best = (auc, sigma, k, s)
    aucs = [v["auroc"] for v in grid.values()]
    print(f"  grid median {np.median(aucs):.3f}   min {min(aucs):.3f}   max {max(aucs):.3f}"
          f"   (max is selection-inflated)")

    _, bs, bk, seg_scores = best
    results = {"pool_grid": grid, "best_pool": {"smooth": bs, "top_k": bk}}

    # ---- classification head ------------------------------------------------ #
    cls = np.array([maps[c.subject][1] for c in cases])
    if not np.isnan(cls).all():
        auc, lo, hi = auroc_ci(y, cls)
        results["cls_head"] = {"auroc": auc, "ci": [lo, hi]}
        print(f"\ncls head            AUROC {auc:.3f}  [{lo:.3f}, {hi:.3f}]")

    # ---- lesion-level metrics (the low-variance selection signal) ----------- #
    rows = []
    for c in cases:
        if c.seg is None:
            continue
        pred_bin = (maps[c.subject][0] > 0.5) & c.mask
        d = lesion_detection(pred_bin, c.seg)
        rows.append({"subject": c.subject, "dice": dice(pred_bin, c.seg),
                     "detected": d["detected"], "n_lesions": d["n_lesions"],
                     "fp": d["false_positive_components"]})
    if rows:
        det, tot = sum(r["detected"] for r in rows), sum(r["n_lesions"] for r in rows)
        results["lesion"] = {"mean_dice": float(np.mean([r["dice"] for r in rows])),
                             "detected": det, "n_lesions": tot,
                             "sensitivity": det / max(tot, 1),
                             "mean_fp_components": float(np.mean([r["fp"] for r in rows]))}
        print(f"lesion detection    {det}/{tot} = {det / max(tot, 1):.3f}   "
              f"mean Dice {results['lesion']['mean_dice']:.3f}   "
              f"mean FP components {results['lesion']['mean_fp_components']:.1f}")

    # ---- ensemble with the learning-free physics detector ------------------- #
    from fomo26.task1_infarct.physics import score_all
    names, X = score_all(cases)
    print("\n=== ensemble with physics (rank-average; no weights fitted) ===")
    for feat in ("p99", "cc_t2", "vol_t2"):
        j = names.index(feat)
        auc_p, lo_p, hi_p = auroc_ci(y, X[:, j])
        combo = rankdata(seg_scores) + rankdata(X[:, j])
        auc_c, lo_c, hi_c = auroc_ci(y, combo)
        results[f"ens_{feat}"] = {"physics": auc_p, "combined": auc_c, "ci": [lo_c, hi_c]}
        print(f"  physics {feat:8} {auc_p:.3f}   + model -> {auc_c:.3f}  [{lo_c:.3f}, {hi_c:.3f}]")

    with open(run_dir / "evaluate.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {run_dir}/evaluate.json")


if __name__ == "__main__":
    main()
