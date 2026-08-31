"""Fit and honestly evaluate the candidate-component ranker.

Protocol. The out-of-fold probability maps are already out-of-fold with respect
to the SEGMENTATION network. The ranker is a second model fitted on top of them,
so it needs its own held-out estimate: leave-one-case-out, grouped by case. A
plain random split over components would leak, because the ~15 candidates from
one volume share a scanner, a brain and a probability map, and the ranker would
be scored on components whose siblings it had trained on.

Three numbers are reported side by side, all through the same native-space
scoring path:

    sum_prob   the current rule -- rank by summed probability
    ranker     leave-one-case-out ranker choice
    ORACLE     the best component available, i.e. the ceiling this can reach

Usage:
    PYTHONPATH=. ./env/bin/python -m fomo26.task2_meningioma.fit_ranker \\
        --run_dir work_dir/fomo26_task2/methods_cv_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from fomo26.common.metrics import dice, nsd_family
from fomo26.task2_meningioma.anatomy import brain_mask, signed_depth
from fomo26.task2_meningioma.data import MODALITIES, load_all
from fomo26.task2_meningioma.postproc import apply_selection
from fomo26.task2_meningioma.ranker import FEATURES, ComponentRanker, extract_candidates

SMALL_MM3 = 1000.0
MODALITY_INDEX = {m: i for i, m in enumerate(MODALITIES)}


def build_dataset(run_dir, recs, cases, tfs, threshold, max_components):
    """-> per-case dicts with candidate masks, features and per-component Dice."""
    map_dir = Path(run_dir) / "oof_maps"
    out, truncated = [], 0
    for rec, case, tf in zip(recs, cases, tfs):
        p = map_dir / f"{case.subject}.npy"
        if not p.is_file():
            continue
        prob = np.load(p).astype(np.float32)
        brain, info = brain_mask(case.images[MODALITY_INDEX["dwi"]], case.mask, case.spacing)
        depth = signed_depth(brain, case.spacing, clip_mm=60.0)

        comps, X = extract_candidates(prob, case.images, depth, case.spacing,
                                      MODALITY_INDEX, threshold, max_components)
        gt_model = case.seg > 0
        d_model = np.array([dice(c, gt_model) for c in comps], dtype=np.float32)

        # did the truncation at max_components drop a component that overlapped GT?
        full_lab, n_full = ndimage.label(prob > threshold)
        hit_any = bool((gt_model & (prob > threshold)).any())
        if hit_any and (len(d_model) == 0 or d_model.max() == 0):
            truncated += 1

        out.append({
            "subject": case.subject, "prob": prob, "comps": comps, "X": X,
            "dice_model": d_model, "tf": tf,
            "gt_native": nib.load(rec["seg"]).get_fdata() > 0,
            "volume_mm3": float(gt_model.sum()) * float(np.prod(tf.target_spacing)),
            "plausible_mask": bool(info["plausible"]), "n_components": int(n_full),
        })
    return out, truncated


def _score_choice(entry, pick, threshold):
    """Apply one component choice and score it on the native grid."""
    if pick is None:
        sel = np.zeros_like(entry["prob"], dtype=bool)
    else:
        sel = entry["comps"][pick]
    mask = apply_selection(entry["prob"], sel, entry["tf"], threshold)
    row = {"dice": dice(mask, entry["gt_native"])}
    row.update(nsd_family(mask, entry["gt_native"], entry["tf"].native_spacing))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--max_components", type=int, default=30)
    ap.add_argument("--min_dice", type=float, default=0.0,
                    help="a candidate counts as positive when its Dice exceeds this")
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    recs, cases, tfs = load_all()
    data, truncated = build_dataset(run_dir, recs, cases, tfs, args.threshold,
                                    args.max_components)
    if not data:
        raise SystemExit(f"no out-of-fold maps in {run_dir}/oof_maps")

    n_cand = sum(len(e["X"]) for e in data)
    n_pos = sum(int((e["dice_model"] > args.min_dice).sum()) for e in data)
    n_hit = sum(1 for e in data if len(e["dice_model"]) and e["dice_model"].max() > 0)
    print(f"{len(data)} cases | {n_cand} candidate components | {n_pos} positive | "
          f"a component overlaps GT in {n_hit}/{len(data)} cases")
    print(f"median components per case: {int(np.median([e['n_components'] for e in data]))}"
          + (f" | WARNING: truncation at --max_components lost the correct component "
             f"in {truncated} case(s)" if truncated else ""))

    # ---- leave-one-case-out ------------------------------------------------- #
    rows = {"sum_prob": [], "ranker": [], "oracle": []}
    picks = []
    for i, entry in enumerate(data):
        tr = [e for j, e in enumerate(data) if j != i and len(e["X"])]
        X = np.concatenate([e["X"] for e in tr])
        y = np.concatenate([(e["dice_model"] > args.min_dice).astype(int) for e in tr])

        if len(entry["X"]) == 0:
            for k in rows:
                rows[k].append({"dice": 0.0, "nsd@1": 0.0, "nsd@2": 0.0, "nsd@3": 0.0})
            picks.append((entry["subject"], None, None, 0.0))
            continue

        r = ComponentRanker(C=args.C).fit(X, y)
        s = r.score(entry["X"])
        pick_rank = int(np.argmax(s))
        # candidates are enumerated in descending summed probability, so index 0
        # IS the current rule's choice
        pick_sum = 0
        pick_orc = int(np.argmax(entry["dice_model"]))

        rows["sum_prob"].append(_score_choice(entry, pick_sum, args.threshold))
        rows["ranker"].append(_score_choice(entry, pick_rank, args.threshold))
        rows["oracle"].append(_score_choice(entry, pick_orc, args.threshold))
        picks.append((entry["subject"], pick_rank, pick_orc,
                      float(entry["dice_model"][pick_orc])))

    vols = np.array([e["volume_mm3"] for e in data])
    small = vols < SMALL_MM3
    print(f"\n{'rule':10s} {'meanDice':>9s} {'small':>7s} {'large':>7s} {'hit':>5s} "
          f"{'NSD@1':>6s} {'NSD@2':>6s}")
    summary = {}
    for name in ("sum_prob", "ranker", "oracle"):
        d = np.array([r["dice"] for r in rows[name]])
        summary[name] = {
            "mean_dice": float(d.mean()),
            "mean_dice_small": float(d[small].mean()),
            "mean_dice_large": float(d[~small].mean()),
            "hit_rate": float((d > 0).mean()),
            "mean_nsd@1": float(np.mean([r["nsd@1"] for r in rows[name]])),
            "mean_nsd@2": float(np.mean([r["nsd@2"] for r in rows[name]])),
        }
        s = summary[name]
        print(f"{name:10s} {s['mean_dice']:9.3f} {s['mean_dice_small']:7.3f} "
              f"{s['mean_dice_large']:7.3f} {s['hit_rate']:5.2f} "
              f"{s['mean_nsd@1']:6.3f} {s['mean_nsd@2']:6.3f}")

    gain = summary["ranker"]["mean_dice"] - summary["sum_prob"]["mean_dice"]
    ceiling = summary["oracle"]["mean_dice"] - summary["sum_prob"]["mean_dice"]
    print(f"\nranker recovers {gain:+.3f} of the {ceiling:+.3f} available "
          f"({gain / ceiling * 100:.0f}% of the ranking headroom)" if ceiling > 0 else "")

    changed = [(s, pr, po) for s, pr, po, _ in picks if pr is not None and pr != 0]
    print(f"ranker changed the choice on {len(changed)}/{len(picks)} cases; "
          f"agreed with the oracle on "
          f"{sum(1 for s, pr, po, dd in picks if pr is not None and pr == po and dd > 0)}")

    # ---- final model, fitted on everything ---------------------------------- #
    X = np.concatenate([e["X"] for e in data if len(e["X"])])
    y = np.concatenate([(e["dice_model"] > args.min_dice).astype(int)
                        for e in data if len(e["X"])])
    final = ComponentRanker(C=args.C).fit(X, y)
    print("\ncoefficients (standardized; sign is the readable part):")
    for k, v in sorted(final.coefficients().items(), key=lambda kv: -abs(kv[1])):
        print(f"  {k:20s} {v:+.3f}")

    payload = {"summary": summary, "threshold": args.threshold,
               "max_components": args.max_components, "min_dice": args.min_dice,
               "features": list(FEATURES), "ranker": final.state()}
    with open(run_dir / "ranker.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nwrote {run_dir}/ranker.json")


if __name__ == "__main__":
    main()
