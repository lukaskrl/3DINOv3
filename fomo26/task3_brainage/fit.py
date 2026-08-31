#!/usr/bin/env python
"""Fit the final Task 3 model on all 494 cases and write a container-ready model dir.

The pipeline this fits (every choice measured -- see README):

    stride-4 patch embed  ->  layer-19 tokens  ->  3^3 spatial pooling
      -> flip-TTA averaged features -> ridge -> de-shrink        [deep member]
    intensity-threshold morphometry -> ridge -> de-shrink        [anatomy member]
    blend w_morph = 0.15

**Slice-thickness augmentation.** The training pool is 494 SynthSR reconstructions
at 1 mm isotropic; validation and test are clinical acquisitions at ~3.9 +- 1.9 mm,
skull-stripped and reoriented but NOT super-resolved. `load_standardized` resamples
those to 1 mm, which fixes the geometry -- but resampling cannot put back detail the
acquisition never recorded, so a model fitted only on 1 mm data still meets an input
distribution it never saw. Measured cost of ignoring this (grouped 5-fold, deep
member, stride 6):

    test 1 mm   5.07      test 4 mm   7.16      test 6 mm  10.68

The damage is overwhelmingly BIAS, not ranking: Pearson r moves 0.931 -> 0.918 while
the predicted mean drifts 45.1 -> 55.4. Fitting on features from volumes degraded to
1/2/4/6 mm and resampled back flattens it to 5.17 / 5.17 / 5.21 for +0.10 MAE on
clean 1 mm input.

So `--features` and `--morph_features` take one entry PER AUGMENTATION CONDITION,
pooled into one design matrix. Every fold split is grouped by case, because a case's
degraded copies are near-duplicates of each other and splitting on rows would leak.

Two calibration details that are easy to get wrong:

* **The de-shrink reference is fitted on OUT-OF-FOLD predictions, not in-sample
  ones.** In-sample ridge predictions have inflated spread, so calibrating
  against them would under-correct the very shrinkage the step exists to fix.
* The de-shrink is affine, so it cannot change Pearson r -- it buys MAE only.
  It is applied because the shrinkage diagnostic says these ridge members need
  it (predicted sd ~11 against a true 13.6), not by default.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

from fomo26.task3_brainage.data import cohort_of, find_cases
from fomo26.task3_brainage.extract import POOL, STRIDE, TAP
from fomo26.task3_brainage.members import RidgeMember
from fomo26.task3_brainage.physics import feature_matrix, extract_all


def evaluate(pred, y, name):
    print(f"  {name:<34s} MAE {np.abs(pred - y).mean():5.2f}  r {pearsonr(pred, y)[0]:.4f}  "
          f"sd {pred.std():4.1f}/{y.std():4.1f}")


def check_stride(labels):
    """Refuse feature files whose filename encodes a stride other than spec.STRIDE.

    model.json records spec.STRIDE, and `predict.py` extracts at spec.STRIDE -- but
    nothing downstream can tell what stride the FITTED features actually came from.
    Fitting on stride-6 features and shipping a stride-4 spec produces a container
    that loads cleanly, runs, and predicts nonsense; package.py's spec-drift check
    compares model.json against spec.py and sees two 4s. The filenames carry the
    only evidence, so use it.
    """
    import re
    seen = {int(m.group(1)) for l in labels for m in [re.search(r"_s(\d+)[_.]", l + ".")] if m}
    bad = seen - {STRIDE}
    if bad:
        raise SystemExit(
            f"error: feature files look like stride {sorted(bad)} but spec.py says STRIDE={STRIDE}.\n"
            f"       files: {', '.join(labels)}\n"
            f"       Fix spec.py or pass the matching features -- do not ship this mismatch.")


def load_conditions(spec, n):
    """'a.npz,b.npz' -> list of (label, (n, d) matrix), all in the same case order."""
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        z = np.load(item)
        key = "tta" if "tta" in z else "X"
        A = np.asarray(z[key], dtype=np.float64)
        if A.ndim == 3:                     # (n, k, d) -- one file holding k conditions
            for j in range(A.shape[1]):
                out.append((f"{Path(item).stem}[{j}]", A[:, j, :]))
            continue
        if A.shape[0] != n:
            raise ValueError(f"{item}: {A.shape[0]} rows, expected {n}")
        out.append((Path(item).stem, A))
    return out


def pooled(conds):
    return np.concatenate([A for _, A in conds], axis=0)


def main():
    ap = argparse.ArgumentParser(description="Fit the final Task 3 model")
    ap.add_argument("--features", default=None,
                    help="comma-separated npz files with a 'tta' array, ONE PER "
                         "AUGMENTATION CONDITION, all in find_cases() order")
    ap.add_argument("--morph_features", default=None,
                    help="npz with morphometry features; either (n, 12) or (n, k, 12) "
                         "for k augmentation conditions. Recomputed from disk if omitted "
                         "-- which gives the 1 mm condition only.")
    ap.add_argument("--blend", type=float, default=0.15,
                    help="weight on the morphometry member. 0.15 is the consensus "
                         "optimum across in-domain grouped CV (5.00), A->B (7.42) and "
                         "B->A (7.05) once BOTH members are thickness-augmented. It was "
                         "0.3 for the clean-only fit; do not carry that over.")
    ap.add_argument("--out", default="build/task3/model",
                    help="stage OUTSIDE fomo26/ (Apptainer copies that tree wholesale, so a "
                         "model dir inside it ships twice) and PER-TASK: a shared "
                         "build/model let Task 1's fold weights leak into this image")
    ap.add_argument("--shrink_k", type=float, default=0.60,
                    help="OUT-OF-DOMAIN MAE calibration: final predictions are mapped "
                         "center_out + k*(p - center_in). The members are de-shrunk to the "
                         "TRAINING label spread (17.43), which is right in-domain (r~0.93) "
                         "and 1.8x over-dispersed on the real cohort (r=0.590), where the "
                         "MAE-optimal spread is r*sd_y=9.58. Affine, so it cannot change r. "
                         "0.60 is the minimax choice over the candidate cohort shapes and "
                         "beats k=1 under every misspecification tested. "
                         "Pass 1.0 to disable.")
    ap.add_argument("--cohort_mean", type=float, default=None,
                    help="Centre to shrink TOWARD. Default None = our own training mean, "
                         "which assumes nothing about the cohort. Do NOT set this to the "
                         "published 46.54: the leaderboard pins |bias|=3.09 but not its "
                         "sign, so the true mean is either 48.27 or 42.09. Re-centring "
                         "gains <=0.19 y on the favourable branch and loses up to 0.73 y "
                         "on the other (worst case 13.95 vs 13.22 for a pure shrink).")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    recs = find_cases()
    n = len(recs)
    y = np.array([r["age"] for r in recs], dtype=float)
    coh = cohort_of(recs)

    if args.morph_features:
        mc = load_conditions(args.morph_features, n)
    else:
        print(f"morphometry over {n} cases (1 mm only -- no augmentation) ...")
        mc = [("morph_1mm", feature_matrix(extract_all([r["path"] for r in recs])))]

    if args.features:
        dc = load_conditions(args.features, n)
    else:
        from fomo26.task3_brainage.extract import extract_deep
        dc = [("deep_1mm", extract_deep([r["path"] for r in recs], device=args.device))]

    print(f"\nmorph conditions ({len(mc)}): {', '.join(l for l, _ in mc)}")
    print(f"deep  conditions ({len(dc)}): {', '.join(l for l, _ in dc)}")
    check_stride([l for l, _ in dc])

    # Pooled design matrices. `groups` repeats the case index once per condition so
    # every fold split keeps a case's degraded copies together.
    Xm, Xd = pooled(mc), pooled(dc)
    ym, yd = np.tile(y, len(mc)), np.tile(y, len(dc))
    gm, gd = np.tile(np.arange(n), len(mc)), np.tile(np.arange(n), len(dc))

    dm = RidgeMember().fit(Xm, ym, groups=gm)
    dd = RidgeMember().fit(Xd, yd, groups=gd)
    w = args.blend

    # Report on the 1 mm rows only, so these numbers stay comparable with every
    # clean-fit measurement in the README.
    print("\n=== out-of-fold on the 1 mm condition (in-domain; optimistic)")
    evaluate(dm.oof[:n], y, "morphometry")
    evaluate(dd.oof[:n], y, f"deep (stride{STRIDE}/L{TAP}/{POOL}^3/TTA)")
    for ww in (0.0, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0):
        evaluate(ww * dm.oof[:n] + (1 - ww) * dd.oof[:n], y, f"blend w_morph={ww:.2f}")

    if len(dc) > 1:
        print("\n=== out-of-fold per deep condition (thickness invariance check)")
        for j, (lab, _) in enumerate(dc):
            evaluate(dd.oof[j * n:(j + 1) * n], y, lab)
    if len(mc) > 1:
        print("\n=== out-of-fold per morph condition")
        for j, (lab, _) in enumerate(mc):
            evaluate(dm.oof[j * n:(j + 1) * n], y, lab)

    print("\n=== cohort transfer (shift-predictive -- choose the blend weight HERE)")
    for a, b, nm in ((0, 1, "A->B"), (1, 0, "B->A")):
        tr, te = coh == a, coh == b
        pm = RidgeMember().fit(pooled([(l, A[tr]) for l, A in mc]), np.tile(y[tr], len(mc)),
                               groups=np.tile(np.arange(tr.sum()), len(mc))
                               ).predict(mc[0][1][te])
        pd_ = RidgeMember().fit(pooled([(l, A[tr]) for l, A in dc]), np.tile(y[tr], len(dc)),
                                groups=np.tile(np.arange(tr.sum()), len(dc))
                                ).predict(dc[0][1][te])
        for ww in (0.0, 0.1, 0.15, 0.2, 0.3):
            evaluate(ww * pm + (1 - ww) * pd_, y[te], f"{nm} w_morph={ww:.2f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from fomo26.task3_brainage.physics import FEATURES

    (out / "model.json").write_text(json.dumps({
        "morph": dm.to_dict(), "deep": dd.to_dict(), "blend_w_morph": w,
        "morph_features": list(FEATURES),
        "spec": {"stride": STRIDE, "tap": TAP, "pool": POOL, "tta_flip": True,
                 "shape": [160, 192, 176]},
        "augmentation": {"deep": [l for l, _ in dc], "morph": [l for l, _ in mc]},
        "n_train": len(y), "age_mean": float(y.mean()), "age_sd": float(y.std()),
        "calibration": {"shrink_k": args.shrink_k,
                        "center_in": float(y.mean()),
                        "center_out": (float(y.mean()) if args.cohort_mean is None
                                       else args.cohort_mean),
                        "fitted_against": os.environ.get(
                            "T3_CALIB_PROVENANCE",
                            "val leaderboard MAE 12.437 / r 0.590 (sub 9776877)")},
    }, indent=2))
    print(f"\nwrote {out/'model.json'}")


if __name__ == "__main__":
    main()
