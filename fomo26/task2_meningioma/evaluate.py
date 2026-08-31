"""Choose the Task 2 decision rule from out-of-fold probability maps.

`train.py` writes one probability map per case (its own out-of-fold prediction).
This module inverts each map to the native grid ONCE and then sweeps threshold x
component rule x minimum size over the cached native maps, which makes an
otherwise expensive search essentially free.

What to select on, and why not mean Dice alone
----------------------------------------------
23 cases is not enough to rank two decent models by mean Dice; the bootstrap
interval is wider than the entire FOMO25 leaderboard for this task (winner 0.261
against a 0.259 baseline). Two guards are therefore printed alongside every
candidate:

* **hit rate** -- the fraction of cases whose predicted mask overlaps the tumour
  at all. Mean Dice factorises roughly as (hit rate) x (Dice given a hit), and
  the hit-rate term is both the larger lever and the more stable estimate.
* **small vs. large breakdown** at 1000 mm^3. The validation and test cohorts are
  Danish and ~17 years older than the finetuning cohort, where meningiomas skew
  smaller and more incidental. A rule that wins on aggregate Dice by sacrificing
  the small tumours is buying a number that will not survive the domain shift, so
  it is reported separately rather than averaged away.

A bootstrap over cases is reported for the winner so the margin over the runner-up
can be read against its own noise instead of taken at face value.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from fomo26.common.io import invert_to_native
from fomo26.common.metrics import dice, nsd_family
from fomo26.task2_meningioma.data import load_all, tumour_volumes
from fomo26.task2_meningioma.postproc import postprocess

SMALL_MM3 = 1000.0


def load_native_maps(run_dir, recs, cases, tfs):
    """-> list of (subject, native prob map, native GT, spacing, volume_mm3, intracranial).

    Everything is inverted to the native grid ONCE here, including the
    intracranial gate, so the sweep below is pure array arithmetic.
    """
    from fomo26.task2_meningioma.anatomy import intracranial_mask
    from fomo26.task2_meningioma.data import MODALITIES

    map_dir = Path(run_dir) / "oof_maps"
    vols = tumour_volumes(cases, tfs)
    dwi_i = MODALITIES.index("dwi")
    out = []
    for rec, case, tf, vol in zip(recs, cases, tfs, vols):
        p = map_dir / f"{case.subject}.npy"
        if not p.is_file():
            continue
        prob = invert_to_native(np.load(p).astype(np.float32), tf, "trilinear")
        gt = nib.load(rec["seg"]).get_fdata() > 0
        intra, _ = intracranial_mask(case.images, case.mask, dwi_i, case.spacing)
        intra = invert_to_native(intra.astype(np.float32), tf, "trilinear") > 0.5
        out.append((case.subject, prob, gt, tf.native_spacing, float(vol), intra))
    return out


def score_rule(entries, rule, with_nsd=False):
    """Apply one decision rule to every case. -> summary dict."""
    rule = dict(rule)
    use_intra = rule.pop("intracranial", False)
    dices, hits, smalls, nsds = [], [], [], []
    for _, prob, gt, spacing, vol, intra in entries:
        mask = postprocess(prob, spacing=spacing,
                           intracranial=intra if use_intra else None, **rule)
        d = dice(mask, gt)
        dices.append(d)
        hits.append(bool((mask & gt).any()))
        smalls.append(vol < SMALL_MM3)
        if with_nsd:
            nsds.append(nsd_family(mask, gt, spacing))

    d = np.array(dices)
    s = np.array(smalls)
    out = {
        "rule": {**rule, "intracranial": use_intra},
        "mean_dice": float(d.mean()),
        "median_dice": float(np.median(d)),
        "hit_rate": float(np.mean(hits)),
        "mean_dice_small": float(d[s].mean()) if s.any() else None,
        "mean_dice_large": float(d[~s].mean()) if (~s).any() else None,
        "n_small": int(s.sum()),
        "per_case_dice": {e[0]: float(v) for e, v in zip(entries, dices)},
    }
    if with_nsd:
        for k in nsds[0]:
            out[f"mean_{k}"] = float(np.mean([n[k] for n in nsds]))
    return out


def bootstrap_dice(entries, rule, n_boot=2000, seed=0):
    """95% interval on mean Dice, resampling CASES."""
    rule = dict(rule)
    use_intra = rule.pop("intracranial", False)
    per = np.array([dice(postprocess(p, spacing=sp,
                                     intracranial=intra if use_intra else None, **rule), g)
                    for _, p, g, sp, _, intra in entries])
    rng = np.random.default_rng(seed)
    boots = [per[rng.integers(0, per.size, per.size)].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(per.mean()), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--spacing", type=float, nargs="+", default=[1.0],
                    help="target spacing the run was TRAINED at: scalar (isotropic) or three\n"
                         "per-axis values. Must match the run -- the cached OOF maps live on\n"
                         "that grid, and scoring them against cases loaded at a different\n"
                         "spacing silently compares mismatched arrays.")
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ap.add_argument("--keep_top", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--min_size_mm3", type=float, nargs="+", default=[0.0, 50.0, 200.0])
    ap.add_argument("--top_n", type=int, default=12, help="rows to print")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    args.spacing = args.spacing[0] if len(args.spacing) == 1 else tuple(args.spacing)
    recs, cases, tfs = load_all(target_spacing=args.spacing)
    entries = load_native_maps(run_dir, recs, cases, tfs)
    if not entries:
        raise SystemExit(f"no out-of-fold maps in {run_dir}/oof_maps")
    n_small = int(sum(e[4] < SMALL_MM3 for e in entries))
    print(f"{len(entries)} out-of-fold maps ({n_small} tumours < {SMALL_MM3:g} mm^3), "
          f"inverted to native grids\n", flush=True)

    results = []
    for t in args.thresholds:
        for k in args.keep_top:
            for m in args.min_size_mm3:
                for intra in (False, True):
                    rule = {"threshold": t, "keep_top": k, "min_size_mm3": m,
                            "fill_holes": True, "fallback_voxels": 10,
                            "intracranial": intra}
                    results.append(score_rule(entries, rule))

    results.sort(key=lambda r: -r["mean_dice"])
    print(f"{'thr':>5s} {'top':>4s} {'minmm3':>7s} {'intra':>6s} {'meanDice':>9s} "
          f"{'medDice':>8s} {'hit':>5s} {'small':>6s} {'large':>6s}")
    for r in results[:args.top_n]:
        q = r["rule"]
        print(f"{q['threshold']:5.2f} {q['keep_top']:4d} {q['min_size_mm3']:7.0f} "
              f"{str(q['intracranial']):>6s} {r['mean_dice']:9.3f} {r['median_dice']:8.3f} "
              f"{r['hit_rate']:5.2f} {(r['mean_dice_small'] or 0):6.3f} "
              f"{(r['mean_dice_large'] or 0):6.3f}")

    best = results[0]
    full = score_rule(entries, best["rule"], with_nsd=True)
    m, lo, hi = bootstrap_dice(entries, best["rule"])
    print(f"\nbest rule: {best['rule']}")
    print(f"  mean Dice {m:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  (23-case CI is wide by "
          f"construction -- read it before believing a margin)")
    print(f"  NSD @1/2/3  {full['mean_nsd@1']:.3f} / {full['mean_nsd@2']:.3f} / "
          f"{full['mean_nsd@3']:.3f}")
    print(f"  hit rate {full['hit_rate']:.3f} | small {full['mean_dice_small']} | "
          f"large {full['mean_dice_large']}")

    worst = sorted(full["per_case_dice"].items(), key=lambda kv: kv[1])[:5]
    print("  worst cases: " + ", ".join(f"{k}={v:.2f}" for k, v in worst))

    payload = {"sweep": [{k: v for k, v in r.items() if k != "per_case_dice"}
                         for r in results],
               "best": full, "bootstrap": {"mean": m, "lo": lo, "hi": hi}}
    with open(run_dir / "evaluate.json", "w") as f:
        json.dump(payload, f, indent=2)
    with open(run_dir / "decision_rule.json", "w") as f:
        json.dump(best["rule"], f, indent=2)
    print(f"\nwrote {run_dir}/evaluate.json and {run_dir}/decision_rule.json")


if __name__ == "__main__":
    main()
