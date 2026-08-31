"""Is the ranking score computed FROM the lesion, or from something else?

A model can post a strong AUROC while never looking at the pathology -- it only
has to find some image property that correlates with the label across the 21
released cases. That failure mode is invisible to AUROC and invisible to Dice,
but it is fatal on a 320-case test set drawn from a different distribution.

The decisive measurement is not "did the prediction overlap the lesion" (Dice)
but "did the voxels that DETERMINE the score lie in the lesion". `pool_score`
takes the mean of the top-k voxels of the smoothed probability map, so those
top-k voxels literally are the submission. If they sit inside the annotated
lesion, the score is lesion-driven. If they sit 40 mm away in the contralateral
hemisphere, the model is right for the wrong reason.

Reported per case:
  top_k_in_gt   fraction of the score-determining voxels inside the lesion  <-- the answer
  max_in_gt     highest probability anywhere inside the lesion
  global_max    highest probability anywhere in the brain
  peak_dist     distance from the global peak to the nearest lesion voxel (mm)

`max_in_gt` vs `global_max` separates the two benign-vs-fatal readings of
Dice = 0: a model that peaks ON the lesion but below the 0.5 threshold (benign,
a calibration/threshold issue) looks completely different from one whose
lesion response is flat while it lights up elsewhere (fatal, a confound).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage

from fomo26.task1_infarct.data import MODALITIES, load_all
from fomo26.task1_infarct.physics import mismatch_map


def analyse(prob, gt, mask, top_k=50, smooth_sigma=1.0):
    p = ndimage.gaussian_filter(prob.astype(np.float32), sigma=smooth_sigma) if smooth_sigma else prob
    p = np.where(mask, p, 0.0)

    flat = p.ravel()
    k = min(top_k, flat.size)
    top_idx = np.argpartition(flat, -k)[-k:]
    top_in_gt = float(gt.ravel()[top_idx].mean())

    peak = np.unravel_index(int(np.argmax(p)), p.shape)
    dist = float(ndimage.distance_transform_edt(~gt)[peak]) if gt.any() else float("nan")

    return {
        "top_k_in_gt": top_in_gt,
        "max_in_gt": float(p[gt].max()) if gt.any() else float("nan"),
        "global_max": float(p.max()),
        "peak_dist": dist,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--maps_dir", default="")
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--smooth_sigma", type=float, default=1.0)
    args = ap.parse_args()

    maps_dir = Path(args.maps_dir or Path(args.run_dir) / "oof_maps")
    recs, cases = load_all(target_spacing=1.0)

    print(f"{'sub':8} {'lesion mm3':>10} | {'MODEL':^38} | {'PHYSICS':^20}")
    print(f"{'':8} {'':>10} | {'topk_in_gt':>10} {'max_in_gt':>9} {'glob_max':>8} {'dist':>7} "
          f"| {'topk_in_gt':>10} {'dist':>7}")
    print("-" * 96)

    lesion_driven = phys_driven = n = 0
    for c in cases:
        if c.seg is None or c.seg.sum() == 0:
            continue
        f = maps_dir / f"{c.subject}.npz"
        if not f.is_file():
            continue
        prob = np.load(f)["prob"].astype(np.float32)
        gt = c.seg > 0
        m = analyse(prob, gt, c.mask, args.top_k, args.smooth_sigma)

        pscore, pmask = mismatch_map(c)
        pscore = np.where(np.isfinite(pscore), pscore, pscore[np.isfinite(pscore)].min())
        pm = analyse(pscore, gt, pmask, args.top_k, smooth_sigma=0.0)

        n += 1
        lesion_driven += m["top_k_in_gt"] > 0.5
        phys_driven += pm["top_k_in_gt"] > 0.5
        print(f"{c.subject:8} {int(gt.sum()):10d} | {m['top_k_in_gt']:10.2f} {m['max_in_gt']:9.3f} "
              f"{m['global_max']:8.3f} {m['peak_dist']:7.1f} | {pm['top_k_in_gt']:10.2f} "
              f"{pm['peak_dist']:7.1f}")

    print(f"\nscore is lesion-driven (>50% of top-{args.top_k} voxels inside GT):")
    print(f"  model   {lesion_driven}/{n}")
    print(f"  physics {phys_driven}/{n}")


if __name__ == "__main__":
    main()
