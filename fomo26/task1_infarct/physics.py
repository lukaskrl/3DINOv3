"""Learning-free acute-infarct detector from the DWI/ADC mismatch.

An acute ischaemic infarct is defined radiologically by restricted diffusion:
bright on DWI b1000 AND dark on ADC. The second half matters -- DWI brightness
alone is also produced by "T2 shine-through" (a T2-hyperintense chronic lesion
bleeding into the DWI contrast), which has NORMAL-to-high ADC. Requiring low
ADC is what separates acute infarct from old white-matter disease.

Why this module exists at all, given we have a foundation model:

  * It has zero learned parameters, so it cannot overfit 21 cases -- its score
    on those 21 is an honest estimate, not a cross-validated one.
  * It anchors every learned model: a fine-tune that cannot beat it is not
    earning its complexity.
  * It is a fallback submission and a plausible ensemble member.

All features are reported as a grid rather than reduced to a single "best"
number, because picking the argmax over a threshold grid using 21 cases is
itself model selection and would inflate the estimate.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import ndimage


def _zscore_in_mask(vol, mask):
    v = vol[mask]
    mu, sd = float(v.mean()), float(v.std())
    return (vol - mu) / (sd + 1e-6)


def mismatch_map(case, erode_mm=3.0, smooth_mm=2.0, w_flair=0.0):
    """-> (score map, eroded brain mask).

    score = z(DWI) - z(ADC) + w_flair * z(FLAIR), all standardized inside the brain,
    smoothed at the scale of a small lesion. High score = bright DWI with dark ADC =
    restricted diffusion.

    `w_flair` > 0 exists because this map is the cascade's PROPOSER and its recall is
    the ceiling on the whole pipeline: the classifier detects 12/13 and the map
    proposes 12/13 at N=50, so nothing downstream can recover the 13th. FLAIR is what
    separates ACUTE from chronic -- the dominant confounder in this population -- so it
    sharpens the proposal RANKING rather than the raw diffusion signature.
    All z-scores use the EROSION-reduced mask, matching the pre-existing convention;
    an analysis script that normalizes over the un-eroded mask will not reproduce
    these ranks (measured: baseline sub-09 lands at 141 rather than 133).
    """
    sp = np.asarray(case.spacing, dtype=float)
    dwi = case.images[case.modalities.index("dwi")]
    adc = case.images[case.modalities.index("adc")]

    # Erode the brain mask: the brain/air boundary and skull-base susceptibility
    # artefacts produce the strongest false DWI-bright/ADC-dark signals.
    # Done with a spacing-aware distance transform rather than N binary_erosion
    # iterations, so an anisotropic grid erodes by `erode_mm` of ANATOMY on every
    # axis (iteration-based erosion would eat 6 mm of slice for every 0.5 mm in-plane).
    mask = case.mask
    if erode_mm > 0:
        eroded = ndimage.distance_transform_edt(mask, sampling=sp) >= erode_mm
        if eroded.any():
            mask = eroded

    score = _zscore_in_mask(dwi, mask) - _zscore_in_mask(adc, mask)
    if w_flair:
        if "flair" not in case.modalities:
            raise ValueError(f"w_flair={w_flair} needs a 'flair' channel; case "
                             f"{case.subject} has {case.modalities}")
        flair = case.images[case.modalities.index("flair")]
        score = score + w_flair * _zscore_in_mask(flair, mask)
    if smooth_mm > 0:
        score = ndimage.gaussian_filter(score, sigma=tuple(smooth_mm / sp))
    score = np.where(mask, score, -np.inf)
    return score, mask


def largest_component_size(binary, min_voxels=0):
    lab, n = ndimage.label(binary)
    if n == 0:
        return 0
    counts = np.bincount(lab.ravel())[1:]
    counts = counts[counts >= min_voxels]
    return int(counts.max()) if counts.size else 0


def features(case, thresholds=(1.5, 2.0, 2.5, 3.0), erode_mm=3.0, smooth_mm=2.0):
    """Scalar summaries of the mismatch map, all monotone in 'infarct present'."""
    score, mask = mismatch_map(case, erode_mm, smooth_mm)
    valid = score[mask]
    sp3 = float(np.prod(np.asarray(case.spacing, dtype=float)))

    out = {
        "max": float(valid.max()),
        "p999": float(np.percentile(valid, 99.9)),
        "p99": float(np.percentile(valid, 99.0)),
        "top100_mean": float(np.sort(valid)[-100:].mean()),
    }
    for t in thresholds:
        hot = (score >= t) & mask
        out[f"vol_t{t:g}"] = float(hot.sum() * sp3)
        out[f"cc_t{t:g}"] = float(largest_component_size(hot) * sp3)
    return out


def score_all(cases, **kw):
    """-> (feature-name list, (N, F) array) over an ordered case list."""
    rows = [features(c, **kw) for c in cases]
    names = list(rows[0])
    return names, np.array([[r[n] for n in names] for r in rows], dtype=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spacing", type=float, default=1.0)
    ap.add_argument("--erode_mm", type=float, default=3.0)
    ap.add_argument("--smooth_mm", type=float, default=2.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from fomo26.common.metrics import auroc_ci
    from fomo26.task1_infarct.data import load_all, labels_of

    recs, cases = load_all(target_spacing=args.spacing)
    y = labels_of(recs)
    print(f"{len(cases)} cases, {int(y.sum())} positive / {int((1 - y).sum())} negative\n")

    names, X = score_all(cases, erode_mm=args.erode_mm, smooth_mm=args.smooth_mm)
    print(f"{'feature':16} {'AUROC':>7}  {'95% CI':>16}")
    print("-" * 44)
    results = {}
    for j, n in enumerate(names):
        auc, lo, hi = auroc_ci(y, X[:, j])
        results[n] = {"auroc": auc, "ci": [lo, hi]}
        print(f"{n:16} {auc:7.3f}  [{lo:.3f}, {hi:.3f}]")

    if args.out:
        payload = {"features": names, "labels": y.tolist(),
                   "subjects": [r["subject"] for r in recs],
                   "scores": X.tolist(), "auroc": results}
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
