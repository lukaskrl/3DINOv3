"""The decision rule that turns a probability map into the submitted mask.

Shared by `evaluate.py` (which chooses the parameters) and `predict.py` (which
applies them), so the numbers we select on are the numbers the container emits.

Three ideas, in descending order of how much they are worth:

1. **Threshold.** Dice and NSD are not rank-only the way Task 1's AUROC was, so
   unlike Task 1 there is a real number to calibrate. A few-shot model trained
   with a Dice loss on a heavily imbalanced target is usually under-confident;
   the optimum is routinely well below 0.5 and moves the score by more than any
   architectural choice available in the remaining time.

2. **One tumour per case.** 21 of the 23 released cases are a single connected
   component (the other two are a dominant mass plus slivers), so keeping only
   the best component is a strong prior. "Best" is scored by summed probability
   rather than by volume: a large, diffuse, low-confidence WMH field can easily
   out-volume a small confident meningioma, and picking by volume would
   systematically choose the confounder on exactly the elderly cohort we are
   being tested on.

3. **Never emit an empty mask.** The organizers' container-validator asserts
   `np.unique(mask) == [0, 1]`, so an all-zero prediction is not merely a zero
   score, it fails validation. When nothing clears the threshold we fall back to
   the top-`fallback_voxels` voxels of the map. Dice on a fallback is ~0 either
   way, so this costs nothing and removes a failure mode.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def postprocess(prob, threshold=0.5, keep_top=1, min_size_mm3=0.0,
                spacing=(1.0, 1.0, 1.0), fill_holes=True, fallback_voxels=10,
                intracranial=None):
    """Probability map -> binary mask, applied on the NATIVE grid.

    `keep_top=0` keeps every component that survives `min_size_mm3`;
    `keep_top=n` keeps the n components with the largest summed probability.

    `intracranial` is an optional boolean mask (parenchyma dilated by ~20 mm, see
    `anatomy.intracranial_mask`) outside which probability is zeroed. Measured over
    all 23 released cases, a 20 mm margin retains 100.00% of every ground-truth
    tumour -- extra-axial as they are -- while deleting scalp, skull and neck from
    the search space. 10 mm is NOT safe: it loses 59% of sub-13.
    """
    prob = np.asarray(prob, dtype=np.float32)
    if intracranial is not None:
        prob = np.where(intracranial, prob, 0.0)
    mask = prob > threshold

    if mask.any():
        vox_mm3 = float(np.prod(spacing))
        lab, n = ndimage.label(mask)
        if n:
            sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:] * vox_mm3
            scores = ndimage.sum(prob, lab, index=np.arange(1, n + 1))
            keep = np.where(sizes >= min_size_mm3)[0]
            if keep.size and keep_top:
                order = keep[np.argsort(scores[keep])[::-1]][:keep_top]
                keep = order
            mask = np.isin(lab, keep + 1) if keep.size else np.zeros_like(mask)

    if not mask.any() and fallback_voxels > 0:
        # required by the validator; also the only sane behaviour when every case
        # in the cohort is known to contain a tumour.
        k = min(int(fallback_voxels), prob.size)
        flat = np.argpartition(prob.ravel(), -k)[-k:]
        mask = np.zeros(prob.shape, dtype=bool)
        mask.ravel()[flat] = True

    if fill_holes and mask.any():
        mask = ndimage.binary_fill_holes(mask)
    return mask


def apply_selection(prob_model, selected, transform, threshold, dilate=2,
                    fill_holes=True, fallback_voxels=10):
    """Model-space component choice -> native-space binary mask.

    The selection is made on the 1 mm isotropic grid (where shape descriptors and
    distance transforms are undistorted), but the PROBABILITY MAP, not the binary
    mask, is what travels back to the native grid -- thresholding after the
    trilinear inversion keeps the sub-voxel boundary that a nearest-neighbour trip
    would throw away. `dilate` guards the few boundary voxels that inversion would
    otherwise clip.
    """
    from fomo26.common.io import invert_to_native

    keep = ndimage.binary_dilation(selected, iterations=dilate) if dilate else selected
    native = invert_to_native((prob_model * keep).astype(np.float32), transform, "trilinear")
    mask = native > threshold
    if not mask.any() and fallback_voxels > 0:
        k = min(int(fallback_voxels), native.size)
        flat = np.argpartition(native.ravel(), -k)[-k:]
        mask = np.zeros(native.shape, dtype=bool)
        mask.ravel()[flat] = True
    if fill_holes and mask.any():
        mask = ndimage.binary_fill_holes(mask)
    return mask


def default_rule():
    """The rule shipped when no sweep has been run yet."""
    return {"threshold": 0.5, "keep_top": 1, "min_size_mm3": 0.0,
            "fill_holes": True, "fallback_voxels": 10}
