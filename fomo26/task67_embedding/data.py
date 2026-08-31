"""Preprocessing for tasks 6 + 7.

The input contract is the loosest of any FOMO26 task: **one NIfTI of undisclosed
modality**, RAS-reoriented and nothing else -- no skull-strip, no coregistration,
no resampling. The test set is Danish clinical routine, so assume thick slices,
intact skull, arbitrary field of view and an arbitrary intensity scale.

Four decisions, each with the measurement behind it:

1. **Resample to 1 mm isotropic first.** Not doing this is the bug that cost task 3
   validation attempt 1 (MAE 34.5): a fixed *voxel* box over a clinical acquisition
   puts the brain at the wrong physical extent. Everything downstream is in mm.

2. **Whole-volume percentile normalization to [-1, 1].** This is what pretraining
   did (verified -- see the `pretraining-normalization` note), so it is what the
   backbone's input distribution expects. It is field-of-view dependent, which is a
   real concern for task 7; `norm="brain"` is the A/B arm, not the default.

3. **Centre the box on the brain, but do NOT strip.** Task 5 measured that zeroing
   outside the mask costs 0.024 AUROC -- the backbone was pretrained on intact
   heads, so stripping trades a confound channel for a representation mismatch.
   deepbet is used only to locate the brain; the head goes in whole.

4. **Air-pad, never zero-pad.** After percentile normalization air is exactly -1,
   which is what makes `> -1` a valid foreground test and what makes padding
   indistinguishable from real background to the backbone.
"""
from __future__ import annotations

import numpy as np

from fomo26.task67_embedding.spec import (AIR, MAX_BRAIN_ML, MIN_BRAIN_ML, OUT_MM,
                                          SHAPE)


def load_ras(path, out_mm=OUT_MM):
    """NIfTI path -> (float32 array in RAS at `out_mm` isotropic, native spacing)."""
    import nibabel as nib
    import torch
    import torch.nn.functional as F

    img = nib.as_closest_canonical(nib.load(str(path)))
    arr = np.asanyarray(img.dataobj, dtype=np.float32)
    while arr.ndim > 3:
        arr = arr[..., 0]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    native = tuple(float(v) for v in img.header.get_zooms()[:3])

    if max(abs(s - out_mm) for s in native) > 1e-3:
        out_shape = tuple(max(1, int(round(n * s / out_mm))) for n, s in zip(arr.shape, native))
        t = torch.from_numpy(np.ascontiguousarray(arr))[None, None]
        arr = F.interpolate(t, size=out_shape, mode="trilinear",
                            align_corners=False)[0, 0].numpy()
    return arr, native


def background_threshold(arr):
    """Intensity at or below which a voxel is background.

    Median + 5 MAD. Exactly zero when the background is exactly zero (so the result
    is bit-identical on clean input), and it rises above the noise floor when an
    upstream step left faint non-zero background -- the failure that sent task 3's
    morphometry to -548 years.

    GUARD: the rule assumes a background-dominated volume so the median sits inside
    background. The container validator's fixture is 32x32x16 of pure noise, where
    the threshold lands above the max and masks everything away. Below a 0.5%
    foreground fraction we declare the whole volume content instead.
    """
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    thr = med + 5.0 * 1.4826 * mad
    if float((arr > thr).mean()) < 0.005:
        return float(arr.min()) - 1.0
    return thr


def percentile_norm(arr, lower=0.05, upper=99.95, mask=None):
    """Percentile scaling to [-1, 1] with clipping.

    `mask=None` reproduces pretraining (percentiles over the whole volume, air -> -1).
    Passing a brain mask computes them inside the brain instead, which removes the
    field-of-view dependence at the cost of no longer matching pretraining. That is
    the A/B, not the default.
    """
    src = arr[mask] if mask is not None and mask.any() else arr
    lo, hi = np.percentile(src, [lower, upper])
    return np.clip((arr - lo) / (hi - lo + 1e-6) * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)


class BrainMasker:
    """Lazily-loaded deepbet, reused across calls (model load costs ~1 s).

    Skull-stripping tools are explicitly permitted preprocessing (the FAQ names
    SynthStrip / HD-BET / ROBEX / BET). deepbet is used because it ships its weights
    inside the wheel, so the container downloads nothing at run time.
    """

    def __init__(self, no_gpu=False):
        self._bet = None
        self._no_gpu = no_gpu

    def __call__(self, arr, spacing):
        import nibabel as nib
        if self._bet is None:
            from deepbet import BrainExtraction
            self._bet = BrainExtraction(no_gpu=self._no_gpu)
        affine = np.diag([float(spacing[0]), float(spacing[1]), float(spacing[2]), 1.0])
        img = nib.Nifti1Image(np.ascontiguousarray(arr, np.float32), affine)
        _, mask_img, _ = self._bet.run(img)
        return np.asanyarray(mask_img.dataobj) > 0.5


def foreground_center(arr, thr=None):
    """Centre of the foreground bounding box, in voxels. The dependency-free fallback."""
    thr = background_threshold(arr) if thr is None else thr
    fg = arr > thr
    if not fg.any():
        return np.array(arr.shape, dtype=np.float64) / 2.0, fg
    idx = np.argwhere(fg)
    return (idx.min(0) + idx.max(0) + 1) / 2.0, fg


def brain_center(arr, spacing=(OUT_MM,) * 3, masker=None, keep_mask=False):
    """-> (centre in voxels, info dict). Brain-mask centroid when it is plausible.

    The guard matters more than the mask. A mask that "works" on a volume with no
    head in it returns a confident centre for nonsense -- task 5 measured exactly
    that on the validator fixture. Anything outside 300-2500 mL falls back to the
    foreground bounding box, which cannot be confidently wrong in the same way.
    """
    info = {"source": "deepbet", "brain_vol_ml": 0.0, "notes": []}
    mask = None
    if masker is not None:
        try:
            mask = masker(arr, spacing)
        except Exception as exc:                              # pragma: no cover
            info["notes"].append(f"deepbet failed: {type(exc).__name__}: {exc}")
            mask = None
    if mask is not None and mask.any():
        vol_ml = float(mask.sum() * float(np.prod(spacing)) / 1000.0)
        info["brain_vol_ml"] = vol_ml
        if MIN_BRAIN_ML <= vol_ml <= MAX_BRAIN_ML:
            if keep_mask:
                info["mask"] = mask
            return np.argwhere(mask).mean(0), info
        info["notes"].append(f"implausible brain volume {vol_ml:.0f} mL")
    info["source"] = "foreground"
    centre, _ = foreground_center(arr)
    return centre, info


def place_in_box(arr, centre, shape=SHAPE, fill=AIR):
    """Place `arr` in a fixed box so that `centre` (voxels) lands at the box centre."""
    out = np.full(shape, fill, dtype=np.float32)
    src_slices, dst_slices = [], []
    for ax in range(3):
        lo = int(round(centre[ax] - shape[ax] / 2.0))
        s0, s1 = max(0, lo), min(arr.shape[ax], lo + shape[ax])
        if s1 <= s0:
            return out, 1.0
        src_slices.append(slice(s0, s1))
        dst_slices.append(slice(s0 - lo, s1 - lo))
    out[tuple(dst_slices)] = arr[tuple(src_slices)]
    filled = float(np.prod([s.stop - s.start for s in dst_slices])) / float(np.prod(shape))
    return out, 1.0 - filled


def prepare_volume(path, masker=None, shape=SHAPE, norm="volume", want_mask=False):
    """NIfTI path -> ((shape) float32 in [-1, 1], info dict). The one production path.

    `want_mask=True` additionally places the deepbet brain mask in the same box and
    returns it as `info["mask"]`, so the morphometry block reads exactly the mask
    that centred the volume rather than re-deriving one that could disagree.
    """
    arr, native = load_ras(path)
    centre, info = brain_center(arr, (OUT_MM,) * 3, masker, keep_mask=want_mask)
    mask = None
    if norm == "brain":
        thr = background_threshold(arr)
        mask = arr > thr
    vol, empty_frac = place_in_box(percentile_norm(arr, mask=mask), centre, shape)
    if want_mask:
        raw = info.pop("mask", None)
        info["mask"] = (None if raw is None else
                        place_in_box(raw.astype(np.float32), centre, shape, fill=0.0)[0] > 0.5)
    info.update(native_spacing=native, resampled_shape=tuple(arr.shape),
                centre=tuple(float(c) for c in centre), empty_frac=empty_frac, norm=norm)
    return vol, info
