"""Volume IO and preprocessing shared by all FOMO26 tasks.

The preprocessing here reproduces the SSL pretraining pipeline's *order of
operations*, because a mismatch silently shifts the backbone's input
distribution:

    train.py:469-495   LoadImaged -> nan_to_num -> ScaleIntensityRangePercentilesd
                       (0.05, 99.95 -> [-1, 1], clip) -> CropForegroundSwapSliceDims
                       (select_fn = x > -1) -> RandomResizedCrop3d -> resize

Two details that are easy to get wrong and are load-bearing:

1. The percentiles are computed over the WHOLE volume, background included.
   Since >50% of a brain volume is air at exactly 0, the 0.05th percentile is 0
   and air maps to exactly -1 -- which is what makes `select_fn = x > -1` a
   valid foreground test downstream. Computing percentiles inside a brain mask
   instead would break that invariant.

2. Axis order. `CropForegroundSwapSliceDims` permutes so the two in-plane axes
   come first and the SLICE axis is last, and `RandomResizedCrop3d.randomize`
   documents the same ("first two dimensions are dicom slice dims/in-plane
   dims, third is number of slices"). So the tensor the ViT saw during
   pretraining is (in-plane, in-plane, slice), and RoPE learned position
   statistics in that frame. FOMO nifti volumes are already RAS (x, y, z) with
   z the thick slice axis, so the permutation is the identity -- but
   `to_pretrain_axes` asserts it rather than assuming it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

AIR = -1.0


def load_nifti(path):
    """-> (float32 array (X, Y, Z), affine, spacing triple)."""
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj, dtype=np.float32)
    while arr.ndim > 3:
        arr = arr[..., 0]
    spacing = tuple(float(v) for v in img.header.get_zooms()[:3])
    return arr, img.affine, spacing


def percentile_norm(arr, lower=0.05, upper=99.95):
    """Whole-volume percentile scaling to [-1, 1] with clipping (pretraining match)."""
    arr = np.nan_to_num(arr, nan=float(np.nanmean(arr)) if np.isnan(arr).any() else 0.0)
    lo, hi = np.percentile(arr, [lower, upper])
    return np.clip((arr - lo) / (hi - lo + 1e-6) * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)


def to_pretrain_axes(arr, spacing):
    """Permute so axes are (in-plane, in-plane, slice), as during pretraining.

    Mirrors `CropForegroundSwapSliceDims.get_permutation`, which picks the pair of
    axes with (near-)equal spacing as the in-plane pair.
    """
    s = spacing
    if abs(s[0] - s[1]) < 1e-2:
        perm = (0, 1, 2)
    elif abs(s[0] - s[2]) < 1e-2:
        perm = (0, 2, 1)
    elif abs(s[1] - s[2]) < 1e-2:
        perm = (1, 2, 0)
    else:
        raise RuntimeError(f"cannot identify the slice axis from spacing {s}")
    return np.transpose(arr, perm), tuple(spacing[p] for p in perm), perm


def as_spacing(target_spacing):
    """Scalar -> isotropic triple; 3-sequence -> itself. Anisotropic targets matter here:
    native in-plane is 0.44-0.9 mm but slices are 5.2-7.2 mm, so upsampling the slice axis
    to 0.5 mm interpolates ~12x and manufactures no information, while in-plane 0.5 mm
    recovers detail we would otherwise throw away."""
    return np.broadcast_to(np.asarray(target_spacing, dtype=np.float64).ravel(), (3,)).copy()


def resize_to(arr, out_shape, mode="trilinear"):
    """Resize a 3D array to an EXACT shape. 'nearest' for labels.

    Separated from `resample` because inverting a resample must land on the shape
    that was recorded, not on whatever `round(n * s / t)` happens to produce the
    second time: the forward and backward roundings are not inverses, and a
    one-voxel drift turns into a silent off-by-one when the mask is pasted back
    into the native grid.
    """
    out_shape = tuple(int(v) for v in out_shape)
    if out_shape == tuple(arr.shape):
        return arr
    t = torch.from_numpy(np.ascontiguousarray(arr))[None, None].float()
    kw = {} if mode == "nearest" else {"align_corners": False}
    t = F.interpolate(t, size=out_shape, mode=mode, **kw)
    return t[0, 0].numpy().astype(arr.dtype)


def resample(arr, spacing, target_spacing, mode="trilinear"):
    """Resample a 3D array to `target_spacing` mm (scalar or per-axis). 'nearest' for labels."""
    src = as_spacing(spacing)
    tgt = as_spacing(target_spacing)
    out_shape = tuple(max(1, int(round(n * s / t))) for n, s, t in zip(arr.shape, src, tgt))
    return resize_to(arr, out_shape, mode), tuple(tgt)


def brain_bbox(mask, margin=2):
    """Tight bounding box of a boolean mask, expanded by `margin` voxels per side."""
    if not mask.any():
        return tuple(slice(0, n) for n in mask.shape)
    out = []
    for ax in range(3):
        idx = np.where(mask.any(axis=tuple(a for a in range(3) if a != ax)))[0]
        lo = max(0, int(idx.min()) - margin)
        hi = min(mask.shape[ax], int(idx.max()) + 1 + margin)
        out.append(slice(lo, hi))
    return tuple(out)


@dataclass
class Transform:
    """Everything needed to map a prediction back onto the native NIfTI grid.

    Task 1 never needed this: its output is one scalar. A segmentation submission
    is scored voxel-wise against the ORIGINAL image, and the challenge validator
    rejects any mask whose shape differs from the reference, so the preprocessing
    chain has to be exactly invertible.

    `prepare_case` applies, in order: permute (`to_pretrain_axes`) -> crop
    (`brain_bbox`) -> resample. Inversion walks that backwards.
    """
    orig_shape: tuple            # native NIfTI shape, before any permutation
    orig_affine: np.ndarray
    native_spacing: tuple        # native spacing, in native axis order
    perm: tuple                  # axis permutation applied by `to_pretrain_axes`
    bbox: tuple                  # crop, expressed in PERMUTED native-spacing voxels
    cropped_shape: tuple         # shape after the crop, BEFORE the resample
    target_spacing: tuple
    final_shape: tuple           # shape the model sees (== Case.shape)

    def as_dict(self):
        """Plain JSON/npz-friendly payload (slices are not serializable)."""
        return {
            "orig_shape": list(self.orig_shape),
            "orig_affine": np.asarray(self.orig_affine).tolist(),
            "native_spacing": list(self.native_spacing),
            "perm": list(self.perm),
            "bbox": [[int(s.start), int(s.stop)] for s in self.bbox],
            "cropped_shape": list(self.cropped_shape),
            "target_spacing": list(self.target_spacing),
            "final_shape": list(self.final_shape),
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            orig_shape=tuple(d["orig_shape"]),
            orig_affine=np.asarray(d["orig_affine"], dtype=np.float64),
            native_spacing=tuple(d["native_spacing"]),
            perm=tuple(d["perm"]),
            bbox=tuple(slice(int(a), int(b)) for a, b in d["bbox"]),
            cropped_shape=tuple(d["cropped_shape"]),
            target_spacing=tuple(d["target_spacing"]),
            final_shape=tuple(d["final_shape"]),
        )


def invert_to_native(arr, tf: Transform, mode="trilinear"):
    """Model-space array (shape `tf.final_shape`) -> native-grid array (`tf.orig_shape`).

    Use mode='trilinear' for a probability map (then threshold in native space --
    thresholding first and resampling a binary mask loses the sub-voxel boundary
    and costs Dice on the small tumours, which is exactly where this task is won)
    and 'nearest' only when inverting an already-binary mask.
    """
    a = np.asarray(arr)
    if tuple(a.shape) != tuple(tf.final_shape):
        raise ValueError(f"expected {tf.final_shape}, got {a.shape}")

    a = resize_to(a.astype(np.float32), tf.cropped_shape, mode)

    permuted_shape = tuple(tf.orig_shape[p] for p in tf.perm)
    out = np.zeros(permuted_shape, dtype=np.float32)
    out[tf.bbox] = a

    return np.transpose(out, np.argsort(tf.perm))


@dataclass
class Case:
    """One preprocessed session: co-registered modalities on a shared isotropic grid."""
    subject: str
    images: np.ndarray           # (M, X, Y, Z) float32 in [-1, 1], modality order = `modalities`
    modalities: tuple
    mask: np.ndarray             # (X, Y, Z) bool brain/foreground
    spacing: tuple               # isotropic, mm
    seg: np.ndarray | None = None   # (X, Y, Z) uint8, when a lesion mask exists
    label: int | None = None

    @property
    def shape(self):
        return self.images.shape[1:]


def prepare_case(subject, modality_paths, seg_path=None, label=None,
                 target_spacing=1.0, crop_to_brain=True, margin=2,
                 return_transform=False, seg_mode="nearest"):
    """Load + normalize + crop + resample one session into a `Case`.

    `modality_paths` is an ordered {name: path} mapping. All modalities are assumed
    co-registered onto a common grid (true within a FOMO session -- verified: identical
    shapes and affines), so one mask and one resampling apply to all of them.

    With `return_transform=True` also returns a `Transform` recording the exact
    permute/crop/resample chain, so a prediction can be mapped back onto the
    native grid via `invert_to_native`. Task 2 (segmentation) needs this; Task 1
    does not, and the default keeps its behaviour unchanged.
    """
    names = tuple(modality_paths)
    arrs, spacing, affine = [], None, None
    for name in names:
        arr, aff, sp = load_nifti(modality_paths[name])
        if spacing is None:
            spacing, affine = sp, aff
            ref_shape = arr.shape
        elif arr.shape != ref_shape:
            raise ValueError(f"{subject}/{name}: shape {arr.shape} != {ref_shape}; not co-registered")
        arrs.append(percentile_norm(arr))

    orig_shape = tuple(ref_shape)
    native_spacing = tuple(spacing)

    vol = np.stack(arrs, 0)                                   # (M, X, Y, Z)
    seg = None
    if seg_path is not None and Path(seg_path).is_file():
        seg = (load_nifti(seg_path)[0] > 0.5).astype(np.uint8)

    # -> (in-plane, in-plane, slice), pretraining frame
    _, spacing, perm = to_pretrain_axes(vol[0], spacing)
    vol = np.stack([np.transpose(v, perm) for v in vol], 0)
    if seg is not None:
        seg = np.transpose(seg, perm)

    mask = (vol > AIR).any(axis=0)
    bb = brain_bbox(mask, margin) if crop_to_brain else tuple(slice(0, n) for n in mask.shape)
    vol = vol[(slice(None),) + bb]
    mask = mask[bb]
    if seg is not None:
        seg = seg[bb]
    cropped_shape = tuple(mask.shape)

    vol = np.stack([resample(v, spacing, target_spacing, "trilinear")[0] for v in vol], 0)
    mask_r, _ = resample(mask.astype(np.float32), spacing, target_spacing, "trilinear")
    mask = mask_r > 0.5
    if seg is not None:
        # `seg_mode="trilinear"` (+ 0.5) is partial-volume averaging rather than
        # point sampling. Measured on the 23 Task 2 masks, the native-space round
        # trip of the label itself goes 0.92 -> 0.97 mean Dice, and the gain is
        # concentrated on the SMALL tumours (sub-06, 324 mm^3: 0.84 -> 0.99) --
        # which is precisely the regime the score is decided in. Default stays
        # "nearest" so Task 1's cached cases are unaffected.
        seg, _ = resample(seg.astype(np.float32), spacing, target_spacing, seg_mode)
        seg = (seg > 0.5).astype(np.uint8) if seg_mode != "nearest" else seg.astype(np.uint8)

    case = Case(subject=subject, images=vol.astype(np.float32), modalities=names,
                mask=mask, spacing=tuple(as_spacing(target_spacing)), seg=seg, label=label)
    if not return_transform:
        return case
    tf = Transform(orig_shape=orig_shape, orig_affine=np.asarray(affine, dtype=np.float64),
                   native_spacing=native_spacing, perm=tuple(perm), bbox=bb,
                   cropped_shape=cropped_shape,
                   target_spacing=tuple(as_spacing(target_spacing)),
                   final_shape=tuple(case.shape))
    return case, tf
