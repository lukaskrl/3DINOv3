"""Brain-referenced canonicalization for FOMO26 Task 5.

Task 5's finetuning volumes carry a confound that dominates every learned
signal: the PACS export cropped control folders to the brain (133-167 mm
anterior-posterior) and left case folders at the full acquisition field of view
(146-250 mm). Measured on the 48-subject build, **AP field of view alone
classifies polymicrogyria at AUROC 0.925**, and a naive brain-trim only moves it
to 0.922 because the residual is face and occiput rather than noise slices.

The fix cannot be a subtraction, because "how much extra was exported" is
exactly what varies. It has to be a positive construction: locate the brain,
then resample every subject into the *same anatomical box at the same
resolution*, so that field of view is not merely uninformative but
unrepresentable. That is what this module does, and the same function runs at
inference time inside the container, where the input is a defaced Danish
clinical T1 rather than a stack of Canadian JPEGs.

**Rules.** The challenge FAQ ("What preprocessing is allowed on FOMO300K in the
Methods Track?") explicitly permits skull-stripping (naming SynthStrip, HD-BET,
ROBEX, BET), N4 bias correction, registration to MNI152, and reorientation /
resampling / intensity normalization -- on both tracks. What is forbidden is
using pretrained models to *generate supervision*: segmentation labels or other
derived annotations. A brain mask used to place a box and to normalize
intensities is preprocessing, which is why `deepbet` is used here; deriving
tissue-class volumes as model *features* would not be, which is why the
morphometry in `morphometry.py` reads intensity thresholds inside the stripped
image instead (same line `task3_brainage/physics.py` draws).

`deepbet` was chosen over the tools the FAQ names because it ships its weights
inside the wheel (17 MB, no runtime download), runs in ~1.5 s/case on GPU and
falls back to CPU -- all three matter for a 120 s/case container. A pure
threshold-and-morphology fallback is kept for the case where it returns nothing,
because a silent mask failure at test time would be unrecoverable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

# The canonical frame, in (LR, AP, SI) millimetres.
#
# Sized by measurement, not by taste. deepbet masks over the 48-subject build
# report `edge_touch = (0, 2, 0)` for **all 24 controls**: the PACS export cut
# the control brains at both the anterior and the posterior face, so their
# apparent 133-167 mm AP extent is the field of view rather than the anatomy.
# The largest box centred on the brain centroid that still lies inside *every*
# subject's source data is 196 x 119 x 160 mm, and the AP number is the binding
# one. Taking 116 mm there means no subject contributes empty voxels, so
# "how much of the box is missing" cannot become the next shortcut. We lose the
# frontal and occipital poles; perisylvian cortex -- the cohort's target -- sits
# comfortably inside a +/-58 mm AP window.
#
# LR is deliberately generous (max measured brain LR extent is 159 mm) and is
# the mirror axis, so left-right flip augmentation stays exact. SI is 152 rather
# than the available 160 because at 160 a few subjects lost a sliver at the
# superior face, and "which subjects have no-data voxels" promptly became the
# next cue (`zero_frac` AUROC 0.625). Any residual gap is mirror-filled rather
# than zero-filled for the same reason.
BOX_MM = (176.0, 96.0, 152.0)
OUT_MM = 1.0
SHAPE = tuple(int(round(b / OUT_MM)) for b in BOX_MM)

# Isotropic size normalization. After the box removes field of view, the only
# geometry cue left is brain SIZE: measured over the 48-subject build, in-box
# brain volume separates the classes at AUROC 0.679 (controls 1385 mL, cases
# 1290 mL). In this cohort that is plausibly real -- polymicrogyria keeps company
# with reduced brain volume, and the controls are age- and sex-matched -- but it
# cannot transfer to a Danish test set spanning ages 1 to 80, where age and sex
# swamp any disease effect on volume. So it is suppressed rather than exploited.
#
# The scale is measured from the left-right and superior-inferior extents of the
# brain mask, which are the two axes the export never truncated (all 24 controls
# report edge_touch=(0,2,0), i.e. anterior-posterior only). TARGET_SIZE_MM is the
# cohort median of sqrt(LR extent * SI extent).
SCALE_TARGET_MM = 143.0
SCALE_LIMITS = (0.65, 1.55)     # refuse absurd rescalings; a mask that bad is a bug

# Resolution standardization. Source spacings here run 0.43-0.77 mm in plane and
# 0.7-1.2 mm through plane, and resampling them all onto the 1 mm canonical grid
# leaves a per-subject sharpness fingerprint. That fingerprint was
# class-correlated (anterior-posterior / in-plane gradient ratio, AUROC 0.649),
# so it is removed the way the intensity fingerprint was: push every subject to
# one common effective point-spread function instead of hoping the differences
# average out.
#
# 1.5 mm sits above the coarsest source spacing (1.2 mm), so every axis of every
# subject is blurred *down* to it and none is sharpened -- the operation is well
# posed in one direction only. It is also the honest resolution to train at: the
# test acquisitions are routine clinical T1 of unknown and likely coarser
# resolution, and polymicrogyria's signs live at 2-5 mm, comfortably above this.
TARGET_FWHM_MM = 1.5

# The point-spread function is NOT the voxel spacing, and treating it as one was
# actively harmful here. Both PPMR scanners acquired at **1.2 mm isotropic**
# (Zhang 2022, Table 5.3); the JPEGs are exports at a finer *display* matrix, so a
# Cigna volume with 0.43 mm in-plane spacing still carries only 1.2 mm of real
# resolution. Blurring it from 0.43 to 1.5 mm while blurring its 0.85 mm
# anterior-posterior axis to the same 1.5 mm added ~1.4 mm of in-plane blur
# against ~1.2 mm through-plane -- i.e. the "resolution standardization" was
# manufacturing the very anisotropy it was meant to remove, and `aniso_ap` still
# read 0.644.
#
# Modelling the per-axis PSF as max(spacing, acquisition resolution) makes the
# blur isotropic for every subject in this cohort, and degrades gracefully at test
# time: a clinical volume with 5 mm slices reports a 5 mm PSF on that axis and is
# left alone, because blurring is the only direction available.
ACQ_FWHM_MM = 1.2

FALLBACK_MASK_MM = 2.0
FALLBACK_ERODE_MM = 8.0
FALLBACK_SMOOTH_MM = 5.0


@dataclass
class CanonInfo:
    """Diagnostics from one canonicalization, for auditing and for `--selftest`."""
    center_mm: tuple = (0.0, 0.0, 0.0)        # brain centroid, world mm
    brain_extent_mm: tuple = (0.0, 0.0, 0.0)  # bounding box of the brain mask
    brain_vol_ml: float = 0.0
    edge_touch: tuple = (0, 0, 0)             # per axis: how many of the 2 faces the mask reaches
    truncated: bool = False
    in_box_frac: float = 1.0                  # share of the brain mask that survived the crop
    empty_frac: float = 0.0                   # share of the output box with no source data
    source: str = "deepbet"
    failed: bool = False
    notes: list = field(default_factory=list)


# --------------------------------------------------------------------------
# brain mask
# --------------------------------------------------------------------------

class BrainMasker:
    """Lazily-loaded deepbet, reused across calls (model load costs ~1 s)."""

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


def fallback_mask(arr, spacing):
    """Threshold + erode + largest component + dilate, on a coarse grid.

    Markedly less reliable than deepbet on this cohort (measured: brain volume
    355-5177 mL across the 48 subjects, versus 1349-1870 mL for deepbet), which
    is exactly why it is only a fallback. It exists so that a mask failure
    degrades instead of crashing.
    """
    small = _resample(arr, spacing, FALLBACK_MASK_MM)
    small = robust_scale(small)
    small = ndi.gaussian_filter(small, FALLBACK_SMOOTH_MM / FALLBACK_MASK_MM)
    nz = small[small > 0.02]
    if nz.size < 100:
        return np.zeros(arr.shape, bool)
    head = small > _otsu(nz)
    lab, n = ndi.label(head)
    if n == 0:
        return np.zeros(arr.shape, bool)
    sizes = ndi.sum(head, lab, range(1, n + 1))
    head = ndi.binary_fill_holes(lab == (int(np.argmax(sizes)) + 1))
    b = _ball(int(round(FALLBACK_ERODE_MM / FALLBACK_MASK_MM)))
    core = ndi.binary_erosion(head, b)
    lab, n = ndi.label(core)
    if n == 0:
        return np.zeros(arr.shape, bool)
    sizes = ndi.sum(core, lab, range(1, n + 1))
    core = lab == (int(np.argmax(sizes)) + 1)
    small_mask = ndi.binary_fill_holes(ndi.binary_dilation(core, b) & head)
    big = ndi.zoom(small_mask.astype(np.float32),
                   np.array([FALLBACK_MASK_MM] * 3) / np.asarray(spacing, float),
                   order=1, prefilter=False) > 0.5
    return _fit(big, arr.shape)


# --------------------------------------------------------------------------
# canonicalization
# --------------------------------------------------------------------------

def canonicalize(arr, spacing, masker=None, box_mm=BOX_MM, out_mm=OUT_MM,
                 strip=False, strip_margin_mm=6.0, scale_norm=False):
    """Volume + spacing -> (canonical volume of shape SHAPE, CanonInfo).

    The output is a `box_mm` cube at `out_mm` isotropic, centred on the brain
    mask centroid, intensity-normalized *inside the brain mask* -- whole-volume
    percentiles are field-of-view dependent, which is the very thing being
    removed here. Voxels with no source data are 0.

    `strip=True` additionally zeroes everything outside the dilated brain mask,
    removing face, scalp, skull and neck in one step. That is the strongest
    available confound killer and is explicitly permitted, but it is an arm to
    A/B rather than the default: a strip that fails on an unseen clinical volume
    fails silently.
    """
    info = CanonInfo()
    arr = np.nan_to_num(np.asarray(arr, np.float32))
    spacing = tuple(float(s) for s in spacing)

    mask = None
    if masker is not None:
        try:
            mask = masker(arr, spacing)
            if mask is None or mask.sum() < 1000:
                mask = None
                info.notes.append("deepbet returned an empty mask")
        except Exception as exc:                      # pragma: no cover
            info.notes.append(f"deepbet failed: {exc}")
            mask = None
    if mask is None:
        mask = fallback_mask(arr, spacing)
        info.source = "fallback"
    if mask.sum() < 1000:
        info.failed = True
        info.notes.append("no brain mask")
        return np.zeros(SHAPE, np.float32), info, np.zeros(SHAPE, bool)

    idx = np.argwhere(mask)
    lo, hi = idx.min(0), idx.max(0) + 1
    sp = np.asarray(spacing)
    info.center_mm = tuple(float(v) for v in idx.mean(0) * sp)
    info.brain_extent_mm = tuple(float(v) for v in (hi - lo) * sp)
    info.brain_vol_ml = float(mask.sum() * np.prod(sp) / 1000.0)
    info.edge_touch = tuple(int(lo[a] <= 0) + int(hi[a] >= mask.shape[a]) for a in range(3))
    info.truncated = sum(info.edge_touch) > 0

    scale = 1.0
    if scale_norm:
        size = float(np.sqrt(info.brain_extent_mm[0] * info.brain_extent_mm[2]))
        if size > 1.0:
            scale = float(np.clip(SCALE_TARGET_MM / size, *SCALE_LIMITS))
        info.notes.append(f"scale={scale:.3f}")
    info.scale = scale

    # Resampling by out_mm/scale makes one output voxel span `scale` times more
    # anatomy, i.e. it shrinks a large brain toward the target size.
    arr = equalize_resolution(arr, spacing)
    iso = _resample(arr, spacing, out_mm / scale)
    mask_iso = _fit(_resample(mask.astype(np.float32), spacing, out_mm / scale) > 0.5,
                    iso.shape)

    if strip:
        r = int(round(strip_margin_mm / out_mm))
        iso = iso * ndi.binary_dilation(mask_iso, _ball(r))

    n = np.array([int(round(b / out_mm)) for b in np.atleast_1d(box_mm)] * (3 if np.isscalar(box_mm) else 1))
    shape = tuple(int(v) for v in n)
    start = np.round(np.array(info.center_mm) * scale / out_mm - n / 2.0).astype(int)
    out = np.zeros(shape, np.float32)
    got = np.zeros(shape, bool)
    box_mask = np.zeros(shape, bool)

    src_lo = np.maximum(start, 0)
    src_hi = np.minimum(start + n, np.array(iso.shape))
    if np.any(src_hi <= src_lo):
        info.failed = True
        info.notes.append("box does not intersect the volume")
        return out, info, box_mask
    dst_lo = src_lo - start
    sl_src = tuple(slice(a, b) for a, b in zip(src_lo, src_hi))
    sl_dst = tuple(slice(a, a + (b - c)) for a, b, c in zip(dst_lo, src_hi, src_lo))
    out[sl_dst] = iso[sl_src]
    got[sl_dst] = True
    box_mask[sl_dst] = mask_iso[sl_src]
    if not got.all():
        out = _mirror_fill(out, got)

    total = float(mask_iso.sum())
    info.in_box_frac = float(box_mask.sum() / total) if total else 0.0
    info.empty_frac = float(1.0 - got.mean())

    norm_mask = box_mask if box_mask.sum() > 100 else got
    if norm_mask.sum() < 100:
        info.failed = True
        info.notes.append("too few in-mask voxels to normalize")
        return out, info, box_mask
    out = histogram_standardize(out, norm_mask)
    return out, info, box_mask


def equalize_resolution(vol, spacing, target_fwhm=TARGET_FWHM_MM):
    """Blur each axis so every subject shares one effective point-spread function.

    The per-axis PSF is `max(spacing, ACQ_FWHM_MM)`, not the spacing -- see the
    note above; using the spacing alone injected anisotropy rather than removing
    it. An axis already coarser than the target is left alone, because blurring
    is the only direction available.
    """
    vol = np.asarray(vol, np.float32)
    sig = []
    for s in spacing:
        psf = max(float(s), ACQ_FWHM_MM)
        extra = max(target_fwhm ** 2 - psf ** 2, 0.0) ** 0.5
        sig.append(extra / 2.355 / float(s))          # in voxels of this axis
    if max(sig) < 1e-3:
        return vol
    return ndi.gaussian_filter(vol, sig).astype(np.float32)


def histogram_standardize(vol, mask):
    """Map a ladder of in-mask percentiles onto fixed targets (Nyul-Udupa).

    Monotone and piecewise linear, so intensity *ordering* -- and therefore every
    edge, boundary and gradient direction -- is untouched, while the marginal
    statistics that were leaking become identical across subjects by
    construction. See the note in `spec.py` for why this replaced plain
    percentile scaling, and why it is not histogram equalization.
    """
    from fomo26.task5.spec import INTENSITY_LANDMARKS, INTENSITY_TARGETS
    vol = np.asarray(vol, np.float32)
    vals = vol[mask]
    knots = np.percentile(vals, INTENSITY_LANDMARKS).astype(np.float64)
    targets = np.asarray(INTENSITY_TARGETS, np.float64)
    # np.interp needs strictly increasing knots; a flat run means that part of the
    # histogram is degenerate (common when air dominates a landmark).
    keep = np.concatenate([[True], np.diff(knots) > 1e-8])
    knots, targets = knots[keep], targets[keep]
    if knots.size < 2:
        return vol
    out = np.interp(vol, knots, targets).astype(np.float32)
    # Linear extrapolation outside the landmark range keeps the map monotone
    # rather than clamping tails onto a plateau.
    lo_slope = (targets[1] - targets[0]) / (knots[1] - knots[0])
    hi_slope = (targets[-1] - targets[-2]) / (knots[-1] - knots[-2])
    below, above = vol < knots[0], vol > knots[-1]
    out[below] = targets[0] + (vol[below] - knots[0]) * lo_slope
    out[above] = targets[-1] + (vol[above] - knots[-1]) * hi_slope
    return np.clip(out, -1.0, 2.0).astype(np.float32)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def robust_scale(arr, lo=0.5, hi=99.5):
    """Percentile scale to [0, 1]. Kills the arbitrary per-volume scale that
    differs between 8-bit JPEG exports and clinical NIfTI."""
    a = np.nan_to_num(np.asarray(arr, np.float32))
    p_lo, p_hi = np.percentile(a, [lo, hi])
    if p_hi <= p_lo:
        p_lo, p_hi = float(a.min()), float(a.max())
        if p_hi <= p_lo:
            return np.zeros_like(a)
    return np.clip((a - p_lo) / (p_hi - p_lo), 0.0, 1.0)


def _resample(arr, spacing, out_spacing):
    zoom = np.asarray(spacing, float) / float(out_spacing)
    return ndi.zoom(arr, zoom, order=1, prefilter=False)


def _ball(r):
    if r < 1:
        return np.ones((1, 1, 1), bool)
    g = np.arange(-r, r + 1)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    return (x * x + y * y + z * z) <= r * r


def _mirror_fill(out, got):
    """Fill the no-data region by reflecting the data that is present.

    Zero-filling would make "this subject did not fill the box" readable off the
    image, and in this cohort that is class-correlated. Reflection keeps the
    intensity statistics local and leaves nothing to count.
    """
    filled = out.copy()
    for ax in range(3):
        idx = np.where(got.any(axis=tuple(a for a in range(3) if a != ax)))[0]
        if idx.size == 0 or (idx[0] == 0 and idx[-1] == out.shape[ax] - 1):
            continue
        lo, hi = int(idx[0]), int(idx[-1]) + 1
        core = np.take(filled, range(lo, hi), axis=ax)
        n_lo, n_hi = lo, out.shape[ax] - hi
        pad = [(0, 0)] * 3
        pad[ax] = (min(n_lo, core.shape[ax]), min(n_hi, core.shape[ax]))
        core = np.pad(core, pad, mode="reflect")
        pad2 = [(0, 0)] * 3
        pad2[ax] = (n_lo - pad[ax][0], n_hi - pad[ax][1])
        if any(v > 0 for v in pad2[ax]):
            core = np.pad(core, pad2, mode="edge")
        filled = core
        got = np.ones_like(got)
    return filled


def _fit(a, shape):
    """Crop or zero-pad `a` to exactly `shape` (zoom lands a voxel off at times)."""
    out = np.zeros(shape, a.dtype)
    sl = tuple(slice(0, min(s, t)) for s, t in zip(a.shape, shape))
    out[sl] = a[sl]
    return out


def _otsu(values):
    """Otsu threshold on a 1-D sample. Local so the container needs no skimage."""
    hist, edges = np.histogram(values, bins=256)
    centers = 0.5 * (edges[1:] + edges[:-1])
    w = np.cumsum(hist)
    mu = np.cumsum(hist * centers)
    total_w, total_mu = w[-1], mu[-1]
    if total_w == 0:
        return float(np.median(values))
    wb = w[:-1]
    wf = total_w - wb
    ok = (wb > 0) & (wf > 0)
    if not ok.any():
        return float(np.median(values))
    mb = mu[:-1][ok] / wb[ok]
    mf = (total_mu - mu[:-1][ok]) / wf[ok]
    return float(centers[:-1][ok][int(np.argmax(wb[ok] * wf[ok] * (mb - mf) ** 2))])
