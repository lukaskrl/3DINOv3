"""Synthetic infarcts: turn 13 positive cases into unlimited hard positives.

Why this is the highest-value lever left. Resolution is no longer the binding
constraint -- the cascade at 0.5 mm made the 48 mm^3 lesion representable
(`max_in_gt` 0.000 -> 0.955). What binds now is that the model must learn a ~4 mm
needle from **13 positive subjects**, and the failures cluster entirely in the
30-350 mm^3 band where we have four or five examples total.

An acute infarct has a simple, well-posed appearance: locally elevated DWI,
depressed ADC, inside parenchyma. That is synthesizable. We harvest the real
lesions as templates -- their SHAPE plus their per-modality intensity offset
relative to surrounding tissue -- and paste rescaled, rotated copies into new
locations, including into the negative cases. That generates positives at exactly
the sizes we fail on, in unlimited quantity.

This is augmentation of the released data, not additional data, so it is within the
challenge rules for both tracks (nothing external is introduced; every voxel comes
from the 21 provided sessions).

Two design points that matter:

* **Deltas, not raw intensities.** A template pasted as absolute values would carry
  its source subject's scanner gain and look wrong in a different case. Storing
  `mean(lesion) - mean(surrounding shell)` per modality and ADDING it makes the
  paste adapt to whatever tissue it lands on, and preserves the sign structure
  (DWI up, ADC down) that defines restricted diffusion.
* **Feathered edges.** Real lesions have partial-volume borders, especially across
  5-7 mm slices. A hard-edged paste would be trivially separable by edge sharpness
  alone, and the model would learn that instead of the diffusion signature.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from fomo26.task1_infarct.cascade import ROI, extract


class LesionBank:
    """Templates harvested from ground-truth components of the TRAINING cases only."""

    def __init__(self, cases, train_idx, modalities, min_voxels=8, shell_mm=6.0):
        self.templates = []
        self.modalities = tuple(modalities)
        for i in train_idx:
            c = cases[i]
            if c.seg is None or c.seg.sum() == 0:
                continue
            sp = np.asarray(c.spacing, dtype=float)
            lab, n = ndimage.label(c.seg > 0)
            for j in range(1, n + 1):
                comp = lab == j
                if comp.sum() < min_voxels:
                    continue
                idx = np.argwhere(comp)
                lo = np.maximum(idx.min(0) - 4, 0)
                hi = np.minimum(idx.max(0) + 5, np.array(comp.shape))
                sl = tuple(slice(a, b) for a, b in zip(lo, hi))
                m = comp[sl]
                if m.sum() < min_voxels:
                    continue

                # intensity offset vs a surrounding shell of healthy-looking tissue
                shell_vox = np.maximum((shell_mm / sp).astype(int), 1)
                dil = ndimage.binary_dilation(
                    comp, ndimage.generate_binary_structure(3, 1),
                    iterations=int(max(shell_vox)))
                shell = dil & ~ndimage.binary_dilation(comp)
                deltas = []
                for mi in range(c.images.shape[0]):
                    vin = float(c.images[mi][comp].mean())
                    vsh = float(c.images[mi][shell].mean()) if shell.any() else vin
                    deltas.append(vin - vsh)
                self.templates.append({
                    "mask": m.astype(np.float32),
                    "deltas": np.array(deltas, dtype=np.float32),
                    "volume_mm3": float(comp.sum() * np.prod(sp)),
                })

    def __len__(self):
        return len(self.templates)


def _resize_mask(mask, factor):
    out = ndimage.zoom(mask, factor, order=1)
    return (out > 0.5).astype(np.float32)


def synthesize_into(img, seg, bank, rng, spacing, target_mm3=(30.0, 400.0),
                    delta_scale=(0.6, 1.4), feather_mm=1.5, max_tries=12):
    """Paste one synthetic lesion into an already-extracted ROI, in place-safe fashion.

    Returns (img, seg) with the pasted lesion added to `seg`. If no valid location is
    found (ROI mostly background), returns the inputs untouched.
    """
    if len(bank) == 0:
        return img, seg
    sp = np.asarray(spacing, dtype=float)
    vox_mm3 = float(np.prod(sp))

    # parenchyma: inside the brain and away from the air boundary, so pastes do not
    # straddle the skull edge where the model would key on the border instead
    brain = img.max(axis=0) > -0.98
    if brain.sum() < 100:
        return img, seg
    inner = ndimage.binary_erosion(brain, iterations=3)
    if inner.sum() < 50:
        inner = brain

    want_global = float(rng.uniform(*target_mm3))
    # prefer templates already near the target size: rescaling a 98,000 mm^3 lesion
    # down to 200 mm^3 destroys its shape, and we have plenty of genuinely small
    # templates (median 50 mm^3) to draw from instead
    near = [i for i, t in enumerate(bank.templates)
            if want_global / 8.0 <= t["volume_mm3"] <= want_global * 8.0]
    pool = near if near else list(range(len(bank.templates)))

    for _ in range(max_tries):
        t = bank.templates[pool[rng.integers(len(pool))]]
        m = t["mask"]
        if rng.random() < 0.5:
            m = np.flip(m, axis=int(rng.integers(3)))
        k = int(rng.integers(4))
        if k:
            m = np.rot90(m, k, axes=(0, 1))
        m = np.ascontiguousarray(m)

        want = want_global
        cur = max(float(m.sum()) * vox_mm3, 1e-6)
        f = (want / cur) ** (1.0 / 3.0)
        f = float(np.clip(f, 0.25, 3.0))
        m = _resize_mask(m, (f, f, max(f, 0.5)))
        if m.sum() < 4 or any(a >= b for a, b in zip(m.shape, img.shape[1:])):
            continue

        # centre on a random interior voxel
        cand = np.argwhere(inner)
        ctr = cand[rng.integers(len(cand))]
        lo = ctr - np.array(m.shape) // 2
        if np.any(lo < 0) or np.any(lo + np.array(m.shape) > np.array(img.shape[1:])):
            continue
        sl = tuple(slice(a, a + s) for a, s in zip(lo, m.shape))

        if seg[sl].sum() > 0:          # never paste onto a real lesion
            continue
        if brain[sl].mean() < 0.9:     # must land in tissue, not air
            continue

        soft = ndimage.gaussian_filter(m, sigma=tuple(feather_mm / sp))
        if soft.max() <= 0:
            continue
        soft = soft / soft.max()

        gain = float(rng.uniform(*delta_scale))
        for mi in range(img.shape[0]):
            img[(mi, *sl)] = np.clip(img[(mi, *sl)] + gain * t["deltas"][mi] * soft, -1, 1)
        seg[sl] = np.maximum(seg[sl], (soft > 0.5).astype(np.float32))
        return img, seg

    return img, seg


def sample_synthetic(cases, case_pool, bank, rng, roi=ROI, zoom=1, **kw):
    """Pick any case + any interior location, extract an ROI, paste a lesion.

    Deliberately draws from ALL training cases including the negatives -- a negative
    subject with a synthetic lesion is a perfectly valid positive, and it breaks the
    correlation between "is a positive subject" and "contains a lesion" that only 13
    subjects would otherwise impose.
    """
    i = int(rng.choice(case_pool))
    c = cases[i]
    shape = c.shape
    ctr = [int(rng.integers(r // 2, max(r // 2 + 1, s - r // 2)))
           for s, r in zip(shape, roi)]
    img, seg = extract(c, ctr, roi, zoom)
    eff_sp = (c.spacing[0] / max(zoom, 1), c.spacing[1] / max(zoom, 1), c.spacing[2])
    img, seg = synthesize_into(img, seg, bank, rng, eff_sp, **kw)
    return img, seg
