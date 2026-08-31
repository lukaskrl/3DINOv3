"""Extra-axial geometric prior: signed distance to the brain-parenchyma surface.

Why this exists
---------------
Task 2 gives FLAIR, DWI b1000 and SWI/T2*. There is no contrast-enhanced T1, so
nothing in the *intensity* signal separates a meningioma from the other thing
that is FLAIR-bright in an elderly brain: white-matter hyperintensity. The
validation and test cohorts are Danish, mean age 65-67, where WMH is close to
universal, while the 23 finetuning cases are Indian, mean age 48. A detector
trained on intensity alone learns "FLAIR-bright blob" on a cohort with little
WMH and then fires on WMH everywhere in the target cohort.

What does separate them is *location*. Meningiomas are extra-axial -- they arise
from the meninges and sit at the convexity, the falx, the tentorium or the skull
base, outside or just at the parenchymal surface. WMH is intra-axial and deep
(periventricular and deep white matter). So a signed distance to the parenchymal
surface is exactly the discriminator the images do not provide.

Measured on the 23 released cases (`python -m ...anatomy`, the gate below):

    median tumour depth              3.3 mm
    median FLAIR-bright non-tumour   9.9 mm
    confounder deeper than tumour    20 / 23 cases
    tumours entirely outside the parenchyma mask   8 / 23

and the separation should widen, not narrow, on the older target cohort, because
its confounders are deep WMH rather than the incidental bright voxels this
younger cohort offers.

Getting the brain mask right is the whole ballgame
--------------------------------------------------
The first attempt thresholded DWI at the median of the head foreground and
produced 2400-3800 cm^3 "brains" -- i.e. most of the head. Under that mask the
prior inverted: tumours looked DEEPER than confounders (34 mm vs 22 mm) and the
gate would have shipped a channel that actively hurt. `brain_mask` therefore
checks the resulting volume against adult physiology and refuses a mask it
cannot make plausible.

DWI b1000 is used as the source, not FLAIR: it is EPI with fat suppression, so
skull marrow, scalp and orbit are near-silent while parenchyma is bright, which
makes it a natural brain extractor with no external tool or atlas (both of which
would also be awkward under the challenge's no-additional-data rule).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# Adult intracranial parenchyma is ~1100-1500 cm^3. The band is deliberately wide:
# it is a sanity check against a catastrophically wrong mask, not a segmentation.
MIN_BRAIN_CM3, MAX_BRAIN_CM3 = 700.0, 2200.0
TARGET_BRAIN_CM3 = 1300.0


def otsu_threshold(v, nbins=256):
    """Otsu's threshold over a 1-D sample. No skimage dependency in the container."""
    v = np.asarray(v, dtype=np.float64).ravel()
    hist, edges = np.histogram(v, bins=nbins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    total = float(np.sum(hist * centers))
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (total - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[int(np.argmax(between[:-1]))])


def _mask_at(dwi, head, thr):
    """Threshold -> open -> largest component -> close -> fill. Returns a bool array."""
    struct = ndimage.generate_binary_structure(3, 1)
    m = (dwi > thr) & head
    if not m.any():
        return m
    m = ndimage.binary_opening(m, struct, iterations=2)
    lab, n = ndimage.label(m)
    if n:
        m = lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:])))
    m = ndimage.binary_closing(m, struct, iterations=4)
    return ndimage.binary_fill_holes(m)


def brain_mask(dwi, head, spacing=(1.0, 1.0, 1.0)):
    """Parenchyma mask from DWI b1000. -> (mask, info dict).

    Otsu first; if the resulting volume is not physiologically plausible, sweep
    the threshold over percentiles of the head foreground and take whichever
    lands closest to `TARGET_BRAIN_CM3`. `info["fallback"]` records which path was
    taken, and `info["plausible"]` is False if even the sweep failed -- callers
    should treat that as "do not trust the prior on this case".
    """
    vox_cm3 = float(np.prod(spacing)) / 1000.0
    sample = dwi[head]
    if sample.size == 0:
        return np.zeros_like(head, dtype=bool), {"plausible": False, "fallback": "empty",
                                                 "volume_cm3": 0.0}

    thr = otsu_threshold(sample)
    m = _mask_at(dwi, head, thr)
    vol = float(m.sum()) * vox_cm3
    if MIN_BRAIN_CM3 <= vol <= MAX_BRAIN_CM3:
        return m, {"plausible": True, "fallback": "otsu", "volume_cm3": vol,
                   "threshold": thr}

    best, best_info = m, {"plausible": False, "fallback": "otsu", "volume_cm3": vol,
                          "threshold": thr}
    best_err = abs(vol - TARGET_BRAIN_CM3)
    for p in (55, 60, 65, 70, 75, 80, 85, 90):
        t = float(np.percentile(sample, p))
        mm = _mask_at(dwi, head, t)
        v = float(mm.sum()) * vox_cm3
        err = abs(v - TARGET_BRAIN_CM3)
        if err < best_err:
            best, best_err = mm, err
            best_info = {"plausible": MIN_BRAIN_CM3 <= v <= MAX_BRAIN_CM3,
                         "fallback": f"p{p}", "volume_cm3": v, "threshold": t}
    return best, best_info


def signed_depth(brain, spacing=(1.0, 1.0, 1.0), clip_mm=30.0):
    """Signed distance to the parenchymal surface, in mm.

    Positive inside the brain (depth), negative outside. Clipped to +-`clip_mm`:
    beyond 30 mm the distinction "deep" vs "deeper" carries no information about
    meningioma-vs-WMH, and leaving the tail unclipped would let the ventricles and
    the air outside the head dominate the channel's dynamic range.
    """
    inside = ndimage.distance_transform_edt(brain, sampling=spacing)
    outside = ndimage.distance_transform_edt(~brain, sampling=spacing)
    return np.clip(inside - outside, -clip_mm, clip_mm).astype(np.float32)


INTRACRANIAL_MARGIN_MM = 20.0


def intracranial_mask(images, head, dwi_index=0, spacing=(1.0, 1.0, 1.0),
                      margin_mm=INTRACRANIAL_MARGIN_MM):
    """Parenchyma dilated by `margin_mm` -- where a meningioma can possibly be.

    Meningiomas are extra-axial, so the mask has to reach OUTSIDE the parenchyma;
    the margin is what makes that safe. Measured over all 23 released cases:

        margin   mean GT retained   worst case
          10 mm       0.957           0.410   <- loses 59% of sub-13
          15 mm       0.9999          0.998
          20 mm       1.0000          1.0000

    20 mm keeps every ground-truth voxel of every case while excluding scalp,
    diploe and neck. It is a hard gate on the prediction, not a crop: the network
    still sees the whole head, so it can use skull and dura as context.
    """
    brain, info = brain_mask(images[dwi_index], head, spacing)
    outside = ndimage.distance_transform_edt(~brain, sampling=spacing)
    return (outside <= float(margin_mm)) & head, info


def prior_channel(images, head, dwi_index=0, spacing=(1.0, 1.0, 1.0), clip_mm=30.0):
    """(M, X, Y, Z) images -> (1, X, Y, Z) prior in [-1, 1], plus the mask info.

    Rescaled to [-1, 1] to match the intensity channels' range, so the decoder's
    input statistics stay uniform.
    """
    brain, info = brain_mask(images[dwi_index], head, spacing)
    sd = signed_depth(brain, spacing, clip_mm) / float(clip_mm)
    return sd[None].astype(np.float32), info


# --------------------------------------------------------------------------- #
# the gate: run this before trusting the channel
# --------------------------------------------------------------------------- #
def _gate(bright_pct=99.0):
    """Measure tumour depth against FLAIR-bright confounder depth over all cases."""
    from fomo26.task2_meningioma.data import MODALITIES, load_all

    dwi_i, flair_i = MODALITIES.index("dwi"), MODALITIES.index("flair")
    _, cases, tfs = load_all()

    print(f"{'sub':8s} {'brain_cm3':>9s} {'src':>6s} {'tum_in_brain':>12s} "
          f"{'tum_depth':>9s} {'fp_depth':>8s} {'sep_mm':>7s}")
    tum, fpd, outside = [], [], []
    for case, tf in zip(cases, tfs):
        sp = tf.target_spacing
        brain, info = brain_mask(case.images[dwi_i], case.mask, sp)
        depth = ndimage.distance_transform_edt(brain, sampling=sp)

        seg = case.seg > 0
        frac_in = float((seg & brain).sum() / max(seg.sum(), 1))
        t_d = float(np.median(depth[seg])) if seg.any() else float("nan")

        # the actual false-positive candidates: FLAIR-bright voxels well inside
        # the parenchyma that are not the tumour
        core = ndimage.binary_erosion(brain, iterations=2)
        hi = np.percentile(case.images[flair_i][core], bright_pct)
        fp = (case.images[flair_i] > hi) & core & ~ndimage.binary_dilation(seg, iterations=5)
        f_d = float(np.median(depth[fp])) if fp.any() else float("nan")

        tum.append(t_d)
        fpd.append(f_d)
        outside.append(frac_in < 0.5)
        flag = "" if info["plausible"] else "  <-- IMPLAUSIBLE MASK"
        print(f"{case.subject:8s} {info['volume_cm3']:9.0f} {info['fallback']:>6s} "
              f"{frac_in:12.2f} {t_d:9.1f} {f_d:8.1f} {f_d - t_d:7.1f}{flag}")

    tum, fpd = np.array(tum), np.array(fpd)
    n_deeper = int((fpd > tum).sum())
    print(f"\nmedian tumour depth              {np.nanmedian(tum):.1f} mm")
    print(f"median FLAIR-bright confounder   {np.nanmedian(fpd):.1f} mm")
    print(f"confounder deeper than tumour    {n_deeper}/{len(tum)} cases")
    print(f"tumours mostly OUTSIDE parenchyma {int(np.sum(outside))}/{len(tum)} cases")

    verdict = n_deeper >= 0.7 * len(tum) and np.nanmedian(fpd) > np.nanmedian(tum)
    print(f"\nGATE: {'PASS -- ship the prior channel' if verdict else 'FAIL -- do not ship'}")
    return verdict


if __name__ == "__main__":
    raise SystemExit(0 if _gate() else 1)
