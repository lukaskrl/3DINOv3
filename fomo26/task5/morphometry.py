"""Learning-free morphometric features for polymicrogyria.

House rule: every task gets a zero-parameter baseline that the learned model has
to beat. Here that baseline is unusually well motivated, for two reasons.

**The diagnostic signs are geometric.** Polymicrogyria is read off three things
(Radiopaedia; AJNR 24:788): an irregular outer cortical surface carrying too many
abnormally small gyri, apparent cortical thickening -- the ribbon is really thin,
the thickening is juxtaposed micro-folds -- and an irregular, "stippled"
grey-white junction, which on thicker slices degrades to plain blurring. Those
are surface-to-volume, thickness-distribution and boundary-gradient statistics,
i.e. exactly the things below.

**Geometry survives domain shift; texture does not.** On task 3 the same class of
hand-crafted volumetric features beat every frozen deep feature under cohort
transfer (MAE 9.82 vs 11.67 cohort A->B) precisely because they carry no
cohort-specific texture. Task 5 is the most shifted task on the board -- Canadian
pediatric JPEG exports for training, Danish adult clinical NIfTI for scoring --
so the argument applies with more force here than it did there.

**Rules.** Tissue classes come from intensity thresholds inside the brain mask,
never from a pretrained segmenter. The challenge FAQ allows a pretrained model to
*preprocess* (skull-strip, bias-correct, register) but not to "generate
segmentation labels or other derived annotations", and tissue-class volumes used
as model inputs would be derived annotations. This is the same line
`task3_brainage/physics.py` draws.

All features are computed on the canonical volume from `canon.py`, so the frame,
the resolution and the intensity scale are already fixed and shared.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

# Perisylvian region of interest, in millimetres relative to the brain-mask
# centroid in the canonical frame. Perisylvian cortex is the site most commonly
# affected and is what the PPMR cohort was selected for ("pediatric PERISYLVIAN
# polymicrogyria"), but "any region of the cortical mantle can be involved" and
# the Danish test cohort is unselected epilepsy -- so this is a region to report
# *alongside* the whole-brain values, never a gate.
PERISYLVIAN = dict(lr_abs=(22.0, 68.0), ap=(-45.0, 40.0), si=(-35.0, 25.0))


def debias(vol, mask, sigma_mm=20.0):
    """Divide out a slowly-varying multiplicative field estimated inside the mask.

    A poor man's N4, and it earns its place twice over: the PACS exports carry
    per-slice window/level drift that shows as banding in the axial view, and any
    intensity threshold is only as good as the field it sits on. Estimated from
    masked data and smoothed, so it cannot invent structure.
    """
    vol = np.asarray(vol, np.float32)
    m = mask.astype(np.float32)
    num = ndi.gaussian_filter(vol * m, sigma_mm)
    den = ndi.gaussian_filter(m, sigma_mm)
    field = np.where(den > 1e-3, num / np.maximum(den, 1e-6), 1.0)
    ref = float(np.median(field[mask])) if mask.any() else 1.0
    field = np.where(np.abs(field) < 1e-3, ref, field)
    return (vol * ref / field).astype(np.float32)


def tissue_classes(vol, mask):
    """-> (csf, gm, wm) boolean masks, from a 3-way split of in-mask intensities.

    Two-level Otsu on the masked histogram. On T1 the ordering is unambiguous:
    CSF dark, grey matter middle, white matter bright.
    """
    vals = vol[mask]
    if vals.size < 1000:
        z = np.zeros_like(mask)
        return z, z, z
    t1, t2 = _otsu2(vals)
    csf = mask & (vol <= t1)
    gm = mask & (vol > t1) & (vol <= t2)
    wm = mask & (vol > t2)
    return csf, gm, wm


def _otsu2(values, bins=256):
    """Two thresholds by exhaustive Otsu over a 256-bin histogram."""
    hist, edges = np.histogram(values, bins=bins)
    centers = 0.5 * (edges[1:] + edges[:-1])
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    w = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    best, best_ij = -1.0, (bins // 3, 2 * bins // 3)
    for i in range(1, bins - 2):
        w0, mu0 = w[i], mu[i]
        if w0 <= 0:
            continue
        for j in range(i + 1, bins - 1):
            w1 = w[j] - w[i]
            w2 = 1.0 - w[j]
            if w1 <= 0 or w2 <= 0:
                continue
            m0 = mu0 / w0
            m1 = (mu[j] - mu[i]) / w1
            m2 = (mu_t - mu[j]) / w2
            var = w0 * (m0 - mu_t) ** 2 + w1 * (m1 - mu_t) ** 2 + w2 * (m2 - mu_t) ** 2
            if var > best:
                best, best_ij = var, (i, j)
    i, j = best_ij
    return float(centers[i]), float(centers[j])


def _surface_area(mask, spacing=1.0):
    """Face-count surface area in mm^2 -- exact for a voxel mask, and monotone in
    folding, which is all the gyrification proxy needs."""
    a = 0
    for ax in range(3):
        d = np.diff(mask.astype(np.int8), axis=ax)
        a += int(np.abs(d).sum())
    return float(a) * spacing ** 2


def _region_masks(shape, spacing=1.0):
    """-> dict of named boolean region masks in the canonical frame."""
    zc, yc, xc = [np.arange(s, dtype=np.float32) - (s - 1) / 2.0 for s in shape]
    LR = zc[:, None, None] * spacing
    AP = yc[None, :, None] * spacing
    SI = xc[None, None, :] * spacing
    peri = ((np.abs(LR) >= PERISYLVIAN["lr_abs"][0]) & (np.abs(LR) <= PERISYLVIAN["lr_abs"][1])
            & (AP >= PERISYLVIAN["ap"][0]) & (AP <= PERISYLVIAN["ap"][1])
            & (SI >= PERISYLVIAN["si"][0]) & (SI <= PERISYLVIAN["si"][1]))
    regions = {"whole": np.ones(shape, bool), "peri": np.broadcast_to(peri, shape).copy()}
    for name, sel in (("sup", SI >= 0), ("inf", SI < 0),
                      ("ant", AP >= 0), ("post", AP < 0)):
        regions[name] = np.broadcast_to(sel, shape).copy()
    regions["_left"] = np.broadcast_to(LR < 0, shape).copy()
    regions["_right"] = np.broadcast_to(LR >= 0, shape).copy()
    return regions


# Ship the RELATIVE gradient pair only. Priced against the alternatives on clean
# data and on six simulated degradations, selecting on the WORST shifted score
# rather than the clean one:
#
#     form       resid   clean  thick3 thick5 vendor dejpeg defaced clinical  WORST
#     absolute   no      0.865  0.825  0.774  0.737  0.863  0.865   0.725     0.725
#     relative   no      0.841  0.860  0.810  0.742  0.853  0.841   0.731     0.731
#     both       no      0.852  0.850  0.794  0.740  0.860  0.852   0.724     0.724
#     (any)      yes     0.78   0.65   0.64   0.64   0.66   0.78    0.59      0.585
#
# The absolute pair reads higher on clean data and lower everywhere else, which
# is what an acquisition-entangled feature looks like. Residualization is worse
# on every condition and does not ship -- it stays as the diagnostic that proved
# the signal is real (0.773 orthogonal to acquisition, p = 0.000).
EMIT_ABSOLUTE_GRADIENTS = False


def _core(vol, gm, wm, csf, brain, sel, grad=None, include_absolute=None):
    """The feature block, evaluated inside one region."""
    g = gm & sel
    w = wm & sel
    b = brain & sel
    n_b = int(b.sum())
    if n_b < 5000 or g.sum() < 500:
        keys = ["gm_frac", "wm_frac", "csf_frac", "gyr_sv", "gyr_norm",
                "thick_mean", "thick_p90", "thick_sd",
                "gwm_grad_rel", "gwm_grad_cv", "hf_energy"]
        if EMIT_ABSOLUTE_GRADIENTS if include_absolute is None else include_absolute:
            keys += ["gwm_grad", "gwm_grad_sd"]
        return {k: 0.0 for k in keys}
    vol_b = n_b * 1.0
    area_gm = _surface_area(g)
    # Gyrification. Surface-to-volume of the grey-matter ribbon rises with
    # folding, which is the defining feature of polymicrogyria; the normalized
    # form divides out overall brain size so it does not just re-read the
    # brain-volume cue the audit already flagged.
    gyr_sv = area_gm / max(g.sum(), 1)
    gyr_norm = area_gm / max(vol_b ** (2.0 / 3.0), 1.0)
    # Apparent cortical thickness: distance transform inside the ribbon.
    edt = ndi.distance_transform_edt(g)
    tv = edt[g]
    # Grey-white junction sharpness. The "stippled"/blurred junction is the third
    # diagnostic sign, and on thicker slices it is the one that survives.
    grad = _grad_mag(vol) if grad is None else grad
    junction = _boundary(g, w)
    jv = grad[junction] if junction.any() else np.array([0.0])
    # High-frequency surface energy: "too many abnormally small gyri" as a shift
    # of the outer-surface spectrum toward short wavelengths.
    outer = g & ~ndi.binary_erosion(brain, np.ones((3, 3, 3), bool))
    hf = _hf_energy(vol, b)
    # Gradient features are expressed RELATIVE to the region's own mean gradient,
    # never in absolute units.
    #
    # The absolute versions are sharpness statistics, and sharpness is the one
    # acquisition property guaranteed to differ at test time -- our 1 mm
    # reconstructions against routine clinical T1 that is frequently 3-5 mm. Two
    # things went wrong with the absolute form, measured: it leaked (global
    # anterior-posterior/in-plane sharpness ratio separated the classes at 0.649),
    # and removing that leak afterwards by regression cost 0.135 AUROC under a
    # 3 mm slice simulation, because a linear correction fitted on sharp data
    # mis-corrects blurred data.
    #
    # A ratio fixes both at source: multiply every voxel's gradient by a constant
    # and `gwm_grad_rel` and `gwm_grad_cv` do not move. What survives is what the
    # radiology actually describes -- the junction being *less sharp than its
    # surroundings*, and *more variable along its length* -- rather than how sharp
    # the scanner was.
    grad_ref = float(grad[b].mean()) if b.any() else 0.0
    jm = float(jv.mean())
    inc_abs = EMIT_ABSOLUTE_GRADIENTS if include_absolute is None else include_absolute
    out = dict(
        gm_frac=float(g.sum() / vol_b),
        wm_frac=float(w.sum() / vol_b),
        csf_frac=float((csf & sel).sum() / vol_b),
        gyr_sv=float(gyr_sv),
        gyr_norm=float(gyr_norm),
        thick_mean=float(tv.mean()),
        thick_p90=float(np.percentile(tv, 90)),
        thick_sd=float(tv.std()),
        # Both forms are emitted so the two can be compared on one feature pass;
        # `fit`/`shift_eval` select by name. The absolute pair leaks (global
        # sharpness separated the classes at 0.649); the relative pair is NOT
        # blur-invariant as hoped, because the junction is a high-frequency
        # structure and blurs faster than the brain mean, so the ratio moves too.
        # Which pair ships is decided by the worst-case shifted score, not by
        # which story is nicer.
        gwm_grad_rel=float(jm / grad_ref) if grad_ref > 1e-9 else 0.0,
        gwm_grad_cv=float(jv.std() / jm) if jm > 1e-9 else 0.0,
        hf_energy=float(hf),
    )
    if inc_abs:
        out["gwm_grad"] = float(jm)
        out["gwm_grad_sd"] = float(jv.std())
    return out


def _grad_mag(vol):
    gx, gy, gz = np.gradient(vol.astype(np.float32))
    return np.sqrt(gx * gx + gy * gy + gz * gz)


def _boundary(a, b, iters=1):
    """Voxels of `a` that touch `b` -- the interface between two tissue classes."""
    return a & ndi.binary_dilation(b, np.ones((3, 3, 3), bool), iterations=iters)


def _hf_energy(vol, sel, sigma=2.0):
    """Fraction of in-region intensity variance living above a ~2 mm scale."""
    v = vol.astype(np.float32)
    lowpass = ndi.gaussian_filter(v, sigma)
    hi = v - lowpass
    tot = float(v[sel].var())
    return float(hi[sel].var() / tot) if tot > 1e-8 else 0.0


def features(vol, mask, spacing=1.0, debias_sigma=20.0, include_absolute=None):
    """Canonical volume + brain mask -> flat dict of morphometric features.

    Every block is computed whole-brain, inside four anatomical halves and inside
    a perisylvian region, plus a left-right asymmetry of each. Asymmetry matters
    on its own: polymicrogyria is frequently asymmetric, and an asymmetry is
    invariant to scanner gain and to head size in a way absolute values are not.
    """
    vol = np.asarray(vol, np.float32)
    mask = np.asarray(mask, bool)
    out = {}
    if mask.sum() < 5000:
        return out
    v = debias(vol, mask, debias_sigma)
    csf, gm, wm = tissue_classes(v, mask)
    regions = _region_masks(vol.shape, spacing)

    grad = _grad_mag(v)
    for name in ("whole", "peri", "sup", "inf", "ant", "post"):
        for k, val in _core(v, gm, wm, csf, mask, regions[name], grad,
                            include_absolute).items():
            out[f"{name}.{k}"] = val

    left = _core(v, gm, wm, csf, mask, regions["_left"], grad, include_absolute)
    right = _core(v, gm, wm, csf, mask, regions["_right"], grad, include_absolute)
    for k in left:
        lo, hi = left[k], right[k]
        denom = abs(lo) + abs(hi)
        out[f"asym.{k}"] = float(abs(lo - hi) / denom) if denom > 1e-8 else 0.0
    return out
