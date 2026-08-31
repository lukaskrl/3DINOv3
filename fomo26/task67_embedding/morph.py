"""A learning-free morphometry block, appended to the deep embedding as one arm.

PLAN section 3D proposed this and it was never measured, which left the single
best-performing idea of this challenge untested on the one task where it should
help most. On task 3 hand-built volumetrics beat every frozen deep feature under
cohort transfer (MAE 9.82 vs 11.67); on task 5 threshold morphometry beat both the
frozen and the fine-tuned backbone. The probe here is one `nn.Linear` given ~240
samples and ~80 SGD steps -- the consumer that gains most from a handful of
high-information scalars, and the one least able to distil them itself from 30k
pooled activations.

**Modality discipline.** The evaluation sequence is undisclosed, so a feature that
means "CSF" on T1w and "lesion" on FLAIR is a liability. Two rules follow:

* Geometry first. Volumes, extents, moments and asymmetries come from the deepbet
  mask and carry no intensity semantics at all, so they read the same on any
  sequence. These are the features the task-3/task-5 results were actually about.
* Where intensity is used, report BOTH tails -- dark fraction and bright fraction --
  never one signed "CSF-ness". Whichever tail carries the signal on the true
  sequence, the linear head can select it, and the other costs one coefficient.

Everything is expressed as a ratio or in millimetres, never in raw intensity units
or voxel counts, so nothing here depends on the scanner's arbitrary scale or on the
acquisition matrix.
"""
from __future__ import annotations

import numpy as np

from fomo26.task67_embedding.spec import AIR, OUT_MM

MM3_PER_ML = 1000.0
# central cube, in mm from the brain-mask centroid: the ventricular body and the
# structures around it. A crude box beats a fitted atlas here -- the FAQ forbids a
# pretrained segmenter from generating derived annotations used as model input.
CENTRAL_MM = 35.0
NAMES: list[str] = []


def _finite(x, default=0.0):
    x = float(x)
    return x if np.isfinite(x) else default


def _pct(v, qs):
    return np.percentile(v, qs) if v.size else np.zeros(len(qs), np.float64)


def features(vol, info):
    """(box, [-1,1]) volume + `prepare_volume(..., want_mask=True)` info -> 1-D float32.

    Order is fixed and mirrored in `NAMES`; the shipped standardizer is indexed by
    position, so features may be appended but never reordered or removed.
    """
    names, out = [], []

    def add(name, value):
        names.append(name)
        out.append(_finite(value))

    vol = np.asarray(vol, np.float32)
    mask = info.get("mask")
    if mask is None or not np.any(mask):
        # No plausible brain: fall back to the air threshold so the block still
        # returns the right width with honest (if coarse) values.
        mask = vol > (AIR + 1e-3)
    mask = np.asarray(mask, bool)
    vox_ml = (OUT_MM ** 3) / MM3_PER_ML
    n = int(mask.sum())

    idx = np.argwhere(mask).astype(np.float64)
    centroid = idx.mean(0) if n else np.array(vol.shape, np.float64) / 2.0
    extent = (idx.max(0) - idx.min(0) + 1) * OUT_MM if n else np.zeros(3)

    # --- geometry: sequence-independent -------------------------------------
    add("brain_ml", n * vox_ml)
    for a, ax in enumerate("LR AP SI".split()):
        add(f"extent_{ax}", extent[a])
    add("bbox_fill", n / max(1.0, np.prod(extent / OUT_MM)))

    head = vol > (AIR + 1e-3)
    n_head = int(head.sum())
    add("head_ml", n_head * vox_ml)
    # brain-to-head is an intensity-free atrophy proxy: the skull does not shrink.
    add("brain_head_ratio", n / max(1.0, n_head))

    if n:
        c = idx - centroid
        cov = (c.T @ c) / n
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        rad = np.sqrt(np.maximum(ev, 0.0)) * OUT_MM
    else:
        rad = np.zeros(3)
    for i in range(3):
        add(f"radius_{i}", rad[i])
    add("elong_01", rad[0] / max(1e-6, rad[1]))
    add("elong_02", rad[0] / max(1e-6, rad[2]))
    # surface-to-volume: gyrification/atrophy proxy, and thick clinical slices move
    # it in a predictable direction, which is itself information about the scan.
    surf = np.zeros_like(mask)
    for ax in range(3):
        surf |= mask ^ np.roll(mask, 1, axis=ax)
    add("surf_vol", int((surf & mask).sum()) / max(1, n))

    lr = mask.sum(axis=(1, 2))
    half = mask.shape[0] // 2
    vl, vr = float(lr[:half].sum()), float(lr[half:].sum())
    add("lr_asym", abs(vl - vr) / max(1.0, vl + vr))

    for a, ax in enumerate("LR AP SI".split()):
        add(f"centre_off_{ax}", (centroid[a] - vol.shape[a] / 2.0) * OUT_MM)
    add("empty_frac", info.get("empty_frac", 0.0))

    # --- intensity inside the brain: both tails, never one signed direction ---
    v = vol[mask] if n else np.array([AIR], np.float32)
    qs = _pct(v, [1, 5, 10, 25, 50, 75, 90, 99])
    med, iqr = qs[4], max(1e-6, qs[5] - qs[3])
    for q, lbl in zip(qs, "p01 p05 p10 p25 p50 p75 p90 p99".split()):
        add(f"int_{lbl}", q)
    add("int_iqr", iqr)
    add("int_std", v.std())
    add("dark_frac", float((v < med - 0.5 * iqr).mean()))
    add("bright_frac", float((v > med + 0.5 * iqr).mean()))

    r = int(round(CENTRAL_MM / OUT_MM))
    sl = tuple(slice(max(0, int(centroid[a]) - r), int(centroid[a]) + r + 1) for a in range(3))
    cm = mask[sl]
    cv = vol[sl][cm] if cm.any() else v
    add("central_dark_frac", float((cv < med - 0.5 * iqr).mean()))
    add("central_bright_frac", float((cv > med + 0.5 * iqr).mean()))
    add("central_med_offset", float(np.median(cv)) - med)

    # sharpness: separates thin volumetric from thick clinical 2D acquisitions, and
    # on task 5 the same statistic was the strongest single non-anatomical signal.
    g = np.gradient(vol.astype(np.float32))
    gm = np.sqrt(sum(np.square(x) for x in g))
    gv = gm[mask] if n else gm.ravel()
    add("grad_mean", gv.mean())
    add("grad_p90", np.percentile(gv, 90) if gv.size else 0.0)

    # superior/inferior intensity ratio -- ventricular and cortical signal move it
    si = np.argwhere(mask)[:, 2] if n else np.zeros(1, int)
    if n:
        lo, hi = np.percentile(si, [33, 67])
        pts = np.argwhere(mask)
        band = vol[mask]
        add("si_lo_med", float(np.median(band[pts[:, 2] <= lo])) if (pts[:, 2] <= lo).any() else med)
        add("si_hi_med", float(np.median(band[pts[:, 2] >= hi])) if (pts[:, 2] >= hi).any() else med)
    else:
        add("si_lo_med", med)
        add("si_hi_med", med)

    # native spacing: an acquisition descriptor, not anatomy. Kept because the test
    # cohort is clinical routine where slice thickness genuinely differs between
    # protocols; it is the LAST group of the ORIGINAL 40 so it can be sliced off
    # without reindexing -- everything appended below comes after it.
    for a, ax in enumerate("xyz"):
        add(f"spacing_{ax}", (info.get("native_spacing") or (0.0, 0.0, 0.0))[a])

    # ---- v2 additions (indices 40+) -------------------------------------
    # The 34-feature block already matched 1024 deep dimensions on BrainLat, so the
    # question is how much more there is. Everything here stays inside the same two
    # rules: geometry from the mask, and intensity reported as BOTH tails.

    # depth-to-surface: a pure geometry atrophy/gyrification proxy. A thinned,
    # heavily sulcated brain has systematically less deep tissue than a full one.
    if n:
        from scipy import ndimage as ndi
        dt = ndi.distance_transform_edt(mask) * OUT_MM
        dv = dt[mask]
        add("depth_mean", dv.mean())
        add("depth_p90", np.percentile(dv, 90))
        add("depth_max", dv.max())
        # rim vs core: the cortical ribbon against deep tissue, both tails
        core = dt > 6.0
        rim = mask & ~core
        cv_, rv_ = vol[core], vol[rim]
        add("core_frac", float(core.sum()) / max(1, n))
        add("rim_core_med", (float(np.median(rv_)) if rv_.size else med)
                            - (float(np.median(cv_)) if cv_.size else med))
        add("rim_dark_frac", float((rv_ < med - 0.5 * iqr).mean()) if rv_.size else 0.0)
        add("rim_bright_frac", float((rv_ > med + 0.5 * iqr).mean()) if rv_.size else 0.0)
        add("core_dark_frac", float((cv_ < med - 0.5 * iqr).mean()) if cv_.size else 0.0)
        add("core_bright_frac", float((cv_ > med + 0.5 * iqr).mean()) if cv_.size else 0.0)
    else:
        for k in ("depth_mean", "depth_p90", "depth_max", "core_frac", "rim_core_med",
                  "rim_dark_frac", "rim_bright_frac", "core_dark_frac",
                  "core_bright_frac"):
            add(k, 0.0)

    # octant mass distribution: regional atrophy is not symmetric, and eight volume
    # fractions cost eight coefficients while carrying left/right x front/back x
    # top/bottom asymmetry that a single `lr_asym` cannot express.
    c = np.round(centroid).astype(int)
    for a0, a1 in ((0, 0), (0, 1), (1, 0), (1, 1)):
        for a2 in (0, 1):
            sl = tuple(slice(0, c[k]) if bit == 0 else slice(c[k], None)
                       for k, bit in enumerate((a0, a1, a2)))
            add(f"oct_{a0}{a1}{a2}", float(mask[sl].sum()) / max(1, n))

    # hemispheric asymmetry of the intensity tails: a one-sided lesion load or a
    # one-sided ventricular enlargement moves these and nothing above.
    hl, hr = mask.copy(), mask.copy()
    hl[half:] = False
    hr[:half] = False
    for tag, hm in (("l", hl), ("r", hr)):
        hv = vol[hm]
        add(f"{tag}_dark_frac", float((hv < med - 0.5 * iqr).mean()) if hv.size else 0.0)
        add(f"{tag}_bright_frac", float((hv > med + 0.5 * iqr).mean()) if hv.size else 0.0)

    # brain-to-head shell: the CSF/skull gap that widens with atrophy, measured
    # without any intensity model of what fills it.
    add("shell_ml", max(0.0, (n_head - n) * vox_ml))
    add("shell_ratio", (n_head - n) / max(1.0, n_head))

    global NAMES
    if not NAMES:
        NAMES = names
    return np.asarray(out, np.float32)


DIM = 63

# Indices of the ACQUISITION descriptors: empty_frac, grad_mean, grad_p90 and the
# three native spacings. Measured on BrainLat at the official n_train=80: those six
# features ALONE score AUROC 0.713 / F1 0.462 with no anatomy in them at all, which
# is the same shortcut that scored 0.954 on raw task-5 data. Removing them costs the
# block only 0.008 AUROC (0.797 -> 0.789), so the trade is close to free -- and the
# test cohort is Danish clinical routine, where protocol tracks indication and one of
# task 7's undisclosed fairness variables may well be the scanner itself.
ACQ_IDX = (17, 33, 34, 37, 38, 39)
KEEP_IDX = tuple(i for i in range(DIM) if i not in ACQ_IDX)


def keep_indices(*widths):
    """Acquisition-free column indices valid across EVERY given cached width.

    `morph.py` grew from 40 features to 63, and both generations of cache coexist on
    disk: the fit set and the older proxies are 40 columns wide, anything extracted
    since is 63. The first 40 indices are identical in either, so the safe common
    subset is defined by the NARROWEST array in play. Deriving the indices from
    `KEEP_IDX` (which is sized for DIM=63) instead has produced the same
    `IndexError: index 40 is out of bounds` four separate times -- in blockw.py,
    bundle.py, morphab.py and fairab.py. Always route through this function.
    """
    d = min(widths)
    return [i for i in range(d) if i not in ACQ_IDX]
