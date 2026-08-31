"""Evaluation metrics for FOMO26 tasks.

A warning encoded here as `auroc_ci`: the Task 1 finetuning set is 21 cases
(13 positive / 8 negative). The bootstrap CI on an AUROC from that sample is
roughly +-0.12, which is wider than the entire spread of the public leaderboard
(0.44 to 0.78). Model selection on 21-case AUROC alone is therefore not a real
signal -- prefer the voxel/lesion metrics below, which have hundreds to
thousands of independent units, and use AUROC only as a final sanity gate.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score


def auroc_ci(y_true, scores, n_boot=2000, seed=0):
    """-> (auroc, lo95, hi95) with a stratified bootstrap over cases."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    auc = float(roc_auc_score(y, s))
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, pos.size, replace=True),
                              rng.choice(neg, neg.size, replace=True)])
        boots.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, float(lo), float(hi)


def dice(pred, gt, eps=1e-6):
    p, g = np.asarray(pred) > 0, np.asarray(gt) > 0
    denom = p.sum() + g.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * (p & g).sum() / (denom + eps))


def _surface(mask):
    """Boundary voxels of a binary mask: those with a background 6-neighbour."""
    if not mask.any():
        return np.zeros_like(mask)
    return mask & ~ndimage.binary_erosion(mask, ndimage.generate_binary_structure(3, 1))


def nsd(pred, gt, spacing, tol=1.0):
    """Normalized surface distance (a.k.a. surface Dice) at tolerance `tol` mm.

    Fraction of BOTH surfaces that lies within `tol` of the other surface:

        (|S_pred within tol of S_gt| + |S_gt within tol of S_pred|)
        / (|S_pred| + |S_gt|)

    Must be computed on the NATIVE grid with the native `spacing`, because that is
    the geometry the organizers score in -- and here it is severely anisotropic
    (0.43-0.9 mm in plane against 5.2-7.5 mm slices). At those slice thicknesses a
    single-slice disagreement is already >5 mm, so NSD is dominated by the slice
    axis and small tolerances are brutal. The challenge does not publish its
    tolerance; report a family (see `nsd_family`) rather than one number.

    Degenerate cases follow the Dice convention: both empty -> 1.0, one empty -> 0.0.
    """
    p, g = np.asarray(pred) > 0, np.asarray(gt) > 0
    if not p.any() and not g.any():
        return 1.0
    if not p.any() or not g.any():
        return 0.0

    sp, sg = _surface(p), _surface(g)
    sampling = tuple(float(v) for v in np.broadcast_to(np.asarray(spacing, float).ravel(), (3,)))
    # distance_transform_edt measures distance to the nearest ZERO, so invert the
    # surface to get "distance to this surface" at every voxel.
    d_to_g = ndimage.distance_transform_edt(~sg, sampling=sampling)
    d_to_p = ndimage.distance_transform_edt(~sp, sampling=sampling)

    n = int(sp.sum()) + int(sg.sum())
    close = int((d_to_g[sp] <= tol).sum()) + int((d_to_p[sg] <= tol).sum())
    return float(close / n) if n else 1.0


def nsd_family(pred, gt, spacing, tols=(1.0, 2.0, 3.0)):
    """-> {'nsd@1.0': ..., 'nsd@2.0': ...}. One EDT pair is reused across tolerances."""
    p, g = np.asarray(pred) > 0, np.asarray(gt) > 0
    if not p.any() or not g.any():
        v = 1.0 if (not p.any() and not g.any()) else 0.0
        return {f"nsd@{t:g}": v for t in tols}

    sp, sg = _surface(p), _surface(g)
    sampling = tuple(float(v) for v in np.broadcast_to(np.asarray(spacing, float).ravel(), (3,)))
    dg = ndimage.distance_transform_edt(~sg, sampling=sampling)[sp]
    dp = ndimage.distance_transform_edt(~sp, sampling=sampling)[sg]
    n = dg.size + dp.size
    return {f"nsd@{t:g}": float(((dg <= t).sum() + (dp <= t).sum()) / n) for t in tols}


def lesion_detection(pred, gt, min_overlap=0.1, min_lesion_voxels=1):
    """Per-lesion detection over connected components of the ground truth.

    A GT lesion counts as detected when at least `min_overlap` of its voxels are
    covered by the prediction. Also returns false-positive components: predicted
    components that touch no GT lesion at all.

    With 13 positive cases this is the highest-information supervision signal we
    have for model selection -- lesions are the independent unit, not cases.
    """
    gt = np.asarray(gt) > 0
    pred = np.asarray(pred) > 0
    gt_lab, n_gt = ndimage.label(gt)
    pred_lab, n_pred = ndimage.label(pred)

    detected, sizes = 0, []
    for i in range(1, n_gt + 1):
        comp = gt_lab == i
        n = int(comp.sum())
        if n < min_lesion_voxels:
            continue
        sizes.append(n)
        if (comp & pred).sum() >= min_overlap * n:
            detected += 1

    false_pos = 0
    for j in range(1, n_pred + 1):
        if not (pred_lab == j).any():
            continue
        if not ((pred_lab == j) & gt).any():
            false_pos += 1

    n_lesions = len(sizes)
    return {
        "n_lesions": n_lesions,
        "detected": detected,
        "sensitivity": detected / n_lesions if n_lesions else float("nan"),
        "false_positive_components": false_pos,
        "lesion_sizes": sizes,
    }


def summarize(rows):
    """Aggregate per-case dicts -> mean of each numeric field (NaN-safe)."""
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None and not np.isnan(r[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out
