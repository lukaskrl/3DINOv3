"""Task 4 scoring, computed the way the organizers compute it.

This calls `surface_distance` (google-deepmind) directly, exactly as
`fomo26/fomo-metrics::segmentation.py` does, rather than reusing
`common/metrics.py`'s own NSD implementation. On a task whose whole margin lives
in a 1 mm tolerance band around a 2-voxel-thick structure, "equivalent up to
implementation details" is not good enough.

Degenerate-case conventions are copied from the organizers' code and are NOT
symmetric, which matters for the decision rule:

    pred=empty, gt=empty  ->  Dice 1.0   but   NSD 0.0
    pred=empty, gt=filled ->  Dice 0.0         NSD 0.0
    pred=filled, gt=empty ->  Dice 0.0         NSD 0.0

So an empty prediction can never gain NSD and can only gain Dice on a class that
is absent from the ground truth -- and in all 40 released cases both classes are
present. Never emit an empty class.

`compute_multiclass_dsc` / `compute_multiclass_nsd` are documented in the
fomo-metrics README but not implemented in the repository as of this writing, so
the per-class aggregation here (macro-average over the classes present in the GT)
is an assumption. Re-check before the final submission.
"""
from __future__ import annotations

import numpy as np

TOLERANCE_MM = 1.0
FG_CLASSES = (1, 2)


def _bbox_union(*masks, margin=4):
    """Tight box around every input mask, expanded by `margin`. -> tuple of slices.

    Dice and NSD are invariant to cropping as long as both masks are fully
    contained, and `surface_distance` on a full 94 M-voxel volume is both slow and
    memory-hungry. Returns None when every mask is empty.
    """
    shape = masks[0].shape
    any_mask = np.zeros(shape, dtype=bool)
    for m in masks:
        any_mask |= np.asarray(m, dtype=bool)
    if not any_mask.any():
        return None
    out = []
    for ax in range(3):
        idx = np.where(any_mask.any(axis=tuple(a for a in range(3) if a != ax)))[0]
        out.append(slice(max(0, int(idx.min()) - margin),
                         min(shape[ax], int(idx.max()) + 1 + margin)))
    return tuple(out)


def dice_coefficient(pred, gt):
    """Organizers' `compute_dice_coefficient`, including its degenerate cases."""
    p, g = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    ps, gs = int(p.sum()), int(g.sum())
    if ps == 0 and gs == 0:
        return 1.0
    if ps == 0 or gs == 0:
        return 0.0
    return float(2.0 * int((p & g).sum()) / (ps + gs))


def normalized_surface_distance(pred, gt, spacing_mm, tolerance_mm=TOLERANCE_MM):
    """Organizers' `compute_normalized_surface_distance`. Both-empty returns 0.0."""
    import surface_distance as surfdist

    p, g = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    if p.sum() == 0 or g.sum() == 0:
        return 0.0
    box = _bbox_union(p, g)
    p, g = np.ascontiguousarray(p[box]), np.ascontiguousarray(g[box])
    sd = surfdist.compute_surface_distances(g, p, tuple(float(v) for v in spacing_mm))
    v = surfdist.compute_surface_dice_at_tolerance(sd, float(tolerance_mm))
    return 0.0 if (np.isnan(v) or np.isinf(v)) else float(v)


def score_case(pred, gt, spacing_mm, classes=FG_CLASSES, tolerance_mm=TOLERANCE_MM):
    """-> {"dice": {c: …}, "nsd": {c: …}, "mean_dice": …, "mean_nsd": …}.

    Only classes present in the ground truth are averaged, matching the
    fomo-metrics README ("labels inferred from gt if not provided").
    """
    pred, gt = np.asarray(pred), np.asarray(gt)
    d, n = {}, {}
    for c in classes:
        g = gt == c
        if not g.any():
            continue
        p = pred == c
        d[c] = dice_coefficient(p, g)
        n[c] = normalized_surface_distance(p, g, spacing_mm, tolerance_mm)
    return {"dice": d, "nsd": n,
            "mean_dice": float(np.mean(list(d.values()))) if d else float("nan"),
            "mean_nsd": float(np.mean(list(n.values()))) if n else float("nan")}


def summarize(rows, classes=FG_CLASSES):
    """Aggregate per-case dicts from `score_case` into the challenge's task score."""
    out = {}
    for c in classes:
        dv = [r["dice"][c] for r in rows if c in r["dice"]]
        nv = [r["nsd"][c] for r in rows if c in r["nsd"]]
        if dv:
            out[f"dice_{c}"] = float(np.mean(dv))
            out[f"nsd_{c}"] = float(np.mean(nv))
            out[f"dice_{c}_min"] = float(np.min(dv))
            out[f"hit_{c}"] = float(np.mean([v > 0 for v in dv]))
    out["mean_dice"] = float(np.mean([r["mean_dice"] for r in rows]))
    out["mean_nsd"] = float(np.mean([r["mean_nsd"] for r in rows]))
    # The per-task rank is the mean of the two metric ranks, so the single number
    # worth watching is the average of the two -- not Dice alone.
    out["task_score"] = 0.5 * (out["mean_dice"] + out["mean_nsd"])
    return out
