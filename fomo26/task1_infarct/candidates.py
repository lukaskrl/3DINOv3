"""Can a cheap full-resolution detector PROPOSE the lesion, even when it can't rank it?

The cascade idea: run the ViT coarsely (or not at all) to generate candidate
locations at full resolution, then spend the expensive high-resolution ViT pass
only on those ROIs. That buys both SNR and shape inside a feasible budget --
but only if the candidate generator's recall on the SMALL lesions is high.

We already know the physics map's single global PEAK misses all five lesions
below 350 mm^3 (it fires 26-70 mm away). That is a statement about ranking, not
about recall: the lesion may still be the 4th or 12th strongest local maximum,
which is entirely good enough for a proposal stage.

So this measures recall@N: taking the N strongest local maxima of the mismatch
map (non-maximum-suppressed so they are distinct locations), at what rank does a
candidate first land on the lesion -- and would a high-resolution window centred
there contain it?

If recall@N saturates high at a small N, the cascade works. If the small lesions
never appear at any N, there is no proposal stage and the cascade is dead.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy import ndimage

from fomo26.task1_infarct.data import load_all
from fomo26.task1_infarct.physics import mismatch_map

NEG = -1e9


def local_maxima(score, mask, spacing, min_sep_mm=8.0):
    """Non-maximum-suppressed local maxima, strongest first -> (coords, values).

    `spacing` may be per-axis; the suppression window is sized in MILLIMETRES on each
    axis so proposals are separated by a fixed anatomical distance rather than a fixed
    voxel count (which on a 0.5 x 0.5 x 1.0 mm grid would suppress twice as far
    through-plane as in-plane).
    """
    s = np.where(mask & np.isfinite(score), score, NEG)
    sp = np.broadcast_to(np.asarray(spacing, dtype=float).ravel(), (3,))
    size = tuple(max(3, int(round(min_sep_mm / v)) | 1) for v in sp)   # odd window per axis
    mx = ndimage.maximum_filter(s, size=size, mode="constant", cval=NEG)
    peaks = (s == mx) & mask & (s > NEG)
    coords = np.argwhere(peaks)
    if not len(coords):
        return coords, np.array([])
    vals = s[peaks]
    order = np.argsort(-vals)
    return coords[order], vals[order]


def first_hit(coords, gt, spacing, tolerances_mm=(0.0, 5.0, 10.0)):
    """-> {tolerance: rank of the first candidate within that distance of the lesion}.

    Distance-based rather than "inside GT": a proposal 1 mm outside the boundary is a
    perfectly good ROI centre, and scoring it as a miss (as a strict inside-test does)
    understates recall. Symmetrically, "does a fixed window fully contain the lesion"
    is unachievable for lesions larger than the window and understates it the other
    way. Ranks are 1-based; None means never, at any rank.
    """
    sp = np.broadcast_to(np.asarray(spacing, dtype=float).ravel(), (3,))
    dist_mm = ndimage.distance_transform_edt(~gt, sampling=sp)
    d = np.array([dist_mm[tuple(c)] for c in coords]) if len(coords) else np.array([])
    out = {}
    for tol in tolerances_mm:
        hit = np.where(d <= tol)[0]
        out[tol] = int(hit[0]) + 1 if hit.size else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spacing", type=float, default=1.0)
    ap.add_argument("--min_sep_mm", type=float, default=8.0)
    ap.add_argument("--win_mm", type=float, nargs=3, default=[64, 64, 64],
                    help="high-resolution window the cascade would run per candidate")
    args = ap.parse_args()

    recs, cases = load_all(target_spacing=args.spacing)
    pos = [c for c in cases if c.seg is not None and c.seg.sum() > 0]

    print(f"candidate generator: NMS local maxima of z(DWI)-z(ADC), min separation "
          f"{args.min_sep_mm:g} mm; cascade window {args.win_mm[0]:g} mm\n")
    print(f"{'sub':8} {'lesion mm3':>10} {'n_cand':>7} {'rank<=0mm':>13} {'rank<=5mm':>13} "
          f"{'rank<=10mm':>14}")
    print("-" * 72)

    TOL = (0.0, 5.0, 10.0)
    ranks = {t: [] for t in TOL}
    ncand = []
    for c in pos:
        score, mask = mismatch_map(c)
        coords, _ = local_maxima(score, mask, c.spacing, args.min_sep_mm)
        gt = c.seg > 0
        h = first_hit(coords, gt, c.spacing, TOL)
        ncand.append(len(coords))
        for t in TOL:
            ranks[t].append(h[t])
        f = lambda t: ("-" if h[t] is None else h[t])
        print(f"{c.subject:8} {int(gt.sum()):10d} {len(coords):7d} "
              f"{f(0.0):>13} {f(5.0):>13} {f(10.0):>14}")

    n = len(pos)
    print(f"\nrecall@N -- fraction of the 13 positives with a candidate near the lesion")
    print(f"{'N':>5} {'<=0mm (inside)':>16} {'<=5mm':>12} {'<=10mm':>12}")
    for N in (1, 3, 5, 10, 20, 50, 100, 10**9):
        row = [sum(1 for r in ranks[t] if r is not None and r <= N) for t in TOL]
        lab = "all" if N > 10**8 else str(N)
        print(f"{lab:>5} {row[0]}/{n} = {row[0]/n:8.2f} {row[1]}/{n} = {row[1]/n:4.2f} "
              f"{row[2]}/{n} = {row[2]/n:4.2f}")
    print(f"\ncandidates per case: median {int(np.median(ncand))}, range {min(ncand)}-{max(ncand)}")
    print(f"\n(a cascade at N candidates costs N high-res windows per case)")


if __name__ == "__main__":
    main()
