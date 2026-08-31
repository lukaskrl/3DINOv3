#!/usr/bin/env python
"""Open-track backbone sweep for Task 5: where does alldata_ssl_v2 read best?

The methods entry taps fomo300k (ViT-L, 16^3 patch) at stride 8 / layer 19 of 24.
None of those three numbers transfers: alldata_ssl_v2 is a ViT-B with a **8^3**
patch and 12 blocks, so a matched *relative* depth is ~9/12 and a matched *token
grid* needs half the stride. The interesting asymmetry is the receptive field --
16^3 at stride 8 sees 4096 mm^3 per token, 8^3 sees 512 mm^3, and polymicrogyria
is a 2-5 mm cortical malformation. Task 3 found this checkpoint loses on brain
age, but brain age is a global property where the big model's capacity dominates;
a focal target is exactly where the finer patch could pay.

One forward per (subject, stride) covers every tap -- see `extract._token_grids`.

    ./env/bin/python -m fomo26.task5.exp.open_sweep --strides 8 4 --taps 3 5 7 9 11
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from fomo26.task5 import spec
from fomo26.task5.fit import CACHE, FEATS, load_cache

C_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)


def ribbons(subs, vols, masks, force=False):
    """Cortical ribbon per subject, cached -- it is CPU-bound and stride-invariant."""
    out = FEATS / "ribbons.npz"
    if out.exists() and not force:
        d = np.load(out)
        return [d[s] for s in subs]
    from fomo26.task5.extract import cortex_mask
    t0 = time.time()
    r = [cortex_mask(v.astype(np.float32), m).astype(np.uint8)
         for v, m in zip(vols, masks)]
    np.savez_compressed(out, **{s: x for s, x in zip(subs, r)})
    print(f"ribbons computed in {time.time() - t0:.0f}s", flush=True)
    return r


def extract(track, strides, taps, pool_mask="ribbon", device="cuda:0", force=False):
    """Fill FEATS/deep_{track}_s{S}_t{T}_{pool_mask}.npz for every requested cell."""
    from fomo26.task5.extract import features_from_volume, load_backbone_for_eval
    subs, vols, masks, y, g = load_cache(CACHE)
    rib = ribbons(subs, vols, masks) if pool_mask == "ribbon" else None

    def path(S, T):
        return FEATS / f"deep_{track}_s{S}_t{T}_{pool_mask}.npz"

    todo = [(S, [T for T in taps if force or not path(S, T).exists()]) for S in strides]
    todo = [(S, ts) for S, ts in todo if ts]
    if not todo:
        return subs, y, g
    cfg = spec.CONFIG_METHODS if track == "methods" else spec.CONFIG_OPEN
    ck = spec.CKPT_METHODS if track == "methods" else spec.CKPT_OPEN
    bb = load_backbone_for_eval(device, cfg, ck)
    names = None
    for S, ts in todo:
        t0 = time.time()
        rows = {T: [] for T in ts}
        for i, (v, m) in enumerate(zip(vols, masks)):
            vol = v.astype(np.float32)
            w = (rib[i] if pool_mask == "ribbon"
                 else m if pool_mask == "brain" else np.ones_like(m))
            f = features_from_volume(bb, vol, w, device, stride=S, tap=ts)
            for T in ts:
                rows[T].append(f[T])
            if i % 20 == 0:
                print(f"  s{S} {i}/{len(vols)} {time.time() - t0:.0f}s", flush=True)
        for T in ts:
            X = np.nan_to_num(np.array(rows[T], float))
            names = [f"f{j}" for j in range(X.shape[1])]
            np.savez_compressed(path(S, T), X=X, names=np.array(names),
                                subs=np.array(subs), y=y, g=g)
        print(f"  stride {S}: {len(ts)} taps, dim {X.shape[1]}, "
              f"{time.time() - t0:.0f}s", flush=True)
    return subs, y, g


def score_cell(X, y, g, A, C_grid=C_GRID):
    """-> list of (C, fitted AUROC, residualized AUROC)."""
    from sklearn.metrics import roc_auc_score
    from fomo26.task5.fit import grouped_oof
    from fomo26.task5.finetune import residualize_score
    rows = []
    for C in C_grid:
        s = grouped_oof(X, y, g, C=C)
        rows.append((C, roc_auc_score(y, s),
                     roc_auc_score(y, residualize_score(s, A, y, g))))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", default="open", choices=["methods", "open"])
    ap.add_argument("--strides", type=int, nargs="+", default=[8, 4])
    ap.add_argument("--taps", type=int, nargs="+", default=[3, 5, 7, 9, 11])
    ap.add_argument("--pool-mask", default="ribbon", choices=["ribbon", "brain", "box"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-score", action="store_true",
                    help="extract only -- scoring is CPU-bound and can run later")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    from fomo26.task5.residualize import acquisition_matrix
    A, anames, y, g = acquisition_matrix()
    subs, y2, g2 = extract(args.track, args.strides, args.taps, args.pool_mask,
                           device=args.device, force=args.force)
    if args.no_score:
        return
    assert np.array_equal(y, y2)
    print(f"\n{len(y)} subjects, {int(y.sum())} cases, {len(np.unique(g))} groups | "
          f"acquisition covariates {A.shape[1]}\n")

    print(f"{'stride':>6} {'tap':>4} {'C':>8} {'fitted':>8} {'resid':>8}")
    best = {}
    for S in args.strides:
        for T in args.taps:
            p = FEATS / f"deep_{args.track}_s{S}_t{T}_{args.pool_mask}.npz"
            X = np.load(p, allow_pickle=True)["X"]
            for C, f, r in score_cell(X, y, g, A):
                print(f"{S:6d} {T:4d} {C:8.4f} {f:8.3f} {r:8.3f}", flush=True)
                if r > best.get("r", -1):
                    best = dict(r=r, f=f, S=S, T=T, C=C)
            print(flush=True)
    print(f"BEST on residualized: stride {best['S']} tap {best['T']} C {best['C']} "
          f"-> fitted {best['f']:.3f} resid {best['r']:.3f}")


if __name__ == "__main__":
    main()
