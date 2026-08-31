#!/usr/bin/env python
"""One augmented draw, or one shift preset, as a standalone resumable unit.

`blend.augmented_deep_matrix` loops every draw inside one process on one device
and writes a single npz only at the end. At stride 2 that is 8.2 GPU-hours with
no partial result and no way to use the second card, which is the whole reason
this exists. Each draw is independent given its seed, so sharding costs nothing.

The seeding and the row order match `blend.augmented_deep_matrix` EXACTLY --
`default_rng((seed, k, i))` per subject, rows in draw-major order -- so
`--combine` reproduces the file that function would have written. Anything else
would silently fit the shipped model on a different augmentation distribution
than the one its cross-validated score was measured under.

    ./env/bin/python -m fomo26.task5.exp.aug_shard --draw 0 --stride 2 --tap 11
    ./env/bin/python -m fomo26.task5.exp.aug_shard --shift thick5 --stride 2 --tap 11
    ./env/bin/python -m fomo26.task5.exp.aug_shard --combine 6 --stride 2 --tap 11
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from fomo26.task5 import spec
from fomo26.task5.fit import CACHE, FEATS, load_cache


def _paths(track, stride, tap):
    return (lambda k: FEATS / f"deep_augdraw{k}_{track}_s{stride}_t{tap}.npz",
            lambda n: FEATS / f"deep_aug{n}_{track}_s{stride}_t{tap}.npz",
            lambda p: FEATS / f"deep_shift_{p}_{track}_s{stride}_t{tap}.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", default="open", choices=["methods", "open"])
    ap.add_argument("--stride", type=int, required=True)
    ap.add_argument("--tap", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draw", type=int, default=None, help="compute augmented draw k")
    ap.add_argument("--shift", default=None, help="compute one degradation preset")
    ap.add_argument("--combine", type=int, default=None, metavar="N",
                    help="stack draws 0..N-1 into the file blend.py reads")
    args = ap.parse_args()
    draw_p, comb_p, shift_p = _paths(args.track, args.stride, args.tap)

    if args.combine:
        Xs, ys, gs = [], [], []
        for k in range(args.combine):
            d = np.load(draw_p(k))
            Xs.append(d["X"])
            ys.append(d["y"])
            gs.append(d["g"])
        X = np.vstack(Xs)
        out = comb_p(args.combine)
        np.savez_compressed(out, X=X, y=np.concatenate(ys), g=np.concatenate(gs))
        print(f"combined {args.combine} draws -> {out}  X {X.shape}")
        return

    from fomo26.task5.extract import (cortex_mask, features_from_volume,
                                      load_backbone_for_eval)
    subs, vols, brains, y, g = load_cache(CACHE)
    cfg = spec.CONFIG_METHODS if args.track == "methods" else spec.CONFIG_OPEN
    ck = spec.CKPT_METHODS if args.track == "methods" else spec.CKPT_OPEN
    bb = load_backbone_for_eval(args.device, cfg, ck)
    t0 = time.time()

    if args.shift:
        from fomo26.task5.shift import apply_preset, restandardize
        rng = np.random.default_rng(args.seed)
        rows = []
        for i, (v, b) in enumerate(zip(vols, brains)):
            vd = restandardize(apply_preset(v.astype(np.float32), b, args.shift,
                                            rng=rng), b)
            rows.append(features_from_volume(bb, vd, cortex_mask(vd, b), args.device,
                                             stride=args.stride, tap=args.tap))
            if i % 10 == 0:
                print(f"  {args.shift} {i}/{len(vols)} {time.time() - t0:.0f}s", flush=True)
        out = shift_p(args.shift)
        np.savez_compressed(out, X=np.nan_to_num(np.array(rows, float)), y=y, g=g)
        print(f"wrote {out} in {time.time() - t0:.0f}s")
        return

    from fomo26.task5.finetune import AUG, augment
    k = args.draw
    rows = []
    for i, (v, b) in enumerate(zip(vols, brains)):
        rng = np.random.default_rng((args.seed, k, i))
        va, (ba,) = augment(v, (b,), rng, AUG)
        rows.append(features_from_volume(bb, va, cortex_mask(va, ba), args.device,
                                         stride=args.stride, tap=args.tap))
        if i % 10 == 0:
            print(f"  draw {k} {i}/{len(vols)} {time.time() - t0:.0f}s", flush=True)
    out = draw_p(k)
    np.savez_compressed(out, X=np.nan_to_num(np.array(rows, float)), y=y, g=g)
    print(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
