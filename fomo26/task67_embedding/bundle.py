"""Build the artifact the container ships: one conditioner + the variant spec.

The bundle is the ONLY fitted object in the submission. It is an unsupervised
whitening transform (mean + PCA basis) estimated on FOMO300K volumes drawn from
datasets that appear in no evaluation, so it carries no labels and no downstream
adaptation -- it is a property of the pretrained representation, not a finetuned head.

`spec_json` records the exact readout the coefficients were fitted against. A silent
drift between the fitting path and the container path would produce an image that
loads cleanly and emits nonsense, which is precisely how task 3 lost an attempt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fomo26.task67_embedding import condition as C
from fomo26.task67_embedding.extract import derive
from fomo26.task67_embedding.morph import ACQ_IDX as MORPH_ACQ
from fomo26.task67_embedding.spec import (OUT_MM, POOL, SHAPE, STRIDE, TAP, TAPS)
from fomo26.task67_embedding.sweep import W, load_superset

# The shipped stack. alpha trades the two task-6 metrics against each other on the
# proxy (15 reseeds, BrainLat): alpha=1.0 -> AUROC 0.788 / F1 0.291, alpha=0.0 ->
# 0.758 / 0.371. All three together -> 0.776 / 0.393, which wins on rank-average.
# Total width 1024 = spec.PROBE_DIM.
TRIPLE = [dict(mode="whiten", dim=512, alpha=1.0, drop_first=0),
          dict(mode="whiten", dim=256, alpha=0.5, drop_first=4),
          dict(mode="whiten", dim=256, alpha=0.0, drop_first=16)]

# Same three arms, doubled. Re-running the shortlist at the OFFICIAL n_train=80
# (not the 49 the proxy defaults to) showed the regularization optimum moves with
# the training-set size, and the hidden TEST probe sees more data still -- 5,000
# cases against the validation set's 500 -- so the test-optimal width is wider than
# the val-optimal one. This arm measures which side of that we are on.
WIDE = [dict(mode="whiten", dim=1024, alpha=1.0, drop_first=0),
        dict(mode="whiten", dim=512, alpha=0.5, drop_first=4),
        dict(mode="whiten", dim=512, alpha=0.0, drop_first=16)]

PRESETS = {"triple": TRIPLE, "wide": WIDE}


def build(tap=TAP, pool_out=3, use_cls=True, tta=True, mode="whiten", dim=512,
          unit_norm=True, norm="volume", stride=STRIDE, alpha=1.0, drop_first=0,
          out=None, arms=None, fit="whiten", morph_dir=None, morph_keep=True,
          taps=TAPS):
    sup = load_superset(fit)
    if not sup:
        raise RuntimeError(f"no whitening features in feat/{fit} -- run run_extract first")
    # `taps` is the set STORED in the superset files, which is backbone-dependent:
    # the Method ViT-L has 24 blocks and stores (11,15,19,23); the Open-track ViT-B
    # has 12 and stores (2,3,5,8,11). Taking the index from the module constant would
    # silently read the wrong block for the Open bundle.
    ti = list(taps).index(tap)
    X = np.stack([derive(sup[k], ti, pool_out, use_cls, True, tta) for k in sorted(sup)])
    if arms:
        cond = C.fit_stack(X, arms)
        mode = "stack"
    else:
        cond = C.fit(X, mode=mode, dim=dim, unit_norm=unit_norm, alpha=alpha,
                     drop_first=drop_first)
    spec = {"tap": tap, "pool": POOL, "pool_out": pool_out, "use_cls": int(use_cls),
            "tta": int(tta), "stride": stride, "norm": norm, "out_mm": OUT_MM,
            "shape": list(SHAPE), "cond_mode": mode, "cond_dim": int(cond["out_dim"]),
            "unit_norm": int(unit_norm), "fit_n": int(X.shape[0]),
            "alpha": None if arms else float(alpha),
            "drop_first": None if arms else int(drop_first),
            "arms": arms or None, "fit_set": fit, "morph": 0,
            "in_dim": int(cond["in_dim"]), "config": None, "ckpt": None}
    payload = C.flatten(cond)
    if morph_dir:
        # The morphometry standardizer is fitted on the SAME corpus as the whitening
        # basis and on whichever of those subjects have a cached morphometry vector;
        # it carries no labels, so it stays inside the unsupervised-statistics line
        # the rest of the bundle draws.
        mdir = Path(morph_dir)
        ids = sorted(p.stem for p in mdir.glob("*.npy"))
        if len(ids) < 100:
            raise RuntimeError(f"only {len(ids)} morphometry vectors in {mdir}")
        M = np.stack([np.load(mdir / f"{i}.npy") for i in ids])
        # Derive the kept columns from the CACHED width, never from the live
        # morph.KEEP_IDX: morph.py later grew from 40 to 63 features and the two
        # caches coexist, so a constant taken from the module indexes past the end of
        # a 40-column cache. The first 40 indices are identical in both versions,
        # which is exactly why ACQ_IDX slices either one correctly.
        keep = ([i for i in range(M.shape[1]) if i not in MORPH_ACQ] if morph_keep
                else list(range(M.shape[1])))
        M = M[:, keep]
        ms = C.fit_morph(M)
        payload["morph_keep"] = np.asarray(keep, np.int32)
        spec["morph_keep"] = keep
        payload["morph_mean"] = ms["mean"].astype(np.float64)
        payload["morph_std"] = ms["std"].astype(np.float64)
        payload["morph_clip"] = np.asarray([ms["clip"]], np.float64)
        spec["morph"] = 1
        spec["morph_dim"] = int(ms["dim"])
        spec["morph_fit_n"] = int(M.shape[0])
        spec["cond_dim"] = int(cond["out_dim"]) + int(ms["dim"])
        print(f"   + morphometry arm: {ms['dim']} features from {M.shape[0]} volumes")
    # uint8, not a numpy str: `np.asarray("...")` is stored as UTF-32 ('<U485'), and
    # container/package.py has to read this back WITHOUT numpy (the build host has no
    # venv). A uint8 array puts the exact UTF-8 bytes after a fixed .npy header.
    payload["spec_json"] = np.frombuffer(json.dumps(spec).encode("utf-8"),
                                         dtype=np.uint8)
    out = Path(out) if out else W / f"bundle_{mode}{cond['out_dim']}_tap{tap}_p{pool_out}.npz"
    np.savez_compressed(out, **payload)
    print(f"-> {out}  in_dim={cond['in_dim']} out_dim={cond['out_dim']} "
          f"fit_n={X.shape[0]}" + (f" explained={cond.get('explained', 0):.3f}"
                                   if mode == "whiten" else ""))
    return out, spec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tap", type=int, default=TAP)
    ap.add_argument("--taps", type=int, nargs="+", default=list(TAPS),
                    help="tap set stored in the superset files (ViT-B: 2 3 5 8 11)")
    ap.add_argument("--pool-out", type=int, default=3)
    ap.add_argument("--no-cls", action="store_true")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--mode", default="whiten", choices=("raw", "std", "whiten"))
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--no-unit-norm", action="store_true")
    ap.add_argument("--norm", default="volume", choices=("volume", "brain"))
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--drop-first", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--stack", default=None, choices=sorted(PRESETS),
                    help="ship a measured multi-arm concat instead of one conditioner")
    ap.add_argument("--fit", default="whiten",
                    help="feature dir holding the conditioner fit set "
                         "(whiten | whiten_mod | whiten_s4)")
    ap.add_argument("--stride", type=int, default=STRIDE,
                    help="MUST match the stride the fit set was extracted at")
    ap.add_argument("--morph-dir", default=None,
                    help="cached morphometry dir; adds the morphometry arm")
    ap.add_argument("--morph-all", action="store_true",
                    help="keep the acquisition descriptors too (default: drop them)")
    a = ap.parse_args()
    build(tap=a.tap, pool_out=a.pool_out, use_cls=not a.no_cls, tta=not a.no_tta,
          mode=a.mode, dim=a.dim, unit_norm=not a.no_unit_norm, norm=a.norm,
          alpha=a.alpha, drop_first=a.drop_first, out=a.out, stride=a.stride,
          fit=a.fit, morph_dir=a.morph_dir, morph_keep=not a.morph_all,
          arms=PRESETS.get(a.stack), taps=tuple(a.taps))
