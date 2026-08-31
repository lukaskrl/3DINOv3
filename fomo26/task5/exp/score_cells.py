#!/usr/bin/env python
"""Score every cached deep-feature cell in parallel.

`open_sweep.py` scores inline, one cell at a time, which leaves 31 of 32 cores
idle while the GPU sits finished. The features are already on disk and each cell
is independent, so the sweep's real shape is embarrassingly parallel. One BLAS
thread per worker: sklearn's lbfgs on 20160 columns otherwise oversubscribes and
every worker gets slower.

    ./env/bin/python -m fomo26.task5.exp.score_cells 'deep_open_s*_ribbon.npz'
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import re

import numpy as np

from fomo26.task5.fit import FEATS

C_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0)


def one(path, A, y, g, C_grid=C_GRID):
    from sklearn.metrics import roc_auc_score
    from fomo26.task5.fit import grouped_oof
    from fomo26.task5.finetune import residualize_score
    X = np.load(path, allow_pickle=True)["X"]
    best = None
    for C in C_grid:
        s = grouped_oof(X, y, g, C=C)
        f = roc_auc_score(y, s)
        r = roc_auc_score(y, residualize_score(s, A, y, g))
        if best is None or r > best[2]:
            best = (C, f, r)
    return path.name, X.shape[1], best


def main():
    from joblib import Parallel, delayed
    from fomo26.task5.residualize import acquisition_matrix
    pats = sys.argv[1:] or ["deep_open_s*_ribbon.npz"]
    paths = sorted({p for pat in pats for p in FEATS.glob(pat)})
    A, anames, y, g = acquisition_matrix()
    print(f"{len(paths)} cells | {len(y)} subjects, {int(y.sum())} cases, "
          f"{len(np.unique(g))} groups\n", flush=True)
    res = Parallel(n_jobs=min(len(paths), 16), verbose=5)(
        delayed(one)(p, A, y, g) for p in paths)

    def key(n):
        m = re.search(r"_s(\d+)_t(\d+)_", n)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)

    print(f"\n{'cell':40} {'dim':>7} {'bestC':>8} {'fitted':>8} {'resid':>8}")
    for name, dim, (C, f, r) in sorted(res, key=lambda t: key(t[0])):
        print(f"{name:40} {dim:7d} {C:8.4f} {f:8.3f} {r:8.3f}")
    top = max(res, key=lambda t: t[2][2])
    print(f"\nBEST resid: {top[0]}  C={top[2][0]}  fitted {top[2][1]:.3f}  "
          f"resid {top[2][2]:.3f}")


if __name__ == "__main__":
    main()
