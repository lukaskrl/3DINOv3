"""How much of the embedding's norm should the morphometry block own?

`compose` gives every block an equal share: three deep arms and one morphometry arm,
each unit-normed and the whole thing divided by sqrt(4). So 34 hand-built scalars
currently carry **25 %** of the vector's energy against 1024 deep dimensions -- a
default inherited from the stacking convention, never a measured choice.

It is very unlikely to be right. On BrainLat the morphometry block alone matched the
full deep stack on AUROC, which argues for more than a quarter; on OASIS2 it scored
0.611 against the deep stack's 0.708, which argues for less. And because the probe
sweeps a FIXED learning-rate grid, block energy is not a free reparameterisation: it
decides how far 80 SGD steps move each part of the vector.

Costs no GPU and no re-extraction -- it is one scalar applied to cached features.
"""
from __future__ import annotations

import argparse

import numpy as np

from fomo26.task67_embedding import condition as C
from fomo26.task67_embedding.bundle import PRESETS
from fomo26.task67_embedding.finalists import cohort
from fomo26.task67_embedding.morph import ACQ_IDX
from fomo26.task67_embedding.morphab import load_morph
from fomo26.task67_embedding.probe import run_probe
from fomo26.task67_embedding.spec import TAPS
from fomo26.task67_embedding.sweep import BINS, load_superset, variant_matrix

WEIGHTS = [0.0, 0.10, 0.25, 0.40, 0.50, 0.65, 0.80, 1.0]


def weighted(cond, X, ms, M, w):
    """Deep blocks share (1-w) of the squared norm; morphometry owns w."""
    d = np.atleast_2d(C.apply(cond, X))
    k = len(cond["arms"]) if cond.get("mode") == "stack" else 1
    z = np.atleast_2d(C.apply_morph(ms, M))
    if w <= 0.0:
        return d.astype(np.float32)
    if w >= 1.0:
        return z.astype(np.float32)
    return np.concatenate([d * np.sqrt(k) * np.sqrt((1.0 - w) / k),
                           z * np.sqrt(w)], axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", default="brainlat")
    ap.add_argument("--n-seeds", type=int, default=15)
    ap.add_argument("--fit", default="whiten")
    ap.add_argument("--feat", default=None)
    ap.add_argument("--morph", default="morph", help="morph or morph2")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    seeds = list(range(42, 42 + a.n_seeds))

    sup, cohorts, labels, groups, feature1, n_tr, n_va, n_te = cohort(a.proxy, a.feat)
    per = n_tr + n_va + n_te
    n_tr, n_va = 80, 20
    n_te = max(4, per - n_tr - n_va)
    mp = load_morph(a.proxy, root=a.morph)
    sup = {k: v for k, v in sup.items() if k in mp}
    labels = {k: v for k, v in labels.items() if k in sup}
    mw = load_morph("whiten", root=a.morph)
    # Derive `keep` from the CACHED width, not from morph.KEEP_IDX: the v2 block
    # appended features (40 -> 63) and the two caches coexist, so a constant taken
    # from the live module silently indexes past the end of a v1 cache. The first 40
    # indices are identical in both, which is why ACQ_IDX slices either one.
    cached_dim = int(next(iter(mw.values())).shape[0])
    keep = [i for i in range(cached_dim) if i not in ACQ_IDX]
    ms = C.fit_morph(np.stack([mw[k] for k in sorted(mw)])[:, keep])

    ti = list(TAPS).index(19)
    ids, X = variant_matrix(sup, ti, 3, True, True)
    sup_w = load_superset(a.fit)
    _, Xw = variant_matrix(sup_w, ti, 3, True, True)
    cond = C.fit_stack(Xw, PRESETS["triple"], basis=C.pca(Xw))
    M = np.stack([mp[i] for i in ids])[:, keep]
    print(f"{a.proxy}: n={len(ids)} split {n_tr}/{n_va}/{n_te} morph={a.morph}"
          f"({len(keep)}) feat={a.feat or a.proxy} fit={a.fit}", flush=True)
    print(f"\n{'morph share':>11s} {'dim':>5s} {'AUROC':>18s} {'F1':>18s} {'fairA':>6s}",
          flush=True)
    for w in WEIGHTS:
        Z = weighted(cond, X, ms, M, w)
        emb = dict(zip(ids, Z))
        r = [run_probe(emb, labels, groups, feature1, len(cohorts), n_train=n_tr,
                       n_val=n_va, n_test=n_te, seed=s, device=a.device,
                       bins=BINS.get(a.proxy)) for s in seeds]
        g = lambda k: np.array([x[k] for x in r], float)
        se = lambda v: v.std() / np.sqrt(len(v))
        au, f1 = g("ovr_auroc"), g("ovr_f1")
        tag = f"{w:.2f}" + ("  (current)" if abs(w - 0.25) < 1e-9 else "")
        print(f"{tag:>11s} {Z.shape[1]:>5d} {au.mean():.3f}+-{se(au):.3f}(se) "
              f"{f1.mean():.3f}+-{se(f1):.3f}(se) {g('fair_ovr_auroc').mean():>6.3f}",
              flush=True)


if __name__ == "__main__":
    main()
