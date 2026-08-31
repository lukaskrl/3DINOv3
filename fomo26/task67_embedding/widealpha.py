"""Width and alpha, settled locally so neither costs a submission slot.

Both are cheap to answer from the cached supersets, and both were previously read
at the proxy's default n_train=49 rather than the official 80 -- the regime error
recorded as "Defect 1" in PLAN.md. Every arm here carries the morphometry block,
because that is now the reference configuration and the question is what to add to
it, not what to compare against it.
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

CANDS = [("triple (reference)", PRESETS["triple"]),
         ("wide", PRESETS["wide"]),
         ("sharp512 only", [dict(mode="whiten", dim=512, alpha=1.0, drop_first=0)]),
         ("mid256 only", [dict(mode="whiten", dim=256, alpha=0.5, drop_first=4)])]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", default="brainlat")
    ap.add_argument("--n-seeds", type=int, default=15)
    ap.add_argument("--fit", default="whiten")
    ap.add_argument("--feat", default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    seeds = list(range(42, 42 + a.n_seeds))

    sup, cohorts, labels, groups, feature1, n_tr, n_va, n_te = cohort(a.proxy, a.feat)
    per = n_tr + n_va + n_te
    n_tr, n_va = 80, 20
    n_te = max(4, per - n_tr - n_va)
    mp = load_morph(a.proxy)
    sup = {k: v for k, v in sup.items() if k in mp}
    labels = {k: v for k, v in labels.items() if k in sup}
    sup_w = load_superset(a.fit)
    mw = load_morph("whiten")
    cached_dim = int(next(iter(mw.values())).shape[0])
    keep = [i for i in range(cached_dim) if i not in ACQ_IDX]
    ms = C.fit_morph(np.stack([mw[k] for k in sorted(mw)])[:, keep])

    ti = list(TAPS).index(19)
    ids, X = variant_matrix(sup, ti, 3, True, True)
    _, Xw = variant_matrix(sup_w, ti, 3, True, True)
    basis = C.pca(Xw)
    M = np.stack([mp[i] for i in ids])[:, keep]
    print(f"{a.proxy}: n={len(ids)} split {n_tr}/{n_va}/{n_te} fit={a.fit} "
          f"feat={a.feat or a.proxy} seeds={len(seeds)}", flush=True)
    print(f"\n{'candidate':<20s} {'dim':>5s} {'AUROC':>18s} {'F1':>18s} {'fairA':>6s}",
          flush=True)
    for name, arms in CANDS:
        cond = (C.fit(Xw, basis=basis, unit_norm=True, **arms[0]) if len(arms) == 1
                else C.fit_stack(Xw, arms, basis=basis))
        Z = C.compose(cond, X, ms, M)
        emb = dict(zip(ids, np.asarray(Z, np.float32)))
        r = [run_probe(emb, labels, groups, feature1, len(cohorts), n_train=n_tr,
                       n_val=n_va, n_test=n_te, seed=s, device=a.device,
                       bins=BINS.get(a.proxy)) for s in seeds]
        g = lambda k: np.array([x[k] for x in r], float)
        se = lambda v: v.std() / np.sqrt(len(v))
        au, f1 = g("ovr_auroc"), g("ovr_f1")
        print(f"{name:<20s} {Z.shape[1]:>5d} {au.mean():.3f}+-{se(au):.3f}(se) "
              f"{f1.mean():.3f}+-{se(f1):.3f}(se) {g('fair_ovr_auroc').mean():>6.3f}",
              flush=True)


if __name__ == "__main__":
    main()
