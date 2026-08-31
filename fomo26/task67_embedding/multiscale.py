"""Two token resolutions in one embedding, from features already on disk.

Stride 8 beat stride 16 and stride 4 is being extracted, but every candidate so far
has used ONE resolution. A 16^3 patch at stride 16 and at stride 8 are different
receptive-field/overlap regimes, not just more or fewer tokens, so the coarse readout
may carry something the fine one averages out -- the same argument that made 3^3
regional pooling beat global pooling.

Costs nothing: `whiten`/`brainlat` (stride 8) and `whiten_s16`/`brainlat_s16` are
both cached, so this is concatenation and linear algebra, no GPU forwards.

Each scale is conditioned by its OWN whitening basis fitted on its OWN fit set --
the two strides produce different covariance structures and sharing a basis across
them would be the tap/stride mismatch that `bundle.py`'s spec check exists to catch.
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


def deep_block(proxy_sup, fit_key, ids):
    sup_w = load_superset(fit_key)
    ti = list(TAPS).index(19)
    _, Xw = variant_matrix(sup_w, ti, 3, True, True)
    cond = C.fit_stack(Xw, PRESETS["triple"], basis=C.pca(Xw))
    _, X = variant_matrix(proxy_sup, ti, 3, True, True)
    return np.atleast_2d(C.apply(cond, X))          # already unit-norm overall


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", default="brainlat")
    ap.add_argument("--fine", default="brainlat"); ap.add_argument("--fine-fit", default="whiten")
    ap.add_argument("--coarse", default="brainlat_s16")
    ap.add_argument("--coarse-fit", default="whiten_s16")
    ap.add_argument("--n-seeds", type=int, default=15)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    seeds = list(range(42, 42 + a.n_seeds))

    sup_f, cohorts, labels, groups, feature1, n_tr, n_va, n_te = cohort(a.proxy, a.fine)
    sup_c, *_ = cohort(a.proxy, a.coarse)
    mp = load_morph(a.proxy)
    ids = sorted(set(sup_f) & set(sup_c) & set(mp))
    per = n_tr + n_va + n_te
    n_tr, n_va = 80, 20
    n_te = max(4, per - n_tr - n_va)
    labels = {k: labels[k] for k in ids}

    mw = load_morph("whiten")
    d = int(next(iter(mw.values())).shape[0])
    keep = [i for i in range(d) if i not in ACQ_IDX]
    ms = C.fit_morph(np.stack([mw[k] for k in sorted(mw)])[:, keep])
    M = np.stack([mp[i] for i in ids])[:, keep]
    z = np.atleast_2d(C.apply_morph(ms, M))

    F = deep_block({k: sup_f[k] for k in ids}, a.fine_fit, ids)
    Cc = deep_block({k: sup_c[k] for k in ids}, a.coarse_fit, ids)
    print(f"{a.proxy}: n={len(ids)} split {n_tr}/{n_va}/{n_te} fine={a.fine} "
          f"coarse={a.coarse} morph={len(keep)}", flush=True)

    # Morphometry is pinned at 0.25 of the squared norm in EVERY arm -- the value the
    # weight sweep found optimal -- so the only thing varying here is how the
    # remaining 0.75 is split across token resolutions. Otherwise "add a scale" and
    # "shrink the morphometry share" would be confounded.
    MW = 0.25

    def mix(deeps):
        w = np.sqrt((1.0 - MW) / len(deeps))
        return np.concatenate([d * w for d in deeps] + [z * np.sqrt(MW)],
                              axis=1).astype(np.float32)

    variants = {"fine only + morph": mix([F]),
                "coarse only + morph": mix([Cc]),
                "fine + coarse + morph": mix([F, Cc])}
    print(f"\n{'variant':<24s} {'dim':>5s} {'AUROC':>18s} {'F1':>18s} {'fairA':>6s}",
          flush=True)
    for name, Z in variants.items():
        emb = dict(zip(ids, Z))
        r = [run_probe(emb, labels, groups, feature1, len(cohorts), n_train=n_tr,
                       n_val=n_va, n_test=n_te, seed=s, device=a.device,
                       bins=BINS.get(a.proxy)) for s in seeds]
        g = lambda k: np.array([x[k] for x in r], float)
        se = lambda v: v.std() / np.sqrt(len(v))
        au, f1 = g("ovr_auroc"), g("ovr_f1")
        print(f"{name:<24s} {Z.shape[1]:>5d} {au.mean():.3f}+-{se(au):.3f}(se) "
              f"{f1.mean():.3f}+-{se(f1):.3f}(se) {g('fair_ovr_auroc').mean():>6.3f}",
              flush=True)


if __name__ == "__main__":
    main()
