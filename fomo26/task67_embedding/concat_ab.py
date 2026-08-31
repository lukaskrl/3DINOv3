"""Does concatenating the two backbones beat either alone?

The Open track permits external data, and says nothing about how many backbones a
container may run. We hold cached features for both, so the question costs one
offline fit rather than a GPU pass. Each block is conditioned by its OWN whitening
basis and unit-normed before concatenation, then the pair is divided by sqrt(2), so
the result is unit-norm and both halves get equal say -- the same discipline the
3-arm stack uses, and the reason the fixed LR grid stays usable.
"""
from __future__ import annotations
import argparse, json
import numpy as np
from fomo26.task67_embedding import condition as C
from fomo26.task67_embedding.bundle import PRESETS
from fomo26.task67_embedding.finalists import cohort
from fomo26.task67_embedding.probe import run_probe
from fomo26.task67_embedding.spec import TAPS
from fomo26.task67_embedding.sweep import BINS, load_superset, variant_matrix

def block(feat, fit, taps, tap, ids_want):
    sup = load_superset(feat); supw = load_superset(fit)
    ti = list(taps).index(tap)
    ids, X = variant_matrix({k: v for k, v in sup.items() if k in ids_want}, ti, 3, True, True)
    _, Xw = variant_matrix(supw, ti, 3, True, True)
    return ids, C.apply(C.fit_stack(Xw, PRESETS["triple"]), X)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", default="cnp"); ap.add_argument("--n-train", type=int, default=20)
    ap.add_argument("--n-val", type=int, default=5); ap.add_argument("--n-seeds", type=int, default=30)
    ap.add_argument("--tap-l", type=int, default=19); ap.add_argument("--tap-b", type=int, default=3)
    a = ap.parse_args()
    seeds = list(range(42, 42 + a.n_seeds))
    sup, cohorts, labels, groups, feature1, n_tr, n_va, n_te = cohort(a.proxy)
    per = n_tr + n_va + n_te; n_tr, n_va = a.n_train, a.n_val
    n_te = max(4, per - n_tr - n_va)
    want = set(sup)
    idsL, XL = block(a.proxy, "whiten", TAPS, a.tap_l, want)
    idsB, XB = block(f"{a.proxy}_v2", "whiten_v2", (2,3,5,8,11), a.tap_b, want)
    common = [i for i in idsL if i in set(idsB)]
    iL = {k: n for n, k in enumerate(idsL)}; iB = {k: n for n, k in enumerate(idsB)}
    XL = np.stack([XL[iL[k]] for k in common]); XB = np.stack([XB[iB[k]] for k in common])
    labels = {k: labels[k] for k in common}
    variants = {f"ViT-L tap{a.tap_l}": XL, f"ViT-B tap{a.tap_b}": XB,
                "concat L+B": (np.concatenate([XL, XB], 1) / np.sqrt(2)).astype(np.float32)}
    print(f"{a.proxy}: n={len(common)} split {n_tr}/{n_va}/{n_te} seeds={len(seeds)}")
    print(f"{'variant':<16s} {'dim':>6s} {'AUROC':>16s} {'F1':>16s}")
    res = {}
    kseeds = {}
    for nm, Z in variants.items():
        emb = dict(zip(common, np.asarray(Z, np.float32)))
        r = []
        rng = np.random.default_rng
        for s in seeds:
            g = rng(s); sel = []
            for c in sorted(set(labels.values())):
                pool = [i for i in common if labels[i] == c]
                sel += list(g.permutation(pool)[:per])
            sel = set(sel)
            e = {k: v for k, v in emb.items() if k in sel}
            r.append(run_probe(e, {k: labels[k] for k in e}, groups, feature1, len(cohorts),
                               n_train=n_tr, n_val=n_va, n_test=n_te, seed=s,
                               device="cpu", bins=BINS.get(a.proxy)))
        au = np.array([x["ovr_auroc"] for x in r]); f1 = np.array([x["ovr_f1"] for x in r])
        res[nm] = au; kseeds[nm] = f1
        sef = lambda v: v.std(ddof=1)/np.sqrt(len(v))
        print(f"{nm:<16s} {Z.shape[1]:>6d} {au.mean():10.3f}+-{sef(au):.3f} {f1.mean():10.3f}+-{sef(f1):.3f}")
    base = list(res)[0]
    print("\nPAIRED vs each single backbone:")
    for nm in list(res)[:2]:
        d = res["concat L+B"] - res[nm]
        print(f"  concat - {nm:<14s} {d.mean():+.3f} +- {d.std(ddof=1)/np.sqrt(len(d)):.3f} "
              f"({abs(d.mean()/(d.std(ddof=1)/np.sqrt(len(d)))):.1f} se)")

if __name__ == "__main__":
    main()
