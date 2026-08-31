"""Does the morphometry arm earn its 40 dimensions?

Three arms at the OFFICIAL n_train=80 (the proxy's own default of 49 ranks in the
wrong regime -- see PLAN "Defect 1"): the shipped deep stack, the same stack with
the morphometry block appended, and morphometry ALONE. The third is the one that
matters most: on tasks 3 and 5 the learning-free block beat the frozen backbone
outright, so if it does that again here the deep features are not the right thing
to be spending 1024 dimensions on.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fomo26.task67_embedding import condition as C
from fomo26.task67_embedding.bundle import PRESETS
from fomo26.task67_embedding.finalists import cohort
from fomo26.task67_embedding.morph import ACQ_IDX
from fomo26.task67_embedding.probe import run_probe
from fomo26.task67_embedding.spec import TAPS
from fomo26.task67_embedding.sweep import BINS, W, load_superset, variant_matrix


def load_morph(name, ids=None, root="morph"):
    d = W / root / name
    return {p.stem: np.load(p) for p in sorted(d.glob("*.npy"))
            if ids is None or p.stem in ids}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", default="brainlat")
    ap.add_argument("--n-seeds", type=int, default=15)
    ap.add_argument("--n-train", type=int, default=80)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--fit", default="whiten")
    ap.add_argument("--feat", default=None,
                    help="feature dir to read instead of <proxy> (e.g. brainlat_s4)")
    ap.add_argument("--stack", default="triple")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    seeds = list(range(42, 42 + a.n_seeds))

    sup, cohorts, labels, groups, feature1, n_tr, n_va, n_te = cohort(a.proxy, a.feat)
    per_class = n_tr + n_va + n_te
    n_tr, n_va = a.n_train, a.n_val
    n_te = max(4, per_class - n_tr - n_va)

    mp = load_morph(a.proxy)
    sup = {k: v for k, v in sup.items() if k in mp}          # paired comparison only
    labels = {k: v for k, v in labels.items() if k in sup}
    sup_w = load_superset(a.fit)
    mw = load_morph("whiten")
    print(f"{a.proxy}: n={len(sup)} (paired with morphometry) split {n_tr}/{n_va}/{n_te} "
          f"seeds={len(seeds)} fit={a.fit} morph_fit_n={len(mw)}", flush=True)

    arms = PRESETS[a.stack]
    ti = list(TAPS).index(19)
    ids, X = variant_matrix(sup, ti, 3, True, True)
    _, Xw = variant_matrix(sup_w, ti, 3, True, True)
    cond = C.fit_stack(Xw, arms)
    ms = C.fit_morph(np.stack([mw[k] for k in sorted(mw)]))
    M = np.stack([mp[i] for i in ids])

    # Which morphometry features are doing the work? `grad_*`, `spacing_*` and
    # `empty_frac` describe the ACQUISITION, not the patient. Inside one dataset they
    # should not track the diagnosis -- that is exactly why every proxy keeps its
    # classes inside a single cohort -- but BrainLat spans several Latin American
    # sites, so a site/class correlation is possible and would not transfer. GEO is
    # the strictest subset: mask geometry only, no intensity of any kind, so it reads
    # identically on any sequence.
    ACQ = list(ACQ_IDX)
    GEO = list(range(0, 17))
    # from the CACHED width, not from morph.KEEP_IDX -- morph.py grew 40 -> 63 and
    # both caches coexist; the first 40 indices are identical in either.
    KEEP = [i for i in range(M.shape[1]) if i not in ACQ]
    variants = {
        "deep stack": C.apply(cond, X),
        "deep + morph": C.compose(cond, X, ms, M),
        # the configuration actually shipped: deep stack + the acquisition-free block
        "deep + morph34": C.compose(
            cond, X, {**ms, "mean": ms["mean"][KEEP], "std": ms["std"][KEEP]}, M[:, KEEP]),
        "morph only": C.apply_morph(ms, M),
        "morph no-acq": C.apply_morph(
            {**ms, "mean": ms["mean"][KEEP], "std": ms["std"][KEEP]}, M[:, KEEP]),
        "morph geom": C.apply_morph(
            {**ms, "mean": ms["mean"][GEO], "std": ms["std"][GEO]}, M[:, GEO]),
        "acq only": C.apply_morph(
            {**ms, "mean": ms["mean"][ACQ], "std": ms["std"][ACQ]}, M[:, ACQ]),
    }
    print(f"\n{'variant':<16s} {'dim':>5s} {'AUROC':>18s} {'F1':>18s} {'fairA':>6s}",
          flush=True)
    for name, Z in variants.items():
        emb = dict(zip(ids, np.asarray(Z, np.float32)))
        r = [run_probe(emb, labels, groups, feature1, len(cohorts), n_train=n_tr,
                       n_val=n_va, n_test=n_te, seed=s, device=a.device,
                       bins=BINS.get(a.proxy)) for s in seeds]
        g = lambda k: np.array([x[k] for x in r], float)
        se = lambda v: v.std() / np.sqrt(len(v))
        au, f1 = g("ovr_auroc"), g("ovr_f1")
        print(f"{name:<16s} {np.asarray(Z).shape[1]:>5d} "
              f"{au.mean():.3f}+-{se(au):.3f}(se) {f1.mean():.3f}+-{se(f1):.3f}(se) "
              f"{g('fair_ovr_auroc').mean():>6.3f}", flush=True)


if __name__ == "__main__":
    main()
