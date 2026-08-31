"""Head-to-head on the shortlist, at enough reseeds to resolve the differences.

The staged sweeps ranked ~200 cells at 5 seeds each, where the seed-to-seed spread
(sd 0.02 on AUROC, up to 0.15 on F1) is as large as the gaps being ranked. That is
fine for reading MARGINALS -- which is all they were used for -- but not for picking
a single thing to ship. This runs the handful of survivors at 15 seeds and reports
standard errors, so a difference of 0.02 means something.

Candidates span the three axes the sweeps disagreed about:
  * pooling      1^3 (global) vs 3^3 (regional); pool1 has 1080 input dims against
                 908 whitening-fit samples, pool3 has 30240 against the same 908.
  * conditioning single conditioner vs a concat of arms with different alpha.
  * metric bias  alpha=1.0 favours AUROC, alpha=0.0 and `std` favour F1.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from fomo26.task67_embedding import condition as C
from fomo26.task67_embedding.probe import run_probe
from fomo26.task67_embedding.spec import TAPS
from fomo26.task67_embedding.sweep import BINS, W, load_superset, read_csv, variant_matrix

# (name, pool_out, use_cls, tap, arms). `arms` of length 1 is a plain conditioner.
A_SHARP = dict(mode="whiten", dim=512, alpha=1.0, drop_first=0)
A_MID   = dict(mode="whiten", dim=256, alpha=0.5, drop_first=4)
A_FLAT  = dict(mode="whiten", dim=256, alpha=0.0, drop_first=16)
A_STD   = dict(mode="std")

CANDIDATES = [
    ("p3 whiten512 a1.0",        3, True, 19, [A_SHARP]),
    ("p3 triple",                3, True, 19, [A_SHARP, A_MID, A_FLAT]),
    ("p1 whiten256 a0.5 d4",     1, False, 11, [A_MID]),
    ("p1 std",                   1, False, 15, [A_STD]),
    ("p1 triple",                1, False, 19, [A_SHARP, A_MID, A_FLAT]),
    ("p1 sharp+std",             1, False, 15, [A_SHARP, A_STD]),
    ("p1 mid+std",               1, False, 15, [A_MID, A_STD]),
    ("p1 sharp+mid+std",         1, False, 15, [A_SHARP, A_MID, A_STD]),
    # tap 19 was the best single tap at alpha=0.5 (0.774/0.455 on BrainLat), but the
    # pool1 entry above was carried over at tap 11 from the stage-C grid. Depth and
    # pooling are not independent, so tap 19 gets its own row at both poolings.
    ("p1 t19 mid",               1, False, 19, [A_MID]),
    ("p3 t19 mid",               3, True, 19, [A_MID]),
]


def cohort(proxy, feat=None):
    rows = read_csv(proxy)
    meta = {r["ptid"]: r for r in rows}
    sup = load_superset(feat or proxy, set(meta))
    cohorts = sorted({r["selected_cohort"] for r in rows if r["ptid"] in sup})
    c2i = {c: i for i, c in enumerate(cohorts)}
    labels = {p: c2i[meta[p]["selected_cohort"]] for p in sup}
    groups = {p: meta[p]["sex"].strip().lower() or None for p in sup}
    feature1 = {p: meta[p]["age"] for p in sup}
    per_class = min(sum(1 for p in sup if labels[p] == i) for i in range(len(cohorts)))
    n_tr, n_va = max(4, round(per_class * .40)), max(2, round(per_class * .10))
    return sup, cohorts, labels, groups, feature1, n_tr, n_va, max(4, per_class - n_tr - n_va)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", default="brainlat")
    ap.add_argument("--n-seeds", type=int, default=15)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--feat", default=None,
                    help="feature dir to read instead of <proxy> (e.g. brainlat_s16)")
    ap.add_argument("--whiten", default="whiten",
                    help="fit set for the conditioner; must match --feat's stride")
    ap.add_argument("--n-train", type=int, default=None,
                    help="override the per-class train size (the official probe uses 80)")
    ap.add_argument("--n-val", type=int, default=None, help="official: 20")
    ap.add_argument("--n-test", type=int, default=None, help="official: 100")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = list(range(42, 42 + a.n_seeds))

    sup, cohorts, labels, groups, feature1, n_tr, n_va, n_te = cohort(a.proxy, a.feat)
    # The default scales the official 80/20/100 down to the smallest class, which on
    # BrainLat means training on 147 samples where the real probe trains on 240. How
    # much regularization (dim, alpha, drop_first) is optimal depends on n_train, so
    # the shortlist has to be re-read at the REAL training size before it is trusted.
    if a.n_train or a.n_val or a.n_test:
        per_class = n_tr + n_va + n_te
        n_tr = a.n_train or n_tr
        n_va = a.n_val or n_va
        n_te = a.n_test if a.n_test else max(4, per_class - n_tr - n_va)
    sup_w = load_superset(a.whiten)
    print(f"{a.proxy}: n={len(sup)} classes={cohorts} split {n_tr}/{n_va}/{n_te} "
          f"seeds={len(seeds)} feat={a.feat or a.proxy} "
          f"whiten_fit={len(sup_w)} ({a.whiten})", flush=True)

    cache = {}
    print(f"\n{'candidate':<24s} {'dim':>5s} {'AUROC':>18s} {'F1':>18s} "
          f"{'fairA':>6s} {'fairF':>6s}", flush=True)
    results = []
    for name, pool_out, use_cls, tap, arms in CANDIDATES:
        fkey = (tap, pool_out, use_cls)
        if fkey not in cache:
            ti = list(TAPS).index(tap)
            ids, X = variant_matrix(sup, ti, pool_out, use_cls, True)
            _, Xw = variant_matrix(sup_w, ti, pool_out, use_cls, True)
            cache[fkey] = (ids, X, Xw, C.pca(Xw))
        ids, X, Xw, basis = cache[fkey]

        if len(arms) == 1:
            cond = C.fit(Xw, basis=basis, unit_norm=True, **arms[0])
        else:
            cond = C.fit_stack(Xw, arms, basis=basis)
        M = C.apply(cond, X)
        emb = dict(zip(ids, M))
        r = [run_probe(emb, labels, groups, feature1, len(cohorts), n_train=n_tr,
                       n_val=n_va, n_test=n_te, seed=s, device=a.device,
                       bins=BINS.get(a.proxy)) for s in seeds]
        get = lambda k: np.array([x[k] for x in r], float)
        au, f1 = get("ovr_auroc"), get("ovr_f1")
        se = lambda v: float(v.std() / np.sqrt(len(v)))
        rec = {"name": name, "pool_out": pool_out, "use_cls": use_cls, "tap": tap,
               "arms": arms, "dim": int(M.shape[1]),
               "auroc": float(au.mean()), "auroc_se": se(au),
               "f1": float(f1.mean()), "f1_se": se(f1),
               "fair_auroc": float(get("fair_ovr_auroc").mean()),
               "fair_f1": float(get("fair_ovr_f1").mean())}
        results.append(rec)
        print(f"{name:<24s} {rec['dim']:>5d} {rec['auroc']:.3f}+-{rec['auroc_se']:.3f}(se) "
              f"{rec['f1']:.3f}+-{rec['f1_se']:.3f}(se) "
              f"{rec['fair_auroc']:>6.3f} {rec['fair_f1']:>6.3f}", flush=True)

    # Rank-average of the two task-6 metrics -- the aggregation the leaderboard uses.
    for k in ("auroc", "f1"):
        order = sorted(results, key=lambda r: -r[k])
        for i, r in enumerate(order):
            r[f"rank_{k}"] = i + 1
    for r in results:
        r["rank_avg"] = (r["rank_auroc"] + r["rank_f1"]) / 2
    print(f"\n{'by rank-average':<24s} {'rkA':>4s} {'rkF':>4s} {'avg':>5s}")
    for r in sorted(results, key=lambda r: r["rank_avg"]):
        print(f"{r['name']:<24s} {r['rank_auroc']:>4d} {r['rank_f1']:>4d} {r['rank_avg']:>5.1f}")
    out = a.out or str(W / f"finalists_{a.feat or a.proxy}.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
