"""Why does the morphometry block LOSE task-7 F1 while it WINS task-7 AUROC?

The val round answered a question the proxies never asked. Every local measurement
tracked `fair_ovr_auroc`; `morphab.py` prints it as `fairA` and simply never printed
`fair_ovr_f1`. So the one metric that regressed on the leaderboard (T7_F1 0.932 ->
0.919) was the one metric we were not looking at.

Before proposing any fix, this script establishes whether the proxy REPRODUCES the
sign of both val deltas: +0.041 fair-AUROC and -0.013 fair-F1 for `deep + morph34`
over `deep`. A proxy that cannot reproduce a known effect cannot be used to search
for a cure for it.

Everything is PAIRED on seed: each variant sees the identical train/val/test split,
so the deltas are differences of matched pairs and their standard error is the SE of
the per-seed difference, not the (much larger) SE of either arm on its own.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from fomo26.task67_embedding import condition as C
from fomo26.task67_embedding.bundle import PRESETS
from fomo26.task67_embedding.finalists import cohort
from fomo26.task67_embedding.morph import keep_indices
from fomo26.task67_embedding.morphab import load_morph
from fomo26.task67_embedding.probe import run_probe
from fomo26.task67_embedding.spec import TAPS
from fomo26.task67_embedding.sweep import BINS, load_superset, variant_matrix

KEYS = ("ovr_auroc", "ovr_f1", "fair_ovr_auroc", "fair_ovr_f1",
        "disp_ovr_f1_feature2", "disp_ovr_f1_feature1_bin",
        "disp_ovr_auroc_feature2", "disp_ovr_auroc_feature1_bin")


def weighted(d, z, w):
    """Unit-norm deep block `d` and morph block `z` -> one unit-norm vector.

    `w` is the FRACTION OF SQUARED NORM given to morphometry. The shipped bundle
    uses the k-arm default 1/(k+1) = 0.25, which this reproduces exactly at w=0.25;
    exposing it as a continuous knob is what lets the fairness cost be priced.
    """
    d, z = np.atleast_2d(d), np.atleast_2d(z)
    return np.concatenate([d * np.sqrt(1.0 - w), z * np.sqrt(w)], axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", default="brainlat")
    ap.add_argument("--n-seeds", type=int, default=30)
    ap.add_argument("--n-train", type=int, default=80)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--fit", default="whiten")
    ap.add_argument("--feat", default=None,
                    help="feature dir to read instead of <proxy> (e.g. brainlat_bn); "
                         "--fit must match its normalization")
    ap.add_argument("--stack", default="triple")
    ap.add_argument("--tap", type=int, default=19)
    ap.add_argument("--taps", type=int, nargs="+", default=list(TAPS),
                    help="tap set stored in the superset (ViT-B Open: 2 3 5 8 11)")
    ap.add_argument("--weights", default="0.25",
                    help="comma-separated morph block weights to sweep")
    ap.add_argument("--balance", action="store_true",
                    help="subsample every class to n_train+n_val+n_test before splitting")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = list(range(42, 42 + a.n_seeds))

    sup, cohorts, labels, groups, feature1, n_tr, n_va, n_te = cohort(a.proxy, a.feat)
    per_class = n_tr + n_va + n_te
    n_tr, n_va = a.n_train, a.n_val
    n_te = max(4, per_class - n_tr - n_va)

    mp = load_morph(a.proxy)
    sup = {k: v for k, v in sup.items() if k in mp}
    labels = {k: v for k, v in labels.items() if k in sup}
    sup_w, mw = load_superset(a.fit), load_morph("whiten")
    # The conditioner must not be fitted on the cohort it is scored on. The psychiatric
    # proxies each contribute exactly one subject to whiten.csv (5 of 908), so drop
    # them by dataset prefix rather than rebuilding the basis. whiten ptids are
    # "<dataset with / -> __>|<sub>_<ses>".
    from fomo26.task67_embedding.proxy import PROXIES
    ds_pref = PROXIES[a.proxy][0].replace("/", "__") + "|"
    n_before = len(sup_w)
    sup_w = {k: v for k, v in sup_w.items() if not k.startswith(ds_pref)}
    mw = {k: v for k, v in mw.items() if not k.startswith(ds_pref)}
    if len(sup_w) != n_before:
        print(f"[fit] dropped {n_before - len(sup_w)} fit subject(s) from {a.proxy}'s "
              f"own dataset", flush=True)

    ti = list(a.taps).index(a.tap)
    ids, X = variant_matrix(sup, ti, 3, True, True)
    _, Xw = variant_matrix(sup_w, ti, 3, True, True)
    cond = C.fit_stack(Xw, PRESETS[a.stack])
    ms = C.fit_morph(np.stack([mw[k] for k in sorted(mw)]))
    M = np.stack([mp[i] for i in ids])
    KEEP = keep_indices(M.shape[1], int(ms["dim"]))   # narrowest cache wins
    ms34 = {**ms, "mean": ms["mean"][KEEP], "std": ms["std"][KEEP]}

    deep = C.apply(cond, X)
    z34 = C.apply_morph(ms34, M[:, KEEP])

    variants = {"deep (v1)": deep}
    for w in [float(x) for x in a.weights.split(",")]:
        tag = "deep+morph34 (v2)" if abs(w - 0.25) < 1e-9 else f"deep+morph34 w={w:g}"
        variants[tag] = weighted(deep, z34, w)

    print(f"{a.proxy}: n={len(sup)} classes={cohorts} split {n_tr}/{n_va}/{n_te} "
          f"seeds={len(seeds)} fit={a.fit} feat={a.feat or a.proxy} "
          f"balance={a.balance}", flush=True)
    print(f"\n{'variant':<22s} {'dim':>5s} {'AUROC':>7s} {'F1':>7s} "
          f"{'fairA':>7s} {'fairF':>7s} {'dF1sex':>7s} {'dF1age':>7s}", flush=True)

    # `stratified_split` hands each class ALL of its leftovers as training data, so on
    # BrainLat the probe trains on 80 FTD against 185 AD. The organizers' cohort is
    # balanced by construction (80 + 20 + 100 = 200 per class), and an imbalanced
    # training set biases the argmax boundary toward the majority class -- which
    # manufactures per-group F1 spread that has nothing to do with the embedding.
    # Balancing is therefore required before any F1-fairness number can be read.
    keep_per_class = n_tr + n_va + n_te

    def balanced_ids(seed):
        if not a.balance:
            return ids
        rng = np.random.default_rng(seed)
        out = []
        for c in sorted(set(labels.values())):
            pool = [i for i in ids if labels[i] == c]
            out += list(rng.permutation(pool)[:keep_per_class])
        return out

    res = {}
    for name, Z in variants.items():
        emb_all = dict(zip(ids, np.asarray(Z, np.float32)))
        r = []
        for s in seeds:
            sel = set(balanced_ids(s))
            emb = {k: v for k, v in emb_all.items() if k in sel}
            r.append(run_probe(emb, {k: labels[k] for k in emb}, groups, feature1,
                               len(cohorts), n_train=n_tr, n_val=n_va, n_test=n_te,
                               seed=s, device=a.device, bins=BINS.get(a.proxy)))
        res[name] = {k: np.array([x[k] for x in r], float) for k in KEYS}
        g = res[name]
        print(f"{name:<22s} {np.asarray(Z).shape[1]:>5d} {g['ovr_auroc'].mean():7.3f} "
              f"{g['ovr_f1'].mean():7.3f} {g['fair_ovr_auroc'].mean():7.3f} "
              f"{g['fair_ovr_f1'].mean():7.3f} {g['disp_ovr_f1_feature2'].mean():7.3f} "
              f"{g['disp_ovr_f1_feature1_bin'].mean():7.3f}", flush=True)

    base = res["deep (v1)"]
    print(f"\nPAIRED delta vs deep (mean +- se of the per-seed difference), n={len(seeds)}")
    print(f"{'variant':<22s} {'dAUROC':>14s} {'dF1':>14s} {'dfairA':>14s} {'dfairF':>14s}")
    for name, g in res.items():
        if name == "deep (v1)":
            continue
        cells = []
        for k in ("ovr_auroc", "ovr_f1", "fair_ovr_auroc", "fair_ovr_f1"):
            d = g[k] - base[k]
            cells.append(f"{d.mean():+.3f}+-{d.std(ddof=1)/np.sqrt(len(d)):.3f}")
        print(f"{name:<22s} " + " ".join(f"{c:>14s}" for c in cells))

    if a.out:
        json.dump({k: {m: v.tolist() for m, v in g.items()} for k, g in res.items()},
                  open(a.out, "w"), indent=1)
        print("\n->", a.out)


if __name__ == "__main__":
    main()
