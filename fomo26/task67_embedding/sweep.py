"""Rank candidate embeddings on the local proxies with the organizers' own probe.

Every candidate is derived offline from one stored superset tensor, so the whole
grid (tap x pooling x +/-CLS x flip-TTA x conditioning x output dim) costs no GPU
forwards beyond the single extraction pass.

Reported per variant: OvR AUROC, OvR F1 (task 6) and the two fairness scores
(task 7), each as mean +/- sd over `--seeds` resplits. The official run uses seed 42
only; the spread across seeds is what says whether a difference between variants is
real at n=240 training samples.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from fomo26.task67_embedding import condition as C
from fomo26.task67_embedding.extract import derive
from fomo26.task67_embedding.probe import run_probe
from fomo26.task67_embedding.spec import TAPS

W = Path("/home/lukas/projects/3Ddinov3/work_dir/fomo26_task67")

# Fixed age bins per proxy (the organizers pick their own; these only group the
# local fairness report). Chosen to give four non-empty bins on each cohort.
BINS = {
    "brainlat": ((55, 0), (68, 1), (78, 2), (1000, 3)),
    "oasis2": ((70, 0), (78, 1), (85, 2), (1000, 3)),
    "oasis2bin": ((70, 0), (78, 1), (85, 2), (1000, 3)),
    "adhd200": ((12, 0), (16, 1), (20, 2), (1000, 3)),
    # Psychiatric cohorts. Without an entry here `_bin` returns None for every
    # subject, the age variable is dropped from `compute_fairness_score`, and the
    # fairness columns silently collapse to sex only -- visible as `dF1age = nan`.
    # Quartile-ish cuts over each cohort's own age range, matching the 4 bins the
    # dementia proxies use so disparities stay comparable across proxies.
    "cnp": ((28, 0), (35, 1), (42, 2), (1000, 3)),          # range 21-50
    "cnp3": ((28, 0), (35, 1), (42, 2), (1000, 3)),
    "psych_ill": ((30, 0), (40, 1), (52, 2), (1000, 3)),    # range 18-68
    "mdd": ((30, 0), (40, 1), (52, 2), (1000, 3)),          # range 20-66
    "neuro_mix": ((25, 0), (45, 1), (65, 2), (1000, 3)),    # range 6-89
}


def load_superset(name, ptids=None):
    d = W / "feat" / name
    out = {}
    for p in sorted(d.glob("*.npy")):
        if ptids is None or p.stem in ptids:
            out[p.stem] = np.load(p)
    return out


def read_csv(name):
    return list(csv.DictReader((W / f"{name}.csv").open()))


def variant_matrix(sup, tap_index, pool_out, use_cls, tta):
    ids = sorted(sup)
    X = np.stack([derive(sup[i], tap_index, pool_out, use_cls, True, tta) for i in ids])
    return ids, X


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", default="brainlat")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--taps", type=int, nargs="+", default=[19])
    ap.add_argument("--pools", type=int, nargs="+", default=[3])
    ap.add_argument("--cls", type=int, nargs="+", default=[1])
    ap.add_argument("--tta", type=int, nargs="+", default=[1])
    ap.add_argument("--cond", nargs="+", default=["raw", "std", "whiten"])
    ap.add_argument("--dims", type=int, nargs="+", default=[512])
    ap.add_argument("--unit-norm", type=int, nargs="+", default=[1])
    ap.add_argument("--alpha", type=float, nargs="+", default=[1.0])
    ap.add_argument("--drop-first", type=int, nargs="+", default=[0])
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--n-test", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = read_csv(args.proxy)
    meta = {r["ptid"]: r for r in rows}
    sup = load_superset(args.proxy, set(meta))
    sup_w = load_superset("whiten")
    print(f"proxy={args.proxy} n={len(sup)}/{len(rows)} whiten_fit={len(sup_w)}", flush=True)

    cohorts = sorted({r["selected_cohort"] for r in rows if r["ptid"] in sup})
    cls_to_idx = {c: i for i, c in enumerate(cohorts)}
    labels = {p: cls_to_idx[meta[p]["selected_cohort"]] for p in sup}
    groups = {p: meta[p]["sex"].strip().lower() or None for p in sup}
    feature1 = {p: meta[p]["age"] for p in sup}
    per_class = min(sum(1 for p in sup if labels[p] == i) for i in range(len(cohorts)))
    # Scale the official 80/20/100 per-class split down to the smallest class here,
    # keeping the organizers' 40/10/50 proportions exactly.
    n_tr = args.n_train or max(4, int(round(per_class * 0.40)))
    n_va = args.n_val or max(2, int(round(per_class * 0.10)))
    n_te = args.n_test or max(4, per_class - n_tr - n_va)
    print(f"classes={cohorts} smallest={per_class} split per class "
          f"train/val/test = {n_tr}/{n_va}/{n_te}", flush=True)

    results = []
    grid = list(itertools.product(args.taps, args.pools, args.cls, args.tta,
                                  args.cond, args.dims, args.unit_norm,
                                  args.alpha, args.drop_first))
    # Group by FEATURE construction: the derived matrices and the PCA basis depend
    # only on (tap, pool, cls, tta), never on how the result is scaled or truncated.
    # Recomputing a 908 x 30240 SVD per cell was most of the runtime.
    cache, seen = {}, set()
    for tap, pool_out, use_cls, tta, mode, dim, un, alpha, drop in grid:
        key = (tap, pool_out, use_cls, tta, mode, un,
               dim if mode == "whiten" else None,
               alpha if mode == "whiten" else None,
               drop if mode == "whiten" else None)
        if key in seen:
            continue                    # dim/alpha/drop only exist for the whiten arm
        seen.add(key)

        fkey = (tap, pool_out, use_cls, tta)
        if fkey not in cache:
            ti = list(TAPS).index(tap)
            ids, X = variant_matrix(sup, ti, pool_out, bool(use_cls), bool(tta))
            _, Xw = variant_matrix(sup_w, ti, pool_out, bool(use_cls), bool(tta))
            cache[fkey] = (ids, X, Xw, C.pca(Xw))
            print(f"  [features tap{tap} pool{pool_out} cls{use_cls} tta{tta}: "
                  f"{X.shape[1]} dims, PCA basis cached]", flush=True)
        ids, X, Xw, basis = cache[fkey]

        cond = C.fit(Xw, mode=mode, dim=dim, unit_norm=bool(un),
                     alpha=alpha, drop_first=drop, basis=basis)
        emb = dict(zip(ids, C.apply(cond, X)))

        per_seed = [run_probe(emb, labels, groups, feature1, len(cohorts),
                              n_train=n_tr, n_val=n_va, n_test=n_te, seed=sd,
                              device=args.device, bins=BINS.get(args.proxy))
                    for sd in args.seeds]
        rec = {"tap": tap, "pool": pool_out, "cls": use_cls, "tta": tta,
               "cond": mode, "dim": cond["out_dim"], "unit_norm": un,
               "alpha": alpha if mode == "whiten" else None,
               "drop_first": drop if mode == "whiten" else None,
               "in_dim": cond["in_dim"]}
        for k in ("ovr_auroc", "ovr_f1", "fair_ovr_auroc", "fair_ovr_f1"):
            v = np.array([r[k] for r in per_seed], float)
            rec[k], rec[k + "_sd"] = float(v.mean()), float(v.std())
        rec["best_lr"] = sorted({r["best_lr"] for r in per_seed})
        results.append(rec)
        print(f"  tap{tap} pool{pool_out} cls{use_cls} tta{tta} {mode:6s} "
              f"d={cond['out_dim']:<5d} a={alpha:<4} drop={drop:<3d} "
              f"AUROC {rec['ovr_auroc']:.3f}+-{rec['ovr_auroc_sd']:.3f}  "
              f"F1 {rec['ovr_f1']:.3f}+-{rec['ovr_f1_sd']:.3f}  "
              f"fairA {rec['fair_ovr_auroc']:.3f}  fairF {rec['fair_ovr_f1']:.3f}",
              flush=True)

    results.sort(key=lambda r: -(r["ovr_auroc"] + r["ovr_f1"]))
    out = Path(args.out) if args.out else W / f"sweep_{args.proxy}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n-> {out}")
    print(f"\n{'variant':<46s} {'AUROC':>14s} {'F1':>14s} {'fairA':>7s} {'fairF':>7s}")
    for r in results:
        tag = (f"tap{r['tap']} pool{r['pool']} cls{r['cls']} tta{r['tta']} "
               f"{r['cond']}/{r['dim']}"
               + (f" a{r['alpha']} drop{r['drop_first']}" if r["cond"] == "whiten" else ""))
        print(f"{tag:<46s} {r['ovr_auroc']:.3f}+-{r['ovr_auroc_sd']:.3f} "
              f"{r['ovr_f1']:.3f}+-{r['ovr_f1_sd']:.3f} "
              f"{r['fair_ovr_auroc']:>7.3f} {r['fair_ovr_f1']:>7.3f}")


if __name__ == "__main__":
    main()
