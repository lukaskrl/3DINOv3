"""T1w-weighted basis vs sequence-stratified basis, on T1w AND non-T1w cohorts.

A validation slot cannot answer this. The val set is one undisclosed public dataset
and is very probably T1w, so submitting a sequence-stratified basis there can only
measure what the insurance COSTS, never what it buys. The thing it buys is only
visible on a cohort read from another sequence -- which is what `fcd_flair` (170
FLAIR) and `nigerian_t2` (110 T2w) are for, and why they were built.

The deep arms only: morphometry is not cached for the cross-sequence cohorts and is
irrelevant to the question, which is about the whitening basis.
"""
from __future__ import annotations

import argparse

import numpy as np

from fomo26.task67_embedding import condition as C
from fomo26.task67_embedding.bundle import PRESETS
from fomo26.task67_embedding.finalists import cohort
from fomo26.task67_embedding.probe import run_probe
from fomo26.task67_embedding.spec import TAPS
from fomo26.task67_embedding.sweep import BINS, load_superset, variant_matrix

PROXIES = [("brainlat", "T1w"), ("oasis2bin", "T1w"),
           ("fcd_flair", "FLAIR"), ("nigerian_t2", "T2w")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-seeds", type=int, default=15)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    seeds = list(range(42, 42 + a.n_seeds))
    arms = PRESETS["triple"]

    fits = {}
    for key in ("whiten", "whiten_mod"):
        sup_w = load_superset(key)
        ti = list(TAPS).index(19)
        _, Xw = variant_matrix(sup_w, ti, 3, True, True)
        fits[key] = (C.fit_stack(Xw, arms), len(sup_w))
    print("fit sets: " + "  ".join(f"{k}={n}" for k, (_, n) in fits.items()))
    print(f"\n{'proxy':<14s} {'seq':<6s} {'basis':<11s} {'n':>4s} {'AUROC':>18s} {'F1':>18s}",
          flush=True)

    for proxy, seq in PROXIES:
        try:
            sup, cohorts, labels, groups, feature1, n_tr, n_va, n_te = cohort(proxy)
        except Exception as exc:
            print(f"{proxy:<14s} SKIP {type(exc).__name__}: {exc}")
            continue
        per = n_tr + n_va + n_te
        # the official 80/20 where the cohort allows it, scaled down where it does not
        n_tr, n_va = (80, 20) if per >= 110 else (n_tr, n_va)
        n_te = max(4, per - n_tr - n_va)
        ti = list(TAPS).index(19)
        ids, X = variant_matrix(sup, ti, 3, True, True)
        for key, (cond, _) in fits.items():
            emb = dict(zip(ids, np.asarray(C.apply(cond, X), np.float32)))
            r = [run_probe(emb, labels, groups, feature1, len(cohorts), n_train=n_tr,
                           n_val=n_va, n_test=n_te, seed=s, device=a.device,
                           bins=BINS.get(proxy)) for s in seeds]
            g = lambda k: np.array([x[k] for x in r], float)
            se = lambda v: v.std() / np.sqrt(len(v))
            au, f1 = g("ovr_auroc"), g("ovr_f1")
            print(f"{proxy:<14s} {seq:<6s} {key:<11s} {len(ids):>4d} "
                  f"{au.mean():.3f}+-{se(au):.3f}(se) {f1.mean():.3f}+-{se(f1):.3f}(se)",
                  flush=True)


if __name__ == "__main__":
    main()
