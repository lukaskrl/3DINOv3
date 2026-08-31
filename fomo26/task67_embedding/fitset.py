"""Does the conditioner care what the whitening fit set is made of?

Conditioning is the dominant lever on this task (5x anything in feature
construction), and the shipped transform was estimated on 908 FOMO300K volumes that
are **85 % T1w** -- 776 T1w against 9 FLAIR -- while the hidden evaluation set is a
single scan of *undisclosed* modality. If a PCA basis fitted on T1w statistics does
not transfer to another sequence, that is a silent failure sitting underneath the
one thing we know decides the score.

This measures it directly: refit the same conditioner on differently-composed
subsets of the SAME 908 volumes and re-probe. `t1w_80` vs `nonT1w_80` is the
controlled pair -- same fit-set size, different sequence mix -- so a gap there is
about composition and not about how many samples the PCA saw.
"""
from __future__ import annotations

import argparse
import csv
import random

import numpy as np

from fomo26.task67_embedding import condition as C
from fomo26.task67_embedding.finalists import A_FLAT, A_MID, A_SHARP, cohort
from fomo26.task67_embedding.probe import run_probe
from fomo26.task67_embedding.spec import TAPS
from fomo26.task67_embedding.sweep import BINS, W, load_superset, variant_matrix

CANDIDATES = [("p3 triple (shipped)", 3, True, 19, [A_SHARP, A_MID, A_FLAT]),
              ("p1 whiten256 a0.5 d4", 1, False, 11, [A_MID])]


def modality_of(path):
    stem = path.rsplit("/", 1)[-1].removesuffix(".nii.gz")
    return stem.rsplit("_", 1)[-1]


def fit_subsets(seed=0):
    rows = list(csv.DictReader((W / "whiten.csv").open()))
    mod = {r["ptid"]: modality_of(r["nifti_path"]) for r in rows}
    have = {p.stem for p in (W / "feat" / "whiten").glob("*.npy")}
    t1 = sorted(p for p in have if mod.get(p) == "T1w")
    non = sorted(p for p in have if mod.get(p) not in ("T1w", None))
    rng = random.Random(seed)
    t1s = list(t1); rng.shuffle(t1s)
    # modality-balanced: cap any one sequence at the size of the largest non-T1w class
    by_mod = {}
    for p in sorted(have):
        by_mod.setdefault(mod.get(p, "?"), []).append(p)
    cap = max(len(v) for k, v in by_mod.items() if k != "T1w")
    bal = []
    for k in sorted(by_mod):
        v = list(by_mod[k]); rng.shuffle(v)
        bal += v[:cap]
    return {"all (shipped)": sorted(have), "t1w_all": t1, "nonT1w_all": non,
            "t1w_80": sorted(t1s[:len(non)]), "balanced": sorted(bal)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", default="brainlat")
    ap.add_argument("--n-seeds", type=int, default=15)
    ap.add_argument("--n-train", type=int, default=80)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    seeds = list(range(42, 42 + a.n_seeds))

    sup, cohorts, labels, groups, feature1, n_tr, n_va, n_te = cohort(a.proxy)
    per_class = n_tr + n_va + n_te
    n_tr, n_va = a.n_train, a.n_val
    n_te = max(4, per_class - n_tr - n_va)
    sup_w = load_superset("whiten")
    subsets = fit_subsets()
    print(f"{a.proxy}: split {n_tr}/{n_va}/{n_te} seeds={len(seeds)}")
    for k, v in subsets.items():
        print(f"  fit '{k}': n={len(v)}")

    print(f"\n{'candidate':<22s} {'fit set':<14s} {'n':>4s} {'AUROC':>18s} {'F1':>18s}",
          flush=True)
    for name, pool_out, use_cls, tap, arms in CANDIDATES:
        ti = list(TAPS).index(tap)
        ids, X = variant_matrix(sup, ti, pool_out, use_cls, True)
        for key, keep in subsets.items():
            sub = {p: sup_w[p] for p in keep if p in sup_w}
            _, Xw = variant_matrix(sub, ti, pool_out, use_cls, True)
            basis = C.pca(Xw)
            cond = (C.fit(Xw, basis=basis, unit_norm=True, **arms[0]) if len(arms) == 1
                    else C.fit_stack(Xw, arms, basis=basis))
            emb = dict(zip(ids, C.apply(cond, X)))
            r = [run_probe(emb, labels, groups, feature1, len(cohorts), n_train=n_tr,
                           n_val=n_va, n_test=n_te, seed=s, device=a.device,
                           bins=BINS.get(a.proxy)) for s in seeds]
            g = lambda k: np.array([x[k] for x in r], float)
            se = lambda v: v.std() / np.sqrt(len(v))
            au, f1 = g("ovr_auroc"), g("ovr_f1")
            print(f"{name:<22s} {key:<14s} {len(sub):>4d} "
                  f"{au.mean():.3f}+-{se(au):.3f}(se) {f1.mean():.3f}+-{se(f1):.3f}(se)",
                  flush=True)


if __name__ == "__main__":
    main()
