#!/usr/bin/env python
"""Give the morphometric anchor the same augmentation the network gets.

Why this module exists. The finetuning runs are trained with random blur, bias
field, gamma and noise -- which is the *same corruption family* as the
`clinical` and `thick5` shift presets they are then scored under. The anchor was
fitted on clean features only. So a straight comparison of the shift columns
credits the backbone for something augmentation supplied, and would have let
"the network is more robust" stand when the honest statement is "the network was
trained for this and the anchor was not".

The fix is to train the anchor on augmented feature rows drawn from the same
`finetune.AUG` distribution, and only then compare. Augmentation is a property
of the training recipe, not of the architecture, and either candidate is
entitled to it.

Cost is 2.3 s per volume per draw, so K draws over 84 subjects is ~3K minutes.

    ./env/bin/python -m fomo26.task5.aug_anchor --draws 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fomo26.common.metrics import auroc_ci
from fomo26.task5.fit import CACHE, FEATS, load_cache


def augmented_matrix(draws=3, seed=0, force=False):
    """-> (Xa, ya, ga) stacked over `draws` random augmentations of every subject."""
    from fomo26.task5.finetune import AUG, augment
    from fomo26.task5.morphometry import features
    out = FEATS / f"morph_aug{draws}.npz"
    if out.exists() and not force:
        d = np.load(out, allow_pickle=True)
        return d["X"], d["y"], d["g"], list(d["names"])
    subs, vols, brains, y, g = load_cache(CACHE)
    rows, ys, gs = [], [], []
    for k in range(draws):
        for i, (v, b) in enumerate(zip(vols, brains)):
            rng = np.random.default_rng((seed, k, i))
            va, (ba,) = augment(v, (b,), rng, AUG)
            rows.append(features(va, ba))
            ys.append(y[i])
            gs.append(g[i])
        print(f"  draw {k + 1}/{draws} done", flush=True)
    names = sorted(rows[0])
    X = np.nan_to_num(np.array([[r.get(n, 0.0) for n in names] for r in rows], float))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=np.array(ys), g=np.array(gs), names=np.array(names))
    return X, np.array(ys), np.array(gs), names


def select(X, names, want):
    """Subset a cached feature matrix to the shipped feature list.

    The `morph_shift_*` caches were written when `morphometry` still emitted the
    absolute grey-white gradient pair, so they carry 91 columns where the shipped
    anchor has 77. Selecting by NAME rather than recomputing keeps the six preset
    caches usable and, more importantly, guarantees that every candidate is
    compared on the identical feature set instead of on whatever a stale cache
    happened to contain.
    """
    idx = {str(n): i for i, n in enumerate(names)}
    missing = [w for w in want if w not in idx]
    if missing:
        raise KeyError(f"cached features lack {len(missing)} shipped column(s): "
                       f"{missing[:5]} -- recompute with --force")
    return X[:, [idx[w] for w in want]]


def aug_oof(Xc, Xa, ya, ga, Xtest, y, g, C=0.3, n_splits=6, method="proba"):
    """Fit on clean + augmented TRAIN rows, predict the held-out fold of `Xtest`.

    The augmented rows are filtered by group, not by row index, so a subject's
    augmented copies never land on the opposite side of its own split.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(n_splits, len(np.unique(g)))).split(Xc, y, g):
        gtr = set(g[tr])
        m = np.array([x in gtr for x in ga])
        Xf = np.vstack([Xc[tr], Xa[m]])
        yf = np.concatenate([y[tr], ya[m]])
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=C, max_iter=5000,
                                               class_weight="balanced"))
        clf.fit(Xf, yf)
        # `method="decision"` returns log-odds instead of probabilities. Both give
        # the same ORDER, but a probability saturates: with 30240 features the
        # logistic routinely emits 1 - 1e-16, which float64 rounds to exactly 1.0,
        # and every such case then ties. AUROC is rank-only, so ties cost score.
        # Log-odds are unbounded and keep distinct inputs distinct.
        oof[te] = (clf.decision_function(Xtest[te]) if method == "decision"
                   else clf.predict_proba(Xtest[te])[:, 1])
    return oof


def null_labels_with_copies(y, g, draws, n, seed=0):
    """Within-group label permutations, applied identically to the augmented copies.

    The augmented rows are `np.tile` of the subject rows, so a permutation that
    relabels a subject must relabel all of its copies the same way. Permuting
    them independently would train the null model on self-contradictory rows,
    depress the null, and make the real score look more significant than it is.
    """
    from fomo26.task5.audit import _null_labels
    return [(ys, np.tile(ys, draws)) for ys in _null_labels(y, g, n, seed)]


def main():
    from fomo26.task5.shift import PRESETS
    from fomo26.task5.shift_eval import cross_condition_oof, shifted_features
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--presets", nargs="*", default=["clinical", "thick5", "vendor"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--null", type=int, default=0)
    args = ap.parse_args()

    subs, vols, brains, y, g = load_cache(CACHE)
    del vols, brains
    Xc_all, names, Ac, anames = shifted_features("clean")
    Xa, ya, ga, want = augmented_matrix(args.draws, force=args.force)
    want = [str(w) for w in want]
    Xc = select(Xc_all, names, want)
    print(f"\n{len(y)} subjects, {Xa.shape[0]} augmented rows ({args.draws} draws), "
          f"{len(want)} shipped features (cache holds {len(names)})\n")

    print(f"{'condition':12} {'plain':>7} {'aug-trained':>12}   {'delta':>6}")
    base = auroc_ci(y, cross_condition_oof(Xc, Ac, Xc, Ac, y, g, C=args.C,
                                           residualize=False))[0]
    aug = auroc_ci(y, aug_oof(Xc, Xa, ya, ga, Xc, y, g, C=args.C))[0]
    print(f"{'clean':12} {base:7.3f} {aug:12.3f}   {aug - base:+6.3f}")
    worst = [(base, aug)]
    for pre in args.presets:
        Xs_all, snames, As, _ = shifted_features(pre)
        Xs = select(Xs_all, snames, want)
        b = auroc_ci(y, cross_condition_oof(Xc, Ac, Xs, As, y, g, C=args.C,
                                            residualize=False))[0]
        a = auroc_ci(y, aug_oof(Xc, Xa, ya, ga, Xs, y, g, C=args.C))[0]
        worst.append((b, a))
        print(f"{pre:12} {b:7.3f} {a:12.3f}   {a - b:+6.3f}")
    wb, wa = min(x[0] for x in worst), min(x[1] for x in worst)
    print(f"{'WORST':12} {wb:7.3f} {wa:12.3f}   {wa - wb:+6.3f}")

    # Is the augmented model still reading anatomy, or did augmentation just
    # trade one shortcut for another? Same score-level residualization and the
    # same within-group permuted null the plain anchor was held to.
    from sklearn.metrics import roc_auc_score
    from fomo26.task5.audit import _null_labels
    from fomo26.task5.finetune import residualize_score
    sa = aug_oof(Xc, Xa, ya, ga, Xc, y, g, C=args.C)
    ra = auroc_ci(y, residualize_score(sa, Ac, y, g))
    print(f"\nclean, residualized: {ra[0]:.3f} [{ra[1]:.3f}, {ra[2]:.3f}]")
    if args.null:
        obs = roc_auc_score(y, sa)
        null = np.array([
            roc_auc_score(ys, aug_oof(Xc, Xa, yaug, ga, Xc, ys, g, C=args.C))
            for ys, yaug in null_labels_with_copies(y, g, args.draws, args.null)])
        print(f"permuted null ({args.null}): mean {null.mean():.3f}, "
              f"p95 {np.percentile(null, 95):.3f}, max {null.max():.3f}")
        print(f"empirical p = {(null >= obs).mean():.3f}")


if __name__ == "__main__":
    main()
