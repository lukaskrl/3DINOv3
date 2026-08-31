"""Score a candidate the way the challenge will: train clean, test shifted.

Protocol, and the reason for each half:

* fit on the **clean** features of the training folds -- that is all we will ever
  have, since the finetuning set is the only labelled data the rules allow;
* predict on the **degraded** features of the held-out fold -- that is what
  arrives at test time.

Reporting clean cross-validation alone answers a question nobody is scoring. A
candidate that reads 0.79 clean and 0.55 under `clinical` is worse than one that
reads 0.74 clean and 0.70 under `clinical`, and only this protocol can tell them
apart.

    ./env/bin/python -m fomo26.task5.shift_eval --features morph
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fomo26.common.metrics import auroc_ci
from fomo26.task5.fit import CACHE, FEATS, load_cache
from fomo26.task5.shift import PRESETS, apply_preset, restandardize


def shifted_features(preset, cache=CACHE, force=False, seed=0):
    """-> (X, names, A, acq_names) after applying `preset`.

    The acquisition covariates are recomputed on the *degraded* volume, because
    that is what the container would see. Residualizing a shifted case against
    covariates measured on its clean self would be a leak, and would flatter the
    model exactly where it needs to be tested.
    """
    out = FEATS / f"morph_shift_{preset}.npz"
    if out.exists() and not force:
        d = np.load(out, allow_pickle=True)
        return d["X"], list(d["names"]), d["A"], list(d["anames"])
    from fomo26.task5.morphometry import features
    from fomo26.task5.audit import ACQUISITION, geometry_features
    subs, vols, masks, y, g = load_cache(cache)
    rng = np.random.default_rng(seed)
    rows, arows = [], []
    for v, m in zip(vols, masks):
        vol = v.astype(np.float32)
        if preset != "clean":
            vol = apply_preset(vol, m, preset, rng=rng)
            # Re-standardize exactly as the container would; otherwise the
            # comparison measures the normalization rather than the shift.
            vol = restandardize(vol, m)
        rows.append(features(vol, m))
        arows.append(geometry_features(vol, (1.0,) * 3, mask=m))
        print(".", end="", flush=True)
    print()
    names = sorted(rows[0])
    anames = [n for n in sorted(arows[0]) if n in ACQUISITION]
    X = np.nan_to_num(np.array([[r.get(n, 0.0) for n in names] for r in rows], float))
    A = np.nan_to_num(np.array([[r[n] for n in anames] for r in arows], float))
    keep = A.std(0) > 1e-12
    A, anames = A[:, keep], [n for n, k in zip(anames, keep) if k]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, names=np.array(names), A=A, anames=np.array(anames))
    return X, names, A, anames


def cross_condition_oof(X_train, A_train, X_test, A_test, y, g, C=0.1, n_splits=6,
                        residualize=True):
    """Fit clean on the train folds, score the shifted held-out fold.

    The full shipped model, residualization included, so the number answers
    "what would the container score" rather than "what would some classifier
    score".
    """
    from sklearn.model_selection import GroupKFold
    from fomo26.task5.residualize import AcquisitionResidualModel
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(n_splits, len(np.unique(g)))).split(X_train, y, g):
        if residualize:
            m = AcquisitionResidualModel([], None, C=C).fit(X_train[tr], A_train[tr], y[tr])
            oof[te] = m.predict_proba(X_test[te], A_test[te])[:, 1]
        else:
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(C=C, max_iter=5000,
                                                 class_weight="balanced"))
            m.fit(X_train[tr], y[tr])
            oof[te] = m.predict_proba(X_test[te])[:, 1]
    return oof


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="morph", choices=["morph"])
    ap.add_argument("--presets", nargs="*", default=None)
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-residualize", dest="residualize", action="store_false",
                    default=True)
    args = ap.parse_args()

    subs, vols, masks, y, g = load_cache(CACHE)
    del vols, masks
    Xc, names, Ac, anames = shifted_features("clean", force=args.force)
    presets = args.presets or [p for p in PRESETS if p != "clean"]

    print(f"\n{len(y)} subjects, {int(y.sum())} positive, {len(np.unique(g))} groups, "
          f"{len(anames)} acquisition covariates, "
          f"residualize={args.residualize}\n")
    base = auroc_ci(y, cross_condition_oof(Xc, Ac, Xc, Ac, y, g, C=args.C,
                                          residualize=args.residualize))
    print(f"{'condition':12} {'AUROC':>7}  {'95% CI':>16}   {'drop':>6}")
    print(f"{'clean':12} {base[0]:7.3f}  [{base[1]:.3f}, {base[2]:.3f}]   {0.0:6.3f}")
    for pre in presets:
        Xs, _, As, _ = shifted_features(pre, force=args.force)
        au, lo, hi = auroc_ci(y, cross_condition_oof(Xc, Ac, Xs, As, y, g, C=args.C,
                                                     residualize=args.residualize))
        print(f"{pre:12} {au:7.3f}  [{lo:.3f}, {hi:.3f}]   {au - base[0]:+6.3f}")


if __name__ == "__main__":
    main()
