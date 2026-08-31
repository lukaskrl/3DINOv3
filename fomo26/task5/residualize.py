"""Is the signal anatomy, or is it the acquisition wearing anatomy's clothes?

The confound audit answers "can acquisition alone predict the label" (it can, a
little: joint AUROC ~0.63-0.80 depending on subset, against a null whose 95th
percentile is ~0.65). It does not answer the question that decides whether a
model ships: **is what the model reads independent of that channel?**

A morphometric feature can be contaminated without being an acquisition feature.
`gwm_grad_sd` -- the dispersion of the grey-white junction gradient, and the
anchor's strongest single feature -- is a sharpness statistic, and so is
`aniso_ap`. They could be the same number in different clothing.

So: inside each cross-validation fold, regress every candidate feature on the
acquisition features using the **training** rows only, and keep the residual.
Anything the acquisition channel can explain is removed before the classifier
sees it; anything left is orthogonal to it by construction. Fitting the
regression on training rows only keeps the test fold honest.

If the anchor's AUROC survives residualization, it is reading anatomy. If it
collapses toward the null, it was reading the scanner.

    ./env/bin/python -m fomo26.task5.residualize --features morph
"""
from __future__ import annotations

import argparse

import numpy as np

from fomo26.common.metrics import auroc_ci
from fomo26.task5.audit import ACQUISITION, geometry_features
from fomo26.task5.fit import CACHE, load_cache, morph_matrix


def acquisition_matrix(cache=CACHE):
    subs, vols, masks, y, g = load_cache(cache)
    rows = [geometry_features(v.astype(np.float32), (1.0,) * 3, mask=m)
            for v, m in zip(vols, masks)]
    names = [n for n in sorted(rows[0]) if n in ACQUISITION]
    A = np.array([[r[n] for n in names] for r in rows], float)
    keep = A.std(0) > 1e-12                       # drop the constant-by-design ones
    return A[:, keep], [n for n, k in zip(names, keep) if k], y, g


def residual_oof(X, A, y, g, C=0.1, n_splits=6):
    """OOF probabilities after fold-wise residualization of X on A."""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(n_splits, len(np.unique(g)))).split(X, y, g):
        sa = StandardScaler().fit(A[tr])
        Atr, Ate = sa.transform(A[tr]), sa.transform(A[te])
        lr = LinearRegression().fit(Atr, X[tr])
        Rtr = X[tr] - lr.predict(Atr)
        Rte = X[te] - lr.predict(Ate)
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=C, max_iter=5000,
                                               class_weight="balanced"))
        clf.fit(Rtr, y[tr])
        oof[te] = clf.predict_proba(Rte)[:, 1]
    return oof


class AcquisitionResidualModel:
    """The shipped classifier: project out acquisition, then a logistic.

    Residualization is not only a diagnostic here, it is the model. The linear
    map from acquisition covariates to features is fitted once on the training
    set and applies unchanged to a single unseen case, so the same orthogonality
    that made the cross-validated number honest also holds at inference. That is
    the whole defence against a test set whose acquisition differs from ours in
    every respect -- a coefficient that cannot see the scanner cannot be misled
    by a new one.
    """

    def __init__(self, acq_names, feat_names=None, C=0.1):
        self.acq_names = list(acq_names)
        self.feat_names = list(feat_names) if feat_names is not None else None
        self.C = C

    def fit(self, X, A, y):
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.acq_scaler_ = StandardScaler().fit(A)
        self.residualizer_ = LinearRegression().fit(self.acq_scaler_.transform(A), X)
        R = X - self.residualizer_.predict(self.acq_scaler_.transform(A))
        self.clf_ = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=5000, class_weight="balanced"))
        self.clf_.fit(R, y)
        return self

    def predict_proba(self, X, A):
        R = X - self.residualizer_.predict(self.acq_scaler_.transform(A))
        return self.clf_.predict_proba(R)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="morph", choices=["morph", "deep"])
    ap.add_argument("--deep-path", default=None)
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--null", type=int, default=100)
    args = ap.parse_args()

    from sklearn.metrics import roc_auc_score
    from fomo26.task5.audit import _null_labels
    from fomo26.task5.fit import grouped_oof

    A, anames, y, g = acquisition_matrix()
    if args.features == "morph":
        X, names, subs, y2, g2 = morph_matrix()
    else:
        d = np.load(args.deep_path, allow_pickle=True)
        X, y2, g2 = d["X"], d["y"], d["g"]
    assert np.array_equal(y, y2) and np.array_equal(g, g2), "cache/feature mismatch"

    print(f"{X.shape[0]} subjects, {int(y.sum())} positive, {X.shape[1]} features, "
          f"{A.shape[1]} acquisition covariates: {anames}\n")

    raw = auroc_ci(y, grouped_oof(X, y, g, C=args.C))
    res = auroc_ci(y, residual_oof(X, A, y, g, C=args.C))
    acq = auroc_ci(y, grouped_oof(A, y, g, C=1.0))
    print(f"{'as fitted':22} AUROC {raw[0]:.3f}  [{raw[1]:.3f}, {raw[2]:.3f}]")
    print(f"{'acquisition only':22} AUROC {acq[0]:.3f}  [{acq[1]:.3f}, {acq[2]:.3f}]")
    print(f"{'residualized':22} AUROC {res[0]:.3f}  [{res[1]:.3f}, {res[2]:.3f}]"
          f"   change {res[0] - raw[0]:+.3f}")

    if args.null:
        null = np.array([roc_auc_score(ys, residual_oof(X, A, ys, g, C=args.C))
                         for ys in _null_labels(y, g, args.null)])
        print(f"\nresidualized permuted null ({args.null}): mean {null.mean():.3f}, "
              f"p95 {np.percentile(null, 95):.3f}, max {null.max():.3f}")
        print(f"empirical p = {(null >= res[0]).mean():.3f}")


if __name__ == "__main__":
    main()
