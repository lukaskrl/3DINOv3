"""The fitted regression members, with a NumPy-only inference path.

Split out of `fit.py` deliberately. `predict.py` needs exactly one thing from the
training code -- how to turn a feature vector into an age -- and importing
`fit.py` to get it would drag scikit-learn, the KFold machinery and the dataset
module into the container's import closure. Every module on that closure is a
chance for a `ModuleNotFoundError` inside the image that does not reproduce on
the host (Task 1 lost a build to exactly that, on `termcolor`).

So: `predict` is pure NumPy, and scikit-learn is imported lazily inside `fit`,
where it is genuinely needed.
"""
from __future__ import annotations

import numpy as np

ALPHAS = np.logspace(-2, 7, 50)


class RidgeMember:
    """Standardize -> ridge -> de-shrink.

    The de-shrink scale is calibrated on OUT-OF-FOLD predictions rather than
    in-sample ones: in-sample ridge predictions have inflated spread, so
    calibrating against them would under-correct the shrinkage this exists to fix.
    It is an affine map, so it changes MAE but never Pearson r.
    """

    def __init__(self):
        self.mu = self.sd = self.coef = None
        self.intercept = 0.0
        self.ref_mean = 0.0
        self.ref_scale = 1.0
        self.oof = None

    # ---- inference: NumPy only -------------------------------------------- #
    def predict(self, X):
        raw = ((np.asarray(X, dtype=np.float64) - self.mu) / self.sd) @ self.coef + self.intercept
        return (raw - self.ref_mean) * self.ref_scale + self.ref_mean

    def to_dict(self):
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist(), "coef": self.coef.tolist(),
                "intercept": self.intercept, "ref_mean": self.ref_mean,
                "ref_scale": self.ref_scale}

    @classmethod
    def from_dict(cls, d):
        o = cls()
        o.mu, o.sd = np.asarray(d["mu"]), np.asarray(d["sd"])
        o.coef, o.intercept = np.asarray(d["coef"]), float(d["intercept"])
        o.ref_mean, o.ref_scale = float(d["ref_mean"]), float(d["ref_scale"])
        return o

    # ---- fitting: needs scikit-learn, never reached in the container ------- #
    def _fit_raw(self, X, y):
        from sklearn.linear_model import RidgeCV
        mu, sd = X.mean(0), X.std(0) + 1e-9
        m = RidgeCV(alphas=ALPHAS).fit((X - mu) / sd, y)
        return mu, sd, m.coef_, float(m.intercept_)

    def fit(self, X, y, folds=5, seed=0, groups=None):
        """Fit with an out-of-fold pass for the de-shrink reference.

        `groups` gives a case id per ROW. It matters whenever the design matrix is
        slice-thickness augmented: the same case contributes one row per simulated
        thickness, and those rows are near-duplicates. Splitting on rows would put a
        case's 2 mm copy in train and its 4 mm copy in test, so the OOF spread would
        be inflated and the de-shrink calibrated against a leak. Splitting on unique
        case ids keeps every copy of a case on the same side of the fold.
        """
        from sklearn.model_selection import KFold
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        keys = np.arange(len(y)) if groups is None else np.asarray(groups)
        uniq = np.unique(keys)
        oof = np.zeros(len(y))
        for tr_u, te_u in KFold(folds, shuffle=True, random_state=seed).split(uniq):
            tr = np.isin(keys, uniq[tr_u])
            te = ~tr
            mu, sd, c, b = self._fit_raw(X[tr], y[tr])
            oof[te] = ((X[te] - mu) / sd) @ c + b
        self.mu, self.sd, self.coef, self.intercept = self._fit_raw(X, y)
        self.ref_mean = float(oof.mean())
        self.ref_scale = float(y.std() / max(oof.std(), 1e-6))
        self.oof = oof
        return self
