"""Learning-free morphometric age estimator.

The anatomy of brain ageing on T1w is atrophy: grey matter shrinks, sulci and
ventricles widen with CSF (dark on T1). That is a *volumetric ratio* story, and
it can be read off a skull-stripped volume with thresholds alone -- no network,
no atlas, no registration.

Measured on the 494 finetuning cases, 12 features and a ridge:

    random 5-fold CV   MAE 6.58   r 0.878
    cohort A -> B      MAE 9.82   r 0.774

The second number is the interesting one. It beats every frozen deep feature
tested (best was 11.67 / 0.739) and has the best correlation of anything we
measured. Hand-crafted volumetric ratios carry no cohort-specific texture, so
they degrade far less under distribution shift. This belongs in the final
ensemble as a shift-resistant member, not merely as a sanity baseline.

Strongest single correlates with age (measured): grey-matter fraction -0.70,
deep-interior CSF (ventricle proxy) +0.62, low-intensity percentile -0.53,
whole-volume CSF fraction +0.50.

**Rules compliance.** Every feature here is an intensity threshold on the
delivered volume. Deriving tissue volumes from SynthSeg or any other pretrained
segmenter would be a methods-track violation -- the rules forbid using "models
trained on additional data to enrich the dataset with extra supervision".
Skull-stripping is explicitly allowed as preprocessing; pseudo-labelling is not.
Keep this threshold-based.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

FEATURES = ("nvox", "csf", "gm", "wm", "vent", "surf", "ex", "ey", "ez",
            "p50", "p10", "skew")

# Tissue thresholds in units of the volume's own 90th intensity percentile, which
# stands in for the white-matter mode. Normalizing by it is what makes the
# fractions comparable across a set whose raw scale varies 432-993.
CSF_T, GM_T = 0.35, 0.75


def morphometry(vol, spacing=1.0, thr=None):
    """Skull-stripped T1w volume (native intensities) -> feature dict.

    `thr` is the background cut. It defaults to `data.background_threshold(vol)`,
    which is exactly 0 whenever background is exactly 0 -- i.e. bit-identical to the
    old hardcoded `vol > 0` on every one of the 494 finetuning cases, and robust to
    an input whose background is not hard zeros. See that function for why the old
    assumption was worth removing.
    """
    if thr is None:
        from fomo26.task3_brainage.data import background_threshold
        thr = background_threshold(vol)
    m = vol > thr
    if not m.any():
        return dict.fromkeys(FEATURES, 0.0)
    v = vol[m]
    scale = max(float(np.percentile(v, 90)), 1e-6)
    vn = v / scale

    inner = ndimage.binary_erosion(m, iterations=12)
    dv = vol[inner] / scale if inner.any() else np.ones(1, dtype=np.float32)

    idx = [np.where(m.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
    ext = [float(i.max() - i.min() + 1) * spacing for i in idx]

    return {
        "nvox": float(m.sum()),
        "csf": float((vn < CSF_T).mean()),
        "gm": float(((vn >= CSF_T) & (vn < GM_T)).mean()),
        "wm": float((vn >= GM_T).mean()),
        "vent": float((dv < CSF_T).mean()),
        "surf": float((m ^ ndimage.binary_erosion(m)).sum()) / float(m.sum()),
        "ex": ext[0], "ey": ext[1], "ez": ext[2],
        "p50": float(np.percentile(vn, 50)),
        "p10": float(np.percentile(vn, 10)),
        "skew": float(((vn - vn.mean()) ** 3).mean() / (vn.std() ** 3 + 1e-9)),
    }


def feature_matrix(dicts):
    return np.array([[d[k] for k in FEATURES] for d in dicts], dtype=np.float64)


class MorphometryAgeModel:
    """Standardize + ridge over `FEATURES`. Serializable to a plain dict."""

    def __init__(self, alphas=None):
        self.alphas = np.logspace(-2, 6, 40) if alphas is None else np.asarray(alphas)
        self.mu = self.sd = self.coef = None
        self.intercept = 0.0

    def fit(self, X, y):
        from sklearn.linear_model import RidgeCV
        X = np.asarray(X, dtype=np.float64)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        m = RidgeCV(alphas=self.alphas).fit((X - self.mu) / self.sd, y)
        self.coef, self.intercept = m.coef_, float(m.intercept_)
        return self

    def predict(self, X):
        Z = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        return Z @ self.coef + self.intercept

    def to_dict(self):
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist(),
                "coef": self.coef.tolist(), "intercept": self.intercept,
                "features": list(FEATURES)}

    @classmethod
    def from_dict(cls, d):
        o = cls()
        o.mu = np.asarray(d["mu"])
        o.sd = np.asarray(d["sd"])
        o.coef = np.asarray(d["coef"])
        o.intercept = float(d["intercept"])
        return o


def _extract_one(path):
    import nibabel as nib
    arr = np.asanyarray(nib.load(str(path)).dataobj, dtype=np.float32)
    while arr.ndim > 3:
        arr = arr[..., 0]
    return morphometry(arr)


def extract_all(paths, workers=12):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_extract_one, [str(p) for p in paths], chunksize=4))


if __name__ == "__main__":
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import pearsonr

    from fomo26.task3_brainage.data import cohort_of, find_cases

    recs = find_cases()
    ages = np.array([r["age"] for r in recs], dtype=float)
    coh = cohort_of(recs)
    print(f"extracting morphometry for {len(recs)} cases ...")
    X = feature_matrix(extract_all([r["path"] for r in recs]))

    mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 6, 40)))
    p = cross_val_predict(mdl, X, ages, cv=KFold(5, shuffle=True, random_state=0))
    print(f"random 5-fold CV : MAE {np.abs(p - ages).mean():.3f}  r {pearsonr(p, ages)[0]:.3f}")

    for a, b, nm in ((0, 1, "A->B"), (1, 0, "B->A")):
        m = MorphometryAgeModel().fit(X[coh == a], ages[coh == a])
        q = m.predict(X[coh == b])
        print(f"cohort {nm}      : MAE {np.abs(q - ages[coh == b]).mean():.3f}  "
              f"r {pearsonr(q, ages[coh == b])[0]:.3f}  pred sd {q.std():.1f} "
              f"vs true {ages[coh == b].std():.1f}")
