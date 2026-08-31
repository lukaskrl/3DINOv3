"""Pick WHICH candidate component is the meningioma.

Measured on the 5-fold out-of-fold maps, the segmentation network is not the
binding constraint any more:

    top-1 by summed probability   mean Dice 0.146
    ORACLE (best component)       mean Dice 0.239
    a component overlaps GT       15 / 23 cases

The detector already puts mass on the tumour in two thirds of cases; in seven of
those it fires on the tumour AND fires harder somewhere else, so ranking by
summed probability picks the wrong blob (the correct component ranks 3rd, 5th,
5th, 5th, 5th, 10th, 15th). The entire 0.146 -> 0.239 gap is a ranking problem.

That is a far better data regime than the segmentation itself: ~350 labelled
candidate components across 23 cases rather than 23 volumes. And it is where the
extra-axial prior belongs. As a decoder input channel it has to compete with the
ViT's own features; as a ranking feature it directly answers the question that
separates a meningioma from the white-matter hyperintensity it is being confused
with -- how deep is this thing.

Everything here is computed in MODEL space (1 mm isotropic), where the distance
transforms and shape descriptors are not distorted by the 5-7.5 mm slice
spacing. Only the winning component is mapped back to the native grid, and the
probability map -- not the binary mask -- makes that trip, so the boundary keeps
sub-voxel precision.

All features are computable from the images alone. Nothing here sees the label at
inference.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

FEATURES = (
    "log_volume", "sum_prob", "mean_prob", "max_prob", "rank_sum_prob",
    "depth_median", "depth_min", "frac_extra_axial",
    "sphericity", "elongation",
    "flair_contrast", "dwi_contrast", "susc_contrast",
    "rel_dist_to_centre",
)


def _shape_features(comp, spacing):
    """Sphericity and elongation of one component.

    Meningiomas are compact, round, dural-based masses. White-matter
    hyperintensity is diffuse and elongated along the periventricular margin, and
    a confluent WMH field is the single most likely thing to out-score a small
    meningioma on summed probability.
    """
    vox = float(np.prod(spacing))
    volume = float(comp.sum()) * vox
    surf = comp & ~ndimage.binary_erosion(comp, ndimage.generate_binary_structure(3, 1))
    area = float(surf.sum()) * (vox ** (2.0 / 3.0))
    sphericity = (np.pi ** (1 / 3)) * ((6 * volume) ** (2 / 3)) / area if area > 0 else 0.0

    idx = np.argwhere(comp).astype(np.float64) * np.asarray(spacing, dtype=np.float64)
    elongation = 1.0
    if idx.shape[0] >= 4:
        cov = np.cov((idx - idx.mean(0)).T)
        ev = np.linalg.eigvalsh(cov)
        ev = np.clip(ev, 1e-6, None)
        elongation = float(np.sqrt(ev[-1] / ev[0]))
    return volume, float(sphericity), elongation


def _contrast(image, comp, shell):
    """Mean intensity inside the component minus mean in a surrounding shell."""
    if not comp.any() or not shell.any():
        return 0.0
    return float(image[comp].mean() - image[shell].mean())


def component_features(prob, comp, images, depth, spacing, rank, modality_index):
    """-> feature dict for one candidate component. Label-free."""
    volume, sphericity, elongation = _shape_features(comp, spacing)
    shell = ndimage.binary_dilation(comp, iterations=5) & ~ndimage.binary_dilation(comp, iterations=1)

    d = depth[comp]
    centre = np.array(depth.shape, dtype=np.float64) / 2.0
    com = np.array(ndimage.center_of_mass(comp), dtype=np.float64)
    rel = float(np.linalg.norm((com - centre) / centre))

    f = {
        "log_volume": float(np.log10(max(volume, 1.0))),
        "sum_prob": float(prob[comp].sum()) / 1e3,
        "mean_prob": float(prob[comp].mean()),
        "max_prob": float(prob[comp].max()),
        "rank_sum_prob": float(rank),
        "depth_median": float(np.median(d)),
        "depth_min": float(d.min()),
        "frac_extra_axial": float((d <= 0).mean()),
        "sphericity": sphericity,
        "elongation": elongation,
        "rel_dist_to_centre": rel,
    }
    for name, key in (("flair", "flair_contrast"), ("dwi", "dwi_contrast"),
                      ("swi_or_t2s", "susc_contrast")):
        i = modality_index.get(name)
        f[key] = _contrast(images[i], comp, shell) if i is not None else 0.0
    return f


def extract_candidates(prob, images, depth, spacing, modality_index,
                       threshold=0.05, max_components=30, min_voxels=8):
    """-> (list of component masks, feature matrix (N, len(FEATURES))).

    Components are enumerated in descending summed probability and truncated at
    `max_components`; the truncation is reported by the caller rather than left
    silent, because a correct component that falls outside the cut is
    unrecoverable downstream.
    """
    mask = prob > threshold
    lab, n = ndimage.label(mask)
    if n == 0:
        return [], np.zeros((0, len(FEATURES)), dtype=np.float32)

    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    scores = ndimage.sum(prob, lab, index=np.arange(1, n + 1))
    keep = np.where(sizes >= min_voxels)[0]
    keep = keep[np.argsort(scores[keep])[::-1]][:max_components]

    comps, rows = [], []
    for rank, i in enumerate(keep):
        comp = lab == (i + 1)
        comps.append(comp)
        f = component_features(prob, comp, images, depth, spacing, rank, modality_index)
        rows.append([f[k] for k in FEATURES])
    return comps, np.asarray(rows, dtype=np.float32)


class ComponentRanker:
    """Logistic regression over `FEATURES`, ranking candidates by P(is the tumour).

    Logistic rather than a tree ensemble on purpose: there are ~15 positive
    components in the whole training set (one per detected case), so a model with
    fourteen coefficients is already at the edge of what the data supports, and
    the learned signs stay readable -- a ranker whose `depth_median` coefficient
    came out positive would be telling us the extra-axial premise is wrong, and
    that is worth being able to see.
    """

    def __init__(self, C=1.0, seed=0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000,
                                      random_state=seed)

    def fit(self, X, y):
        self.clf.fit(self.scaler.fit_transform(X), y)
        return self

    def score(self, X):
        if len(X) == 0:
            return np.zeros(0, dtype=np.float32)
        return self.clf.predict_proba(self.scaler.transform(X))[:, 1]

    def coefficients(self):
        return dict(zip(FEATURES, self.clf.coef_[0].round(3).tolist()))

    def state(self):
        return {"mean": self.scaler.mean_.tolist(), "scale": self.scaler.scale_.tolist(),
                "coef": self.clf.coef_[0].tolist(), "intercept": float(self.clf.intercept_[0]),
                "features": list(FEATURES)}

    @staticmethod
    def score_from_state(state, X):
        """Apply a saved ranker without sklearn -- keeps the container light."""
        X = np.asarray(X, dtype=np.float64)
        if len(X) == 0:
            return np.zeros(0)
        z = (X - np.asarray(state["mean"])) / np.asarray(state["scale"])
        return 1.0 / (1.0 + np.exp(-(z @ np.asarray(state["coef"]) + state["intercept"])))
