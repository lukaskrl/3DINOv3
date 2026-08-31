"""Feature conditioning -- the lever this submission is betting on.

The organizers' probe is one linear layer trained by SGD for 20 epochs on ~240
samples: about 80 gradient steps, at learning rates fixed in advance on a 1e-5..0.1
grid. SGD is not invariant to per-dimension scaling, so how the embedding is
*conditioned* decides how far those 80 steps can travel -- independently of how much
information the embedding contains.

The leaderboard shows this is not hypothetical. A dozen submissions score OvR F1 of
exactly 0.167, which is `2/(C(C+1))` at C=3: the macro-F1 of a CONSTANT predictor on
a balanced 3-class test split. Their embeddings were not merely weak, they were
unlearnable by that probe in that many steps.

Three arms, in increasing order of intervention:

  raw      ship the pooled features as they come out of the backbone. What most
           competitors do.
  std      subtract a fixed mean and divide by a fixed per-dimension std. Removes
           the anisotropy that makes one shared learning rate wrong for most
           coordinates.
  whiten   PCA to `dim` with unit variance per component. Makes the covariance
           isotropic, so every retained direction learns at the same rate, and it
           doubles as the dimensionality reduction.

All statistics are fitted on FOMO300K volumes drawn from datasets that appear in no
proxy -- unsupervised, in-track, and disjoint from anything they are evaluated on.
`unit_norm` then puts ||x|| at 1 so the useful learning rates land in the MIDDLE of
the organizers' grid rather than at its edge.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def pca(F):
    """Economy SVD of the centred matrix, shared by every (dim, alpha, drop_first).

    Recomputing this per sweep cell dominated the runtime: the basis depends only on
    the feature construction, never on how it is subsequently scaled or truncated.
    """
    F = np.asarray(F, dtype=np.float64)
    mean = F.mean(0)
    _, s, Vt = np.linalg.svd(F - mean, full_matrices=False)
    return {"mean": mean, "s": s, "Vt": Vt, "n": F.shape[0], "d": F.shape[1]}


def fit(F, mode="whiten", dim=512, unit_norm=True, shrink=0.0, alpha=1.0, drop_first=0,
        basis=None):
    """(N, D) fit matrix -> a conditioner dict. `dim` is capped at N-1 for PCA.

    `alpha` interpolates between plain PCA and full whitening: components are scaled
    by `var ** (-alpha / 2)`, so alpha=0 leaves the variance spectrum untouched and
    alpha=1 makes it exactly isotropic. Full whitening is not obviously right --- it
    gives a component holding 0.1% of the variance the same say as one holding 20%,
    which amplifies noise as readily as signal at 240 training samples.

    `drop_first` discards the leading components before scaling. The top directions
    of a frozen-feature covariance are typically global intensity and acquisition,
    not anatomy; dropping them is the standard trick for embedding spaces and is the
    one conditioning knob that should help task 7 (group disparity) directly.
    """
    if basis is None:
        F = np.asarray(F, dtype=np.float64)
        n, d, mean = F.shape[0], F.shape[1], F.mean(0)
    else:
        n, d, mean = basis["n"], basis["d"], basis["mean"]
    out = {"mode": mode, "unit_norm": bool(unit_norm), "mean": mean.astype(np.float32),
           "in_dim": int(d)}
    if mode == "raw":
        out["out_dim"] = d
        return out
    if mode == "std":
        std = np.asarray(F, dtype=np.float64).std(0)
        out["scale"] = (1.0 / (std + EPS)).astype(np.float32)
        out["out_dim"] = d
        return out
    if mode != "whiten":
        raise ValueError(mode)

    k = int(min(dim + drop_first, n - 1, d))
    if k < dim + drop_first:
        print(f"[condition] PCA dim capped {dim + drop_first} -> {k} (n={n} fit samples)")
    if basis is None:
        basis = pca(F)
    s, Vt = basis["s"], basis["Vt"]
    sel = slice(drop_first, k)
    var = (s[sel] ** 2) / max(1, n - 1)
    if shrink > 0.0:                      # ridge-style floor on tiny eigenvalues
        var = var + shrink * float(var.mean())
    W = (Vt[sel] / (var + EPS)[:, None] ** (alpha / 2.0)).astype(np.float32)   # (k', D)
    out["W"] = W
    out["out_dim"] = int(W.shape[0])
    out["alpha"] = float(alpha)
    out["drop_first"] = int(drop_first)
    out["explained"] = float((s[sel] ** 2).sum() / max(EPS, (s ** 2).sum()))
    return out


def fit_stack(F, arms, basis=None):
    """Fit several conditioners on the same features and concatenate their outputs.

    Measured on BrainLat over 15 reseeds (see the README table): alpha trades the two
    task-6 metrics against each other -- alpha=1.0 gives the best AUROC (0.788) and
    the worst F1 (0.291), alpha=0.0 the reverse (0.758 / 0.371). Concatenating three
    arms scores 0.776 / 0.393: it gives up ~1 standard error of AUROC and gains five
    of F1, which is the better trade when both metrics are ranked and averaged.

    Each block is unit-normed independently and the concatenation is divided by
    sqrt(n_arms), so the whole vector is unit-norm again. That matters because the
    organizers' probe sweeps a FIXED learning-rate grid: letting the block count
    change ||x|| would silently move which of their 13 learning rates is usable.
    """
    if basis is None:
        basis = pca(F)
    conds = [fit(F, basis=basis, unit_norm=True, **a) for a in arms]
    return {"mode": "stack", "arms": conds, "unit_norm": True,
            "in_dim": int(basis["d"]),
            "out_dim": int(sum(c["out_dim"] for c in conds))}


def apply(cond, X):
    """(N, D) or (D,) -> conditioned features, float32."""
    x = np.asarray(X, dtype=np.float32)
    single = x.ndim == 1
    if single:
        x = x[None]
    if cond["mode"] == "stack":
        arms = cond["arms"]
        blocks = [apply(a, x) for a in arms]
        out = np.concatenate(blocks, axis=1) / np.sqrt(len(arms))
        out = out.astype(np.float32)
        return out[0] if single else out
    x = x - cond["mean"]
    if cond["mode"] == "std":
        x = x * cond["scale"]
    elif cond["mode"] == "whiten":
        x = x @ cond["W"].T
    if cond["unit_norm"]:
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + EPS)
    x = x.astype(np.float32)
    return x[0] if single else x


def flatten(cond):
    """Conditioner -> a flat dict of arrays, so it round-trips through a plain .npz.

    `allow_pickle=False` is deliberate on the load side: the container must never
    unpickle, and a stack of conditioners is the only nested structure here, so its
    arms are prefixed `arm{i}_` rather than stored as objects.
    """
    if cond["mode"] != "stack":
        return {k: np.asarray(v) for k, v in cond.items()}
    out = {"mode": np.asarray("stack"), "n_arms": np.asarray(len(cond["arms"])),
           "in_dim": np.asarray(cond["in_dim"]), "out_dim": np.asarray(cond["out_dim"]),
           "unit_norm": np.asarray(True)}
    for i, a in enumerate(cond["arms"]):
        for k, v in a.items():
            out[f"arm{i}_{k}"] = np.asarray(v)
    return out


def save(cond, path):
    np.savez_compressed(path, **flatten(cond))


def _scalars(d):
    d["mode"] = str(d["mode"])
    d["unit_norm"] = bool(d["unit_norm"])
    d["in_dim"] = int(d["in_dim"])
    d["out_dim"] = int(d["out_dim"])
    return d


def load(path):
    z = np.load(path, allow_pickle=False)
    files = set(z.files)
    if "n_arms" not in files:
        return _scalars({k: z[k] for k in z.files})
    n = int(z["n_arms"])
    arms = []
    for i in range(n):
        pre = f"arm{i}_"
        arms.append(_scalars({k[len(pre):]: z[k] for k in z.files if k.startswith(pre)}))
    return {"mode": "stack", "arms": arms, "unit_norm": True,
            "in_dim": int(z["in_dim"]), "out_dim": int(z["out_dim"])}


# -------------------------------------------------------------------------
# morphometry block
# -------------------------------------------------------------------------

def fit_morph(M, clip=5.0):
    """(N, 40) morphometry matrix -> a standardizer for the morphometry arm.

    The deep arms are whitened, so the morphometry block has to arrive on the same
    footing or the fixed learning-rate grid will simply not move it. Standardize,
    clip, then unit-norm the block exactly like every other arm.

    Clipping is not cosmetic here: `brain_ml` and the spacing features have heavy
    tails over a clinical corpus, and one outlier subject with a 6 sigma coordinate
    would dominate the block's unit norm and silently mute the other 39 features
    for that subject.
    """
    M = np.asarray(M, dtype=np.float64)
    mean = M.mean(0)
    std = M.std(0)
    std[std < EPS] = 1.0
    return {"mean": mean, "std": std, "clip": float(clip), "dim": int(M.shape[1])}


def apply_morph(ms, m):
    z = (np.asarray(m, dtype=np.float64) - ms["mean"]) / ms["std"]
    z = np.clip(z, -ms["clip"], ms["clip"])
    n = np.linalg.norm(z, axis=-1, keepdims=True)
    return (z / np.maximum(n, EPS)).astype(np.float32)


def compose(cond, x_deep, morph_std=None, m=None):
    """Deep conditioner output (+ optional morphometry arm) -> the shipped vector.

    `apply` already divides a k-arm stack by sqrt(k) so the whole thing is unit-norm.
    Re-scaling by sqrt(k) recovers the individual unit-norm blocks, so appending the
    morphometry block and dividing by sqrt(k+1) keeps every block equally weighted
    and the output on the unit sphere -- which is what puts the useful learning rates
    in the middle of the organizers' fixed grid.
    """
    d = apply(cond, x_deep)
    if morph_std is None or m is None:
        return d
    single = d.ndim == 1
    d = np.atleast_2d(d)
    z = np.atleast_2d(apply_morph(morph_std, m))
    k = len(cond["arms"]) if cond.get("mode") == "stack" else 1
    out = (np.concatenate([d * np.sqrt(k), z], axis=1) / np.sqrt(k + 1)).astype(np.float32)
    return out[0] if single else out
