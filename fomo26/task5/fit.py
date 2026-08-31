"""Cross-validated fitting and honest scoring for Task 5.

Two rules this module exists to enforce.

**Split on `group`, never on subject.** Each of the 24 source folders holds one
polymicrogyria case and the three controls matched to it on age, sex and
scanner. A random split puts a case and its own matched controls on opposite
sides, and the model can then answer by similarity rather than by pathology.
`GroupKFold` on the folder id is the only valid split here.

**Report the interval, not the point.** With 24 positives and 72 controls the
standard error of an AUROC is around 0.06, and the validation leaderboard this
feeds (37 cases, SE 0.082) is noisier still. A bare point estimate invites
selecting on noise, which is how a field ends up with a third of its entries
below chance. Every number here comes with a bootstrap CI and a label-permuted
null.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fomo26.common.metrics import auroc_ci

CACHE = Path("work_dir/fomo26_task5/cache")
FEATS = Path("work_dir/fomo26_task5/features")


def load_cache(cache=CACHE, keep_uncovered=False):
    """Load the canonical cache, dropping subjects whose source data misses the box.

    A subject that does not cover the canonical frame had the gap mirror-filled,
    which fabricates anatomy -- fine as a defence against `zero_frac` leaking, not
    fine as training data. Measured over the 96-subject build, requiring full
    coverage of the 176 x 116 x 152 mm box keeps **all 24 cases, all 24 groups and
    53 of 72 controls**; the 19 dropped are all controls whose PACS export was
    truncated too aggressively in the anterior-posterior direction. Excluding
    finetuning samples is explicitly permitted ("Users may exclude or filter
    samples from the finetuning dataset, but may not add new data").
    """
    subs, vols, masks, y, g = [], [], [], [], []
    dropped = []
    for f in sorted(Path(cache).glob("*.npz")):
        d = np.load(f)
        if not keep_uncovered and float(d.get("empty_frac", 0.0)) > 0:
            dropped.append(f.stem)
            continue
        subs.append(f.stem)
        vols.append(d["vol"])
        masks.append(d["mask"])
        y.append(int(d["label"]))
        g.append(str(d["group"]))
    if dropped:
        print(f"dropped {len(dropped)} subject(s) not covering the canonical box")
    return subs, vols, masks, np.array(y), np.array(g)


def morph_matrix(cache=CACHE, out=None, force=False):
    """-> (X, names, subs, y, groups), caching the feature table on disk."""
    out = Path(out) if out else FEATS / "morph.npz"
    if out.exists() and not force:
        d = np.load(out, allow_pickle=True)
        return d["X"], list(d["names"]), list(d["subs"]), d["y"], d["g"]
    from fomo26.task5.morphometry import features
    subs, vols, masks, y, g = load_cache(cache)
    rows = []
    for i, (v, m) in enumerate(zip(vols, masks)):
        rows.append(features(v.astype(np.float32), m))
        print(".", end="", flush=True)
    print()
    names = sorted(rows[0])
    X = np.array([[r.get(n, 0.0) for n in names] for r in rows], float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, names=np.array(names), subs=np.array(subs), y=y, g=g)
    return X, names, subs, y, g


def deep_matrix(cache=CACHE, out=None, force=False, stride=None, tap=None,
                pool_mask="ribbon", device="cuda:0", track="methods"):
    """-> (X, names, subs, y, groups) of frozen backbone features, cached on disk.

    `pool_mask` selects which tokens count: "ribbon" weights each token by the
    share of cortical grey matter in its receptive field, "brain" by the share of
    brain (the ablation that shows whether restricting to cortex is what helps),
    and "box" weights every token equally (the global-pool arm a shortcut-hunting
    model would prefer).
    """
    from fomo26.task5 import spec
    from fomo26.task5.extract import (cortex_mask, features_from_volume,
                                      load_backbone_for_eval)
    stride = stride or spec.STRIDE
    tap = tap or spec.TAP
    tag = f"deep_{track}_s{stride}_t{tap}_{pool_mask}"
    out = Path(out) if out else FEATS / f"{tag}.npz"
    if out.exists() and not force:
        d = np.load(out, allow_pickle=True)
        return d["X"], list(d["names"]), list(d["subs"]), d["y"], d["g"]

    subs, vols, masks, y, g = load_cache(cache)
    cfg = spec.CONFIG_METHODS if track == "methods" else spec.CONFIG_OPEN
    ck = spec.CKPT_METHODS if track == "methods" else spec.CKPT_OPEN
    bb = load_backbone_for_eval(device, cfg, ck)
    rows = []
    for i, (v, m) in enumerate(zip(vols, masks)):
        vol = v.astype(np.float32)
        if pool_mask == "ribbon":
            w = cortex_mask(vol, m)
        elif pool_mask == "brain":
            w = m
        else:
            w = np.ones_like(m)
        rows.append(features_from_volume(bb, vol, w, device, stride=stride, tap=tap))
        print(f"  {i + 1}/{len(vols)} {subs[i]}", flush=True)
    X = np.nan_to_num(np.array(rows, float))
    names = [f"f{j}" for j in range(X.shape[1])]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, names=np.array(names), subs=np.array(subs), y=y, g=g)
    return X, names, subs, y, g


def grouped_oof(X, y, g, C=0.1, n_splits=6, seed=0):
    """Out-of-fold probabilities from an L2 logistic, split on `group`."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    oof = np.zeros(len(y))
    n_splits = min(n_splits, len(np.unique(g)))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, g):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=C, max_iter=5000,
                                               class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof


def permuted_null(X, y, g, C=0.1, n=50, seed=0):
    """AUROC distribution with labels shuffled WITHIN each group.

    Permuting whole groups is the identity here -- all 24 groups hold one case and
    three controls, so their label patterns are interchangeable. Re-drawing which
    member of a group is the case keeps the matched design and the class balance
    and destroys only the image-label association, which is the null we want.
    """
    from sklearn.metrics import roc_auc_score
    from fomo26.task5.audit import _null_labels
    return np.array([roc_auc_score(ys, grouped_oof(X, ys, g, C=C))
                     for ys in _null_labels(y, g, n, seed)])


def fit_member(X, y, C):
    """Refit on every subject, for shipping. CV chose C; this uses all the data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
    clf.fit(X, y)
    return clf


def save_bundle(path, members, models, morph_names, C_by_member, track="methods",
                stride=None, tap=None, oof=None, acq_names=(), residualized=False,
                oof_by_member=None, blend_w=None, score_space="proba"):
    """Write the deployable bundle `predict.py` loads.

    Carries the feature *names* alongside the fitted pipelines, because a
    morphometry dict is only meaningful in the column order it was fitted in, and
    the spec constants, because coefficients are only meaningful against the
    feature construction that produced them.
    """
    import joblib
    from fomo26.task5 import spec
    bundle = dict(
        members=list(members), models=models, morph_names=list(morph_names),
        C=C_by_member, track=track,
        stride=stride or spec.STRIDE, tap=tap or spec.TAP, pool=spec.POOL,
        config=spec.CONFIG_METHODS if track == "methods" else spec.CONFIG_OPEN,
        ckpt=spec.CKPT_METHODS if track == "methods" else spec.CKPT_OPEN,
        box_mm=None, oof=oof,
        acq_names=list(acq_names), residualized=bool(residualized),
        # Per-member out-of-fold score distributions, so a single test case can
        # be mapped to a percentile at inference (see `predict.predict_one`).
        oof_by_member={k: np.asarray(v, float) for k, v in (oof_by_member or {}).items()},
        blend_w=blend_w,
        blend_weights=(None if blend_w is None else
                       {"morph": 1.0 - float(blend_w), "deep": float(blend_w)}),
        score_space=score_space,
    )
    from fomo26.task5.canon import BOX_MM, OUT_MM
    bundle["box_mm"] = BOX_MM
    bundle["out_mm"] = OUT_MM
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="morph", choices=["morph", "deep", "both"])
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--tap", type=int, default=None)
    ap.add_argument("--pool-mask", default="ribbon", choices=["ribbon", "brain", "box"])
    ap.add_argument("--track", default="methods", choices=["methods", "open"])
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--C", type=float, default=None, help="fixed L2 strength; default sweeps")
    ap.add_argument("--null", type=int, default=0, help="permutations for the null")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--save-bundle", default=None,
                    help="refit on all subjects and write a deployable bundle here")
    ap.add_argument("--residualize", action="store_true", default=False,
                    help="project the acquisition channel out of the features. "
                         "OFF by default: it is the right *diagnostic* (it proved "
                         "the signal is real, p=0.000) but the wrong shipped "
                         "model -- it loses ~0.14 AUROC on every simulated "
                         "degradation, because a linear correction fitted on "
                         "sharp data extrapolates badly to blurred data.")
    ap.add_argument("--no-residualize", dest="residualize", action="store_false")
    ap.add_argument("--augment", type=int, default=0, metavar="DRAWS",
                    help="train on DRAWS extra augmented copies of every subject "
                         "(morph only). Measured at DRAWS=3: clean CV unchanged, "
                         "residualized 0.787 -> 0.796, worst simulated shift "
                         "0.731 -> 0.779. Inference is unchanged -- same features, "
                         "same pipeline, only the fitted coefficients differ.")
    args = ap.parse_args()

    from sklearn.metrics import roc_auc_score
    if args.features == "morph":
        X, names, subs, y, g = morph_matrix(args.cache, force=args.force)
    elif args.features == "deep":
        X, names, subs, y, g = deep_matrix(args.cache, force=args.force,
                                           stride=args.stride, tap=args.tap,
                                           pool_mask=args.pool_mask, track=args.track)
    else:
        Xm, nm, subs, y, g = morph_matrix(args.cache, force=args.force)
        Xd, nd, _, _, _ = deep_matrix(args.cache, force=args.force, stride=args.stride,
                                      tap=args.tap, pool_mask=args.pool_mask,
                                      track=args.track)
        from sklearn.preprocessing import StandardScaler
        X = np.hstack([StandardScaler().fit_transform(Xm),
                       StandardScaler().fit_transform(Xd)])
        names = [f"m.{n}" for n in nm] + [f"d.{n}" for n in nd]
    Xa = ya = ga = None
    if args.augment:
        if args.features != "morph":
            raise SystemExit("--augment is implemented for --features morph only")
        from fomo26.task5.aug_anchor import augmented_matrix
        Xa, ya, ga, anames = augmented_matrix(args.augment, force=args.force)
        if [str(n) for n in anames] != [str(n) for n in names]:
            raise SystemExit("augmented feature names differ from the clean set; "
                             "rerun with --force")
    print(f"{X.shape[0]} subjects, {int(y.sum())} positive, "
          f"{len(np.unique(g))} groups, {X.shape[1]} features"
          + (f", +{Xa.shape[0]} augmented rows" if Xa is not None else "") + "\n")

    # Single-feature ranking, for reading rather than for selecting.
    aus = []
    for j, n in enumerate(names):
        v = X[:, j]
        au = roc_auc_score(y, v) if np.ptp(v) > 0 else 0.5
        aus.append((max(au, 1 - au), au, n))
    aus.sort(reverse=True)
    print(f"top {args.top} single features (grouped CV not applied -- in-sample):")
    for a, raw, n in aus[:args.top]:
        print(f"  {n:26} {raw:.3f}")

    Cs = [args.C] if args.C else [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    print("\ngrouped-CV L2 logistic:")
    best = None
    for C in Cs:
        if Xa is not None:
            from fomo26.task5.aug_anchor import aug_oof
            oof = aug_oof(X, Xa, ya, ga, X, y, g, C=C)
        else:
            oof = grouped_oof(X, y, g, C=C)
        au, lo, hi = auroc_ci(y, oof)
        print(f"  C={C:<6} AUROC {au:.3f}  [{lo:.3f}, {hi:.3f}]")
        if best is None or au > best[0]:
            best = (au, C, oof)
    print(f"\nbest: C={best[1]}  AUROC {best[0]:.3f}")

    if args.null:
        if Xa is not None:
            # The null must be drawn under the SAME model that produced `best`,
            # augmented rows included, and a subject's copies must carry its
            # permuted label -- otherwise the null trains on contradictory rows,
            # comes out low, and inflates the apparent significance.
            from sklearn.metrics import roc_auc_score as _auc
            from fomo26.task5.aug_anchor import aug_oof, null_labels_with_copies
            null = np.array([
                _auc(ys, aug_oof(X, Xa, yaug, ga, X, ys, g, C=best[1]))
                for ys, yaug in null_labels_with_copies(y, g, args.augment, args.null)])
        else:
            null = permuted_null(X, y, g, C=best[1], n=args.null)
        print(f"permuted null over {len(null)} shuffles: "
              f"mean {null.mean():.3f}, p95 {np.percentile(null, 95):.3f}, "
              f"max {null.max():.3f}")
        print(f"empirical p = {(null >= best[0]).mean():.3f}")

    FEATS.mkdir(parents=True, exist_ok=True)
    tag = args.features if args.features == "morph" else \
        f"{args.features}_{args.track}_s{args.stride or 'd'}_{args.pool_mask}"
    np.savez_compressed(FEATS / f"{tag}_oof.npz", oof=best[2], y=y, g=g,
                        subs=np.array(subs), C=best[1])

    if args.save_bundle:
        if args.features == "both":
            raise SystemExit("--save-bundle expects one member at a time; "
                             "build the ensemble from per-member bundles")
        names_for_bundle = names if args.features == "morph" else []
        if args.residualize:
            from fomo26.task5.residualize import (AcquisitionResidualModel,
                                                  acquisition_matrix)
            A, anames, ya, ga = acquisition_matrix(args.cache)
            assert np.array_equal(ya, y), "acquisition/feature cache mismatch"
            model = AcquisitionResidualModel(anames, names_for_bundle,
                                             C=best[1]).fit(X, A, y)
        else:
            anames = []
            # Augmented rows join the final refit exactly as they joined every
            # cross-validated fit, so the shipped coefficients come from the same
            # objective the reported number was measured under.
            Xf = X if Xa is None else np.vstack([X, Xa])
            yf = y if Xa is None else np.concatenate([y, ya])
            model = fit_member(Xf, yf, best[1])
        save_bundle(args.save_bundle, [args.features],
                    {args.features: model},
                    names_for_bundle, {args.features: best[1]},
                    track=args.track, stride=args.stride, tap=args.tap,
                    oof=best[2], acq_names=anames,
                    residualized=bool(args.residualize))
        print(f"wrote bundle -> {args.save_bundle}"
              f"  (residualized={args.residualize}, augment={args.augment})")


if __name__ == "__main__":
    main()
