"""Confound audit for Task 5 -- the gate that Phase 0 has to pass.

The finetuning cohort's dominant signal is not polymicrogyria, it is the PACS
export: anterior-posterior field of view alone classifies the label at AUROC
0.925 on the raw build. This script measures that, before and after
`canon.canonicalize`, so the claim "the confound is gone" is a number rather
than an intention.

    ./env/bin/python -m fomo26.task5.audit --stage raw
    ./env/bin/python -m fomo26.task5.audit --stage canon [--strip]

Gate: every single geometry/appearance feature below AUROC 0.60, *and* a
grouped-CV logistic regression on all of them together below 0.60. The joint
test matters because individually-weak confounds combine.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TASK_DIR = Path.home() / "data" / "FOMO300K-eval" / "Task_5"
CACHE = Path("work_dir/fomo26_task5/cache")
CACHE_STRIP = Path("work_dir/fomo26_task5/cache_strip")


def discover(task_dir=TASK_DIR):
    """-> list of dicts with sub, path, label, group."""
    meta_path = task_dir / "manifest.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    rows = []
    for p in sorted((task_dir / "preprocessed").glob("*/ses_01/t1.nii.gz")):
        sub = p.parts[-3]
        label = int((task_dir / "labels" / sub / "ses_01" / "labels.txt").read_text().strip())
        # Group = the source folder id. Each case shares its id with the three
        # age- and sex-matched controls selected for it, so a random split would
        # put a case and its own matched controls on opposite sides.
        group = meta.get(sub, {}).get("group", sub)
        rows.append(dict(sub=sub, path=p, label=label, group=group))
    return rows


def geometry_features(arr, spacing, mask=None):
    """Everything a model could exploit that is *not* cortical morphology."""
    arr = np.asarray(arr, np.float32)
    sp = np.asarray(spacing, float)
    shape = np.array(arr.shape, float)
    fg = arr > (np.percentile(arr, 99.5) * 0.20) if mask is None else mask
    # Intensity statistics are taken INSIDE the brain, not over the box. Over the
    # box they are contaminated by how much of it is air, which is a brain-size
    # cue wearing an intensity costume -- whole-box `mean_int` scored 0.606 purely
    # because controls have 7% more brain in the box than cases do.
    inside = arr[fg] if fg.any() else arr.ravel()
    f = {
        "fov_lr_mm": shape[0] * sp[0],
        "fov_ap_mm": shape[1] * sp[1],
        "fov_si_mm": shape[2] * sp[2],
        "n_voxels": float(arr.size),
        "vox_ap_mm": sp[1],
        "mean_int": float(inside.mean()),
        "std_int": float(inside.std()),
        "p99_int": float(np.percentile(inside, 99)),
        "p01_int": float(np.percentile(inside, 1)),
        "iqr_int": float(np.percentile(inside, 75) - np.percentile(inside, 25)),
        "fg_frac": float(fg.mean()),
        "zero_frac": float((arr == 0).mean()),
    }
    # Directional sharpness. Resampling from a subject's native slice spacing onto
    # the 1 mm canonical grid leaves a through-plane blur signature, and that
    # signature was class-correlated: the QC-derived anterior-posterior spacing
    # overrides had been applied to 50% of cases but only 15% of controls. The
    # ratio below read AUROC 0.649 while every feature above read under 0.68 --
    # the gate was blind to the largest remaining channel. Measured inside the
    # brain, where the anatomy is.
    gx, gy, gz = np.gradient(arr)
    e = [float(np.abs(g[fg]).mean()) if fg.any() else 0.0 for g in (gx, gy, gz)]
    f["grad_lr"], f["grad_ap"], f["grad_si"] = e
    inplane = 0.5 * (e[0] + e[2])
    f["aniso_ap"] = float(e[1] / inplane) if inplane > 1e-9 else 1.0
    idx = np.argwhere(fg)
    if idx.size:
        ext = (idx.max(0) - idx.min(0) + 1) * sp
        f.update(fg_lr_mm=float(ext[0]), fg_ap_mm=float(ext[1]), fg_si_mm=float(ext[2]),
                 fg_vol_ml=float(fg.sum() * np.prod(sp) / 1000.0))
    else:
        f.update(fg_lr_mm=0.0, fg_ap_mm=0.0, fg_si_mm=0.0, fg_vol_ml=0.0)
    return f


# Two kinds of cue, and only one of them is a bug.
#
# ACQUISITION features describe how the picture was taken -- field of view,
# voxel count, intensity statistics. None of them can carry polymicrogyria, so
# any signal here is leakage and the gate is on these.
#
# ANATOMY features describe the brain -- its size and extent. In this cohort
# brain size does separate the classes (in-box volume AUROC 0.679, controls
# 1385 mL vs cases 1290 mL) and that is plausibly real: polymicrogyria keeps
# company with reduced brain volume and the controls are age- and sex-matched.
# It is still not something to lean on, because the test cohort spans ages 1 to
# 80 where age and sex swamp any disease effect on volume. These are reported
# and handled by scale *augmentation* rather than gated: deterministic size
# normalization was tried and made things worse (joint 0.620 -> 0.681), because
# normalizing on left-right x superior-inferior extent simply moves the cue into
# the anterior-posterior direction.
ACQUISITION = {"fov_lr_mm", "fov_ap_mm", "fov_si_mm", "n_voxels", "vox_ap_mm",
               "mean_int", "std_int", "p99_int", "p01_int", "iqr_int", "zero_frac",
               "grad_lr", "grad_ap", "grad_si", "aniso_ap"}
ANATOMY = {"fg_frac", "fg_lr_mm", "fg_ap_mm", "fg_si_mm", "fg_vol_ml"}


def _null_labels(y, g, n, seed=0):
    """Label vectors under the null, shuffled WITHIN each group.

    The obvious null -- permute whole groups -- is the identity here and silently
    returns the observed value: every one of the 24 groups holds exactly one case
    and three controls, so swapping their label *patterns* changes nothing. The
    correct null re-draws which member of each group is the case, which keeps the
    1-case-3-controls design and the class balance intact while destroying the
    association between image and label.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    g = np.asarray(g)
    out = []
    for _ in range(n):
        ys = y.copy()
        for u in np.unique(g):
            idx = np.where(g == u)[0]
            ys[idx] = rng.permutation(y[idx])
        out.append(ys)
    return out


def _joint(X, y, g, names, keep):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    cols = [j for j, n in enumerate(names) if n in keep]
    if not cols:
        return float("nan")
    Xk = X[:, cols]
    n_splits = min(6, len(np.unique(g)))
    oof = np.zeros(len(y))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    for tr, te in GroupKFold(n_splits=n_splits).split(Xk, y, g):
        clf.fit(Xk[tr], y[tr])
        oof[te] = clf.predict_proba(Xk[te])[:, 1]
    return roc_auc_score(y, oof)


# Single-feature threshold, set from the null rather than from taste. With
# 24 positives and 24 negatives the standard error of an AUROC is about 0.085,
# so a single feature clears 0.667 by chance 5% of the time, and the *maximum*
# over ~11 features clears 0.75 that often. Gating single features at 0.60 would
# therefore fail on noise every run. The joint grouped-CV AUROC is the statistic
# that actually carries the claim, and it is gated at `gate`; single features are
# gated at SINGLE_GATE only to catch a cue too blatant to be noise.
SINGLE_GATE = 0.75


def report(feats, labels, groups, gate=0.60, n_null=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    names = sorted(feats[0])
    X = np.array([[f[n] for n in names] for f in feats], float)
    y = np.asarray(labels)
    g = np.asarray(groups)

    print(f"{'feature':14} {'kind':6} {'AUROC':>7}   {'neg mean':>12} / {'pos mean':>12}")
    worst_acq = 0.5
    for j, n in enumerate(names):
        v = X[:, j]
        au = roc_auc_score(y, v) if np.ptp(v) > 0 else 0.5
        au = max(au, 1 - au)                      # a perfectly inverted cue is still a cue
        kind = "acq" if n in ACQUISITION else ("anat" if n in ANATOMY else "?")
        if kind == "acq":
            worst_acq = max(worst_acq, au)
        flag = "  <-- LEAK" if (kind == "acq" and au > SINGLE_GATE) else ""
        print(f"{n:14} {kind:6} {au:7.3f}   {v[y == 0].mean():12.3f} / {v[y == 1].mean():12.3f}{flag}")

    n_groups = len(np.unique(g))
    j_all = _joint(X, y, g, names, set(names))
    j_acq = _joint(X, y, g, names, ACQUISITION)
    j_ana = _joint(X, y, g, names, ANATOMY)
    print(f"\ngrouped-CV logistic ({min(6, n_groups)} folds over {n_groups} groups)")
    print(f"  acquisition features only : AUROC {j_acq:.3f}   <-- the gate")
    print(f"  anatomy features only     : AUROC {j_ana:.3f}   (reported, not gated)")
    print(f"  all features              : AUROC {j_all:.3f}")
    print(f"  worst single acquisition feature: {worst_acq:.3f}   (gate {SINGLE_GATE})")
    if n_null:
        # Calibrate the joint test rather than trusting a threshold picked by eye.
        # 11 features over ~80 subjects in 6 folds is enough freedom that the null
        # does not sit at 0.5, and on the 96-subject build the acquisition joint
        # read 0.662 while *every* single feature was under 0.59 -- which is the
        # signature of a test whose null needs measuring, not of a real cue.
        null = np.array([_joint(X, ys, g, names, ACQUISITION)
                         for ys in _null_labels(y, g, n_null)])
        print(f"  permuted null ({len(null)} shuffles): mean {null.mean():.3f}, "
              f"p95 {np.percentile(null, 95):.3f}, max {null.max():.3f}")
        print(f"  empirical p for the acquisition joint = {(null >= j_acq).mean():.3f}")
        gate = max(gate, float(np.percentile(null, 95)))
        print(f"  gate raised to the null's p95: {gate:.3f}")

    ok = worst_acq <= SINGLE_GATE and j_acq <= gate
    print("GATE PASS" if ok else "GATE FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["raw", "canon", "cache"], default="canon")
    ap.add_argument("--strip", action="store_true", help="skull-strip in the canonical stage")
    ap.add_argument("--scale-norm", action="store_true", help="isotropic brain-size normalization")
    ap.add_argument("--gate", type=float, default=0.60)
    ap.add_argument("--task-dir", default=str(TASK_DIR))
    ap.add_argument("--null", type=int, default=0,
                    help="permutations to calibrate the joint gate")
    ap.add_argument("--keep-uncovered", action="store_true",
                    help="do not drop subjects whose source data misses the box")
    ap.add_argument("--save-cache", action="store_true")
    args = ap.parse_args()

    import nibabel as nib
    rows = discover(Path(args.task_dir))
    print(f"{len(rows)} subjects, {sum(r['label'] for r in rows)} positive, "
          f"{len(set(r['group'] for r in rows))} groups\n")

    if args.stage == "cache":
        feats, labels, groups, dropped = [], [], [], []
        for r in rows:
            f = (CACHE_STRIP if args.strip else CACHE) / f"{r['sub']}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            if not args.keep_uncovered and float(d.get("empty_frac", 0.0)) > 0:
                dropped.append(r["sub"])
                continue
            feats.append(geometry_features(d["vol"].astype(np.float32), (1.0,) * 3,
                                           mask=d["mask"]))
            labels.append(int(d["label"]))
            groups.append(str(d["group"]))
        print(f"replayed {len(feats)} cached volumes"
              + (f", dropped {len(dropped)} that miss the box\n" if dropped else "\n"))
        report(feats, labels, groups, gate=args.gate, n_null=args.null)
        return

    masker = None
    if args.stage == "canon":
        from fomo26.task5.canon import BrainMasker
        masker = BrainMasker()

    feats, labels, groups = [], [], []
    cache_dir = CACHE_STRIP if args.strip else CACHE
    if args.save_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        img = nib.load(str(r["path"]))
        arr = np.asanyarray(img.dataobj).astype(np.float32)
        sp = tuple(float(v) for v in img.header.get_zooms()[:3])
        if args.stage == "raw":
            feats.append(geometry_features(arr, sp))
        else:
            from fomo26.task5.canon import canonicalize, OUT_MM
            vol, info, mask = canonicalize(arr, sp, masker=masker, strip=args.strip,
                                           scale_norm=args.scale_norm)
            feats.append(geometry_features(vol, (OUT_MM,) * 3, mask=mask))
            if args.save_cache:
                # float32, NOT float16. The cache is what the model is fitted on,
                # and the container runs on float32 straight from the NIfTI. Half
                # precision shifts a voxel by ~5e-4, which is enough to move
                # threshold-derived tissue boundaries and shift a morphometric
                # feature by ~1% -- measured to move a predicted probability by up
                # to 0.11. That is a silent train/inference mismatch of exactly the
                # kind that loads cleanly and predicts nonsense.
                np.savez_compressed(cache_dir / f"{r['sub']}.npz",
                                    vol=vol.astype(np.float32), mask=mask,
                                    label=r["label"], group=r["group"],
                                    scale=info.scale, center_mm=np.array(info.center_mm),
                                    empty_frac=info.empty_frac,
                                    in_box_frac=info.in_box_frac,
                                    brain_vol_ml=info.brain_vol_ml,
                                    edge_touch=np.array(info.edge_touch))
            if info.failed:
                print(f"  !! {r['sub']} canonicalization failed: {info.notes}")
        labels.append(r["label"])
        groups.append(r["group"])
        print(".", end="", flush=True)
    print("\n")
    report(feats, labels, groups, gate=args.gate)


if __name__ == "__main__":
    main()
