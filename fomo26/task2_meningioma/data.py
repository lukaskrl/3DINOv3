"""Task 2 (meningioma segmentation) case discovery and preprocessing.

On-disk layout of the released finetuning set:

    Task_2/preprocessed/sub-XX/ses-01/{dwi_b1000,flair}.nii.gz + {swi|t2s}.nii.gz
    Task_2/labels/sub-XX/ses-01/seg.nii.gz        present for ALL 23 cases

Facts about this set that drive the design (measured, not assumed):

  * 23 sessions, every one with a tumour. There is no image-level label and no
    negative case, so nothing here is stratified on a class -- folds are
    stratified on tumour VOLUME instead (see `volume_strata`).
  * Susceptibility contrast is `t2s` in 15 cases and `swi` in 8. As in Task 1
    this is one channel carrying two different sequences.
  * Tumour volume spans three orders of magnitude: 76 mm^3 (5.3 mm equivalent
    sphere) to 111,537 mm^3, median 1,226 mm^3 (~13 mm). At 5.2-7.5 mm slices the
    MEDIAN tumour is about two slices thick.
  * Native grids are severely anisotropic: 0.43-0.9 mm in plane, 5.2-7.5 mm
    slices, 18-30 slices.
  * 21/23 cases are a single connected component; sub-04 and sub-19 are a
    dominant mass plus slivers. "One tumour per case" is a usable prior.
  * The volumes are DEFACED, not skull-stripped -- skull, scalp, orbits and
    temporalis are all present. Meningiomas are extra-axial, so skull-stripping
    would delete the target. `crop_to_brain` here crops to the whole head.
  * Modality coverage is not guaranteed: sub-20's `t2s` covers 9 of 21 slices and
    misses 67% of the lesion slices. Train with modality dropout.

Two differences from `task1_infarct.data`, both load-bearing:

  * every case carries a `Transform` (`common.io`), because a segmentation is
    scored on the NATIVE grid and the challenge validator rejects a mask whose
    shape differs from the input;
  * segmentations are resampled with `seg_mode="trilinear"` (partial volume)
    rather than nearest. Measured over the 23 masks, the native round trip of the
    label itself goes 0.890 -> 0.972 mean Dice, and the worst case 0.613 ->
    0.913. That is a ceiling on anything we can score, gained for free, and it is
    concentrated exactly on the small tumours.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from fomo26.common.io import Case, Transform, as_spacing, prepare_case

ROOT = Path(os.environ.get("FOMO_TASK2_ROOT", "/home/lukas/data/FOMO300K-eval/Task_2"))
CACHE = Path(os.environ.get("FOMO_TASK2_CACHE",
                            "/home/lukas/data/FOMO300K-eval/.cache/task2"))

# Challenge-canonical order (FOMO25 baseline `task_configs.py`, task2_config):
# ("DWI", "T2FLAIR", "SWI_OR_T2STAR").
MODALITIES = ("dwi", "flair", "swi_or_t2s")
FILENAMES = {"dwi": "dwi_b1000", "flair": "flair"}


def find_cases(root=ROOT):
    """-> ordered list of {subject, session, paths, seg, susceptibility}. Deterministic."""
    root = Path(root)
    img_root, lab_root = root / "preprocessed", root / "labels"
    cases = []
    for sub_dir in sorted(img_root.glob("sub-*")):
        for ses_dir in sorted(sub_dir.glob("ses-*")):
            paths = {}
            for key in ("dwi", "flair"):
                p = ses_dir / f"{FILENAMES[key]}.nii.gz"
                if not p.is_file():
                    break
                paths[key] = str(p)
            if len(paths) != 2:
                continue
            # exactly one of SWI / T2* is present per session
            susc = next((ses_dir / f"{n}.nii.gz" for n in ("swi", "t2s")
                         if (ses_dir / f"{n}.nii.gz").is_file()), None)
            if susc is None:
                continue
            paths["swi_or_t2s"] = str(susc)

            seg = lab_root / sub_dir.name / ses_dir.name / "seg.nii.gz"
            cases.append({
                "subject": sub_dir.name,
                "session": ses_dir.name,
                "paths": {k: paths[k] for k in MODALITIES},
                "seg": str(seg) if seg.is_file() else None,
                "susceptibility": susc.name.split(".")[0],
            })
    return cases


def load_case(rec, target_spacing=1.0, cache_dir=CACHE, use_cache=True):
    """Preprocess one record -> (Case, Transform), memoized on disk."""
    sp = as_spacing(target_spacing)
    key = f"{rec['subject']}_{rec['session']}_sp" + "x".join(f"{v:g}" for v in sp)
    cache = Path(cache_dir) / f"{key}.npz"
    if use_cache and cache.is_file():
        z = np.load(cache, allow_pickle=False)
        case = Case(subject=rec["subject"], images=z["images"], modalities=MODALITIES,
                    mask=z["mask"].astype(bool), spacing=tuple(sp),
                    seg=z["seg"] if "seg" in z.files else None)
        return case, Transform.from_dict(json.loads(str(z["transform"])))

    case, tf = prepare_case(rec["subject"], rec["paths"], seg_path=rec["seg"],
                            target_spacing=target_spacing, return_transform=True,
                            seg_mode="trilinear")
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        payload = {"images": case.images, "mask": case.mask.astype(np.uint8),
                   "transform": np.array(json.dumps(tf.as_dict()))}
        if case.seg is not None:
            payload["seg"] = case.seg
        tmp = cache.with_suffix(".tmp.npz")
        np.savez(tmp, **payload)
        os.replace(tmp, cache)
    return case, tf


def load_all(target_spacing=1.0, root=ROOT, cache_dir=CACHE, use_cache=True):
    """-> (recs, cases, transforms), index-aligned."""
    recs = find_cases(root)
    out = [load_case(r, target_spacing, cache_dir, use_cache) for r in recs]
    return recs, [c for c, _ in out], [t for _, t in out]


def tumour_volumes(cases, transforms):
    """Per-case tumour volume in mm^3, measured on the MODEL grid (isotropic)."""
    return np.array([
        float(c.seg.sum()) * float(np.prod(t.target_spacing)) if c.seg is not None else 0.0
        for c, t in zip(cases, transforms)
    ])


def volume_strata(volumes, n_strata=3):
    """Tertile (by default) labels for stratified CV.

    Task 1 stratifies folds on the image label; there is no label here, and the
    thing that actually varies -- and that the India -> Denmark domain shift moves
    -- is tumour size. Stratifying on volume keeps every fold from being all-large
    or all-small, which with 23 cases is otherwise a real risk.
    """
    v = np.asarray(volumes, dtype=float)
    edges = np.quantile(v, np.linspace(0, 1, n_strata + 1)[1:-1])
    return np.digitize(v, edges)


# --------------------------------------------------------------------------- #
def _selftest(target_spacing=1.0, use_cache=True):
    """Load every case and verify the preprocessing chain is exactly invertible."""
    import nibabel as nib

    from fomo26.common.io import invert_to_native
    from fomo26.common.metrics import dice, nsd_family

    recs, cases, tfs = load_all(target_spacing=target_spacing, use_cache=use_cache)
    print(f"{len(recs)} cases @ {tuple(as_spacing(target_spacing))} mm\n")
    print(f"{'sub':8s} {'susc':5s} {'native':18s} {'model':18s} {'vol_mm3':>9s} "
          f"{'ncomp':>5s} {'inv_dice':>8s} {'nsd@1':>6s}")

    dices = []
    for rec, case, tf in zip(recs, cases, tfs):
        gt = nib.load(rec["seg"]).get_fdata() > 0
        back = invert_to_native(case.seg.astype(np.float32), tf, "trilinear") > 0.5
        assert back.shape == gt.shape == tuple(tf.orig_shape), \
            f"{rec['subject']}: {back.shape} vs {gt.shape} vs {tf.orig_shape}"

        from scipy import ndimage
        _, ncomp = ndimage.label(case.seg)
        d = dice(back, gt)
        n1 = nsd_family(back, gt, tf.native_spacing, (1.0,))["nsd@1"]
        dices.append(d)
        print(f"{case.subject:8s} {rec['susceptibility']:5s} {str(tuple(tf.orig_shape)):18s} "
              f"{str(tuple(case.shape)):18s} "
              f"{case.seg.sum() * np.prod(tf.target_spacing):9.0f} {ncomp:5d} "
              f"{d:8.3f} {n1:6.3f}")

    dices = np.array(dices)
    print(f"\nlabel round-trip ceiling: mean Dice {dices.mean():.4f}  min {dices.min():.3f}")
    if dices.min() < 0.85:
        raise SystemExit(f"inversion is lossy on at least one case (min {dices.min():.3f})")

    vols = tumour_volumes(cases, tfs)
    strata = volume_strata(vols)
    print(f"volume tertiles: {np.bincount(strata).tolist()}  "
          f"(edges {np.quantile(vols, [1 / 3, 2 / 3]).round(0).tolist()} mm^3)")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--spacing", type=float, default=1.0)
    ap.add_argument("--no_cache", dest="cache", action="store_false", default=True)
    a = ap.parse_args()
    if a.selftest:
        _selftest(a.spacing, a.cache)
    else:
        for r in find_cases():
            print(r["subject"], r["susceptibility"], "seg" if r["seg"] else "NO SEG")
