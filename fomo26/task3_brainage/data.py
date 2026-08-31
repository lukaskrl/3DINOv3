"""Task 3 (brain age) case discovery and preprocessing.

On-disk layout of the released finetuning set:

    Task_3/preprocessed/sub-XXX/ses-01/t1w.nii.gz
    Task_3/labels/sub-XXX/ses-01/labels.txt      integer age in years

This is by far the cheapest FOMO task to preprocess, because the organizers
already delivered a homogeneous grid (measured over all 494 cases):

  * every volume is 176 x 256 x 256 at 1.0 mm isotropic, RAS -- identical;
  * skull-stripped (89% exact zeros) and defaced;
  * gradient anisotropy 1.08-1.10 everywhere, i.e. NO through-plane blur, so
    these are SynthSR-style isotropic reconstructions and the acquisition
    fingerprint is already erased. No resampling is needed or wanted.

So the only work is: percentile-normalize, crop to the brain, and place it in a
fixed patch-aligned box. Brain extents are 123-158 x 146-186 x 133-162 mm, so
`SHAPE = (160, 192, 176)` contains the largest brain in the set with room to
spare and is divisible by the 16^3 patch (grid 10 x 12 x 11 = 1320 tokens).

Two invariants that are load-bearing and easy to break:

1. The percentile normalization runs over the WHOLE volume, background
   included, exactly as in pretraining. Because >85% of the volume is air at
   exactly 0, the 0.05th percentile is 0 and air maps to exactly -1 -- which is
   what makes `> -1` a valid foreground test afterwards, and what makes the
   padding value -1 indistinguishable from real background to the backbone.
2. The per-volume intensity scale is arbitrary (max 432-993 across the set), so
   normalization is per-volume and must never be replaced by a global constant.

The whole set caches to one fp16 memmap of ~5.3 GB, which fits in RAM and makes
epochs disk-free.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("FOMO_TASK3_ROOT", "/home/lukas/data/FOMO300K-eval/Task_3"))
CACHE = Path(os.environ.get("FOMO_TASK3_CACHE",
                            "/home/lukas/data/FOMO300K-eval/.cache/task3"))

SHAPE = (160, 192, 176)     # patch-16 aligned; covers the largest brain in the set
AIR = -1.0

# Axis 0 of the RAS grid is left-right. It is the ONLY anatomically valid flip
# axis for augmentation here -- and unlike the segmentation harness (where L/R
# flips corrupted laterality labels) age has no lateralised target, so it is free.
LR_AXIS = 0


def find_cases(root=ROOT):
    """-> ordered list of {subject, session, path, age}. Deterministic."""
    root = Path(root)
    img_root, lab_root = root / "preprocessed", root / "labels"
    cases = []
    for sub_dir in sorted(img_root.glob("sub-*")):
        for ses_dir in sorted(sub_dir.glob("ses-*")):
            img = ses_dir / "t1w.nii.gz"
            if not img.is_file():
                continue
            lab = lab_root / sub_dir.name / ses_dir.name / "labels.txt"
            age = float(lab.read_text().strip()) if lab.is_file() else None
            cases.append({"subject": sub_dir.name, "session": ses_dir.name,
                          "path": str(img), "age": age})
    return cases


def percentile_norm(arr, lower=0.05, upper=99.95):
    """Whole-volume percentile scaling to [-1, 1] with clipping (pretraining match)."""
    lo, hi = np.percentile(arr, [lower, upper])
    return np.clip((arr - lo) / (hi - lo + 1e-6) * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)


def background_threshold(arr):
    """Intensity at or below which a voxel is background. 0 for our pool, by design.

    Both this pipeline's foreground tests -- `morphometry`'s `vol > 0` and
    `center_in_box`'s `arr > AIR` -- assumed background is EXACTLY zero. That holds
    for all 494 finetuning volumes (86-89% exact zeros, float32, no scl_slope/
    scl_inter) and it is an assumption about the input, which is precisely the class
    of thing that produced validation attempt 1.

    If it fails the failure is total and silent. Measured on sub-001 (true age 72),
    adding uniform background noise of amplitude 1 against a brain p90 of 323 --
    0.3% of signal:

        background exactly 0   brain fills 22.8%   morphometry ->    55.5
        background U(0, 1)     brain fills  100%   morphometry ->  -548.5
        background U(0, 20)    brain fills  100%   morphometry ->  -392.3

    Clamped, those are 5.0 against a true 72, and the deep member is equally
    destroyed because the brain no longer occupies a plausible fraction of the box.
    Plausible causes: a non-zero `scl_inter` in the header, an intensity
    normalization applied upstream, or a skull-strip that leaves faint noise rather
    than hard zeros.

    A median + MAD threshold removes the assumption at zero cost. Background is a
    large majority of every volume, so the median sits inside it and the MAD measures
    its spread. When background is exactly zero, median = 0 and MAD = 0, so the
    threshold is exactly 0 and every downstream number is BIT-IDENTICAL -- no refit,
    no re-extraction. When it is not, the threshold rises above the noise:

        U(0, 1)  -> 2.55        U(0, 5)  -> 12.7        U(0, 20) -> 50.8

    all far below the CSF cut at 0.35 x p90 = 113, so no real tissue is lost.
    """
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    thr = med + 5.0 * 1.4826 * mad

    # GUARD. The rule above assumes a dominant background spike, so that the median
    # sits inside background. For a volume that is entirely signal it instead lands
    # ~5 sigma above the median and masks everything away. The container validator's
    # fixture is exactly that -- 32x32x16 of synthetic noise, median 100, MAD 17,
    # threshold 226 against a max of 216 -- and it made `center_in_box` raise, which
    # exited predict.py rc=1. An invalid prediction is scored 100.
    #
    # If the threshold leaves implausibly little foreground, the volume is not
    # background-dominated and the honest answer is that all of it is content.
    # 0.5% is far below any real brain (our 494 run 11-14%, and even a very large
    # field of view stays well above 1%), so this cannot fire on real input.
    if float((arr > thr).mean()) < 0.005:
        return float(arr.min()) - 1.0
    return thr


def center_in_box(arr, shape=SHAPE, fill=AIR, mask=None):
    """Centre the brain's bounding box inside a fixed `shape` box, padding with air.

    Centring on the BRAIN rather than on the image grid removes the residual
    head-position variation between cases, which would otherwise be a nuisance
    factor the position-encoded ViT has to spend capacity undoing.

    `mask` lets the caller supply a foreground mask derived from the NATIVE
    intensities (see `background_threshold`). Without it the fallback is the old
    `arr > AIR` test, which is only valid when background normalized to exactly -1.
    """
    m = (arr > AIR) if mask is None else mask
    if not m.any():
        # Never raise: predict.py exiting non-zero is scored as an invalid prediction
        # (100), whereas centring on the full grid merely gives a poor one. If there is
        # no foreground to centre on, the whole grid is the best available bounding box.
        m = np.ones_like(arr, dtype=bool)
    out = np.full(shape, fill, dtype=np.float32)
    src, dst = [], []
    for ax in range(3):
        idx = np.where(m.any(axis=tuple(a for a in range(3) if a != ax)))[0]
        lo, hi = int(idx.min()), int(idx.max()) + 1
        c, want = (lo + hi) // 2, shape[ax]
        s0 = max(0, c - want // 2)
        s1 = min(arr.shape[ax], s0 + want)
        s0 = max(0, s1 - want)
        d0 = (want - (s1 - s0)) // 2
        src.append(slice(s0, s1))
        dst.append(slice(d0, d0 + (s1 - s0)))
    out[tuple(dst)] = arr[tuple(src)]
    return out


TARGET_SPACING = 1.0


def load_standardized(path, target_spacing=TARGET_SPACING):
    """NIfTI path -> (array resampled to `target_spacing` mm isotropic in RAS, native spacing).

    THIS IS THE BUG THAT COST VALIDATION ATTEMPT 1 (MAE 34.5, r 0.215).

    The finetuning set is uniformly 176x256x256 at 1.0 mm isotropic RAS, because it
    was delivered as SynthSR-style reconstructions. So the original code placed the
    *native voxel* array straight into the fixed 160x192x176 **voxel** box and
    resampled nothing -- correct, by accident, for every case we could test against.

    The validation and test sets are NOT delivered that way. Per the FOMO26 FAQ they
    get "RAS + skull-strip with SynthSeg" only, over clinical acquisitions whose
    native slice thickness the design doc puts at ~3.9 mm. Feeding those through a
    voxel-indexed box makes the brain occupy the wrong physical extent entirely.
    Measured on sub-001 (true age 72), morphometry member alone:

        1x1x1.0 mm (as trained)   brain fills 22.8% of the box  ->  55.5
        1x1x2.0 mm                            11.6%             ->  84.3
        1x1x3.9 mm                             6.0%             -> 128.6
        1x1x5.0 mm                             4.6%             -> 144.9
        0.9x0.9x3.9 mm (clinical)              5.2%             -> 130.2

    Clamped to [5, 100], those become ~100, and a test cohort with mean age ~47
    scores about 53 MAE. We measured 34.5, i.e. roughly half the cases were wrecked
    -- consistent with a mix of near-isotropic and thick-slice acquisitions.

    Two properties make this fix safe without refitting anything:

      * it is an EXACT IDENTITY on 1 mm isotropic RAS input, so every number
        measured on the finetuning set still holds and the fitted ridge
        coefficients remain valid;
      * `as_closest_canonical` guarantees RAS, which `LR_AXIS = 0` (the flip axis
        for TTA) silently assumed and never verified.

    Returns the resampled array AND the native spacing, so callers can log it --
    a per-case record of input geometry is what would have caught this immediately.
    """
    import nibabel as nib
    import torch
    import torch.nn.functional as F

    img = nib.as_closest_canonical(nib.load(str(path)))     # -> RAS, identity if already RAS
    arr = np.asanyarray(img.dataobj, dtype=np.float32)
    while arr.ndim > 3:
        arr = arr[..., 0]
    native = tuple(float(v) for v in img.header.get_zooms()[:3])

    # Non-finite voxels -- a NaN-masked skull-strip, or a corrupted volume. These do
    # NOT raise. They propagate silently through the resample, through both members
    # and the blend, and `np.clip(nan, lo, hi)` is nan, so `predict.py` wrote the
    # literal string "nan" to the output file and exited 0 -- past the try/except
    # fallback, which only catches exceptions. MEASURED on a clean fixture: NaNs in
    # the background, 50 NaNs inside the brain, and a single +inf ALL produced "nan".
    # Scoring treats an unparseable prediction as 100, against ~13.6 for emitting the
    # cohort mean, so one such case costs more than the entire calibration gains.
    #
    # nan -> 0 is a RECOVERY, not merely a guard: background is exactly 0 across all
    # 494 cases, so a NaN-masked strip round-trips to the volume we would have been
    # given anyway. +-inf -> 0 treats an unusable voxel as background. Guarded by the
    # `isfinite` test so the ordinary path is untouched and bit-identical.
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        print(f"WARNING: {n_bad} non-finite voxels in {path}; replaced with 0",
              file=__import__("sys").stderr)

    if max(abs(s - target_spacing) for s in native) > 1e-3:
        out_shape = tuple(max(1, int(round(n * s / target_spacing)))
                          for n, s in zip(arr.shape, native))
        t = torch.from_numpy(np.ascontiguousarray(arr))[None, None]
        arr = F.interpolate(t, size=out_shape, mode="trilinear",
                            align_corners=False)[0, 0].numpy()
    return arr, native


def prepare_volume(path, shape=SHAPE):
    """NIfTI path -> (shape) float32 in [-1, 1], 1 mm isotropic, brain-centred, air-padded."""
    arr, _ = load_standardized(path)
    return center_in_box(percentile_norm(arr), shape,
                         mask=arr > background_threshold(arr))


def build_cache(root=ROOT, cache_dir=CACHE, shape=SHAPE, workers=12, force=False):
    """Materialize the whole set into one fp16 memmap. Returns (recs, path)."""
    from concurrent.futures import ProcessPoolExecutor

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = "x".join(str(s) for s in shape)
    vol_path = cache_dir / f"vols_{tag}_f16.npy"
    meta_path = cache_dir / f"meta_{tag}.json"

    recs = find_cases(root)
    if vol_path.is_file() and meta_path.is_file() and not force:
        meta = json.loads(meta_path.read_text())
        if meta["subjects"] == [r["subject"] for r in recs]:
            return recs, vol_path
    tmp = vol_path.with_suffix(".tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                   shape=(len(recs), *shape))
    with ProcessPoolExecutor(workers) as ex:
        for i, v in enumerate(ex.map(prepare_volume, [r["path"] for r in recs], chunksize=4)):
            mm[i] = v.astype(np.float16)
            if i % 50 == 0:
                print(f"  cached {i}/{len(recs)}", flush=True)
    mm.flush()
    del mm
    os.replace(tmp, vol_path)
    meta_path.write_text(json.dumps({
        "shape": list(shape),
        "subjects": [r["subject"] for r in recs],
        "ages": [r["age"] for r in recs],
    }))
    return recs, vol_path


def load_all(root=ROOT, cache_dir=CACHE, shape=SHAPE, mmap=True):
    """-> (recs, volumes (N,*shape) fp16, ages (N,) float32, cohort (N,) int)."""
    recs, vol_path = build_cache(root, cache_dir, shape)
    vols = np.load(vol_path, mmap_mode="r" if mmap else None)
    ages = np.array([r["age"] for r in recs], dtype=np.float32)
    return recs, vols, ages, cohort_of(recs)


def cohort_of(recs):
    """Cohort index from the subject number.

    The subject index encodes cohort in this release (measured): sub-001..200 are
    the older Boston/MGH block (mean age 59.2), sub-201..494 the younger addition
    (mean 35.6). Age correlates with subject index at r = -0.61, so a contiguous
    or index-ordered split leaks badly -- and the A/B transfer between these two
    blocks is the only local protocol that predicts the leaderboard.
    """
    return np.array([0 if int(r["subject"].split("-")[1]) <= 200 else 1 for r in recs],
                    dtype=int)


if __name__ == "__main__":
    recs, vols, ages, coh = load_all()
    print(f"{len(recs)} cases, volumes {vols.shape} {vols.dtype}")
    print(f"age {ages.min():.0f}-{ages.max():.0f} mean {ages.mean():.1f} sd {ages.std():.1f}")
    for c in (0, 1):
        m = coh == c
        print(f"  cohort {c}: n={m.sum()} mean age {ages[m].mean():.1f}")
