#!/usr/bin/env python3
"""Pre-resample a seg task to a fixed target spacing, once, to disk.

Why: matching nnU-Net's AMOS geometry means 0.685 mm in-plane, which is 3.6x the voxels
of the 1.5 mm-iso benchmark (54 Mvox vs 15 Mvox per volume, measured). Resampling that on
the fly costs 5.5 s per volume per cache miss and 0.42 GB per cached volume; doing it once
to disk removes both.

Writes, per case, into `--out`:
    <id>_img.nii    int16 RAW HU, resampled          (~108 MB at AMOS/0.685mm)
    <id>_lab.nii    uint8/uint16 labels, resampled   (~54 MB)
    manifest.csv    id,image,label,label_native,group
    meta.json       provenance + per-case separate-z decisions

Uncompressed .nii so nibabel can memory-map it, and int16 HU rather than normalised
floats so the normalisation can be changed later without re-resampling (the CT window is
an unclipped affine map, so it commutes with interpolation exactly).

Resampling is `resample_nnunet.resample_to_spacing`, which is bit-identical to nnU-Net's
own implementation (see tests/test_resample_nnunet.py): image order-3 spline in-plane +
order-0 along the slice axis, label one-hot order-1 + argmax, separate-z decided per
volume from its own spacing.

`label_native` keeps the ORIGINAL label path so native-resolution Dice is still scored on
the raw GT grid (run_seg's `_to_native` prefers it) -- otherwise pre-resampling would
silently change the eval protocol.

    PYTHONPATH=. ./env/bin/python tools/preresample_seg.py --task amos300_seg \
        --pixdim 0.6845703125 0.6845703125 2.0 --workers 6

Order/ids/groups are preserved exactly, so `group_split(cases, seed=0)` yields the same
split as the original task (asserted by --verify-split).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dinov3.eval.medical.seg.resample_nnunet import resample_to_spacing  # noqa: E402
from dinov3.eval.medical.seg.tasks_seg import get_seg_task  # noqa: E402

# Dataset / repo roots are machine specific; override via the environment.
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")


def _load_ras(path):
    """Load -> (1,X,Y,Z) float array in RAS, plus its affine. Same orientation code path
    as the training pipeline (MONAI Orientationd axcodes='RAS')."""
    from monai.transforms import LoadImage, EnsureChannelFirst, Orientation
    t = LoadImage(image_only=True)(str(path))
    t = EnsureChannelFirst()(t)
    t = Orientation(axcodes="RAS")(t)
    return np.asarray(t.as_tensor(), dtype=np.float64), np.asarray(t.affine, dtype=np.float64)


def _spacing_from_affine(affine) -> np.ndarray:
    return np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(0))


def _resampled_affine(affine, old_shape, new_shape) -> np.ndarray:
    """Affine of the resampled grid.

    The resampling maps new index i to old index `s*(i+0.5)-0.5` with s = old/new
    (align_corners=False), i.e. old = s*i + (s-1)/2. Composing that with the original
    affine keeps world coordinates exact, which is what lets `_to_native` map a
    prediction back onto the untouched GT grid. `s` uses the ACTUAL shape ratio, not the
    requested spacing ratio, because compute_new_shape rounds.
    """
    s = np.asarray(old_shape, dtype=np.float64) / np.asarray(new_shape, dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = np.diag(s)
    m[:3, 3] = (s - 1.0) / 2.0
    return np.asarray(affine, dtype=np.float64) @ m


def _union_bbox(a, b):
    return tuple(slice(min(x.start, y.start), max(x.stop, y.stop)) for x, y in zip(a, b))


def _label_bbox(lab: np.ndarray):
    sl = []
    for ax in range(3):
        idx = np.where((lab > 0).any(axis=tuple(i for i in range(3) if i != ax)))[0]
        sl.append(slice(0, 0) if len(idx) == 0 else slice(int(idx[0]), int(idx[-1]) + 1))
    return tuple(sl)


def _body_bbox(hu: np.ndarray, threshold: float, margin: int = 2):
    """Slices of the bounding box of everything denser than `threshold` HU.

    Replaces the pipeline's `CropForegroundd`, for two reasons. (1) It has to happen
    somewhere: uncropped, an AMOS volume at 0.685 mm is 84 Mvox = 672 MB per cached
    volume as float32 image+label. (2) The pipeline's default `select_fn = img > 0` is
    threshold-free only by accident -- on the old percentile normalisation it landed at
    HU -104..-539 (case-dependent), and under the CT window it would land at HU -1000,
    i.e. a near no-op. An explicit HU threshold is predictable: -900 keeps lung
    parenchyma (-700..-900) and everything denser, discarding only surrounding air.

    nnU-Net does NOT crop AMOS CT (its crop_to_nonzero is a verified no-op on HU data),
    so this is a deliberate deviation, in the same direction the pipeline already went.
    """
    mask = hu > threshold
    sl = []
    for ax in range(3):
        proj = mask.any(axis=tuple(i for i in range(3) if i != ax))
        idx = np.where(proj)[0]
        if len(idx) == 0:                            # empty -> keep the whole axis
            sl.append(slice(0, mask.shape[ax]))
        else:
            sl.append(slice(max(0, int(idx[0]) - margin),
                            min(mask.shape[ax], int(idx[-1]) + 1 + margin)))
    return tuple(sl)


def _process(args):
    case, out_dir, pixdim, case_id, crop_hu = args
    import nibabel as nib

    img_p = Path(out_dir) / f"{case_id}_img.nii"
    lab_p = Path(out_dir) / f"{case_id}_lab.nii"
    if img_p.is_file() and lab_p.is_file():          # restart-safe
        # report the shape from the header too, so meta.json's stats stay correct after a
        # partial re-run rather than describing only the newly written cases
        return dict(id=case_id, status="exists", image=str(img_p), label=str(lab_p),
                    new_shape=[int(x) for x in nib.load(str(img_p)).shape])

    t0 = time.time()
    img, aff = _load_ras(case["image"])
    lab, laff = _load_ras(case["label"])
    if img.shape[1:] != lab.shape[1:]:
        return dict(id=case_id, status="shape-mismatch",
                    detail=f"image {img.shape[1:]} vs label {lab.shape[1:]}")

    cur = _spacing_from_affine(aff)
    new_img, dsz, ax = resample_to_spacing(img, cur, pixdim, is_seg=False)
    new_lab, _, _ = resample_to_spacing(np.rint(lab), cur, pixdim, is_seg=True)
    new_shape = new_img.shape[1:]
    out_aff = _resampled_affine(aff, img.shape[1:], new_shape)

    if crop_hu is not None:
        # Union with the label's own bbox so the crop can NEVER clip annotation. Needed on
        # real data: 4 of 300 AMOS cases (0283/0313/0326/0325) have 10-952 GT voxels of
        # aorta/adrenal/bladder sitting in air at HU ~= -1000 beyond the posterior body
        # edge -- annotation bleed. Dropping them would shrink the Dice denominator and
        # stop matching nnU-Net, which does not crop at all.
        sl = _union_bbox(_body_bbox(new_img[0], crop_hu), _label_bbox(new_lab[0]))
        fg_before = int((new_lab[0] > 0).sum())
        new_img = new_img[(slice(None), *sl)]
        new_lab = new_lab[(slice(None), *sl)]
        if int((new_lab[0] > 0).sum()) != fg_before:  # invariant, must hold by construction
            return dict(id=case_id, status="crop-lost-label",
                        detail=f"{fg_before - int((new_lab[0] > 0).sum())} GT voxels dropped")
        out_aff = out_aff.copy()                      # origin shifts with the crop
        out_aff[:3, 3] += out_aff[:3, :3] @ np.array([s.start for s in sl], dtype=np.float64)
        cropped_shape = new_img.shape[1:]
    else:
        cropped_shape = new_shape

    lab_dtype = np.uint8 if float(np.nanmax(new_lab)) <= 255 else np.uint16

    ni = nib.Nifti1Image(np.rint(new_img[0]).astype(np.int16), out_aff)
    ni.header.set_slope_inter(1, 0)                  # get_fdata() returns exact HU
    nib.save(ni, str(img_p))
    nl = nib.Nifti1Image(new_lab[0].astype(lab_dtype), out_aff)
    nl.header.set_slope_inter(1, 0)
    nib.save(nl, str(lab_p))

    return dict(id=case_id, status="ok", image=str(img_p), label=str(lab_p),
                old_shape=list(map(int, img.shape[1:])),
                resampled_shape=list(map(int, new_shape)),
                new_shape=list(map(int, cropped_shape)),
                old_spacing=[round(float(x), 6) for x in cur],
                separate_z=bool(dsz), lowres_axis=(None if ax is None else int(ax)),
                labels=sorted(int(v) for v in np.unique(new_lab)), seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="amos300_seg")
    ap.add_argument("--pixdim", type=float, nargs=3, required=True,
                    metavar=("X", "Y", "Z"),
                    help="target spacing in RAS order (in-plane, in-plane, slice)")
    ap.add_argument("--out", default=None, help="default $DATA_ROOT/_resampled/<task>_<spacing>")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases (smoke test)")
    ap.add_argument("--crop_hu", type=float, default=-900.0,
                    help="crop to the bbox of voxels above this HU (replaces the pipeline's "
                         "CropForegroundd; -900 keeps lung and denser, drops surrounding air). "
                         "Pass 'nan' to disable and keep the full resampled grid.")
    ap.add_argument("--verify-split", action="store_true",
                    help="assert group_split on the new manifest reproduces the original split")
    args = ap.parse_args()

    ts = get_seg_task(args.task)
    cases = ts.build()
    if args.limit:
        cases = cases[:args.limit]
    tag = "x".join(f"{p:g}" for p in args.pixdim)
    out_dir = Path(args.out or f"{DATA_ROOT}/_resampled/{ts.name}_{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ids must be stable and unique; the manifest's own id column is the case/patient key
    ids, seen = [], {}
    for c in cases:
        base = c.get("group") or Path(c["image"]).name.split(".")[0]
        n = seen.get(base, 0)
        seen[base] = n + 1
        ids.append(base if n == 0 else f"{base}__{n}")

    print(f"task={ts.name}  cases={len(cases)}  target spacing={args.pixdim} (RAS order)")
    print(f"out={out_dir}  workers={args.workers}")

    crop_hu = None if np.isnan(args.crop_hu) else float(args.crop_hu)
    print(f"body crop: {'disabled' if crop_hu is None else f'bbox of HU > {crop_hu:g}'}")
    jobs = [(cases[i], str(out_dir), tuple(args.pixdim), ids[i], crop_hu)
            for i in range(len(cases))]
    recs, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_process, j): j[3] for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            recs[r["id"]] = r
            if r["status"] not in ("ok", "exists"):
                print(f"  [{k}/{len(jobs)}] {r['id']}: {r['status']} {r.get('detail','')}")
            elif k % 25 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"  [{k}/{len(jobs)}] {el/60:.1f} min elapsed, "
                      f"eta {el/k*(len(jobs)-k)/60:.1f} min", flush=True)

    bad = [r for r in recs.values() if r["status"] not in ("ok", "exists")]
    written = [r for r in recs.values() if r["status"] in ("ok", "exists")]

    # manifest in the ORIGINAL case order so group_split() is unchanged
    man = out_dir / "manifest.csv"
    with open(man, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "image", "label", "label_native", "group"])
        w.writeheader()
        for i, c in enumerate(cases):
            r = recs.get(ids[i])
            if not r or r["status"] not in ("ok", "exists"):
                continue
            w.writerow({"id": ids[i], "image": r["image"], "label": r["label"],
                        "label_native": c["label"], "group": c["group"]})

    sized = [r for r in written if "new_shape" in r]
    meta = {
        "task": ts.name, "target_spacing_ras": list(args.pixdim), "n_cases": len(cases),
        "n_written": len(written), "n_failed": len(bad),
        "resampling": "nnU-Net separate-z (image order3/order_z0, label onehot order1/order_z0)",
        "image_dtype": "int16 raw HU", "note": "normalisation is applied at load time, not baked in",
        # only cases resampled in THIS run record the decision (a restart reports "exists")
        "separate_z_cases": sum(1 for r in written if r.get("separate_z")),
        "separate_z_known_for": sum(1 for r in written if "separate_z" in r),
        "median_new_shape": (list(map(int, np.median([r["new_shape"] for r in sized], axis=0)))
                             if sized else None),
        "failures": [{k: r[k] for k in ("id", "status", "detail") if k in r} for r in bad],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    gb = sum(os.path.getsize(p) for p in out_dir.glob("*.nii")) / 2**30
    print(f"\nwrote {len(written)}/{len(cases)} cases, {gb:.1f} GB -> {man}")
    if sized:
        print(f"median resampled shape {meta['median_new_shape']} (over {len(sized)} cases)  "
              f"separate-z used on {meta['separate_z_cases']}/{meta['separate_z_known_for']} "
              f"of the cases resampled in this run")
    if bad:
        print(f"FAILED {len(bad)}: {[(r['id'], r['status']) for r in bad][:10]}")

    if args.verify_split:
        from dinov3.eval.medical.probe.run import group_split
        from dinov3.eval.medical.seg.tasks_seg import _manifest_cases
        new_cases = _manifest_cases(str(man))
        a = group_split(cases, 0, kind="seg")
        b = group_split(new_cases, 0, kind="seg")
        same = all(
            [cases[i]["group"] for i in a[k]] == [new_cases[i]["group"] for i in b[k]]
            for k in range(3))
        print(f"split identical to {ts.name}: {same}  "
              f"(train/val/test {[len(x) for x in b]})")
        if not same:
            raise SystemExit("SPLIT MISMATCH -- results would not be comparable")


if __name__ == "__main__":
    main()
