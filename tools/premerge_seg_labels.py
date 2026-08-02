"""Merge per-structure segmentation masks into single multi-class label volumes.

TotalSegmentator: 104 binary <organ>.nii.gz per case -> combined uint8 label.
HaN-Seg:          30 <case>_OAR_<name>.seg.nrrd per case -> combined uint8 label.

Class index = position in the SORTED structure-name list (fixed across cases), so
label k means the same structure everywhere. Combined labels + the name->index map
are written under <root>/combined/. Idempotent; skips existing outputs.

  ./env/bin/python tools/premerge_seg_labels.py --task totalseg --n 120
  ./env/bin/python tools/premerge_seg_labels.py --task hanseg
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import nibabel as nib
import SimpleITK as sitk

# Dataset / repo roots are machine specific; override via the environment.
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")

TS_ROOT = f"{DATA_ROOT}/original_gt/ts/Totalsegmentator_dataset"
HAN_ROOT = f"{DATA_ROOT}/original_gt/hanseg/HaN-Seg/set_1"


def _struct_names_totalseg():
    ref = sorted(glob.glob(f"{TS_ROOT}/s0000/segmentations/*.nii.gz"))
    return sorted(os.path.basename(x)[:-7] for x in ref)


def _oar_names_hanseg():
    names = set()
    for f in glob.glob(f"{HAN_ROOT}/case_*/*_OAR_*.seg.nrrd"):
        b = os.path.basename(f)
        names.add(b.split("_OAR_", 1)[1][:-9])   # strip 'case_XX_OAR_' and '.seg.nrrd'
    return sorted(names)


def merge_totalseg(n):
    names = _struct_names_totalseg()
    name2idx = {nm: i + 1 for i, nm in enumerate(names)}
    outdir = Path(TS_ROOT).parent / "combined"
    outdir.mkdir(exist_ok=True)
    json.dump({"classes": ["background"] + names}, open(outdir / "classes.json", "w"), indent=2)
    cases = sorted(d for d in glob.glob(f"{TS_ROOT}/s*") if os.path.isdir(d))[:n]
    for k, cdir in enumerate(cases):
        case = os.path.basename(cdir)
        out = outdir / f"{case}.nii.gz"
        if out.is_file():
            continue
        segdir = Path(cdir) / "segmentations"
        ref = None
        combined = None
        for nm in names:
            f = segdir / f"{nm}.nii.gz"
            if not f.is_file():
                continue
            img = nib.load(str(f))
            if ref is None:
                ref = img
                combined = np.zeros(img.shape, dtype=np.uint8)
            combined[np.asarray(img.dataobj) > 0] = name2idx[nm]
        nib.save(nib.Nifti1Image(combined, ref.affine), str(out))
        print(f"  [{k+1}/{len(cases)}] {case} -> {out.name}", flush=True)
    print(f"TotalSeg: {len(cases)} cases, {len(names)} classes -> {outdir}")


def merge_hanseg(n):
    names = _oar_names_hanseg()
    name2idx = {nm: i + 1 for i, nm in enumerate(names)}
    outdir = Path(HAN_ROOT).parent / "combined"
    outdir.mkdir(exist_ok=True)
    json.dump({"classes": ["background"] + names}, open(outdir / "classes.json", "w"), indent=2)
    cases = sorted(d for d in glob.glob(f"{HAN_ROOT}/case_*") if os.path.isdir(d))[:n]
    for k, cdir in enumerate(cases):
        case = os.path.basename(cdir)
        out = outdir / f"{case}.nii.gz"
        if out.is_file():
            continue
        ref = combined = None
        for f in sorted(glob.glob(f"{cdir}/*_OAR_*.seg.nrrd")):
            nm = os.path.basename(f).split("_OAR_", 1)[1][:-9]
            img = sitk.ReadImage(f)
            arr = sitk.GetArrayFromImage(img)
            if ref is None:
                ref = img
                combined = np.zeros(arr.shape, dtype=np.uint8)
            combined[arr > 0] = name2idx[nm]
        out_img = sitk.GetImageFromArray(combined)
        out_img.CopyInformation(ref)
        sitk.WriteImage(out_img, str(out))
        print(f"  [{k+1}/{len(cases)}] {case} -> {out.name}", flush=True)
    print(f"HaN-Seg: {len(cases)} cases, {len(names)} classes -> {outdir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["totalseg", "hanseg"])
    ap.add_argument("--n", type=int, default=100000)
    a = ap.parse_args()
    (merge_totalseg if a.task == "totalseg" else merge_hanseg)(a.n)
