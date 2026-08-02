#!/usr/bin/env python
"""
Normalize the downloaded original GT into uniform (image, label) training pairs with the
label map on the SAME voxel grid as its image. Writes:

  original_gt/_normalized/<dataset>/labels/<id>.nii.gz     # aligned integer label map
  original_gt/_normalized/<dataset>/manifest.csv           # id,image,label,fg_voxels,n_classes,content
  original_gt/_normalized/<dataset>/label_legend.csv       # (ts/hanseg) structure -> id

Images are NOT copied — the manifest points at the CADS image (or, for KiTS, the original
co-registered image). Alignment strategy per dataset (see DS):
  resample   : mask has a valid affine -> nearest-neighbor resample onto the CADS grid
               (idempotent when already aligned: amos/bcv; fixes LPS/RAS flips: verse/ribfrac)
  copy       : mask already built on the CADS grid (lidc)
  merge_ts   : 104 per-structure binaries -> one label map (TS geom) -> resample to CADS
  merge_hnrrd: 30 OAR .seg.nrrd (SimpleITK) -> label map resampled onto CADS grid
  pair_orig  : use the dataset's OWN co-registered image (kits: mask has null affine)

QC: fraction of foreground voxels landing on body (image HU > -400); flags < 0.5.

Usage:
  ./env/bin/python tools/normalize_gt.py --only amos,verse --limit 3   # validate
  ./env/bin/python tools/normalize_gt.py --only amos,bcv,lidc,verse,ribfrac,ts,hanseg
  ./env/bin/python tools/normalize_gt.py --only kits                   # after imaging lands
"""
import argparse, csv, glob, os, re, shutil
import numpy as np, nibabel as nib
from nibabel.processing import resample_from_to
import os

# Dataset / repo roots are machine specific; override via the environment.
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")

C = f"{DATA_ROOT}/CADS-dataset"
G = f"{DATA_ROOT}/original_gt"
OUT = f"{G}/_normalized"


def one(paths):
    paths = sorted(paths); return paths[0] if paths else None


# resolvers: id (from CADS image filename) -> source label path/dir
def lab_amos(i):   return f"{G}/amos/amos22/labelsTr/{i}.nii.gz"
def lab_bcv(i):    return f"{G}/bcv/RawData/Training/label/label{i}.nii.gz"
def lab_verse(i):  return one(glob.glob(f"{G}/verse/**/{i}_seg-vert_msk.nii.gz", recursive=True))
def lab_ribf(i):   return one(glob.glob(f"{G}/ribfrac/**/{i}-label.nii.gz", recursive=True))
def lab_lidc(i):   return f"{G}/lidc/derived/masks/{i}_nodule_mask.nii.gz"
def dir_ts(i):     return one(glob.glob(f"{G}/ts/**/{i}/segmentations", recursive=True))
def dir_hnrrd(i):  return one(glob.glob(f"{G}/hanseg/**/{i}", recursive=True))
def kits_case(i):  return one(glob.glob(f"{G}/kits21/**/case_{i}", recursive=True))

DS = {
 "amos":    dict(imgs=f"{C}/0038_amos/images/*.nii.gz",        idre=r"(amos_\d+)_0000",         mode="resample",    res=lab_amos),
 "bcv":     dict(imgs=f"{C}/0005_bcv_abdomen/images/*.nii.gz", idre=r"img(\d+)_0000",           mode="resample",    res=lab_bcv),
 "verse":   dict(imgs=f"{G}/verse/**/rawdata/**/*_ct.nii.gz",  idre=r"(.+)_ct\.nii\.gz$",       mode="native",      res=lab_verse),  # ORIGINAL img+mask, natively paired (CADS affines unreliable for ~1/3)
 "ribfrac": dict(imgs=f"{C}/0013_ribfrac/images/*.nii.gz",     idre=r"(RibFrac\d+)-image_0000", mode="resample",    res=lab_ribf),
 "lidc":    dict(imgs=f"{C}/0016_lidc/images/*.nii.gz",        idre=r"_(1\.3\.6\.1\.4\.1\.14519\.[0-9.]+?)_0000", mode="copy", res=lab_lidc),
 "ts":      dict(imgs=f"{C}/0037_totalsegmentator/images/*.nii.gz", idre=r"(s\d+)_0000",        mode="merge_ts",    res=dir_ts),
 "hanseg":  dict(imgs=f"{C}/0039_han_seg/images/*.nii.gz",     idre=r"(case_\d+)_0000",         mode="merge_hnrrd", res=dir_hnrrd),
 "kits":    dict(imgs=f"{C}/0003_kits21/images/*.nii.gz",      idre=r"KITScase_(\d+)_0000",     mode="pair_orig",   res=kits_case),
}


def content(cads_img_path, label_arr):
    v = np.asarray(nib.load(cads_img_path).dataobj, dtype=np.float32)
    fg = label_arr > 0
    return (int(fg.sum()), float((v[fg] > -400).mean()) if fg.sum() else float("nan"))


def aligned_resample(img, src_lab_path):
    lab = nib.load(src_lab_path)
    if lab.shape[:3] == img.shape[:3] and np.allclose(lab.affine, img.affine, atol=1e-3):
        return np.asarray(lab.dataobj)
    return np.asarray(resample_from_to(lab, img, order=0).dataobj)


def build_ts_legend():
    ref = one(glob.glob(f"{G}/ts/**/segmentations", recursive=True))
    names = sorted(os.path.basename(f)[:-7] for f in glob.glob(f"{ref}/*.nii.gz"))
    return {n: i + 1 for i, n in enumerate(names)}


def build_hanseg_legend():
    names = set()
    for f in glob.glob(f"{G}/hanseg/**/*OAR*.seg.nrrd", recursive=True):
        m = re.search(r"_OAR_(.+)\.seg\.nrrd$", os.path.basename(f))
        if m: names.add(m.group(1))
    return {n: i + 1 for i, n in enumerate(sorted(names))}


def merge_ts(img, seg_dir, name2id):
    files = sorted(glob.glob(f"{seg_dir}/*.nii.gz"))
    ref = nib.load(files[0]); lm = np.zeros(ref.shape[:3], np.uint8)
    for f in files:
        b = np.asarray(nib.load(f).dataobj) > 0
        lm[b] = name2id.get(os.path.basename(f)[:-7], 0)
    src = nib.Nifti1Image(lm, ref.affine)
    return np.asarray(resample_from_to(src, img, order=0).dataobj).astype(np.uint8)


def merge_hanseg(cads_img_path, case_dir, name2id):
    import SimpleITK as sitk
    cads = sitk.ReadImage(cads_img_path)
    lm = np.zeros(sitk.GetArrayFromImage(cads).shape, np.uint8)  # (z,y,x)
    for f in sorted(glob.glob(f"{case_dir}/*OAR*.seg.nrrd")):
        m = re.search(r"_OAR_(.+)\.seg\.nrrd$", os.path.basename(f))
        if not m: continue
        idx = name2id[m.group(1)]
        oar = sitk.ReadImage(f)
        rs = sitk.Resample(oar, cads, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        lm[sitk.GetArrayFromImage(rs) > 0] = idx
    return np.transpose(lm, (2, 1, 0))  # (z,y,x) -> (x,y,z) to match nibabel image array


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(k for k in DS if k != "kits"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    keys = [k.strip() for k in a.only.split(",")]

    for name in keys:
        if name not in DS:
            print(f"[{name}] unknown; skip"); continue
        cfg = DS[name]; rx = re.compile(cfg["idre"])
        odir = f"{OUT}/{name}"; os.makedirs(f"{odir}/labels", exist_ok=True)
        legend = None
        if cfg["mode"] == "merge_ts":     legend = build_ts_legend()
        if cfg["mode"] == "merge_hnrrd":  legend = build_hanseg_legend()
        if legend:
            with open(f"{odir}/label_legend.csv", "w", newline="") as fh:
                csv.writer(fh).writerows([("structure", "id")] + sorted(legend.items(), key=lambda x: x[1]))

        rows, done, nolab, low = [], 0, 0, 0
        imgs = sorted(glob.glob(cfg["imgs"], recursive=True))
        for ip in imgs:
            if a.limit and done >= a.limit: break
            m = rx.search(os.path.basename(ip))
            if not m: continue
            gid = m.group(1)
            src = cfg["res"](gid)
            if not src or not os.path.exists(src):
                nolab += 1; continue
            img = nib.load(ip)
            image_path = ip
            try:
                if cfg["mode"] == "resample":
                    arr = aligned_resample(img, src)
                elif cfg["mode"] == "native":
                    # original image + original mask (same BIDS grid) -> use as-is; resample only if
                    # shapes somehow differ. No dependence on CADS's (broken) re-converted affines.
                    lab = nib.load(src)
                    arr = (np.asarray(lab.dataobj) if lab.shape[:3] == img.shape[:3]
                           else np.asarray(resample_from_to(lab, img, order=0).dataobj))
                elif cfg["mode"] == "copy":
                    arr = np.asarray(nib.load(src).dataobj)
                elif cfg["mode"] == "merge_ts":
                    arr = merge_ts(img, src, legend)
                elif cfg["mode"] == "merge_hnrrd":
                    arr = merge_hanseg(ip, src, legend)
                elif cfg["mode"] == "pair_orig":
                    kimg = f"{src}/imaging.nii.gz"
                    if not os.path.exists(kimg):
                        nolab += 1; continue
                    image_path = kimg
                    img = nib.load(kimg)
                    arr = np.asarray(nib.load(f"{src}/aggregated_MAJ_seg.nii.gz").dataobj)
            except Exception as e:
                print(f"  [{name}] {gid} FAILED: {e}"); continue

            arr = arr.astype(np.uint8)
            out_lab = f"{odir}/labels/{gid}.nii.gz"
            nib.save(nib.Nifti1Image(arr, img.affine, img.header), out_lab)
            fg, ct = content(image_path, arr)
            if not np.isnan(ct) and ct < 0.5: low += 1
            rows.append(dict(id=gid, image=image_path, label=out_lab, fg_voxels=fg,
                             n_classes=int(len(np.unique(arr)) - 1), content=round(ct, 3) if not np.isnan(ct) else ""))
            done += 1
            if done % 100 == 0: print(f"  [{name}] {done} done")

        with open(f"{odir}/manifest.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["id", "image", "label", "fg_voxels", "n_classes", "content"])
            w.writeheader(); w.writerows(rows)
        cts = [r["content"] for r in rows if r["content"] != ""]
        print(f"[{name}] pairs={done}  no-label={nolab}  low-content(<0.5)={low}  "
              f"mean-content={np.mean(cts):.2f}" if cts else f"[{name}] pairs={done} no-label={nolab}")


if __name__ == "__main__":
    main()
