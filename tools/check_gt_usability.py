#!/usr/bin/env python
"""
Final usability check: for each downloaded original-GT dataset, can we form
(CADS image, GT mask) training pairs where the mask is a voxel labelmap on the SAME
grid as the image? Samples a few cases per dataset and reports:

  - pairing: does each CADS image have a matching GT file (by id)?
  - shape:   does the GT voxel grid equal the CADS image grid?
  - content: do labeled voxels land on body (HU > -400)? (catches L-R / axis flips
             even when the shape matches, since a mirrored mask falls into air)
  - verdict + the specific action needed.

Usage: ./env/bin/python tools/check_gt_usability.py [--n 5]
"""
import argparse, glob, os, re
import numpy as np, nibabel as nib
import os

# Dataset / repo roots are machine specific; override via the environment.
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")

C = f"{DATA_ROOT}/CADS-dataset"
G = f"{DATA_ROOT}/original_gt"


def first(paths):
    return sorted(paths)[0] if paths else None


# id -> gt path resolvers for the voxel-labelmap datasets
def r_amos(k):   return f"{G}/amos/amos22/labelsTr/{k}.nii.gz"
def r_bcv(k):    return f"{G}/bcv/RawData/Training/label/label{k}.nii.gz"
def r_kits(k):   return first(glob.glob(f"{G}/kits21/**/case_{k}/aggregated_MAJ_seg.nii.gz", recursive=True))
def r_ribf(k):   return first(glob.glob(f"{G}/ribfrac/**/{k}-label.nii.gz", recursive=True))
def r_verse(k):  return first(glob.glob(f"{G}/verse/**/{k}_*_msk.nii.gz", recursive=True))
def r_lidc(k):   return f"{G}/lidc/derived/masks/{k}_nodule_mask.nii.gz"
def r_ts(k):     return first(glob.glob(f"{G}/ts/**/{k}/segmentations/liver.nii.gz", recursive=True))  # probe one structure

# dataset -> (cads image glob, id-from-image-filename, gt resolver, kind, note)
DS = {
 "amos":    (f"{C}/0038_amos/images/*.nii.gz",        r"(amos_\d+)_0000",        r_amos,  "labelmap"),
 "bcv":     (f"{C}/0005_bcv_abdomen/images/*.nii.gz", r"img(\d+)_0000",          r_bcv,   "labelmap"),
 "kits21":  (f"{C}/0003_kits21/images/*.nii.gz",      r"KITScase_(\d+)_0000",    r_kits,  "labelmap"),
 "ribfrac": (f"{C}/0013_ribfrac/images/*.nii.gz",     r"(RibFrac\d+)-image_0000",r_ribf,  "labelmap"),
 "verse":   (f"{C}/0010_verse/images/*.nii.gz",       r"(sub-[a-z0-9]+)_",       r_verse, "labelmap"),
 "lidc":    (f"{C}/0016_lidc/images/*.nii.gz",        r"_(1\.3\.6\.1\.4\.1\.14519\.[0-9.]+?)_0000", r_lidc, "labelmap"),
 "ts":      (f"{C}/0037_totalsegmentator/images/*.nii.gz", r"(s\d+)_0000",       r_ts,    "perstructure(104 binaries -> merge)"),
 "hanseg":  (f"{C}/0039_han_seg/images/*.nii.gz",     r"(case_\d+)_0000",        None,    "nrrd(.seg.nrrd -> convert)"),
 "chaos":   (f"{C}/0007_chaos/images/*.nii.gz",       r"(chaos_\d+)_0000",       None,    "png-per-slice(2D -> stack)"),
}


def hdr(p):
    n = nib.load(p); return tuple(n.shape[:3])


def content_ok(img_path, msk_path):
    """fraction of labeled voxels with HU > -400 (on body)."""
    im = nib.load(img_path); mk = nib.load(msk_path)
    if im.shape[:3] != mk.shape[:3]:
        return None
    v = np.asarray(im.dataobj, dtype=np.float32); m = np.asarray(mk.dataobj) > 0
    if m.sum() < 10:
        return -1.0
    return float((v[m] > -400).mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=5); a = ap.parse_args()
    print(f"{'dataset':9} {'pairs':>6} {'shape=':>7} {'content':>8}  verdict")
    print("-" * 78)
    for name, (cg, idre, resolve, kind) in DS.items():
        imgs = sorted(glob.glob(cg))
        rx = re.compile(idre)
        pairs = []
        for ip in imgs:
            m = rx.search(os.path.basename(ip))
            if not m:
                continue
            gp = resolve(m.group(1)) if resolve else None
            pairs.append((ip, gp))
        matched = [(i, g) for i, g in pairs if g and os.path.exists(g)]
        sample = matched[:a.n]

        if "labelmap" not in kind:  # format needs conversion; just report pairing
            print(f"{name:9} {len(matched):>3}/{len(pairs):<3} {'—':>7} {'—':>8}  NEEDS CONVERSION: {kind}")
            continue

        sm = ct = 0; conts = []
        for ip, gp in sample:
            try:
                if hdr(ip) == hdr(gp):
                    sm += 1
                    c = content_ok(ip, gp)
                    if c is not None:
                        conts.append(c)
                        if c > 0.7:
                            ct += 1
            except Exception:
                pass
        n = len(sample)
        cavg = f"{np.mean(conts):.2f}" if conts else "n/a"
        if kind.startswith("perstructure"):
            verdict = f"per-structure; probe shape {sm}/{n} — MERGE 104 binaries" + ("" if sm == n else " + geom")
        elif sm < n:
            verdict = "GRID MISMATCH -> resample/transpose to CADS grid"
        elif ct < n:
            verdict = "shape ok but labels land in AIR -> FLIP/orientation fix"
        else:
            verdict = "READY (aligned to CADS grid)"
        print(f"{name:9} {len(matched):>3}/{len(pairs):<3} {sm}/{n:<5} {cavg:>8}  {verdict}")


if __name__ == "__main__":
    main()
