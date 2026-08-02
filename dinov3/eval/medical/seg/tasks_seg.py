"""Segmentation-task registry. Each build() returns cases {"image","label","group"}
with `image`/`label` pointing at actual .nii files, and a SegTaskSpec (n_classes,
class names, recommended pixdim/roi).
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, List, Tuple

from dinov3.eval.medical.probe.tasks import _parse_info_cfg, _resolve_nii, ACDC_ROOT


import json

# Dataset / repo roots are machine specific; override via the environment.
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")


@dataclass
class SegTaskSpec:
    name: str
    build: Callable[[], List[dict]]
    n_classes: int                    # incl. background (label 0)
    classes: List[str]
    pixdim: Tuple[float, float, float] = (1.5, 1.5, 1.5)
    roi: Tuple[int, int, int] = (96, 96, 96)
    binarize: bool = False            # map label>0 -> 1 (foreground vs bg)
    # spatial axes (into the RAS (D,H,W)=(L-R, A-P, S-I) volume) that are SAFE to
    # random-flip in training and to mirror at test time (p=0.5 per axis, as nnU-Net's
    # MirrorTransform does). A flip flips the LABEL with the image, so the pair stays
    # self-consistent; the risk is only that the model can no longer TELL a paired or
    # level-ordered class apart, which happens when the disambiguating anatomy falls
    # outside the patch. Measured on TotalSegmentator: L<->R flips gave femur_left 0.57
    # vs femur_right 0.05. So axis0=L<->R is restricted for whole-body tasks and
    # axis2=S<->I for level-ordered labels (vertebrae/ribs), while abdominal-organ tasks
    # (AMOS/BCV) and single-class ones (KiTS, ACDC) use all 3 like nnU-Net.
    flip_axes: Tuple[int, ...] = (1,)
    # "percentile" (per-volume 0.05/99.95 -> [-1,1], clip -- the historical default, and
    # the only sensible choice for MRI) or "ct_window" (clamp-free affine map of a fixed
    # HU window into [0,1], which is what pretraining actually did). See seg/data.py.
    normalization: str = "percentile"
    ct_window: Tuple[float, float] = (-1000.0, 400.0)
    # data on disk is already at `pixdim`, in RAS, and body-cropped (tools/preresample_seg.py)
    # -> skip Spacingd + CropForegroundd and keep cached volumes in their stored dtype.
    presampled: bool = False


# --------------------------------------------------------------------------- #
# ACDC cardiac segmentation: bg / RV / myocardium / LV (labels 0..3).
# ED+ES frames per patient; both image and *_gt are stored as DIRECTORIES holding
# one inner .nii on this disk copy -> resolve. group=patient (leak-free split).
# Very anisotropic (~10 slices) -> resample to isotropic 1.5mm in the pipeline.
# --------------------------------------------------------------------------- #
ACDC_SEG_CLASSES = ["background", "RV", "myocardium", "LV"]


def build_acdc_seg():
    root = Path(ACDC_ROOT)
    cases = []
    for pdir in sorted(root.glob("patient*")):
        cfg = pdir / "Info.cfg"
        if not cfg.is_file():
            continue
        info = _parse_info_cfg(cfg)
        for key in ("ED", "ES"):
            if key not in info:
                continue
            fr = int(float(info[key]))
            img = _resolve_nii(pdir / f"{pdir.name}_frame{fr:02d}.nii")
            lab = _resolve_nii(pdir / f"{pdir.name}_frame{fr:02d}_gt.nii")
            if img and lab:
                cases.append({"image": img, "label": lab, "group": pdir.name})
    return cases


# --------------------------------------------------------------------------- #
# BraTS 2023 Adult-Glioma (GLI) brain-tumor segmentation (official Synapse set).
# Multi-modal MRI (t1n/t1c/t2w/t2f); the
# DINO backbone is SINGLE-CHANNEL, so we feed ONE modality per case -- default
# FLAIR (t2f), the best single sequence for whole-tumor extent (swap with
# partial(build_brats_seg, modality="t1c") for enhancing-tumor emphasis). Labels
# are already contiguous 0=bg / 1=NCR (necrotic core) / 2=ED (edema) / 3=ET
# (enhancing) -> n_classes=4, no remap. Volumes are 1mm iso already -> pixdim=1.0.
# group=case id (one study per subject -> leak-free split). `brats_wt_seg`
# binarizes to whole-tumor for a single-number tumor Dice.
# --------------------------------------------------------------------------- #
BRATS_ROOT = f"{DATA_ROOT}/brats/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
BRATS_CLASSES = ["background", "NCR", "ED", "ET"]


def build_brats_seg(modality="t2f", root=BRATS_ROOT):
    root = Path(root)
    cases = []
    for d in sorted(root.glob("BraTS-GLI-*")):
        if not d.is_dir():
            continue
        b = d.name
        img = d / f"{b}-{modality}.nii.gz"
        lab = d / f"{b}-seg.nii.gz"
        if img.is_file() and lab.is_file():
            cases.append({"image": str(img), "label": str(lab), "group": b})
    return cases



# --------------------------------------------------------------------------- #
CADS_JSON = f"{DATA_ROOT}/CADS_dataset.json"
CADS_551_CLASSES = [
    "background", "spleen", "kidney_right", "kidney_left", "gallbladder", "liver",
    "stomach", "aorta", "inferior_vena_cava", "portal_splenic_vein", "pancreas",
    "adrenal_gland_right", "adrenal_gland_left", "lung_upper_lobe_left",
    "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right",
    "lung_lower_lobe_right",
]


def build_cads_organs_seg():
    entries = json.load(open(CADS_JSON))
    cases = []
    for e in entries:
        seg_dir = e.get("segmentation_dir")
        if not seg_dir:
            continue
        lab = Path(seg_dir) / f"{Path(seg_dir).name}_part_551.nii.gz"
        if lab.is_file() and Path(e["image"]).is_file():
            cases.append({"image": e["image"], "label": str(lab), "group": Path(seg_dir).name})
    return cases


# =========================================================================== #
# REAL manual-GT segmentation, standardized under
#   $DATA_ROOT/original_gt/_normalized/<dataset>/
#     labels/<id>.nii.gz            single-file multiclass labels
#     manifest.csv                  id,image,label,fg_voxels,n_classes,content
#     label_legend.csv (some)       structure,id
# The manifest's `image` path is already resolved (CADS copy or original), so one
# generic builder wires every dataset. (ACDC is MRI, not normalized -> own builder.)
# =========================================================================== #
NORM = f"{DATA_ROOT}/original_gt/_normalized"


def _manifest_cases(manifest, exclude=frozenset()):
    cases = []
    for r in csv.DictReader(open(manifest)):
        if r["id"] in exclude:
            continue
        if os.path.isfile(r["image"]) and os.path.isfile(r["label"]):
            # `group` overrides `id` as the split key when present (multi-frame datasets
            # like ACDC: several rows share one patient -> leak-free patient-level split).
            # CT manifests have no `group` column and their `id` is already the case/patient.
            c = {"image": r["image"], "label": r["label"],
                 "group": (r.get("group") or "").strip() or r["id"]}
            # pre-resampled manifests carry the ORIGINAL label path so native-resolution
            # Dice is still scored on the untouched GT grid (run_seg._to_native)
            if (r.get("label_native") or "").strip():
                c["label_native"] = r["label_native"]
            cases.append(c)
    return cases


def _legend_classes(legend, n_total):
    """['background', name_1, ...] from a <structure,id> legend (ids 1-based);
    generic 'c<i>' where a name is missing / no legend file."""
    names = {}
    if os.path.isfile(legend):
        for r in csv.DictReader(open(legend)):
            names[int(r["id"])] = r["structure"]
    return ["background"] + [names.get(i, f"c{i}") for i in range(1, n_total)]


def _seg(dataset, n_classes, classes=None, binarize=False, name=None,
         pixdim=(1.5, 1.5, 1.5), roi=(96, 96, 96), flip_axes=(1,), exclude=frozenset()):
    """SegTaskSpec from a _normalized dataset dir (manifest + optional legend)."""
    if classes is None:
        classes = _legend_classes(f"{NORM}/{dataset}/label_legend.csv", n_classes)
    return SegTaskSpec(name or f"{dataset}_seg",
                       partial(_manifest_cases, f"{NORM}/{dataset}/manifest.csv", exclude=exclude),
                       n_classes=n_classes, classes=classes, pixdim=pixdim, roi=roi,
                       binarize=binarize, flip_axes=flip_axes)


# LIDC nodule masks whose geometry passed the locked-IJ regeneration but were flagged by the
# lung-air-shell QC (frac of a 3-vox shell that is lung air < 0.5) as not clearly intrapulmonary
# — ambiguous/low-confidence GT (juxtapleural/mediastinal or noisy low-dose scans). Excluded
# from lidc_seg to keep the benchmark on unambiguous nodules. See tools/lidc_xml_to_gt.py QC and
# work_dir/lidc_qc/4_flagged12.png. Trim this set if any prove to be valid on manual review.
LIDC_EXCLUDE = frozenset({
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.219349715895470349269596532320",  # air 0.01
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.964952370561266624992539111877",  # air 0.01
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.282512043257574309474415322775",  # air 0.03
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.312127933722985204808706697221",  # air 0.09
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.144883090372691745980459537053",  # air 0.14
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.478062284228419671253422844986",  # air 0.33
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.943403138251347598519939390311",  # air 0.34
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.309672797925724868457151381131",  # air 0.35
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.242761658169703141430370511586",  # air 0.45
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.897684031374557757145405000951",  # air 0.46
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.122621219961396951727742490470",  # air 0.48
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.133378195429627807109985347209",  # air 0.49
})


AMOS_CLASSES = ["background", "spleen", "kidney_right", "kidney_left", "gallbladder",
                "esophagus", "liver", "stomach", "aorta", "inferior_vena_cava",
                "pancreas", "adrenal_gland_right", "adrenal_gland_left", "duodenum",
                "bladder", "prostate_uterus"]
BCV_CLASSES = ["background", "spleen", "kidney_right", "kidney_left", "gallbladder",
               "esophagus", "liver", "stomach", "aorta", "inferior_vena_cava",
               "portal_splenic_vein", "pancreas", "adrenal_gland_right", "adrenal_gland_left"]
KITS_CLASSES = ["background", "kidney", "tumor", "cyst"]
VERSE_CLASSES = (["background"] + [f"C{i}" for i in range(1, 8)] + [f"T{i}" for i in range(1, 13)]
                 + [f"L{i}" for i in range(1, 7)] + ["sacrum", "cocc", "T13"])  # 29


REGISTRY = {
    # MRI cardiac (not in _normalized) — own builder. No laterality/level pairs -> all
    # flips safe. Very anisotropic (slice ~10mm); 1.5iso interpolates z heavily but
    # already works (~0.77); revisit with a thin-slab config later.
    "acdc_seg": SegTaskSpec("acdc_seg", build_acdc_seg, n_classes=4, classes=ACDC_SEG_CLASSES,
                            pixdim=(1.5, 1.5, 1.5), roi=(96, 96, 96), flip_axes=(0, 1, 2)),
    # MRI brain-tumor — BraTS 2023 GLI, single-modality (FLAIR) into single-channel backbone
    "brats_seg": SegTaskSpec("brats_seg", partial(build_brats_seg, modality="t2f"),
                             n_classes=4, classes=BRATS_CLASSES,
                             pixdim=(1.0, 1.0, 1.0), roi=(96, 96, 96)),
    "brats_wt_seg": SegTaskSpec("brats_wt_seg", partial(build_brats_seg, modality="t2f"),
                                n_classes=2, classes=["background", "whole_tumor"],
                                pixdim=(1.0, 1.0, 1.0), roi=(96, 96, 96), binarize=True),
    # CT, manifest-driven real GT. IMPORTANT axis convention: after Orientationd(RAS)
    # every volume is canonicalized to (R, A, S), so axis0/axis1 are ALWAYS in-plane
    # and axis2 is ALWAYS the through-plane (slice) axis. pixdim/roi are therefore
    # ordered (in-plane, in-plane, through-plane). We keep fine 1mm in-plane (recovers
    # small-structure detail, e.g. KiTS tumor/cyst) and leave the through-plane at ~its
    # native thick spacing (3-5mm) -> NO upsampling/fabrication, RAM & eval-cost bounded.
    # (Earlier specs wrote the coarse value FIRST, e.g. (2.5,1.5,1.5); after RAS that
    #  lands on axis0 = IN-PLANE, so it downsampled the fine in-plane detail and
    #  UPSAMPLED the slice axis -- the exact opposite of the intent. Fixed here.)
    #   AMOS/BCV: *_left/*_right organ pairs, but all 3 flips anyway -> matches nnU-Net,
    #     which mirrors (0,1,2) on this exact dataset and still scores 0.948/0.945 on the
    #     left/right kidneys. A mirrored volume is a self-consistent situs-inversus body,
    #     so laterality stays learnable from the adjacent asymmetric anatomy (liver vs
    #     spleen) -- which for abdominal organs is inside the patch. Was (1,2).
    #   TotalSegmentator/VerSe keep a restricted set: there the disambiguating anatomy is
    #     usually OUTSIDE the patch (measured: L<->R flips gave femur_left 0.57 vs
    #     femur_right 0.05) or the labels are level-ordered (vertebrae, ribs).
    #   KiTS: single "kidney" class, no pairs -> all 3 flips safe (like nnU-Net).
    # native medians (in-plane,in-plane,slice): amos [0.72,0.72,5.0] bcv [0.76,0.76,3.0]
    # kits [0.82,0.82,2.75].
    "amos_seg": _seg("amos", 16, AMOS_CLASSES, pixdim=(1.0, 1.0, 2.5),
                     roi=(128, 128, 128), flip_axes=(0, 1, 2)),
    # Full 300 labeled CT: 200 CADS-train + 100 official validation (imagesVa/labelsVa,
    # Zenodo 7155725). Same spec as amos_seg; larger pool -> group_split makes its own
    # leak-free split over all 300. (200-case amos_seg kept for the in-flight runs.)
    "amos300_seg": _seg("amos300", 16, AMOS_CLASSES, pixdim=(1.0, 1.0, 2.5),
                        roi=(128, 128, 128), flip_axes=(0, 1, 2)),
    # AMOS at nnU-Net's OWN geometry, for the head-to-head against the official baseline
    # (nnU-Net 0.8954 vs our 1.5mm-iso 0.8609 on the same 45 test cases). Everything here
    # mirrors Dataset703_AMOS300/nnUNetPlans 3d_fullres:
    #   spacing  [2.0, 0.6846, 0.6846] in nnU-Net's slice-first order -> RAS
    #            (0.6846, 0.6846, 2.0): native in-plane, slice axis 5.0 -> 2.0
    #   patch    [64, 192, 160] slice-first -> RAS roi (192, 160, 64). The 192/160 split
    #            is a planner VRAM artifact (both in-plane dims of their median shape are
    #            585), so the assignment to our two in-plane axes is arbitrary.
    #            480 ViT tokens vs 512 at 128^3; measured 34.7 GiB vs 36.9 GiB peak.
    #   norm     fixed CT window (nnU-Net's fingerprint window is (-986, 379); we use
    #            pretraining's (-1000, 400), within 1.5%), unclamped -> [0,1]
    #   resampling  nnU-Net's separate-z, applied offline by tools/preresample_seg.py:
    #            PYTHONPATH=. ./env/bin/python tools/preresample_seg.py \
    #                --task amos300_seg --pixdim 0.6845703125 0.6845703125 2.0
    # amos300_seg is left untouched so the 0.8609 baseline stays reproducible.
    "amos300_nnunet_seg": SegTaskSpec(
        "amos300_nnunet_seg",
        partial(_manifest_cases,
                f"{DATA_ROOT}/_resampled/amos300_seg_0.68457x0.68457x2/manifest.csv"),
        n_classes=16, classes=AMOS_CLASSES,
        pixdim=(0.6845703125, 0.6845703125, 2.0), roi=(192, 160, 64),
        flip_axes=(0, 1, 2), normalization="ct_window", ct_window=(-1000.0, 400.0),
        presampled=True),
    "bcv_seg": _seg("bcv", 14, BCV_CLASSES, pixdim=(1.0, 1.0, 2.5),
                    roi=(128, 128, 128), flip_axes=(0, 1, 2)),
    # KiTS ships genuine thin-slice reconstructions (through-plane 0.5-5mm across
    # cases), so a full 1mm-iso target only 2x-downsamples the high-res cases (vs 4x
    # at 2mm) -> their real Z detail survives. It upsamples the thick majority, but
    # that's smooth interpolation (no harm) and the cache still fits (~118GB/255 vols).
    # (Contrast AMOS/BCV above: ~5mm slices with no high-res cases -> 1mm would be
    #  pure fabrication, so they stay anisotropic.)
    # KiTS23 (489 cases) — raw segmentation.nii.gz, already co-registered to imaging,
    # labels 0-3 (bg/kidney/tumor/cyst). Replaces KiTS21 (was `kits_seg`, 300 cases),
    # which is fully removed. Old v21 run outputs are kept under their `kits_seg` name.
    "kits23_seg": _seg("kits23", 4, KITS_CLASSES, pixdim=(1.0, 1.0, 1.0),
                       roi=(128, 128, 128), flip_axes=(0, 1, 2)),
    "totalseg_seg": _seg("ts", 105, name="totalseg_seg"),     # legend -> 104 structures (1203 cases)
    "hanseg_seg": _seg("hanseg", 31),                          # legend -> 30 OARs
    "verse_seg": _seg("verse", 29, VERSE_CLASSES),             # vertebra labeling C1..sacrum
    "lidc_seg": _seg("lidc", 2, ["background", "nodule"], exclude=LIDC_EXCLUDE),  # lung-nodule (binary); 12 QC-flagged cases dropped
    "ribfrac_seg": _seg("ribfrac", 2, ["background", "fracture"], binarize=True),  # instance->binary
}


def get_seg_task(name) -> SegTaskSpec:
    if name not in REGISTRY:
        raise KeyError(f"unknown seg task '{name}'; have {sorted(REGISTRY)}")
    return REGISTRY[name]
