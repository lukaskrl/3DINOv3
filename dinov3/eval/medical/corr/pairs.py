"""Pair + landmark builders for the correspondence probe.

A pair is {"src", "tgt", "landmarks", "kind", ...} where `landmarks` is a list of
(src_point_mm, tgt_point_mm) in each volume's own isotropic-mm frame. Two families,
and the distinction MATTERS for how a recall number should be read:

REGISTERED pairs (`kind="identity"`) -- two volumes of the SAME patient already in
  the same physical space (BraTS sequences; SPADe PET/CT). The reference match of a
  point is that same point, so the ground truth is exact and a millimetre tolerance
  is exactly the right criterion. This is the honest cross-modality measurement.

CENTROID pairs (`kind="centroid"`) -- two DIFFERENT subjects, landmarks taken as
  organ centroids from the label maps. There is no true point-to-point map between
  two bodies, so "within 5 mm of the other subject's centroid" is a proxy that
  conflates feature quality with inter-subject anatomical variability: two healthy
  livers' centroids can sit 20+ mm apart after nothing worse than a different breath
  hold. For these pairs the harness therefore also reports `label_recall` -- did the
  match land inside the SAME organ -- which is the question the features can
  actually answer. Read label_recall for cross-subject, mm-recall for registered.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
NORM = f"{DATA_ROOT}/original_gt/_normalized"
BRATS_ROOT = f"{DATA_ROOT}/brats/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
SPADE_ROOT = f"{DATA_ROOT}/spade"


def _manifest(dataset):
    rows = []
    p = f"{NORM}/{dataset}/manifest.csv"
    if not os.path.isfile(p):
        return rows
    for r in csv.DictReader(open(p)):
        if os.path.isfile(r["image"]) and os.path.isfile(r["label"]):
            rows.append(r)
    return rows


def build_amos_cross_subject(n_pairs=10, seed=0, dataset="amos"):
    """Cross-subject abdominal CT (the paper's CT->CT setting). Landmarks are organ
    centroids, resolved lazily by run_corr (it needs the resampled label grid to put
    them in mm). Pairs are consecutive disjoint subjects under a fixed shuffle."""
    rows = _manifest(dataset)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    pairs = []
    for a, b in zip(idx[0::2], idx[1::2]):
        if len(pairs) >= n_pairs:
            break
        pairs.append({"kind": "centroid", "modality_src": "ct", "modality_tgt": "ct",
                      "src": rows[a]["image"], "tgt": rows[b]["image"],
                      "src_label": rows[a]["label"], "tgt_label": rows[b]["label"],
                      "name": f"{rows[a]['id']}->{rows[b]['id']}"})
    return pairs


def build_brats_cross_sequence(n_pairs=10, seed=0, src_seq="t2f", tgt_seq="t1c",
                              n_landmarks=19, root=BRATS_ROOT):
    """Co-registered MRI sequences of the SAME subject -> exact identity ground truth.
    A clean cross-contrast test at 1 mm iso: same anatomy, genuinely different
    appearance. Landmarks are foreground voxels sampled inside the brain."""
    cases = sorted(d for d in Path(root).glob("BraTS-GLI-*") if d.is_dir())
    rng = np.random.default_rng(seed)
    pairs = []
    for i in rng.permutation(len(cases))[:n_pairs]:
        d = cases[i]
        s, t = d / f"{d.name}-{src_seq}.nii.gz", d / f"{d.name}-{tgt_seq}.nii.gz"
        if s.is_file() and t.is_file():
            pairs.append({"kind": "identity", "modality_src": "mri", "modality_tgt": "mri",
                          "src": str(s), "tgt": str(t), "n_landmarks": n_landmarks,
                          "name": f"{d.name}:{src_seq}->{tgt_seq}"})
    return pairs


def build_spade_ct_pet(n_pairs=10, seed=0, n_landmarks=19, root=SPADE_ROOT,
                       spacing_mm=None):
    """Paired whole-body PET/CT (the paper's CT->PET setting), stored as ct.npy +
    pet.npy on the same grid -> identity ground truth.

    NOTE: .npy carries no header, so the voxel size is NOT recoverable from the file.
    `spacing_mm` must be supplied for any millimetre metric to mean anything; without
    it the run is rejected rather than silently reporting mm computed from an assumed
    spacing.
    """
    studies = []
    for pat in sorted(Path(root).glob("*")):
        for st in sorted(pat.glob("*")):
            ct, pet = st / "ct.npy", st / "pet.npy"
            if ct.is_file() and pet.is_file():
                studies.append((str(ct), str(pet), f"{pat.name}/{st.name}"))
    rng = np.random.default_rng(seed)
    pairs = []
    for i in rng.permutation(len(studies))[:n_pairs]:
        ct, pet, name = studies[i]
        pairs.append({"kind": "identity", "modality_src": "ct", "modality_tgt": "pet",
                      "src": ct, "tgt": pet, "n_landmarks": n_landmarks,
                      "spacing_override": spacing_mm, "name": name})
    return pairs


def centroids_mm(label_arr, spacing, min_voxels=50):
    """{class_id: (z,y,x) centroid in mm} for every class present with enough voxels.
    Tiny structures are skipped: a centroid from a handful of voxels is noise, and on
    HaN-Seg-style label sets most classes are tiny."""
    out = {}
    for c in np.unique(label_arr):
        if c == 0:
            continue
        pos = np.argwhere(label_arr == c)
        if len(pos) < min_voxels:
            continue
        out[int(c)] = tuple((pos.mean(axis=0) * spacing).tolist())
    return out


def sample_foreground_mm(vol_arr, spacing, n, seed=0, thresh=None):
    """`n` foreground voxel positions in mm, for identity pairs. `thresh` defaults to
    the volume's own mean, which separates body from air well enough on both CT
    windows and percentile-scaled MRI."""
    t = float(vol_arr.mean()) if thresh is None else thresh
    pos = np.argwhere(vol_arr > t)
    if len(pos) == 0:
        return []
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(pos), size=min(n, len(pos)), replace=False)
    return [tuple((pos[i] * spacing).tolist()) for i in sel]


REGISTRY = {
    "amos_cross_subject": build_amos_cross_subject,
    "brats_cross_sequence": build_brats_cross_sequence,
    "spade_ct_pet": build_spade_ct_pet,
}


def get_pairs(name, **kw):
    if name not in REGISTRY:
        raise KeyError(f"unknown pair set '{name}'; have {sorted(REGISTRY)}")
    return REGISTRY[name](**kw)
