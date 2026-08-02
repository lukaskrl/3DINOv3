"""Downstream-task registry for frozen-feature probes.

Each task is a TaskSpec whose `build()` returns a DETERMINISTIC, ordered list of
cases: {"image": abs_path, "label": int|float, "group": leak-free split key}.

- classification labels are ints 0..C-1 (see TaskSpec.classes for names)
- regression labels are floats
- `group` (patient/scan id) keeps all of a subject's volumes in one split

Adding a task = add one builder + register it. No runner changes needed.
"""
from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

# Dataset / repo roots are machine specific; override via the environment.
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")


@dataclass
class TaskSpec:
    name: str
    kind: str                       # "binary" | "multiclass" | "regression"
    build: Callable[[], List[dict]]
    classes: Optional[List[str]] = None   # class names for classification tasks
    modality: str = ""
    region: str = ""


# --------------------------------------------------------------------------- #
# ACDC — cardiac-disease classification (5-class), one label per patient.
# Uses the ED + ES frames as two samples per patient (same label); group=patient
# so the two frames never straddle the train/test boundary.
# --------------------------------------------------------------------------- #
ACDC_ROOT = f"{DATA_ROOT}/body_mri/acdc/ACDC/database/training"
ACDC_CLASSES = ["NOR", "DCM", "HCM", "MINF", "RV"]


def _parse_info_cfg(path):
    info = {}
    for line in open(path):
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    return info


def _resolve_nii(p: Path):
    """This ACDC copy stores each `patientXXX_frameNN.nii` as a DIRECTORY holding
    one inner .nii (e.g. CMD03Gate1.nii). Resolve to the actual volume file."""
    if p.is_file():
        return str(p)
    for cand in (p, Path(str(p) + ".gz")):
        if cand.is_dir():
            inner = sorted(x for x in cand.glob("*.nii*") if x.is_file())
            if inner:
                return str(inner[0])
        elif cand.is_file():
            return str(cand)
    return None


def build_acdc():
    root = Path(ACDC_ROOT)
    cls2idx = {c: i for i, c in enumerate(ACDC_CLASSES)}
    cases = []
    for pdir in sorted(root.glob("patient*")):
        cfg = pdir / "Info.cfg"
        if not cfg.is_file():
            continue
        info = _parse_info_cfg(cfg)
        grp = info.get("Group")
        if grp not in cls2idx:
            continue
        label = cls2idx[grp]
        for key in ("ED", "ES"):
            if key not in info:
                continue
            fr = int(float(info[key]))
            img = _resolve_nii(pdir / f"{pdir.name}_frame{fr:02d}.nii")
            if img is not None:
                cases.append({"image": img, "label": label, "group": pdir.name})
    return cases


# --------------------------------------------------------------------------- #
# ARTILLERY — osteoporosis classification (3-class) and BMD regression.
# Shared COCO-style annotation file; image = images_full/<file_name>.
# group = art_id (per-scan; keeps a subject's repeat scans out of both splits).
# --------------------------------------------------------------------------- #
ARTILLERY_ROOT = f"{DATA_ROOT}/ARTILLERY"
ARTILLERY_ANN = f"{ARTILLERY_ROOT}/annotations/artillery_all_128x128x128.json"
ARTILLERY_CLASSES = ["normal", "osteopenia", "osteoporosis"]


def _artillery_entries():
    ann = json.load(open(ARTILLERY_ANN))
    imgs = ann["images"] if isinstance(ann, dict) else ann
    out = []
    for e in imgs:
        img = Path(ARTILLERY_ROOT) / "images_full" / e["file_name"]
        if img.is_file():
            e = dict(e)
            e["_img"] = str(img)
            out.append(e)
    # deterministic order by art_id / file_name
    out.sort(key=lambda e: str(e.get("art_id", e["file_name"])))
    return out


def build_artillery_osteo():
    cls2idx = {c: i for i, c in enumerate(ARTILLERY_CLASSES)}
    cases = []
    for e in _artillery_entries():
        c = e.get("class")
        if c not in cls2idx:
            continue
        cases.append({"image": e["_img"], "label": cls2idx[c],
                      "group": str(e.get("art_id", e["file_name"]))})
    return cases


def build_artillery_bmd():
    cases = []
    for e in _artillery_entries():
        v = e.get("bmd1")
        if v is None:
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        cases.append({"image": e["_img"], "label": v,
                      "group": str(e.get("art_id", e["file_name"]))})
    return cases


# --------------------------------------------------------------------------- #
# FOMO300K brain MRI — label-only tasks from participants.tsv (no masks on disk).
# sex (binary), age (regression), diagnosis (curated 3-class). One volume per
# subject; group = dataset/subject (leak-free).
# --------------------------------------------------------------------------- #
FOMO_JSON = f"{DATA_ROOT}/FOMO300K.json"
FOMO_TSV = f"{DATA_ROOT}/FOMO300K/participants.tsv"
_SUB_RE = re.compile(r"(sub-[A-Za-z0-9]+)")
_SES_RE = re.compile(r"(ses-[A-Za-z0-9]+)")
# Stroke cohort images aren't in FOMO300K.json -> only Control/Brain Tumor
# materialize, so this is a clean binary task.
FOMO_DIAG_CLASSES = ["Control", "Brain Tumor"]


def _isnum(s):
    try:
        float(s); return True
    except (TypeError, ValueError):
        return False


def _fomo_diag_canon(g):
    g = (g or "").strip()
    if g.lower() == "control":
        return "Control"
    if g == "Brain Tumor":
        return g
    return None


def _build_fomo_cases():
    """One volume per subject with {image, group, sex, age, diag}. Cached per process."""
    if getattr(_build_fomo_cases, "_cache", None) is not None:
        return _build_fomo_cases._cache
    vols = json.load(open(FOMO_JSON))
    lut = {}
    for r in csv.DictReader(open(FOMO_TSV), delimiter="\t"):
        lut[(r["dataset"], r["participant_id"], r.get("session_id", ""))] = r
    seen, cases = set(), []
    for v in vols:
        p, ds = v["image"], v["dataset"]
        sm = _SUB_RE.search(p)
        if not sm:
            continue
        sid = sm.group(1)
        se = _SES_RE.search(p)
        ses = se.group(1) if se else ""
        r = lut.get((ds, sid, ses)) or lut.get((ds, sid, "ses-01")) or lut.get((ds, sid, ""))
        if r is None:
            continue
        key = f"{ds}/{sid}"
        if key in seen or not Path(p).is_file():
            continue
        seen.add(key)
        cases.append({
            "image": p, "group": key,
            "sex": {"M": 0, "F": 1}.get(r.get("sex", "").strip()),
            "age": float(r["age"]) if _isnum(r.get("age", "")) else None,
            "diag": _fomo_diag_canon(r.get("group", "")),
        })
    _build_fomo_cases._cache = cases
    return cases


def build_fomo_sex():
    return [{"image": c["image"], "label": c["sex"], "group": c["group"]}
            for c in _build_fomo_cases() if c["sex"] is not None]


def build_fomo_age():
    return [{"image": c["image"], "label": c["age"], "group": c["group"]}
            for c in _build_fomo_cases() if c["age"] is not None and 0.0 <= c["age"] <= 120.0]


def build_fomo_diagnosis():
    idx = {c: i for i, c in enumerate(FOMO_DIAG_CLASSES)}
    return [{"image": c["image"], "label": idx[c["diag"]], "group": c["group"]}
            for c in _build_fomo_cases() if c["diag"] is not None]


def build_artillery_tscore():
    cases = []
    for e in _artillery_entries():
        v = e.get("t_score1")
        if v is None:
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        cases.append({"image": e["_img"], "label": v,
                      "group": str(e.get("art_id", e["file_name"]))})
    return cases


REGISTRY = {
    "acdc_disease": TaskSpec(
        "acdc_disease", "multiclass", build_acdc, classes=ACDC_CLASSES,
        modality="cardiac MRI", region="heart"),
    "artillery_osteo": TaskSpec(
        "artillery_osteo", "multiclass", build_artillery_osteo, classes=ARTILLERY_CLASSES,
        modality="CT", region="spine"),
    "artillery_bmd": TaskSpec(
        "artillery_bmd", "regression", build_artillery_bmd,
        modality="CT", region="spine"),
    "artillery_tscore": TaskSpec(
        "artillery_tscore", "regression", build_artillery_tscore,
        modality="CT", region="spine"),
    "fomo_sex": TaskSpec(
        "fomo_sex", "binary", build_fomo_sex, classes=["M", "F"],
        modality="brain MRI", region="brain"),
    "fomo_age": TaskSpec(
        "fomo_age", "regression", build_fomo_age,
        modality="brain MRI", region="brain"),
    "fomo_diagnosis": TaskSpec(
        "fomo_diagnosis", "multiclass", build_fomo_diagnosis, classes=FOMO_DIAG_CLASSES,
        modality="brain MRI", region="brain"),
}


def get_task(name) -> TaskSpec:
    if name not in REGISTRY:
        raise KeyError(f"unknown task '{name}'; have {sorted(REGISTRY)}")
    return REGISTRY[name]
