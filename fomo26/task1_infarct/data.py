"""Task 1 (infarct classification) case discovery and preprocessing.

On-disk layout of the released finetuning set:

    Task_1/preprocessed/sub-XX/ses-01/{dwi_b1000,flair,adc,swi|t2s}.nii.gz
    Task_1/labels/sub-XX/ses-01/label.txt        "0" or "1"
    Task_1/labels/sub-XX/ses-01/seg.nii.gz       present for the 13 positives only

Facts about this set that drive the design (measured, not assumed):

  * 21 sessions, 13 positive / 8 negative.
  * Every positive ships a voxel-level lesion mask; negatives ship none (their
    lesion mask is implicitly all-background, which is real supervision).
  * Lesions are TINY: 58 mm^3 at the smallest (12 voxels on a single slice),
    median 635 mm^3, and 6 of 13 under 1000 mm^3.
  * Native grids are severely anisotropic -- 0.44-0.9 mm in plane against
    5.2-7.2 mm slices, 20-30 slices total.
  * Brain extent is consistent at roughly 130 x 165 x 140 mm.

The anisotropy plus the lesion sizes are why this task needs an isotropic
resample and a dense (stride-8) token grid: at the pretraining default of a
whole-brain volume resized to 96^3, one stride-16 token spans ~14,000 mm^3, so
the smallest lesion is 0.4% of a single token and is arithmetically invisible.
At 1 mm isotropic with stride 8 a token spans ~512 mm^3 and the same lesion is
~11% of a token.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from fomo26.common.io import Case, as_spacing, prepare_case

ROOT = Path(os.environ.get("FOMO_TASK1_ROOT", "/home/lukas/data/FOMO300K-eval/Task_1"))
CACHE = Path(os.environ.get("FOMO_TASK1_CACHE",
                            "/home/lukas/data/FOMO300K-eval/.cache/task1"))

# Challenge-canonical modality order (task_configs.py: DWI, T2FLAIR, ADC, SWI_OR_T2STAR).
# The fourth channel is whichever susceptibility-weighted contrast the site acquired;
# the challenge guarantees exactly one of SWI / T2* per case.
#
# NOTE on the fourth channel. `train.py` defaults to dwi+adc+flair and DROPS it.
# Rationale, and the case against:
#   * DWI + ADC carry the defining signature (restricted diffusion); FLAIR separates
#     acute from chronic, which is the dominant confounder in this population.
#   * "swi_or_t2s" is not one sequence but two, with materially different contrast,
#     mixed 16:5 in the finetuning set -- and the 5 T2* cases (sub-03..sub-07) are a
#     contiguous block, i.e. a single scanner. Percentile normalization narrows that
#     gap but does not equate the two.
#   * Against exclusion: SWI/T2* is how haemorrhage and haemorrhagic transformation
#     are seen, which is clinically what separates an infarct from a bleed. Measured:
#     the susceptibility type predicts the label only weakly, and the physics score
#     holds within the SWI-only subgroup (AUROC 0.817 of 0.846 overall), so the
#     "it is just a site marker" worry is not supported by the data.
# Treat this as an ABLATION to run (`--modalities dwi adc flair swi_or_t2s`), decided on
# held-out lesion detection sensitivity rather than 21-case AUROC.
MODALITIES = ("dwi", "flair", "adc", "swi_or_t2s")
FILENAMES = {"dwi": "dwi_b1000", "flair": "flair", "adc": "adc"}


def find_cases(root=ROOT):
    """-> ordered list of {subject, session, paths, seg, label}. Deterministic."""
    root = Path(root)
    img_root, lab_root = root / "preprocessed", root / "labels"
    cases = []
    for sub_dir in sorted(img_root.glob("sub-*")):
        for ses_dir in sorted(sub_dir.glob("ses-*")):
            paths = {}
            for key in ("dwi", "flair", "adc"):
                p = ses_dir / f"{FILENAMES[key]}.nii.gz"
                if not p.is_file():
                    break
                paths[key] = str(p)
            if len(paths) != 3:
                continue
            # exactly one of SWI / T2* is present per session
            susc = next((ses_dir / f"{n}.nii.gz" for n in ("swi", "t2s")
                         if (ses_dir / f"{n}.nii.gz").is_file()), None)
            if susc is None:
                continue
            paths["swi_or_t2s"] = str(susc)

            lab_dir = lab_root / sub_dir.name / ses_dir.name
            label_file = lab_dir / "label.txt"
            label = int(label_file.read_text().strip()) if label_file.is_file() else None
            seg = lab_dir / "seg.nii.gz"
            cases.append({
                "subject": sub_dir.name,
                "session": ses_dir.name,
                "paths": {k: paths[k] for k in MODALITIES},
                "seg": str(seg) if seg.is_file() else None,
                "label": label,
                "susceptibility": susc.stem.replace(".nii", ""),
            })
    return cases


def load_case(rec, target_spacing=1.0, cache_dir=CACHE, use_cache=True) -> Case:
    """Preprocess one record (see `common.io.prepare_case`), memoized on disk."""
    sp = as_spacing(target_spacing)
    key = f"{rec['subject']}_{rec['session']}_sp" + "x".join(f"{v:g}" for v in sp)
    cache = Path(cache_dir) / f"{key}.npz"
    if use_cache and cache.is_file():
        z = np.load(cache, allow_pickle=False)
        seg = z["seg"] if "seg" in z.files else None
        return Case(subject=rec["subject"], images=z["images"], modalities=MODALITIES,
                    mask=z["mask"].astype(bool), spacing=tuple(sp),
                    seg=seg, label=rec["label"])

    case = prepare_case(rec["subject"], rec["paths"], seg_path=rec["seg"],
                        label=rec["label"], target_spacing=target_spacing)
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        payload = {"images": case.images, "mask": case.mask.astype(np.uint8)}
        if case.seg is not None:
            payload["seg"] = case.seg
        np.savez(cache.with_suffix(".tmp.npz"), **payload)
        os.replace(cache.with_suffix(".tmp.npz"), cache)
    return case


def load_all(target_spacing=1.0, root=ROOT, cache_dir=CACHE, use_cache=True):
    recs = find_cases(root)
    return recs, [load_case(r, target_spacing, cache_dir, use_cache) for r in recs]


def labels_of(recs):
    return np.array([r["label"] for r in recs], dtype=int)
