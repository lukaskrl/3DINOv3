"""Convert FOMO26 Task 1 into an nnU-Net v2 raw dataset.

Rationale for using real nnU-Net rather than our cascade's ViT:

  * Our DINO model IS trained for detection (Dice + BCE on the lesion masks), but only
    inside physics-proposed ROIs -- it has never seen an arbitrary brain region, which
    is why using it as its own proposer scored 0.644. nnU-Net trains on patches sampled
    across the WHOLE volume, so it detects free-standing.
  * It works at full resolution with no patch-16 / 8 mm token grid, which is the
    structural limit we spent this project working around.
  * Our model's Dice is 0.32-0.39 -- a mediocre segmenter that localizes well enough to
    rank. nnU-Net is purpose-built for exactly this small-labelled-set regime.

Legality (Methods track): nnU-Net is trained FROM SCRATCH on the 21 released cases only.
No pretraining data, no extra finetuning data, no pretrained weights, no pseudo-labels.
The track rule restricts pretraining DATA (FOMO300K only) and forbids additional
finetuning data -- a randomly-initialized network uses neither. Do NOT substitute any
pretrained nnU-Net checkpoint: that would violate it immediately.

The 8 negative cases are included with ALL-ZERO masks. They are real supervision -- "no
lesion anywhere in this brain" -- and dropping them would train a model that has only
ever seen brains containing lesions.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from fomo26.task1_infarct.data import find_cases

# nnU-Net channel order; kept explicit because dataset.json must match the _0000 suffixes
CHANNELS = ["dwi", "adc", "flair", "swi_or_t2s"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default=os.environ.get(
        "nnUNet_raw", "/home/lukas/data/nnunet/nnUNet_raw"))
    ap.add_argument("--dataset_id", type=int, default=801)
    ap.add_argument("--name", default="FOMO1Infarct")
    ap.add_argument("--channels", nargs="+", default=CHANNELS)
    args = ap.parse_args()

    ds = Path(args.raw) / f"Dataset{args.dataset_id:03d}_{args.name}"
    for sub in ("imagesTr", "labelsTr"):
        (ds / sub).mkdir(parents=True, exist_ok=True)

    recs = find_cases()
    n_pos = 0
    for r in recs:
        cid = r["subject"].replace("-", "")
        ref = nib.load(r["paths"]["dwi"])
        for ci, ch in enumerate(args.channels):
            shutil.copy(r["paths"][ch], ds / "imagesTr" / f"{cid}_{ci:04d}.nii.gz")

        if r["seg"]:
            seg = nib.load(r["seg"])
            arr = (np.asanyarray(seg.dataobj) > 0.5).astype(np.uint8)
            n_pos += 1
        else:
            # negative case: an explicit all-zero mask, NOT an omission
            arr = np.zeros(ref.shape[:3], dtype=np.uint8)
            seg = ref
        nib.save(nib.Nifti1Image(arr, seg.affine, seg.header if r["seg"] else ref.header),
                 ds / "labelsTr" / f"{cid}.nii.gz")

    meta = {
        "channel_names": {str(i): c for i, c in enumerate(args.channels)},
        "labels": {"background": 0, "infarct": 1},
        "numTraining": len(recs),
        "file_ending": ".nii.gz",
        # z-score per channel: matches how the images were acquired-and-normalized here,
        # and nnU-Net's CT-style global normalization would be wrong for MRI
        "normalization_schemes": ["ZScore"] * len(args.channels),
    }
    (ds / "dataset.json").write_text(json.dumps(meta, indent=2))

    print(f"wrote {ds}")
    print(f"  {len(recs)} cases ({n_pos} with lesion masks, {len(recs)-n_pos} all-zero)")
    print(f"  {len(args.channels)} channels: {args.channels}")
    print(f"\nnext:")
    print(f"  export nnUNet_raw={args.raw}")
    print(f"  export nnUNet_preprocessed={Path(args.raw).parent}/nnUNet_preprocessed")
    print(f"  export nnUNet_results={Path(args.raw).parent}/nnUNet_results")
    print(f"  nnUNetv2_plan_and_preprocess -d {args.dataset_id} --verify_dataset_integrity")


if __name__ == "__main__":
    main()
