# 3DINOv3-medical

Self-supervised pretraining of a **3D vision transformer on volumetric medical
images** — CT, MRI and PET — with the DINOv3 objective (DINO + iBOT + KoLeo, plus
Gram anchoring), and the evaluation harness to tell whether the resulting features
are any good.

Everything operates on native 3D volumes: 3D patch embedding, 3D RoPE, 3D
crops/augmentations, single-channel input, and downstream heads that predict in
voxel space.

<div align="center">
  <img src="figures/architecture_V3.png" alt="3D DINOv3 training architecture: multi-modal volumes, global and local 3D crops, student/teacher ViT, DINO/iBOT/KoLeo losses and Gram anchoring against a frozen reference checkpoint" width="100%"/>
</div>

A volume is cropped into global and local 3D views. The student sees both, the EMA
teacher only the globals; DINO, iBOT and KoLeo are computed on class and patch
tokens. In the Gram-anchoring stage, patch-token Gram matrices are additionally
pulled toward those of a frozen reference checkpoint, which repairs dense features
that degrade over long training.

## What's in the repository

| Path | Contents |
|---|---|
| [dinov3/](dinov3/) | The model, 3D data pipeline, SSL training loop and evaluation code |
| [dinov3/configs/](dinov3/configs/) | The four SSL stage configs — see [the config overview](dinov3/configs/README.md) |
| [dinov3/eval/medical/](dinov3/eval/medical/) | Downstream harnesses: [segmentation](dinov3/eval/medical/seg/README.md), [frozen-feature probes](dinov3/eval/medical/probe/README.md), [age regression](dinov3/eval/medical/age_regression/README.md), feature correlation |
| [tools/](tools/) | Single entry point `run.py` + the dataset-preparation pipeline — see [tools/README.md](tools/README.md) |
| [tests/](tests/) | Unit tests for the nnU-Net ports and interactive QC scripts — see [tests/README.md](tests/README.md) |
| [figures/](figures/) | The figures used below |

Backbones are `vit3d_base` and `vit3d_large` ([vision_transformer.py](dinov3/models/vision_transformer.py)),
with a configurable in-plane and through-plane patch size (`patch_size`, `patch_size_d`).

## Installation

Linux, Python 3.10, PyTorch ≥ 2.7 with CUDA:

```shell
python -m venv env
./env/bin/pip install -r requirements.txt
```

MONAI, nibabel and wandb are also needed for the medical data pipeline, downstream
harnesses and logging respectively. Prefix commands with `PYTHONPATH=.` so the
`dinov3` package is importable.

## Filesystem roots (`DATA_ROOT` / `REPO_ROOT`)

No dataset or output path is hardcoded in this repository. The training configs,
evaluation harnesses and helper scripts under [tools/](tools/) and [tests/](tests/)
resolve their paths from two environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `DATA_ROOT` | `./data` | Root holding the datasets and generated datalists |
| `REPO_ROOT` | the repository directory | Used for `work_dir/` run outputs and for locating sibling scripts |

Set them once per shell rather than editing source files:

```shell
export DATA_ROOT=/mnt/datasets
export REPO_ROOT=$(git rev-parse --show-toplevel)
```

YAML configs reference them through OmegaConf interpolation
(`${oc.env:DATA_ROOT,./data}`), so the same override applies to training runs.

## Data

SSL training reads a MONAI-style JSON datalist of NIfTI volumes, built by scanning
a directory:

```shell
python dinov3/data/datasets/create_medical_json.py \
    --root $DATA_ROOT/my_corpus --output $DATA_ROOT/my_corpus.json
```

Point `train.dataset_path` at the result. For a mixed corpus, `sampling_mode`,
`sampling_group_key` and `sampling_modality_map` balance the draw across datasets
and modalities; set `sampling_mode: null` for a single dataset.

The segmentation datasets go through a separate preparation pipeline (label
merging, GT normalization onto the image grid, usability checks, pre-resampling) —
[tools/README.md](tools/README.md) documents each step.

**None of the medical datasets used here (FOMO300K, CADS, OASIS, BraTS, AMOS, ACDC,
LIDC, TotalSegmentator, …) are redistributed in this repository.** Each must be
obtained from its own source under its own data-use agreement.

## Training

All stages run through one entry point; the stage is whichever config you pass.

```shell
# Stage 1 — pretrain from scratch
python tools/run.py pretrain --config dinov3/configs/ssl_pretrain.yaml \
    --out work_dir/pretrain --gpus 0,1 -- optim.epochs=60

# Stage 2 — Gram anchoring (anything after `--` is an OmegaConf override)
python tools/run.py pretrain --config dinov3/configs/ssl_gram_anchor.yaml \
    --out work_dir/gram_anchor --gpus 0,1 -- \
    student.resume_from_teacher_chkpt=work_dir/pretrain/checkpoint_299999.pth \
    gram.ckpt=work_dir/pretrain/checkpoint_299999.pth
```

| Stage | Config | Status |
|---|---|---|
| 1. Pretrain | `ssl_pretrain.yaml` | validated |
| 2. Gram anchoring | `ssl_gram_anchor.yaml` | validated |
| 3. High-res adaptation | `ssl_highres_adapt.yaml` | untested in 3D |
| 4. Distillation | `ssl_distillation.yaml` | untested in 3D |

Stages 1 and 2 are the ones behind the results below. Give every stage a fresh
`--out`, or the checkpointer resumes the previous run instead of starting the new
one. See [dinov3/configs/README.md](dinov3/configs/README.md) for what each stage
needs handed to it and for the gotchas (3D token counts grow cubically with crop
size — recheck the batch size after any change).

## Evaluation

```shell
# frozen-backbone probes; --checkpoint latest picks the newest complete ckpt
python tools/run.py probe --run-dir work_dir/pretrain --dense

# downstream segmentation sweep, one job per GPU, crash tolerant
python tools/run.py downstream --run-dir work_dir/pretrain --checkpoint latest \
    --seg-tasks all --modes frozen,finetune --gpus 0,1
```

- **Segmentation** — decoder on frozen or finetuned features, sliding-window
  inference, per-class Dice. Registered tasks include ACDC, BraTS, AMOS, BCV,
  TotalSegmentator, HaN-Seg, VerSe, LIDC and RibFrac.
  → [seg/README.md](dinov3/eval/medical/seg/README.md)
- **Linear probes** — features extracted once per checkpoint and cached, then cheap
  sklearn heads for classification and regression (ACDC disease, spine
  osteoporosis, BMD). → [probe/README.md](dinov3/eval/medical/probe/README.md)
- **Age regression** — frozen-backbone age prediction on OASIS-1 T1w.
  → [age_regression/README.md](dinov3/eval/medical/age_regression/README.md)
- **Label-free** — RankMe and feature-std trajectories across checkpoints, so
  representation collapse shows up without any downstream labels.

## Feature quality

The checks below come from [tests/inference.py](tests/inference.py), which loads a
teacher checkpoint and inspects patch features directly — no probe, no decoder, no
labels.

**Cosine similarity to a query voxel.** Pick one voxel (red dot) and score every
other voxel by cosine similarity to it. The sharpest read on whether features are
anatomically meaningful, and whether that holds across CT, MRI and PET:

![Cosine similarity to a marked query voxel across CT, MRI and PET](figures/cosine_sim.png)

**Gram anchoring.** The same view, before and after stage 2. Anchored similarity
maps stay concentrated on the queried structure instead of bleeding into
background and noise:

![Cosine similarity maps with and without Gram anchoring, across five datasets](figures/quality_gram_anchoring.png)

**Resolution.** PCA of patch features mapped to RGB, for one volume run at
progressively finer voxel spacings — how much anatomical structure the features
resolve as the token grid gets finer:

![PCA-RGB of patch features at four input resolutions](figures/resolution.png)

Across-resolution comparisons only mean anything with a shared colour mapping;
`reuse_reference_pca` fits the PCA basis and colour range once and reuses them, so
a visible colour difference is a real difference in the features.

[tests/README.md](tests/README.md) also covers ground-truth and prediction overlay
QC, and the crop/loss inspector for checking that 3D crops actually land on anatomy.

## Acknowledgement

Built on Meta AI Research's [DINOv3](https://github.com/facebookresearch/dinov3)
codebase, extended from 2D images to 3D volumes. The original code and model
weights are released under the DINOv3 License; the upstream configuration set is
kept unmodified under [dinov3/configs/train/](dinov3/configs/train/) for reference.

```bibtex
@misc{simeoni2025dinov3,
  title={{DINOv3}},
  author={Sim{\'e}oni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc and Yi, Seungeun and Ramamonjisoa, Micha{\"e}l and Massa, Francisco and Haziza, Daniel and Wehrstedt, Luca and Wang, Jianyuan and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and Sentana, Leonel and Roberts, Claire and Vedaldi, Andrea and Tolan, Jamie and Brandt, John and Couprie, Camille and Mairal, Julien and J{\'e}gou, Herv{\'e} and Labatut, Patrick and Bojanowski, Piotr},
  year={2025},
  eprint={2508.10104},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2508.10104},
}
```
