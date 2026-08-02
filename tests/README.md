# tests/

Two kinds of thing live here, and they are not interchangeable:

1. **Unit tests** (`test_*.py`) — self-contained, assert-style, no dataset and no GPU
   needed. These are the ones to run in CI or after touching the nnU-Net ports.
2. **Interactive QC / diagnostic scripts** — Jupyter-style `# %%` cells meant to be
   stepped through in an editor (or run headless to dump PNGs). They need a trained
   checkpoint and the real datasets, so they cannot be run unattended.

All paths resolve from `DATA_ROOT` and `REPO_ROOT` (see
[Filesystem roots](../README.md#filesystem-roots-data_root--repo_root) in the top-level
README). Nothing here hardcodes a machine-specific path; set the two variables once per
shell instead of editing sources.

```shell
export REPO_ROOT=$(git rev-parse --show-toplevel)
export DATA_ROOT=/path/to/datasets
```

---

## Unit tests

| Script | Covers |
|---|---|
| [test_aug_nnunet.py](test_aug_nnunet.py) | The nnU-Net augmentation port, [`dinov3/eval/medical/seg/aug_nnunet.py`](../dinov3/eval/medical/seg/aug_nnunet.py) |
| [test_resample_nnunet.py](test_resample_nnunet.py) | The nnU-Net resampling port, [`dinov3/eval/medical/seg/resample_nnunet.py`](../dinov3/eval/medical/seg/resample_nnunet.py) |

```shell
PYTHONPATH=. ./env/bin/python tests/test_aug_nnunet.py
PYTHONPATH=. ./env/bin/python tests/test_resample_nnunet.py
```

Both print one `PASS`/`FAIL` line per case on synthetic volumes — no dataset required.
They exist because these two ports are easy to get subtly wrong in ways that silently
degrade downstream Dice rather than crash: grid/centre conventions in the fused
crop+affine, label resampling inventing class values, out-of-volume regions being
border-smeared instead of constant-filled, and the separate-z decision table.

`test_resample_nnunet.py` can additionally be checked **bit-for-bit against nnU-Net
itself**. `nnunetv2` lives in a separate venv (`env_nnunet/`) and cannot be imported
alongside the main one, so the comparison runs in two passes via a dumped reference:

```shell
./env_nnunet/bin/python tests/test_resample_nnunet.py --emit-reference /tmp/ref.npy
PYTHONPATH=. ./env/bin/python  tests/test_resample_nnunet.py --check-reference /tmp/ref.npy
```

---

## Interactive QC scripts

### [inference.py](inference.py) — feature-quality inspection

The main "is the backbone any good?" script. Loads a teacher checkpoint, runs one volume
through the backbone, and inspects the patch features directly — no probe, no decoder,
no labels. Three things it produces:

**PCA-RGB of patch features.** The first three principal components of the patch
features mapped to RGB. Run the same volume at several target spacings to see how much
structure the features resolve as the token grid gets finer:

![PCA-RGB of patch features across input resolutions](../figures/resolution.png)

Comparing across resolutions only means something if the colour mapping is shared —
a per-run PCA refit gives a new eigenbasis (arbitrary component signs, PC2/PC3 swapping
when eigenvalues are close) and per-run min-max rescales each channel, both of which
change the colours even when the features did not. `reuse_reference_pca = True` fits the
basis and colour range once and reuses them, so any colour difference you see is real.
`pca_color_mode = "sigmoid"` reproduces the upstream DINOv3 notebook mapping (whitened
components through `sigmoid(gain * z)`), which is absolute rather than per-run.

**Cosine-similarity maps.** Pick a voxel (red dot) and score every other voxel by cosine
similarity of its feature to that query. This is the sharpest read on whether features
are anatomically meaningful and whether they transfer across modality:

![Cosine similarity to a marked query voxel, CT and MRI](../figures/cosine_sim.png)

The same view is how Gram anchoring gets evaluated — the anchored model's similarity
maps stay concentrated on the queried structure instead of bleeding into background:

![Cosine similarity with and without Gram anchoring](../figures/quality_gram_anchoring.png)

**Lesion separability across resolutions.** A quantitative companion to the PCA maps:
crisper is only useful if it is also more *discriminative*. Takes the mean feature of a
small lesion ROI as a prototype, scores every voxel against it, and reports ROC-AUC,
Fisher ratio and contrast separating the lesion from a shell of adjacent normal tissue,
per resolution. This cell ships commented out — uncomment it and set `sep_scales`.

Key knobs at the top of the file: `path_to_checkpoint`, `sample_index` (or
`sample_path`), `target_spacing`, `head_mask_threshold`, `gpu_id`. Prefer
`target_spacing` over `resize_shape` when comparing scans — a fixed voxel count gives
every volume a *different* physical size per token, so features are not comparable
across subjects.

### [viz_gt_check.py](viz_gt_check.py) — ground-truth QC

Samples random cases from every normalized segmentation dataset under
`$DATA_ROOT/original_gt/_normalized/<ds>/manifest.csv` and renders three orthogonal
views per case — axial, coronal, sagittal — each at the slice where the label is largest
in that plane, cropped around the segmentation with the mask overlaid. Use it after
running [tools/normalize_gt.py](../tools/normalize_gt.py) to confirm labels are aligned,
oriented and merged as intended before spending GPU time on them.

Set `ONLY` to restrict to specific datasets (`None` = all discovered), `SEED` for
reproducible picks. `VIZ_SAVE=<dir>` writes PNGs instead of showing (headless).

### [viz_seg_predictions.py](viz_seg_predictions.py) — prediction QC

Sibling of `viz_gt_check.py`, but loads a finetuned decoder (`best.pt`), runs the exact
`run_seg` inference stack (sliding-window + optional TTA) on the **held-out test split**,
and renders CT | GROUND TRUTH | PREDICTION with the per-case per-class Dice in the title.
Everything is shown in the network's working grid, so the pixels and the printed Dice
agree. Use it to find *which* classes and cases drag the mean down.

```shell
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 ./env/bin/python tests/viz_seg_predictions.py
```

Config block at the top: `RUN_DIR`, `CKPT`, `DECODER`, `MODE`, `SEG_TREE`, `TASKS`.
`SEED` **must** match the finetune seed (`run_seg` default `0`) or you will be sampling
from a different split than the one the model was held out from.

### [visualize_ct3d_crops_and_losses.py](visualize_ct3d_crops_and_losses.py) — augmentation + loss QC

Builds the exact 3D augmentation/cropping pipeline used in training, applies it to one CT
volume, visualizes the global and local crops with the patch grid overlaid, then assembles
a one-sample batch and runs `SSLMetaArch.forward_backward` to report the DINO global/local
and iBOT losses on it. Also plots CLS-token diagnostics (2D PCA of pre-head embeddings and
of post-head logits, entropies, teacher/student cosine).

```shell
PYTHONPATH=. python tests/visualize_ct3d_crops_and_losses.py
```

This is the tool for "are my crops actually landing on anatomy?" — the failure mode it
exists to catch is crops that are mostly background, where the DINO objective degenerates
into matching background to background because that is uniform, common, and easy, and the
model never learns fine anatomical detail. Relevant knobs: `crops.*_crops_scale` and
`crops.localcrops_subset_of_globalcrops` in the config, plus the foreground-biased
sampling in [`DataAugmentationDINO3d`](../dinov3/data/augmentations_3d.py)
(`foreground_threshold`, `foreground_crop_prob`, `min_foreground_ratio`) — note those
three are **constructor defaults only**, not currently plumbed through the YAML by
[`train.py`](../dinov3/train/train.py), so foreground biasing is off unless you wire
them up.
