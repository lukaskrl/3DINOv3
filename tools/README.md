# tools/

Entry point plus the preprocessing pipeline. Every path here resolves from
`DATA_ROOT` / `REPO_ROOT` (see the repository README) — nothing is hardcoded to a
particular machine or run.

## Entry point

`run.py` — the single launcher for all three workflows. Run
`python tools/run.py <cmd> --help` for the full flag list.

```bash
# SSL pretraining (torchrun/FSDP over --gpus)
python tools/run.py pretrain --config dinov3/configs/ssl_pretrain.yaml \
    --out work_dir/pretrain --gpus 0,1 -- optim.epochs=60

# frozen-backbone probes; --checkpoint latest picks the newest COMPLETE ckpt
# and extracts its teacher weights if they are not on disk yet
python tools/run.py probe --run-dir work_dir/pretrain --dense

# downstream sweep, one job per GPU, crash tolerant, live status.json
python tools/run.py downstream --run-dir work_dir/pretrain --checkpoint latest \
    --seg-tasks all --modes frozen,finetune --gpus 0,1
```

`pretrain` drives every SSL stage — the stage is whichever config you pass. See
[the config overview](../dinov3/configs/README.md) for the four stages and what
each one needs handed to it.

Anything after `--` is forwarded verbatim (OmegaConf overrides for `pretrain`,
extra `run_seg` flags for `downstream`). Per-task epoch budgets and RAM caps
belong in a `--profile` JSON, not in code — they depend on the dataset sizes and
the card you are running on:

```json
{"totalseg_seg": {"epochs": 500, "cache_num": 72, "val_cache_num": 24}}
```

## Checkpoints & probes

| Script | Purpose |
|---|---|
| `extract_teacher_checkpoint.py` | sharded DCP training checkpoint → single-file teacher `.pth` |
| `probe_checkpoints.py` | frozen-backbone age/sex heads + label-free RankMe/feat_std trajectory across checkpoints |
| `dense_probe.py` | patch-level probe: mean-pooled patch heads + spatial-coherence metrics |
| `score_nnunet_preds.py` | score externally produced predictions with the seg harness's own Dice, so numbers stay comparable |

## Data preparation

SSL training reads a JSON datalist, built by scanning a directory of volumes:

```bash
python dinov3/data/datasets/create_medical_json.py \
    --root $DATA_ROOT/my_corpus --output $DATA_ROOT/my_corpus.json
```

Point `train.dataset_path` at the result. `--pattern`, `--group-depth` and
`--seg-subdir` adapt it to your directory layout; `--help` documents the emitted
schema and which field each part of the pipeline reads.

The scripts below build the *segmentation* datasets, roughly in this order. None of
the underlying datasets are redistributed here — each has its own source and
data-use agreement.

| Script | Purpose |
|---|---|
| `download_brats.py` | fetch BraTS 2023 Adult-Glioma from Synapse (needs your own token + accepted conditions) |
| `fetch_original_gt.py` | pull expert GT for the openly downloadable CADS source datasets (Zenodo/GitHub only) |
| `premerge_seg_labels.py` | per-structure masks → one multi-class label volume (TotalSegmentator, HaN-Seg) |
| `normalize_gt.py` | align every GT mask onto its image's voxel grid; writes `_normalized/<ds>/{labels,manifest.csv}` |
| `lidc_xml_to_gt.py` | LIDC-IDRI radiologist XML → consensus nodule masks + per-nodule table |
| `make_acdc_manifest.py` | emit a `_normalized`-style manifest for ACDC (MRI, skips the CT-only pipeline) |
| `check_gt_usability.py` | verify pairing / shape / content per dataset before training on it |
| `preresample_seg.py` | pre-resample a seg task to a fixed spacing once, to disk |
| `resample_big_volumes.py` | cap in-plane resolution of fat-tail SSL volumes; writes copies + a new datalist |
