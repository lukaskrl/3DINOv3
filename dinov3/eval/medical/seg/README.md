# Downstream 3D segmentation

Train a decoder on frozen (or finetuned) DINOv3-3D features and evaluate with
**sliding-window inference + per-class Dice**. A ground-up rewrite of the old
BraTS-only `dinov3/eval/medical/segmentation/main.py` (which was binary,
single-center-crop eval, and used the wrong normalization).

**Default decoder = `dense`** (`model_dense.py`). Any run that doesn't pass
`--decoder` — including the `tools/run.py downstream` sweep — uses it. Pass
`--decoder {unetr,vitadapter,swin_unetr,dynunet}` to override.

`dense` is the default because it is the head the **frozen** protocol is supposed
to report: every input it sees is a DINOv3 feature, so the frozen Dice measures the
representation rather than a second network trained alongside it. `vitadapter`
trains a from-scratch multi-scale CNN fused into the backbone, which is the
stronger head but makes a "frozen backbone" number harder to defend — keep it for
the fine-tuned ceiling and for explicit head A/Bs.

## Layout
- `model_dense.py` — **default** `DinoDenseSeg`: re-runs the pretrained patch-embed
  conv at stride 8 for a 2× finer token grid (zero new backbone params), then a
  light residual + trilinear-upsample decoder. No raw-image encoder.
- `model_vitadapter.py` — `DinoViTAdapterSeg` (`--decoder vitadapter`): ViT-Adapter
  injects multi-scale spatial priors into the DINO backbone, decoded to full res.
- `model.py` — `DinoUNETRSeg` (`--decoder unetr`): taps 4 spread-out ViT layers via
  `get_intermediate_layers(n=[...], reshape=True)` (each 6³ at 96³ input),
  up-projects them to 48³/24³/12³/6³ skips, decodes 6³→96³ with transposed-conv
  blocks. Multi-class head. `freeze_backbone` flag + per-group LRs.
- `data.py` — datalist-driven MONAI pipeline. **Normalization matches
  pretraining** (percentile 0.05/99.95 → [-1,1]); isotropic `Spacingd`;
  `RandCropByPosNegLabel` train / sliding-window eval.
- `tasks_seg.py` — seg task registry (adapters + `n_classes`, `pixdim`, `roi`).
- `run_seg.py` — train/eval loop: `DiceCELoss(softmax)`, group-aware split,
  `sliding_window_inference`, `DiceMetric(include_background=False)` → per-class
  Dice, best-ckpt save, CSV.

## Run
A single task, directly:
```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python -m dinov3.eval.medical.seg.run_seg \
    --run_dir work_dir/<run> --task acdc_seg --checkpoint 59999 \
    --epochs 40 --freeze          # --finetune to unfreeze the backbone
```
Output → `<run_dir>/downstream/seg/<frozen|finetune>/<task>/` containing
`best.pt`, `metrics.csv`, `train.log`. Frozen and finetune write to **separate
folders** (per task), so they never overwrite each other's checkpoints.

Full sweep across all registered tasks × both modes, one job per GPU:
```bash
python tools/run.py downstream --run-dir work_dir/<run> --checkpoint latest \
    --seg-tasks all --modes frozen,finetune --gpus 0,1
```
That writes the tree above plus `downstream/seg/_sweep/{master.log,status.json}`,
and `downstream/probe/` when `--probe-tasks` is passed. Per-task epoch budgets and
RAM caps go in a `--profile` JSON rather than in code, since they are specific to
the dataset sizes and the card being used.

