# FOMO26 challenge submissions

Per-task code for the [FOMO26 Foundation Model Challenge for Brain MRI](https://fomo26.github.io/)
(MICCAI 2026). One self-contained package per task, sharing `common/`.

```
fomo26/
├── common/              shared across tasks: volume IO, resampling, backbone, metrics
│   ├── io.py            NIfTI load -> isotropic resample -> percentile [-1,1]
│   ├── backbone.py      load an SSL teacher checkpoint for eval
│   └── metrics.py       AUROC (+bootstrap CI), lesion detection sensitivity, Dice
├── task1_infarct/       Task 1 -- binary infarct classification (metric: AUROC)
└── <task N>/            one folder per task, same internal layout
```

Each task package has the same internal layout:

| file | role |
| --- | --- |
| `data.py` | case discovery over `~/data/FOMO300K-eval/Task_N`, preprocessing, disk cache |
| `physics.py` | learning-free domain baseline (anchor + ensemble member + fallback) |
| `model.py` | backbone + task head |
| `train.py` | cross-validated fine-tuning, writes out-of-fold predictions |
| `predict.py` | container entrypoint, exactly the CLI the challenge specifies |
| `container/` | `Apptainer.def` + build script |

## Challenge constraints (apply to every task)

* Submission is an Apptainer `.sif` with the entrypoint at `/app/predict.py`.
* Runtime budget: 120 s per case on one 80 GB H100.
* **3 valid submissions per team, per task, per track.**
* Methods track may pretrain on FOMO300K only; Open track may use anything.
  Resampling, reorientation, skull-stripping and bias-field correction are
  explicitly allowed as preprocessing on both tracks.
* Additional data for *finetuning* is forbidden on both tracks.

## Which pretrained model goes where

| track | run dir | teacher checkpoint |
| --- | --- | --- |
| Methods | `work_dir/fomo300k` | `work_dir/fomo300k/teacher_213799.pth` |
| Open | `work_dir/alldata_ssl_v2` | `work_dir/alldata_ssl_v2/eval/training_224999/teacher_checkpoint.pth` |

The two backbones are genuinely different foundation models (FOMO300K-only vs.
the CT + body-MRI + brain mixture), which is what makes a submission to both
tracks legal.
