# Frozen-feature downstream probes

Evaluate a DINOv3-3D SSL checkpoint on downstream medical tasks by fitting a
**linear head on frozen backbone features** (the standard "is the FM any good"
signal). Two-phase and checkpoint-sweepable: extract features once per
checkpoint (disk-cached), then fit cheap sklearn heads.

## Layout
- `core.py`  — the ONLY code that touches the SSL checkpoint. `load_backbone`
  (loads `eval/training_<it>/teacher_checkpoint.pth`), `load_volume`
  (percentile→[-1,1]@96³, **exactly matching pretraining** — do not change),
  thread-pooled `extract_features`, and a content-hashed feature cache.
- `tasks.py` — task registry. Each `TaskSpec.build()` returns a deterministic,
  ordered list of `{"image", "label", "group"}`. Add a task = add a builder.
- `run.py`   — generic runner: group-aware, class-stratified split; binary /
  multiclass / regression heads; per-class metrics; CSV out.

## Run
```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 NCCL_P2P_DISABLE=1 \
  ./env/bin/python -m dinov3.eval.medical.probe.run \
    --run_dir work_dir/alldata_ssl \
    --tasks acdc_disease,artillery_osteo,artillery_bmd \
    --checkpoints 59999          # omit to sweep ALL eval/training_* dumps
    --n_max 600                  # group-aware cap per task (0 = all)
```
Output → `<run_dir>/probe_downstream/downstream_probe.csv` (+ cached `feats_*.npy`).

## Registered tasks (GT verified on disk)
| task | kind | data | notes |
|---|---|---|---|
| `acdc_disease` | 5-class | ACDC cardiac MRI, 200 vols / 100 patients | ED+ES frames per patient; group=patient |
| `artillery_osteo` | 3-class | ARTILLERY spine CT, 1948 | normal/osteopenia/osteoporosis |
| `artillery_bmd` | regression | ARTILLERY spine CT, 1948 | bone-mineral-density (bmd1) |

## Smoke-test result (ckpt 59999, frozen CLS linear probe, n_max=600)
- acdc_disease: balanced_acc 0.40 (chance 0.20), macro-AUC 0.74
- artillery_osteo: balanced_acc 0.48 (chance 0.33), macro-AUC 0.62
- artillery_bmd: pearson 0.36, MAE 0.159 (r² still <0 — Ridge `alpha` needs tuning)

All above chance → frozen features carry real signal; validates the harness (not
a tuned benchmark — 59999 is ~20% into a data-bound run).

## Gotchas baked in
- **Normalization must match pretraining** (0.05/99.95 → [-1,1]). The old seg
  `main.py` used 1–99 → [0,1]; do not copy that for frozen features.
- **ACDC on disk** stores each `patientXXX_frameNN.nii` as a *directory* holding
  one inner `.nii` — `tasks._resolve_nii` handles it.
- Feature cache is keyed by the **hash of the image list**, so tasks over the
  same images+order share one extraction. `--n_max` picks different subsets for
  classification (stratified) vs regression (shuffle), so those won't share.

## Adding a task
Add a `build_*()` returning `{"image","label","group"}` cases + a `TaskSpec` to
`REGISTRY`. Classification labels = ints `0..C-1`; regression = float; `group` =
subject id (keeps a subject out of both train and test).
