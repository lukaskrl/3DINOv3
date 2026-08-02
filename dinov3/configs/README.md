# 3D SSL configs

Four stages, run in order. Each continues from the previous stage's **teacher
checkpoint** (`work_dir/<run>/checkpoint_<ITER>.pth` — the consolidated `.pth`, not
the sharded `ckpt/<iter>/` DCP directory; use
`tools/extract_teacher_checkpoint.py` to produce one).

| Stage | Config | Status | Needs handed to it |
|---|---|---|---|
| 1. Pretrain | `ssl_pretrain.yaml` | validated | nothing — trains from scratch |
| 2. Gram anchoring | `ssl_gram_anchor.yaml` | validated | `student.resume_from_teacher_chkpt`, `gram.ckpt` |
| 3. High-res adaptation | `ssl_highres_adapt.yaml` | **untested in 3D** | `student.resume_from_teacher_chkpt`, `gram.ckpt` |
| 4. Distillation | `ssl_distillation.yaml` | **untested in 3D** | `distillation.checkpoint_path` |

Stages 3 and 4 are translations of the 2D recipes in [train/](train/) onto the 3D
knobs. The code paths they use exist and are exercised in 2D, but neither config
has been run on this codebase — each carries a header listing what to verify
first. Stages 1 and 2 are the ones behind the reported results.

`ssl_default_config.yaml` is not a stage. `get_default_config()` loads it as the
base that every config above is merged onto, so it defines the full key schema and
the fallback value for anything a stage config omits.

[train/](train/) is upstream DINOv3's original 2D configuration set, kept unmodified
for reference.

## Running a stage

All four go through the same entry point — the stage is whichever config you pass:

```bash
# stage 1
python tools/run.py pretrain --config dinov3/configs/ssl_pretrain.yaml \
    --out work_dir/pretrain --gpus 0,1

# stage 2 (anything after `--` is an OmegaConf override)
python tools/run.py pretrain --config dinov3/configs/ssl_gram_anchor.yaml \
    --out work_dir/gram_anchor --gpus 0,1 -- \
    student.resume_from_teacher_chkpt=work_dir/pretrain/checkpoint_299999.pth \
    gram.ckpt=work_dir/pretrain/checkpoint_299999.pth
```

Always give a later stage a **fresh `--out`**: pointing it at the previous stage's
directory makes the checkpointer resume that run instead of starting the new one.

## Gotchas

- **`hrft` is dead config.** The block exists in the defaults but no Python in this
  repo reads it. Resolution is changed through `crops.global_crops_size`, not that flag.
- **Distillation asserts against the teacher config.** `ibot.separate_head`,
  `dino.head_n_prototypes`, `ibot.head_n_prototypes` and `student.patch_size` must
  match between `ssl_distillation.yaml` and whatever
  `distillation.full_cfg_path` points at, or setup fails. Change one, change both.
- **3D token counts grow cubically.** `(crop/16)³`: 96→216, 128→512, 160→1000,
  192→1728 tokens, against O(tokens²) attention. Re-check batch size after any
  crop-size change.
- **Dataset paths resolve from `DATA_ROOT`** via `${oc.env:DATA_ROOT,./data}`; the
  mixed-corpus `sampling_*` keys assume a multi-dataset datalist and can be set to
  `null` for a single dataset.
