# FOMO26 Task 1 — infarct detection

Binary classification of acute ischaemic infarct from clinical brain MRI
(Denmark + India). Scored by **AUROC** on a held-out test set of ~320 cases.
Finetuning set: **21 sessions, 13 positive / 8 negative.**

## Where the bar is

Live FOMO26 validation leaderboard (queried from the Synapse API), plus FOMO25
for history:

| | AUROC |
| --- | --- |
| FOMO26 Methods track, best | 0.777 |
| FOMO26 Open track, best | 0.739 |
| FOMO25 supervised baseline | 0.769 |
| FOMO25 winner | 0.789 |
| A frozen-probe entry on the FOMO26 board | 0.649 |

Nobody has meaningfully beaten the organizers' baseline in two years. The task
is not "get a foundation model to work", it is "generalize from 21 cases".

## Why the obvious approach fails

Measured over the 21 released cases:

| property | value |
| --- | --- |
| lesion volume, smallest | **58 mm³** (12 voxels, single slice) |
| lesion volume, median | 635 mm³ |
| positives under 1000 mm³ | 6 of 13 |
| in-plane spacing | 0.44 – 0.9 mm |
| **slice spacing** | **5.2 – 7.2 mm** (20–30 slices) |
| brain extent | ~130 × 165 × 140 mm |

Our SSL pretraining resizes a crop to 96³, so a whole-brain view has ~1.5 mm
voxels and **one stride-16 token spans ~14,000 mm³**. The smallest lesion is
0.4% of a single token, the median 4.5%. Six of thirteen positives are
sub-token needles that are gone before the transformer sees them — which is
exactly why a global CLS probe scores ~0.65.

The fix is resolution, not capacity:

* resample to **1 mm isotropic** (explicitly permitted preprocessing),
* run the patch embed at **stride 8** (`model_dense.dense_intermediate_layers`,
  zero new backbone parameters, RoPE-3D regenerates positions natively).

A token then spans ~512 mm³ and the smallest lesion is ~11% of one.

## What supervises it

The 13 positives ship voxel-level `seg.nii.gz`. **Segmentation is a training
signal, never an input** — at inference the container gets only the four
images. Using it converts 21 image labels into ~113k labelled lesion voxels
plus millions of labelled background voxels, and lets the 8 negatives supervise
"no lesion anywhere" densely rather than once.

The map is pooled to a scalar with a fixed rule (`pool_score`: top-k mean of the
smoothed probability). Because **AUROC is rank-only**, no calibration and no
second trained stage is needed — the pooled value *is* the submission. An
optional attention-pooled classification head is trained jointly as an
alternative to the fixed rule.

## Learning-free anchor

`physics.py` implements the radiological definition directly: an acute infarct
is **bright on DWI b1000 and dark on ADC** (requiring low ADC is what rejects
T2 shine-through from chronic white-matter disease). Score map is
z(DWI) − z(ADC) inside an eroded brain mask, smoothed at lesion scale.

It has **zero learned parameters**, so its score on the 21 cases is honest
rather than cross-validated:

| feature | AUROC | 95% CI |
| --- | --- | --- |
| `p99` | 0.846 | [0.635, 1.000] |
| `cc_t2` (largest cluster volume) | 0.808 | [0.577, 1.000] |
| `vol_t2` / `vol_t2.5` | 0.769 | [0.538, 0.98] |
| `p999` | 0.712 | [0.481, 0.923] |
| `max` | 0.558 | [0.317, 0.798] |

Read the family, not the maximum: the grid max is selection-inflated, and the
CIs are enormous. But the mechanism is real, and the mid-grid is already at
baseline level. Any learned model that cannot beat this is not earning its
complexity.

## The statistics trap

With 13 positives and 8 negatives the bootstrap CI on AUROC spans **~0.24** —
wider than the entire leaderboard. 21-case AUROC **cannot** rank two decent
models, and there are only 3 validation submissions per track to buy real
feedback with.

So model selection uses **per-lesion detection sensitivity and Dice** (99 GT
lesion components across the 13 positives — an order of magnitude more
independent units), with AUROC as a final sanity gate only.

## Results (pooled out-of-fold, 21 cases)

Scoring rule `cc0.5_conf` / N=50 / max, fixed across runs. **Grid median** is the
median AUROC over all 160 scoring cells -- the robust number, since any single cell
on 21 cases is noise.

| model | AUROC | grid median | components /101 | Dice |
| --- | --- | --- | --- | --- |
| physics only (0 params) | 0.846 | - | 8/13 peak-on-lesion | - |
| 1 mm whole-brain, frozen | 0.817 | - | 8/101 | 0.190 |
| cascade, frozen | 0.885 | 0.731 | 9/101 | 0.224 |
| cascade + unfreeze 4 | 0.913 | 0.837 | 14/101 | 0.260 |
| cascade + unfreeze 8 | 0.904 | 0.904 | 20/101 | 0.270 |
| **cascade + unfreeze 12 (shipped)** | **0.923** | **0.904** | 18/101 | 0.351 |
| cascade + unfreeze 24 | 0.827 | 0.885 | **25/101** | **0.389** |
| cascade + unfreeze 24 + patch embed | 0.846 | 0.798 | 22/101 | 0.326 |

Read the depth curve on grid median: it rises to 8-12 blocks and **turns over** after,
so ~12 is the overfitting boundary at 21 subjects. Training the patch-embed conv hurts
(0.904 -> 0.798): its pretrained filters transfer to 0.5 mm fine.

Full fine-tuning is the best SEGMENTER (25/101, Dice 0.389) and the worst case
CLASSIFIER (0.827) -- more sensitivity means more false positives on hard negatives,
and max-over-proposals converts each into a case-level error. Relevant to tasks 2/4,
which are scored on segmentation quality directly.

We ship **unfreeze 12**: best AUROC, tied-best grid median, and it keeps a 12-block
frozen prefix so the 5-fold ensemble costs ~3x one backbone instead of 5x.

## Multi-seed ensembling, and HOW the members are combined

Retraining the same recipe under seeds 0/1/2 (`cascade_v11_synth`, `_seed1`, `_seed2`)
gives 15 models whose fold splits differ, so each case has 3 genuinely out-of-fold
members. `oof_ensemble.py` scores all of them through the container path and compares
the combination rules (self-checked to 0.0000 against `sweep_stats_n50.json`):

| aggregation | AUROC |
| --- | --- |
| single seed 0 / 1 / 2 | 0.928 / 0.942 / **0.962** |
| average the MAPS, then score (shipped until 2026-08-18) | 0.957 |
| median over members | 0.957 |
| **average the per-ROI SCORES** | **1.000** |
| max over members | 1.000 |

**Averaging maps loses to a single member.** `cc0.5_conf` thresholds at 0.5, so
averaging the K maps first makes the ensemble a per-voxel majority vote: a lesion only
a minority found peaks at m/K and is deleted. sub-10 peaked at exactly 0.333 with 3
members and scored 0.0, which alone accounts for 0.957 vs 1.000. The failure gets
worse as K grows -- at the 15-model ensemble a lesion needs 8 members to agree per
voxel. Averaging the SCORES instead lets a 1-of-K detection still contribute 1/K.
Prefer it over max-over-members (also 1.000): max imports every member's false
positives, and per-ROI averaging additionally requires members to agree on *where*.

1.000 on 21 cases is saturation, not perfection -- the margin is lowest positive
0.0953 vs highest negative 0.0556. The ordering is trustworthy because it rests on a
mechanism; the value is not.

Ensembling also improves the low-variance metrics: components 18/101 -> 23/101, and
Dice rises on the small lesions (sub-05, the 48 mm^3 case, 0.092 -> 0.223).

Other measured results worth not relearning:
* `pos_frac` 0.30 is optimal; 0.20 degrades everything (v3).
* Physics ensembling helps every FROZEN model and hurts every unfrozen one -- the
  adapted backbone has absorbed the mismatch signal.
* Score tiebreaks are anti-correlated here; see `cascade_inference.score_case`.
* The `cls_head` logit posts the highest AUROCs but is not lesion-driven. Do not ship it.

## Layout

| file | role |
| --- | --- |
| `data.py` | case discovery, preprocessing, disk cache |
| `physics.py` | learning-free DWI/ADC mismatch detector |
| `model.py` | multi-modal dense lesion head over the frozen backbone |
| `train.py` | stratified K-fold CV, pooled out-of-fold predictions |
| `inference.py` | shared-backbone ensemble sliding window (container path) |
| `evaluate.py` | re-score through the container path, pooling sweep, ensembling |
| `cascade.py` | proposals, ROI extraction, 0.5x0.5x1.0 mm config |
| `train_cascade.py` | cascade CV training |
| `sweep_cascade.py` | 160-cell scoring sweep from one inference pass |
| `cascade_inference.py` | container inference: shared frozen prefix + K fold tails |
| `oof_ensemble.py` | true out-of-fold score of a multi-seed ensemble, per combination rule |
| `diagnose.py` | is the score computed FROM the lesion? |
| `candidates.py` | proposal recall@N |
| `predict.py` | challenge CLI entrypoint (dispatches on `meta["mode"]`) |
| `container/` | `Apptainer.def`, `package.py`, `build.sh` |

## Reproduce

```bash
# learning-free anchor
PYTHONPATH=. ./env/bin/python -m fomo26.task1_infarct.physics

# 5-fold CV fine-tune (Methods track backbone)
PYTHONPATH=. ./env/bin/python -m fomo26.task1_infarct.train \
    --ckpt work_dir/fomo300k/teacher_213799.pth \
    --config work_dir/fomo300k/config.yaml \
    --out work_dir/fomo26_task1/methods_v1

# re-score through the container path + pooling sweep + physics ensemble
PYTHONPATH=. ./env/bin/python -m fomo26.task1_infarct.evaluate \
    --run_dir work_dir/fomo26_task1/methods_v1

# build the submission
fomo26/task1_infarct/container/build.sh work_dir/fomo26_task1/methods_v1
```

Swap `--ckpt`/`--config` to `work_dir/alldata_ssl_v2` for the Open track.
