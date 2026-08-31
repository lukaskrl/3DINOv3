# FOMO26 Task 2 — meningioma segmentation

Binary segmentation of meningioma from non-contrast clinical brain MRI
(FLAIR + DWI b1000 + SWI/T2*). Scored by **Dice and NSD**. Finetuning set:
**23 sessions, all positive.** Validation 25 cases, test 107 — both Danish,
while the finetuning cohort is Indian.

## Where the bar is

FOMO25, the same task:

| | Dice | NSD |
| --- | --- | --- |
| Winning Methods-track entry (Dolphin_creators) | 0.261 | 0.232 |
| Supervised in-domain baseline | 0.259 | — |
| Supervised out-of-domain baseline | 0.095 | — |

Nobody has solved this. Mean per-case Dice factorises roughly as
(hit rate) × (Dice given a hit), and a cleanly delineated FLAIR-bright mass
scores 0.6–0.8 once found — so 0.26 is a **~35–40% hit rate**. The lever is
detection and false-positive suppression, not boundary refinement.

## What the data actually is (measured)

| property | value |
| --- | --- |
| cases | 23, every one positive |
| susceptibility channel | `t2s` in 15, `swi` in 8 |
| tumour volume | 76 – 111,537 mm³, median **1,226 mm³** |
| median equivalent diameter | ~13 mm |
| in-plane spacing | 0.43 – 0.9 mm |
| **slice spacing** | **5.2 – 7.5 mm** (18–30 slices) |
| single-component cases | 21 / 23 |
| skull-stripped? | **No** — defaced only |

The median tumour is about **two slices thick**. The smallest (5.3 mm) is
thinner than one slice.

Two consequences that shape everything here:

* **Do not skull-strip.** Meningiomas are extra-axial; stripping deletes the
  target. `prepare_case` crops to the whole head.
* **Modality coverage is not guaranteed.** sub-20's `t2s` covers 9 of 21 slices
  and misses two thirds of the lesion. Hence modality dropout in training.

## Why it is hard, and what this package does about it

There is no contrast-enhanced T1. Nothing in the *intensity* signal separates a
meningioma from the other FLAIR-bright thing in an elderly brain — white-matter
hyperintensity — and the test cohort is Danish, ~17 years older than the
finetuning cohort, so WMH is close to universal there and rare here.

What separates them is **location**: meningiomas are extra-axial, WMH is deep.
`anatomy.py` turns that into geometry, via a DWI-b1000-derived parenchyma mask
(DWI is fat-suppressed EPI, so skull and scalp are near-silent — a brain
extractor with no external tool or atlas, which the no-additional-data rule
would make awkward anyway). Two products:

* a **signed-depth channel** (`prior_channel`), fed to the decoder at full
  resolution and deliberately *not* tokenized — the ViT was pretrained on MR
  intensity, not on synthetic distance maps;
* a **hard intracranial gate** (`intracranial_mask`), parenchyma dilated 20 mm.

> **The depth premise does not survive contact with the model's real false
> positives, and the gate that "confirmed" it was circular.** `_gate()` compares
> tumour voxels against 99th-percentile FLAIR-bright voxels sampled inside an
> *eroded* parenchyma mask — which forces the confounder sample to be deep by
> construction. It reports tumour 3.3 mm vs confounder 9.9 mm (20/23 cases) and
> that number means nothing. Measured instead against the components the trained
> model actually ranks first, the ordering **reverses**: the correct component
> sits at median depth 2.8 mm and the wrong top-1 at 1.2 mm (n=8). The model's
> false positives are superficial, in the same anatomical zone as meningiomas —
> not the deep WMH the premise assumed. The depth channel is retained (it is
> geometry the decoder may still use) but it is **not** a ranking feature, and a
> gate has to sample confounders the way the model produces them.

The intracranial gate, which is a coverage claim rather than a discrimination
claim, does hold:

```
intracranial margin   mean GT retained   worst case
      10 mm                0.957            0.410   <- loses 59% of sub-13
      15 mm                0.9999           0.998
      20 mm                1.0000           1.0000
```

The gate is free: 20 mm keeps **every** ground-truth voxel of **every** case
while deleting scalp, diploe and neck from the search space.

> The first version of the brain mask thresholded DWI at the median of the head
> foreground and produced 2,400–3,800 cm³ "brains". Under it the prior *inverted*
> — tumours looked deeper than confounders (34 mm vs 22 mm) — and would have
> shipped a channel that actively hurt. `brain_mask` now checks its output
> against adult physiology (`_gate()` is the guard; run it before believing the
> channel).

## Two bugs worth knowing about

**Label resampling.** `prepare_case` resamples segmentations with nearest
neighbour by default. At 0.43 mm in-plane → 1 mm that point-samples away most of
a small tumour's boundary. Task 2 passes `seg_mode="trilinear"` (partial volume
+ 0.5). Native-space round trip of the label itself:

| | mean Dice | worst |
| --- | --- | --- |
| nearest | 0.890 | 0.613 |
| trilinear | **0.972** | 0.913 |

That is a ceiling on anything we can score, and the gain is concentrated on the
small tumours where the task is decided.

**`DiceLoss(batch=True)`.** MONAI's and nnU-Net's usual setting pools
intersection and union across the batch before taking the ratio, so each patch is
weighted by its tumour volume. With tumours spanning three orders of magnitude, a
300 mm³ meningioma sharing a batch with a 17,000 mm³ one contributes ~2% of the
gradient. Measured on a first 800-iteration run, on cases it had **trained** on:

```
sub-05  vol   8378 mm3   Dice 0.831
sub-04  vol  17048 mm3   Dice 0.765
sub-02  vol  12730 mm3   Dice 0.685
sub-06  vol    300 mm3   Dice 0.000
sub-07  vol    543 mm3   Dice 0.000
sub-09  vol    459 mm3   Dice 0.000
```

It had not memorized a single small tumour. `--dice_batch` now defaults off.
nnU-Net survives `batch=True` because it trains 1000 epochs on hundreds of
cases; 23 cases give one pass through the size range and every patch has to
count equally.

## The decision rule is the submission

Unlike Task 1, whose AUROC was rank-only, Dice and NSD need a calibrated
threshold. `evaluate.py` sweeps threshold × component rule × minimum size ×
intracranial gate over cached out-of-fold maps, **inverted to the native grid**,
because that is what the challenge scores. `postproc.py` applies the winner and
`package.py` refuses to build a container without it.

Three ideas in the rule:

1. **Threshold.** A few-shot model trained with a Dice loss on a heavily
   imbalanced target is usually under-confident; the optimum sits well below 0.5.
2. **One tumour per case** (21/23), picking the component with the largest
   *summed probability* rather than the largest volume — a diffuse low-confidence
   WMH field easily out-volumes a small confident meningioma, and picking by
   volume would systematically choose the confounder on exactly the cohort we are
   tested on.
3. **Never emit an empty mask.** The organizers' validator asserts
   `np.unique(mask) == [0, 1]`, so an all-zero prediction *fails validation*
   rather than merely scoring zero.

## Model selection with 23 cases

Mean-Dice CI over 23 cases is wider than the entire FOMO25 leaderboard for this
task (winner 0.261 against a 0.259 baseline). So `evaluate.py` reports, next to
every candidate: **hit rate** (the larger and more stable factor) and a
**small (<1000 mm³) vs. large breakdown** — a rule that wins on aggregate Dice by
sacrificing small tumours is buying a number that will not survive the shift to
an older cohort.

## Layout

| file | role |
| --- | --- |
| `data.py` | case discovery, preprocessing, disk cache, `--selftest` |
| `anatomy.py` | parenchyma mask, signed-depth prior, intracranial gate, `_gate()` |
| `model.py` | Task 1's dense head with `n_prior=1`; input assembly |
| `train.py` | volume-stratified K-fold, writes out-of-fold probability maps |
| `postproc.py` | probability map -> submitted mask |
| `evaluate.py` | decision-rule sweep, scored in native space |
| `predict.py` | challenge CLI entrypoint |
| `container/` | `Apptainer.def`, `package.py`, `build.sh` |

Reused unchanged: `fomo26/common/{io,backbone,metrics}.py`,
`fomo26/task1_infarct/{model,inference}.py`,
`dinov3/eval/medical/seg/model_dense.py`.

## Reproduce

```bash
# preprocessing is exactly invertible (mean label ceiling 0.972)
PYTHONPATH=. ./env/bin/python -m fomo26.task2_meningioma.data --selftest

# the prior must pass its gate before you trust it
PYTHONPATH=. ./env/bin/python -m fomo26.task2_meningioma.anatomy

# 5-fold CV fine-tune (Methods track backbone)
PYTHONPATH=. ./env/bin/python -m fomo26.task2_meningioma.train \
    --ckpt work_dir/fomo300k/teacher_213799.pth \
    --config work_dir/fomo300k/config.yaml \
    --out work_dir/fomo26_task2/methods_v1

# choose threshold + post-processing on the out-of-fold maps
PYTHONPATH=. ./env/bin/python -m fomo26.task2_meningioma.evaluate \
    --run_dir work_dir/fomo26_task2/methods_v1

# build the submission
fomo26/task2_meningioma/container/build.sh work_dir/fomo26_task2/methods_v1
```

Swap `--ckpt`/`--config` to `work_dir/alldata_ssl_v2` for the Open track.

Long runs must be launched **detached** (`setsid`), not backgrounded from an
agent session — see `tools/run_task2_ab.sh`.

## Runtime

Budget is 120 s/case on one H100. Measured on an A6000 (slower), largest case
(187×230×176 at 1 mm, 7.6 M voxels), 5-fold ensemble sharing one frozen backbone:

| configuration | time |
| --- | --- |
| overlap 0.5, no TTA | 29 s |
| overlap 0.25, no TTA | 22 s |
| overlap 0.25, 3-way flip TTA | 65 s |
