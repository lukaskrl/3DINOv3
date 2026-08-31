# FOMO26 Task 3 — brain age regression

Predict chronological age (years) from a **single T1w** brain MRI.
Scored by **mean absolute error and Pearson r**, combined as the average of the
two metric ranks. Task weight in the unified leaderboard: **10%**.

Everything below marked *(measured)* was computed on the 494 local finetuning
cases; everything marked *(published)* comes from the FOMO25 paper
(arXiv:2604.11679), the FOMO26 site, or the BIAS design doc (Zenodo 19714192).

## Contract

```
apptainer run --nv container.sif --t1 /input/t1.nii.gz --output /output/age.txt
```

One case per invocation, **120 s on one H100**, output is a text file holding a
single finite float — the age in years. There is **no range check** on the
value (unlike tasks 1 and 5). Verified against `fomo26/container-validator`
(`TaskDef` inputs for task3 are exactly `("--t1",)`).

Two contract details worth writing down:

* The April design doc says a task-3 case carries **T1w *and* T2w**. The June
  container validator passes **only `--t1`**. The validator is what runs, so the
  model must be T1-only. Do not build a two-channel model.
* The validator's `display_name` for task3 reads "Lesion Volume Regression" —
  a copy-paste leftover, not a different task.

## Where the bar is

FOMO25, same task, same hidden test set *(published)*:

| | MAE (y) | r |
| --- | --- | --- |
| **Best methods-track entry** (FOMO2JOMO) | **10.96** | 0.651 |
| Organizer baseline `unet_b` | 12.05 | 0.538 |
| Organizer baseline `unet_xl` | 12.82 | 0.446 |
| Supervised in-domain reference | ≈13.05 | — |
| Best open-track entry (FOMO2JOMO) | 6.80 | 0.861 |

The whole methods-track field spanned roughly ±2 years around "predict the
mean". The open-track 6.80 is not a comparable result: that team took
**BrainAgeNeXt off the shelf** — a supervised brain-age model trained on 11,574
age-labelled T1w scans — kept its original regression head, did **no**
finetuning, and applied a global bias shift. Legal in the open track only.

**The FOMO25 numbers are a soft target, because the task changed.** FOMO25 gave
200 finetuning cases from Boston (mean age 61.9) against a Danish test set
(mean 48.7). That 13-year covariate shift is most of why the field sat at 11–12.
FOMO26 ships **494** cases *(measured)* spanning 19–80 with mean **45.2** —
i.e. the finetuning distribution now nearly matches the test distribution. See
"Why this year is easier" below.

## What the data actually is *(measured)*

| property | value |
| --- | --- |
| cases | **494**, one session each, `t1w.nii.gz` only |
| label | `labels/sub-XXX/ses-01/labels.txt`, integer years |
| grid | **176 × 256 × 256, 1.0 mm isotropic, RAS — identical for all 494** |
| skull-stripped | **yes** (89% exact zeros, corners empty), defaced |
| intensity | non-negative, **arbitrary per-volume scale** (max 432–993) |
| age range | 19–80, mean 45.2, sd 17.4, **bimodal** (peaks ~23 and ~58) |
| gradient anisotropy | 1.08–1.10 across *all* cases — near-isotropic |

That last row matters. The design doc says the finetune cohort was acquired at
5.07 mm slice thickness and validation/test at 3.88 mm, but the delivered
volumes show **no through-plane blur anisotropy at all**. These are SynthSR-style
1 mm isotropic reconstructions (the finetune source is cited as the SynthSR MGH
Wild cohort). The organizer preprocessing has largely **erased the acquisition
fingerprint** — which is good news, and changes what the domain gap actually is.

### Cohort structure

Subject index is not random — it encodes cohort *(measured)*:

| block | n | mean age | sd |
| --- | --- | --- | --- |
| sub-001 … sub-200 | 200 | **59.2** | 12.2 |
| sub-201 … sub-494 | 294 | **35.6** | 13.6 |

The first block is, to within sampling noise, the FOMO25 Boston/MGH finetuning
set (published as 200 cases, mean 61.9). FOMO26 appears to have kept it and
added 294 mostly-younger cases. K-means on acquisition fingerprints does **not**
recover this split (clusters cut across it), so the two blocks differ in **age
distribution, not appearance**. Age vs. subject index correlates at r = −0.61 —
never use a contiguous or index-ordered split.

## Measured baselines

Five-fold random CV over all 494, ridge regression:

| features | dim | CV MAE | r |
| --- | --- | --- | --- |
| predict the mean | — | 15.44 | — |
| **morphometry** (12 hand-crafted) | 12 | **6.58** | 0.878 |
| 3Dino frozen, 96³ input, cls | 1080 | 7.77 | 0.827 |
| 3Dino frozen, 96³, octant-pool | 8640 | 7.17 | 0.860 |
| 3Dino frozen, **192³**, octant-pool | 8640 | **6.24** | 0.895 |
| 3Dino frozen, native 1 mm (176×224×192), octant-pool | 8640 | 6.36 | 0.888 |
| 192³ + native octant-pool + morphometry | ~18k | **5.90** | 0.903 |

Backbone: `work_dir/fomo300k/teacher_213799.pth`, vit3d_large, embed_dim 1080,
**isotropic 16³ patch embed** (confirmed from the checkpoint —
`patch_embed.proj.weight` is `(1080, 1, 16, 16, 16)`; the `patch_size_3d:
[2,16,16]` key in the run config is dead on this code path).

Three conclusions, all load-bearing:

1. **Input resolution is the dominant frozen-feature knob.** Mean-pooled tokens
   go 7.39 → 6.42 MAE from 96³ to 192³. At 96³ the whole brain is 6³ = 216
   tokens at ~1.7 mm; age lives in sulcal width and ventricle boundaries, which
   that grid cannot represent. **Do not reuse the 96³ probe geometry here.**
2. **Spatial pooling beats global pooling.** Octant-pooled patch tokens beat
   both mean-pool and CLS at every resolution — atrophy is regionally
   heterogeneous, and CLS throws that away.
3. **A frozen probe is not competitive on its own.** 12 hand-crafted
   morphometry features beat 1080-d CLS features. The pretrained backbone earns
   its keep through finetuning, not through linear probing — consistent with
   what we already measured on the segmentation benchmarks (pretrained-vs-scratch
   was +6.2 Dice on AMOS while frozen probes were unimpressive).

## The real problem: shrinkage under covariate shift

Random 5-fold CV over 494 cases is **in-domain and badly optimistic**. Training
on cohort A (sub ≤ 200, mean 59.2) and testing on cohort B (mean 35.6)
reproduces the published leaderboard almost exactly *(measured)*:

| A → B | MAE | r | pred sd |
| --- | --- | --- | --- |
| frozen probe, raw | 11.04 | 0.732 | 9.0 |
| + age-balanced sample weights | **9.57** | 0.748 | 10.2 |
| + train-side de-shrink (no test labels) | **9.58** | 0.732 | 10.5 |
| + *oracle* mean shift (uses test labels — upper bound) | 7.87 | 0.732 | — |
| morphometry only, raw | **9.82** | **0.774** | — |

11.04 MAE / r 0.73 against a published winner of 10.96 / 0.651 — the simulation
is faithful. And it isolates the failure mode: **the model predicts sd 9.0
against a true sd of 13.6.** It is regressing to the training mean. That single
pathology is worth ~1.5 MAE, and it is why every top FOMO25 team independently
built anti-mean-collapse machinery (age-balanced sampling, binned resampling, a
variance penalty on the loss) plus a post-hoc bias correction.

Two further findings from the same experiment:

* **Morphometry is more robust under shift than the deep features** (9.82 vs
  11.67 raw, and the best r of anything tested). Hand-crafted volumetric ratios
  do not encode cohort-specific texture. It belongs in the final ensemble as a
  shift-resistant member, not just as a sanity baseline.
* **Do not blindly rescale predictions onto the published test moments.**
  Matching predictions to (48.7, 17.0) made A→B *worse* — 11.04 → 14.64. It only
  helps if the assumed target moments are right, and the cost of being wrong is
  large and one-directional. Prefer the train-side de-shrink, which buys nearly
  the same gain with no distributional assumption.

## Why this year is easier than the leaderboard suggests

The FOMO25 field's 11–12 MAE was mostly the 62 → 49 year cohort shift. FOMO26's
494-case finetuning pool has mean 45.2 / sd 17.4 against a stated test set of
mean 48.7 / sd 17.0 — nearly the same distribution, and it now covers the young
end that FOMO25's Boston-only set entirely lacked.

Honest expectation for a well-built entry: between the in-domain 5.99 and the
worst-case-shift 9.57, so **roughly 7–8 MAE frozen, and better finetuned**,
against a 10.96 record. This is the most winnable of the four tasks we have
looked at — the bar is low, the data is plentiful and clean, and the failure
mode is diagnosed.

## Built and measured

`data.py` / `physics.py` / `model.py` / `train.py` are in place. The 494 cases
cache to one 5.3 GB fp16 memmap at 160×192×176 (the largest brain in the set is
158×186×162 mm, so nothing is clipped), grid 10×12×11 = 1320 tokens.

**Final pipeline — entirely frozen, no finetuning.** `fit.py` → `predict.py`:

```
stride-4 patch embed → layer-19 tokens → 3³ pooling → flip-TTA
    → ridge → OOF-calibrated de-shrink                        [deep,   w=0.7]
intensity-threshold morphometry → ridge → de-shrink           [anatomy, w=0.3]
```

| protocol | MAE | r |
| --- | --- | --- |
| out-of-fold over all 494 (in-domain) | **4.80** | 0.938 |
| cohort A → B (worst-case 24-year shift) | **6.01** | 0.868 |
| cohort B → A | **6.58** | 0.803 |
| *FOMO25 methods-track winner, for reference* | *10.96* | *0.651* |

`w_morph = 0.3` is the consensus optimum: best or within noise of best on all
three protocols (A→B prefers 0.3–0.4, B→A prefers 0.0–0.3, in-domain prefers
0.3). It was chosen on the transfer protocols, not the in-domain one.

Two calibration details worth keeping:

* **The de-shrink reference is fitted on out-of-fold predictions, not in-sample
  ones.** In-sample ridge predictions have inflated spread, so calibrating
  against them under-corrects the very shrinkage the step exists to fix. Moving
  to OOF calibration alone took the blend from 5.19 to 5.02 in-domain.
* **Flip-TTA on the features** (average the volume with its L/R mirror before the
  ridge) is worth ~0.3 MAE and +0.01 r, and is anatomically free.

Container verified end-to-end: `predict.py --t1 ... --output ...` writes a single
float and runs in **52 s/case including backbone load** on an A6000, against a
120 s budget on an H100 (which is roughly 2–3× faster in bf16, so expect ~20–25 s
there). The margin is real but thinner than at stride 8 — **if the submission
ever times out, `extract.py:STRIDE = 6` is the drop-in fallback** at 1.34 s per
forward instead of 10.4, costing ~0.4 MAE on A→B. Do not add a fold ensemble on
top of stride 4 without re-timing.

### Token resolution is the single biggest lever

A stride-16 token at 1 mm spans 4096 mm³ — coarse against the sulcal and
ventricular detail that carries the age signal. Re-running the pretrained 16³
patch-embed conv at **stride 8** doubles token resolution (1320 → 9177 tokens)
with **zero new parameters**, exactly as Task 1 does for small lesions:

| frozen 3Dino ridge, de-shrunk | A→B MAE | r | CV MAE | r |
| --- | --- | --- | --- | --- |
| stride 16, 2³ pool | 9.73 | 0.721 | 6.39 | 0.891 |
| **stride 8, 2³ pool** | **8.03** | **0.821** | **5.46** | **0.918** |
| stride 8, 3³ pool | 7.91 | 0.822 | 5.33 | 0.924 |
| stride 8, 4³ pool | 7.95 | 0.821 | 5.21 | 0.926 |
| stride 16 ⊕ stride 8 concatenated | 9.11 | 0.769 | 5.79 | 0.908 |

Stride is worth ~1.7 MAE and +0.10 r; pooling granularity beyond 2³ is worth a
further ~0.1–0.25. Concatenating the two strides is **worse than stride 8 alone**
— the coarse features add dimensionality without information, so drop them.

**Finer than stride 8 is affordable** (an earlier note here claimed otherwise;
that was wrong). Attention is quadratic in *compute*, but `dinov3.layers.attention`
goes through `scaled_dot_product_attention`, which dispatches to a
memory-efficient kernel — so peak memory barely moves and the cost is wall-clock,
not VRAM. Measured on one A6000, single forward to layer 19:

| stride | token grid | tokens | s/forward | peak VRAM |
| --- | --- | --- | --- | --- |
| 8 | 19×23×21 | 9,177 | 0.48 | 2.2 GiB |
| 6 | 25×30×27 | 20,250 | 1.34 | 2.6 GiB |
| 4 | 37×45×41 | 68,265 | 10.39 | 4.3 GiB |

Stride 4 with flip-TTA is ~21 s/case plus ~8 s of backbone load — still inside
the 120 s budget. The real cost is offline: 494 cases × 2 flips × 10.4 s ≈ 2.9 h
per extraction pass.

Note what a finer stride does and does not do. The 16³ kernel and its receptive
field are unchanged; only the sampling lattice gets denser (stride 8 = 50%
overlap between neighbouring tokens, stride 4 = 75%). It buys spatial sampling
density, not new information — but it has **not** saturated by stride 8:

| deep member alone, de-shrunk | A→B MAE | r | OOF MAE | r |
| --- | --- | --- | --- | --- |
| stride 16 | 9.73 | 0.721 | 6.39 | 0.891 |
| stride 8 | 7.44 | 0.841 | 5.21 | 0.928 |
| stride 6 | 6.86 | 0.850 | 5.08 | 0.931 |
| **stride 4** | **6.59** | **0.855** | **4.90** | **0.935** |

Gains decelerate (−2.29, −0.58, −0.27 MAE on A→B) but never turn over, so
**stride 4 is the production setting**. Stride 4 wins A→B and in-domain; B→A
prefers stride 6 by 0.05 MAE, which is noise. Concatenating two strides is again
worse than the finer one alone (6+4 → 6.77 vs 6.59), the same pattern as 16+8 and
8+6: the coarser lattice adds dimensionality without information.

This also reverses an earlier ordering. At stride 8 the deep features finally
beat morphometry on correlation (r 0.821 vs 0.774), where at stride 16 they lost
on both metrics. Extraction costs ~0.75 s/case frozen — irrelevant against the
120 s budget.

### Finetuning, first attempt: loses to the frozen blend

`--protocol ab --unfreeze 4 --epochs 40 --balanced 1`, LDL head, 16 min on one
A6000:

| | MAE | r | pred sd |
| --- | --- | --- | --- |
| finetuned, last 4 blocks | 11.31 | 0.638 | 13.6 / 13.6 |
| frozen blend (same protocol) | **7.97** | **0.795** | 11.4 / 13.6 |
| frozen morphometry alone | 7.59 | 0.774 | 13.1 / 13.6 |

Training L1 fell to ~4.7 while test MAE sat at 11.3 — it memorised a 200-case
cohort. Unfreezing 4 ViT-L blocks is ~56 M trainable parameters against 200
training volumes, and no amount of balanced sampling fixes that arithmetic.

The LDL head did exactly what it was designed to do (predicted sd 13.6 against a
true 13.6 — zero shrinkage, versus the ridge's 8.6), and the de-shrink correctly
made it slightly *worse* (11.31 → 11.58), which is a clean confirmation of the
"apply only where the diagnostic says so" rule. The mechanism worked; the
generalisation did not.

Caveat on scope: A→B is the *hardest* configuration — 200 training cases and a
24-year shift. The real setting has all 494 cases spanning 19–80. Finetuning
deserves a CV-protocol run before being written off, but it now has to beat 5.28,
not 12.05.

### Longer training makes it worse, not better

The obvious objection to the above is that 40 epochs is short and 4 unfrozen
blocks is not the **full unfreeze** that was decisive on Task 2 (0.146 → 0.576
Dice). So: 200 epochs, all 24 blocks trainable (341 M params), lr 1e-4 with a
0.1× backbone multiplier, A→B protocol, 2.5 h:

| epoch | 10 | **20** | 40 | 80 | 120 | 200 |
| --- | --- | --- | --- | --- | --- | --- |
| MAE | 12.11 | **11.71** | 17.49 | 15.62 | 15.29 | 17.32 |
| r | 0.657 | **0.730** | 0.645 | 0.597 | 0.551 | 0.536 |
| train loss | 8.93 | 5.24 | 2.53 | 0.70 | 0.33 | 0.14 |

It peaks at **epoch 20** and degrades monotonically after. Training loss reaches
0.14 — it memorises 200 volumes outright. More training time is not the missing
ingredient; the run was already past its optimum at the point the 40-epoch run
stopped.

**Why Task 2's lesson does not transfer.** There, full unfreeze was the whole
ballgame because segmentation supplies dense voxel-wise supervision — tens of
thousands of labelled voxels per case. Here each case carries exactly **one
scalar**. 494 numbers cannot constrain 341 M parameters, and no schedule fixes
that arithmetic. This is a property of the task, not of the recipe.

Two finetuning configurations have now lost to the frozen ridge *at matched
stride* (4-block: 11.31 vs 9.73; full unfreeze: 11.71 vs 9.73), so the effort
went into features instead — where stride-8 alone bought 1.7 MAE. `train.py`
retains `--unfreeze -1`, `--stride` and `--grad_ckpt` if this is ever revisited;
stride-8 finetuning would need `--grad_ckpt 1`, since 9177 tokens through 24
trainable blocks will not otherwise fit.

### Three things measurement contradicted

Recorded because they were in the original plan and are wrong:

* **Label-distribution learning does not automatically beat an L1 head.** On
  frozen features an MLP with plain balanced L1 scored 10.15 A→B against LDL's
  11.23. LDL delivers what it promises — predicted sd 12.4 vs L1's 11.5 — but
  better-calibrated spread did not convert into better MAE or r here. It earns
  its place in the *finetuned* model, where a scalar head is much more prone to
  collapse (the finetune run holds sd 13.7 against a true 13.6), not in the
  frozen readout.
* **De-shrinking is a fix for one specific pathology, not a universal gain.** It
  is worth 2.2 MAE on ridge (9.82 → 7.59 for morphometry, 11.96 → 9.73 for
  3Dino) because heavy L2 over-shrinks the predictions. It is a **no-op** on an
  MLP head that already has correct spread (10.33 → 10.26). Apply it where the
  shrinkage diagnostic says it is needed; do not apply it blindly.
* **A frozen probe *is* competitive after all**, provided it is blended. The
  earlier conclusion ("frozen probing is not competitive, the backbone earns its
  keep through finetuning") held for any single frozen feature set, but the
  morphometry ⊕ 3Dino blend at 7.97 A→B is already far past the published bar.
  Finetuning now has to beat a strong baseline rather than a weak one.

## Backbone check: alldata_ssl_v2 does not displace fomo300k

`alldata_ssl_v2` @ 299999 is a different animal — `vit3d_base`, **8³ patch**,
720-dim, 12 blocks, **92 M params** against fomo300k's ViT-L/16³, 1080-dim,
24 blocks, 341 M. Natively half the patch size at a quarter of the parameters.
Tapped at block 9 (0.83 relative depth, matching tap 19/24 on the big model),
everything else identical:

| backbone | tokens | A→B MAE | r | OOF MAE | r |
| --- | --- | --- | --- | --- | --- |
| alldata ViT-B/8³, stride 8 | 10,560 | 7.95 | 0.816 | 5.66 | 0.915 |
| alldata ViT-B/8³, stride 4 | 78,819 | 6.83 | 0.834 | 5.15 | 0.932 |
| **fomo300k ViT-L/16³, stride 4** | 68,265 | **6.59** | **0.855** | **4.90** | **0.935** |

alldata loses at every matched setting, including its own best config — the one
that most exploits the finer native patch. Note the comparison confounds
pretraining corpus with capacity (92 M vs 341 M), so it does **not** show that
CT + body-MRI pretraining is bad for brain T1w; it shows this particular smaller
checkpoint does not win here.

The two backbones *are* mildly complementary at stride 4, unlike at stride 8
where the ensemble was actively worse:

| blend (+ 0.3 morphometry) | A→B MAE | r | OOF MAE | r |
| --- | --- | --- | --- | --- |
| fomo300k s4 only | 6.26 | 0.868 | 4.81 | 0.938 |
| 0.35 fomo300k s4 + 0.35 alldata s4 | **6.16** | **0.870** | **4.71** | 0.940 |
| concatenated s4 features | 6.41 | 0.869 | 4.71 | **0.942** |

**But this is open-track only and we are not taking it.** alldata_ssl_v2 is
pretrained on CT and body MRI outside FOMO300K, so any submission using it leaves
the methods track. The gain is 0.10 MAE for a second backbone at inference, and
there is a live rules question about whether one submission may carry two
pretrained checkpoints at all ("each submission must use the same pretrained
checkpoint across all downstream tasks" — that constrains across tasks, but the
intent for within-task is unclear; email fomo26@di.ku.dk before relying on it).

**Methods-track submission stays fomo300k stride-4 + morphometry.**

## Container

```
fomo26/task3_brainage/container/
  package.py      stage build/task3/{model,app}, with two build-breaking guards
  Apptainer.def   image definition
  build.sh        run from the REPO ROOT
```

```
PYTHONPATH=. ./env/bin/python -m fomo26.task3_brainage.fit --features <deep.npz>
fomo26/task3_brainage/container/build.sh task3_brainage.sif
```

Everything Task 1 paid for in failed builds is carried over: a staged app tree
rather than the live source (copying `fomo26/` wholesale once shipped a sibling
task's checkpoints, 12 GB instead of 7.6), the model dir staged **outside**
`fomo26/`, `--arch amd64`, `--ignore-subuid` (subuid maps exist but the setuid
`newuidmap` helpers do not), and the `kernel.apparmor_restrict_unprivileged_userns=0`
prerequisite. Dependencies were re-traced for *this* task's closure by running a
full single-case prediction and reading back `sys.modules`.

Two things specific to Task 3, both found while building this:

* **`build/model` is shared across tasks.** Task 1 stages there too, and 300 MB of
  its open-track `fold*.pth` plus a stale `meta.json` were sitting in the dir that
  would have been copied into this image. Staging is now per-task
  (`build/task3/`), and `package.py` **fails the build** on any file in the model
  dir other than `model.json`, `backbone.pth`, `config.yaml`.
* **`package.py` refuses to build if `model.json` disagrees with `extract.py`'s
  live `stride`/`tap`/`pool`.** The ridge coefficients are only meaningful against
  the exact feature construction they were fitted on, so a stride change without a
  re-fit yields a container that loads cleanly and predicts nonsense — the one
  failure mode that no smoke test would catch.

`wandb` is deliberately absent: it appears in the trace, but only via
`dinov3/logging/wandb_logger.py`, which wraps it in `try/except ImportError`.
scikit-learn is not needed either — `members.RidgeMember.predict` is pure NumPy
and sklearn is imported lazily inside `.fit()`, which the container never calls.
Both it and monai/SimpleITK/einops are installed anyway as ~300 MB of insurance.

**Verified before building:** the staged tree runs standalone from outside the
repo (`cwd=/tmp`, only `build/task3/app` on the path), resolves `dinov3` to the
staged copy, and predicts 66.32 for sub-001 in **43 s** — matching the in-repo
result exactly. Staged sizes: model 1.56 GB, app 2.5 MB.

### Validation: ALL 12 TESTS PASSED

Official FOMO26 validator, GPU enabled, `task3_brainage.sif` (4.7 GB):
instance start, GPU visible inside the container (2 devices), entrypoint runs
rc=0, output exists / non-empty / valid UTF-8 / single float / finite.

`validate.sh` vendors the validator at `./container-validator` and materializes
its **git-lfs fixtures** — upstream ships them as 130-byte LFS pointers, and
cloning without git-lfs leaves stubs that fail to load as NIfTI, which then looks
like a bug in *our* container. It also only requires PyYAML, not the full
`requirements.txt`: task3's output is text and `output_text.py` is stdlib-only;
numpy/nibabel are imported lazily inside the NIfTI/numpy checks task3 never runs.

Two host issues it works around, neither a container defect: `runner.py:45`
hardcodes `--nvccli`, which apptainer refuses under setuid and which needs
`nvidia-container-toolkit` installed; the script falls back to legacy `--nv`
(host GPU-injection only — all compliance tests unchanged) if it sees that error.

### The clamp is load-bearing, and should be tightened

The validator's fixture is **32×32×16 synthetic noise**, not a brain. On it the
members predicted **245 and 347 years** — the bbox-extent features (32/32/16 vs a
trained range of 123–158 mm) are far outside the ridge's support, so it
extrapolates wildly. Only `predict.py`'s clamp produced a valid output.

On real data this never happens (measured):

| protocol | blend prediction range | outside [18, 90] |
| --- | --- | --- |
| out-of-fold, in-domain | 6.0 – 89.4 | 12 / 494 |
| A→B (24-year shift) | 13.6 – 74.0 | 5 / 294 |
| B→A | 14.8 – 79.1 | 2 / 200 |

The current `[5, 100]` clamp binds on 0/494. But the challenge population is
documented as adults **≥18**, so predictions below 18 are certainly wrong, and
tightening to `[18, 95]` is free and principled (not tuned on test data):

| clamp | in-domain MAE / r | A→B | B→A |
| --- | --- | --- | --- |
| [5, 100] (current) | 4.806 / 0.9380 | 6.258 | 6.716 |
| **[18, 95]** | **4.723 / 0.9402** | **6.232** | **6.699** |
| [19, 80] (training range — overfits) | 4.664 / 0.9417 | 6.213 | 6.689 |

Worth ~0.08 MAE, which is noise. The real argument is damage control on the
one-shot test set: a single pathological case clamped at 100 against a mean age
of ~49 costs ~51/800 ≈ 0.06 MAE on its own. **Requires a rebuild**, so it is
queued for the test submission rather than applied mid-validation.

## Validation attempt 1: FAILED — MAE 34.51, r 0.215

Submission 9776082, team LST-FE, method track. For scale: predicting the constant
cohort mean scores ~13.6, and the current leaderboard leader is 9.56. This was
worse than every scored entry but three.

**Root cause: the pipeline never resampled.** `prepare_volume` placed the *native
voxel* array straight into the fixed 160×192×176 **voxel** box. The finetuning set
is uniformly 176×256×256 at 1.0 mm isotropic RAS (SynthSR-style reconstructions),
so this was correct by accident on every case we could test. The validation and
test sets get **"RAS + skull-strip with SynthSeg" only** (FOMO26 FAQ), over
clinical acquisitions whose native slice thickness the design doc puts at ~3.9 mm.

Reproduced locally on sub-001 (true age 72), morphometry member alone:

| input | brain fills box | predicted age |
| --- | --- | --- |
| 1×1×1.0 mm (as trained) | 22.8% | 55.5 |
| 1×1×2.0 mm | 11.6% | 84.3 |
| 1×1×3.9 mm | 6.0% | **128.6** |
| 1×1×5.0 mm | 4.6% | **144.9** |
| 0.9×0.9×3.9 mm (clinical) | 5.2% | **130.2** |

Clamped to [5, 100] those all become ~100. That established the bug was real, but
**not** that it accounted for the observed score — a plausible mechanism is not an
explanation, and shipping a fix for the wrong cause would have burnt attempt 2.

### Reproducing the failure — the bug is the whole story

`exp/reproduce_attempt1.py` replays it: the **shipped** coefficients
(`build/task3/model/model.json`, clean-fit, w_morph = 0.30) through the **old**
unresampled preprocessing, on the 494 cases resampled onto simulated clinical grids
(slice thickness N(3.9, 1.9) clipped to [1, 8], in-plane from {0.9, 1.0, 1.1},
seed 0, n = 160).

| | MAE | r | mean prediction |
| --- | --- | --- | --- |
| **reproduction** | **42.50** | **0.264** | 83.3 (true 42.2) |
| **leaderboard attempt 1** | **34.506** | **0.215** | — |

Same regime, same collapsed correlation. The reproduction slightly *over*-predicts
the damage, and the thickness breakdown says why:

| simulated thickness | n | MAE | mean prediction |
| --- | --- | --- | --- |
| 1–2 mm | 32 | 10.43 | 47.8 |
| 2–3 mm | 29 | 33.08 | 74.6 |
| 3–4 mm | 32 | 53.16 | 91.6 |
| 4–5 mm | 23 | 51.29 | 99.9 |
| 5–8 mm | 44 | 59.70 | 100.0 (saturated) |

Cases ≤ 4 mm score 32.19, ≤ 5 mm score 35.98. So 34.506 corresponds to an effective
mean slice thickness of ~**2.5–3 mm** — thinner than the design doc's 3.9 ± 1.9,
i.e. the validation set holds a meaningful fraction of near-isotropic scans. That is
a measurement of the hidden set's geometry, taken through the leaderboard.

**Conclusion: no second failure of comparable size is hiding.** Something worth
2–3 MAE cannot be excluded; the 20+ MAE regime is fully accounted for.

Two things this contradicted, both of which had been asserted here on estimates:

* *"Roughly half the cases were wrecked."* No — 54% saturated at the clamp and
  essentially all were damaged; even the ≤ 2.5 mm subset scores MAE 15.
* *Morphometry was assumed to be the member that saturated.* It was the **less**
  damaged one: morph 41.13 / r 0.352 against **deep 43.00 / r 0.129, mean
  prediction 127.1**. The deep member is 70% of the blend and was the bigger
  casualty — out-of-distribution box occupancy destroys ViT features more
  thoroughly than it destroys threshold morphometry.

Two things let this through, both worth remembering:

* **Every protocol we had was blind to it.** In-domain OOF, A→B and B→A all draw
  from the same uniformly-1 mm pool, so none could see a geometry assumption.
* **The container validator passed 12/12.** Its fixture is 32×32×16 synthetic
  noise; it checks output *format*, never plausibility. The 245/347-year raw
  predictions it printed were the warning, and they read as a fixture artefact.

### The fix

`data.py:load_standardized` reorients to RAS (`as_closest_canonical`) and
resamples to 1.0 mm isotropic before anything else. `predict.py` now loads once and
feeds **both** members the same standardized array — previously it loaded the raw
volume separately for morphometry, which is how thick-slice data reached the
anatomy member unresampled. It also logs native spacing per case, which is the
record that would have caught this immediately.

Two properties verified, and both are why this needs **no refitting**:

* **Exact identity on 1 mm RAS input** — `max |old − new| = 0.00e+00` over 8 cases,
  shapes unchanged, `prepare_volume` bit-identical. So every measured number and
  every fitted ridge coefficient remains valid.
* **Anisotropic input repaired** — brain-fill back to 23–26% from 5–6%, and
  morphometry on sub-001 goes from 128–145 to 36–51 years.

### Residual: thick-slice blur is a real domain gap

The fix restores geometry, not information. Resampling 3.9 mm slices to 1 mm
cannot recover detail, and morphometry still drifts (sub-001: 55.5 native vs 36.6
at simulated 2 mm) because blur genuinely changes the CSF/GM/WM intensity
fractions it thresholds on. Our training pool is *all* 1 mm SynthSR, so the model
has never seen a thick-slice acquisition.

### Slice-thickness augmentation closes it — measured

Protocol: degrade each 1 mm volume to a simulated slice thickness and resample
back exactly as `load_standardized` will at inference, then fit on the pooled
conditions. Grouped 5-fold **by case**, so a case's degraded copies never straddle
a fold — splitting on rows would leak near-duplicates and inflate everything.
Stride 6 (the sweep at stride 4 costs 4× the GPU time; see the stride note below).

Deep member alone, MAE at each test thickness:

| fitted on | test 1 mm | 2 mm | 4 mm | 6 mm | weighted¹ |
|---|---|---|---|---|---|
| 1 mm only | 5.07 | 5.54 | 7.16 | 10.68 | 7.43 (r .926) |
| 1/2/4/6 mm | 5.17 | 5.13 | 5.17 | 5.21 | **5.17** (r .929) |

¹ weights 0.10/0.25/0.40/0.25, roughly the mass of the stated 3.9 ± 1.9 mm
distribution at 1/2/4/6 mm.

Two things worth stating plainly:

* **The damage is bias, not ranking.** Across 1→6 mm the clean-fit model's
  Pearson r moves only 0.931 → 0.918, while its predicted mean drifts 45.1 →
  55.4. Blur does not destroy the model's ability to order brains by age; it
  shifts the whole prediction upward, because a blurred brain looks atrophied.
  That is why the metric damage is almost entirely recoverable by fitting on the
  degraded distribution, and why it was invisible in every r-based diagnostic.
* **The augmented model is genuinely flat**, 5.13–5.21 across the whole range,
  for +0.10 MAE on clean 1 mm input. That is the trade, and it is cheap.

**Morphometry needed the augmentation more than the deep member did**, and
carrying over its old blend weight would have thrown away most of the gain:

| member / blend | weighted MAE | weighted r |
|---|---|---|
| morph, 1 mm fit | 12.11 | .733 |
| morph, augmented fit | 8.02 | .842 |
| deep, augmented fit | 5.17 | .929 |
| blend w_morph = 0.30 *(the shipped weight)* | 5.12 | .931 |
| **blend w_morph = 0.15** | **5.00** | **.933** |

w_morph = 0.15 is the consensus optimum across all three protocols — in-domain
grouped CV (5.00), A→B (7.42) and B→A (7.05). The old 0.30 was fitted when
morphometry was a shift-*resistant* partner on clean data; under thickness it is
the member that collapses, so the weight had to be re-chosen rather than
inherited. It still earns its place at low weight: it is the only thing that
lifts r above the deep member's 0.929.

**Both members are refit; `predict.py` is unchanged.** The container ships new
ridge coefficients in `model.json` and nothing else — the augmentation lives
entirely in how the coefficients were fitted, which keeps this a low-risk change
to an image that already passed all 12 validator tests.

### Acquisition orientation: axis-2-only augmentation causes NEGATIVE transfer

The augmentation above blurs RAS axis 2 (inferior–superior), i.e. an axially
acquired scan. But preprocessing is RAS + skull-strip over *clinical* acquisitions:
a sagittal T1 reorients with its thick direction along axis 0, a coronal one along
axis 1. Invariance to blur along one axis does not imply invariance along another —
so this was measured rather than assumed (`exp/extract_blur_axis.py`, stride 6,
4 mm, grouped 5-fold). MAE / r:

| fitted on | axial 1 mm | axial 4 mm | **sagittal 4 mm** | coronal 4 mm |
| --- | --- | --- | --- | --- |
| clean 1 mm only | 5.07 / .931 | 7.16 / .928 | 5.46 / .927 | 5.29 / .926 |
| axis-2 aug (1/2/4/6) | 5.17 / .928 | 5.17 / .929 | **6.77 / .913** | 5.31 / .924 |
| **all-axis aug** | 5.12 / .931 | 5.15 / .931 | **5.34 / .926** | 5.13 / .931 |

Two findings, and the second is the one that matters.

**Blur damage is strongly anisotropic.** Along axis 2 it costs 2.1 MAE; along axis 0
or 1 it costs 0.2–0.4 even with no augmentation at all. The orientations are not
symmetric risks.

**Axis-2-only augmentation makes sagittal input worse than doing nothing**, 5.46 →
6.77. It fits an axis-specific correction, and applying that correction to a scan
blurred along a different axis actively harms it. For any sagittally acquired case
in val/test the "fix" would have been a regression. All-axis augmentation removes
it and is statistically tied with clean-fit on clean data.

So the shipped deep member pools **five** conditions: axial 1/2/4 mm plus sagittal
and coronal at 4 mm. Morphometry pools the same five — if the anatomy member were
fitted on a narrower set than the deep one, the blend would mix members calibrated
to different input distributions.

**6 mm was dropped from the shipped fit** (it remains in the stride-6 evidence
above). The reproduction put the validation set at ~2.5–3 mm effective thickness,
so a 6 mm condition pads a tail that probably is not there, and at stride 4 under
GPU contention it was the single longest job in the queue — ~3 h for the least
valuable condition. The augmented model is flat from 1–6 mm anyway, so the tail it
buys is cheap to lose.

### A third input assumption, found by the same question — and removed

Both foreground tests in the inference path assumed background is **exactly zero**:
`physics.morphometry`'s `vol > 0`, and `center_in_box`'s `arr > AIR`. True for all
494 finetuning volumes (86–89% exact zeros, float32, no `scl_slope`/`scl_inter` —
checked). An assumption about the input, which is the class of thing that produced
attempt 1.

Failure is total and silent. sub-001 (true age 72), uniform background noise of
amplitude 1 against a brain p90 of 323 — 0.3% of signal:

| background | brain fill | morphometry |
| --- | --- | --- |
| exactly 0 | 22.8% | 55.5 |
| U(0, 1) | 100% | **−548.5** |
| U(0, 20) | 100% | **−392.3** |

Clamped, that is 5.0 against a true 72, and the deep member dies with it.

**Fix: `data.background_threshold`**, a median + MAD cut, computed once from the
native intensities and shared by both members. Background is a large majority of
every volume, so the median sits inside it and the MAD measures its spread. When
background is exactly zero, median = 0 and MAD = 0, so the threshold is exactly 0.

*Verified, not asserted:* over all 494 cases the threshold is 0 on every one, and
both the preprocessed volume and all 12 morphometry features are **bit-identical**
(`max |old − new| = 0.000e+00`). No refit, no re-extraction. Under corruption it
recovers: morphometry returns 55.5 / 56.0 / 66.7 at U(0,1) / U(0,5) / U(0,20), and
the deep member's input stays within 0.005–0.108 of the clean reference with **zero**
bounding-box shift.

How likely was it? Moderate. Val/test run through the same organizer preprocessing
that produced our exact-zero pool, so hard zeros are probable; the plausible routes
are a non-zero `scl_inter`, an upstream intensity normalization, or a strip leaving
faint noise. Moderate probability, total cost, zero-cost fix.

This is the same failure shape as the original bug: an assumption about input
geometry that no protocol varied. It was the second one found by asking *what did I
hold constant that the test set does not?* — which is worth continuing to ask
rather than treating as closed.

## Shipped model — seven augmentation conditions, stride 4

Deep and morphometry members both pool the same seven conditions: axial 1 / 2 / 4 mm,
sagittal 4 mm, coronal 4 mm, and rotations +10° / −15° about the L–R axis.

| protocol | MAE | r |
| --- | --- | --- |
| in-domain OOF, w_morph 0.15 | **4.63** | 0.9437 |
| A→B transfer | 6.03 | 0.8739 |
| B→A transfer | 5.92 | 0.8265 |

Per-condition OOF is flat to within ~0.15 MAE across every simulated shift axis, where
the clean-fit model spanned 4.81 → 7.44.

### Rotation needed TWO angles, not one

A single +10° condition leaves 0.87 MAE on an unseen −15° tilt — the same
partly-condition-specific correction that axis-2-only blur produced, in milder form:

| fitted on | clean | +10° (trained) | **−15° (held out)** |
| --- | --- | --- | --- |
| no rotation condition | 4.96 | 6.05 | **7.76** |
| +10° only | 4.74 | 4.85 | **5.61** |
| both angles | 4.66 | 4.94 | **4.75** |

Both angles are shipped. A **+20° extrapolation check**, outside the trained span,
confirms the model degrades gracefully rather than falling off a cliff:

| fitted on | clean | +10° | −15° | **+20° (extrapolated)** |
| --- | --- | --- | --- | --- |
| no rotation condition | 4.96 | 6.05 | 7.76 | **8.79** |
| +10° only | 4.74 | 4.85 | 5.61 | 5.42 |
| **shipped (+10, −15)** | **4.66** | 4.94 | 4.75 | **5.45** |
| oracle (+20° trained) | 4.70 | 4.91 | 4.85 | 5.13 |

A third angle is deliberately **not** added: training on +20° recovers only 0.32 more
there while costing 0.04 at clean, 0.10 at −15° and 0.03 at +10°. Even the oracle cannot
close 20° (5.13 vs 4.66), so it is intrinsically harder rather than under-trained, and
clinical AC-PC tilt is typically 0–15°. Weighted by realistic prevalence the trade is
neutral at best.

### Isotropic resolution loss is already covered — no condition needed

Every other condition degrades one axis. A genuinely low-resolution acquisition loses
detail on all three at once, which single-axis blur structurally cannot represent:

| fitted on | clean | axial 4 mm | **iso 1.5 mm (unseen)** |
| --- | --- | --- | --- |
| clean 1 mm only | 4.81 | 7.44 | **5.01** |
| shipped (7 conditions) | 4.66 | 4.77 | **4.69** |
| oracle (+ iso 1.5 in training) | 4.65 | 4.77 | **4.67** |

Isotropic loss is **intrinsically mild** — the clean-fit model loses 0.20 MAE against
2.63 for single-axis 4 mm. Losing detail evenly costs far less than losing it in one
direction, which is why through-plane thickness was the dangerous axis. The shipped
model handles it already; training on it gains 0.02. Not added.

### Dress rehearsal — end-to-end on real files

`exp/dress_rehearsal.py`. 30 cases written twice as actual `.nii.gz`: clean 1 mm RAS,
and clinical (thick slices + an **oblique affine** + a non-RAS axis order). Obliquity is
baked into the affine, not the array, so `as_closest_canonical` cannot undo it — the
real scenario for an angled acquisition.

Run against the FINAL seven-condition model (an earlier run tested the six-condition
fit; the artifact changed afterwards, so it was re-run — verifying something adjacent to
what you ship is the same species of mistake that cost attempt 1):

| | six-condition | **final, seven-condition** |
| --- | --- | --- |
| paired \|clinical − clean\| mean | 2.77 | **2.82** |
| median / max | 2.48 / 7.07 | **2.68 / 7.08** |
| cases > 5 y / > 10 y | 2/30 / 0/30 | **2/30 / 0/30** |
| mean prediction (true 48.4) | 49.4 → 46.8 | **49.6 → 46.9** |

The paired difference is the headline because the model was fitted on all 494, so
absolute MAE here is in-sample and optimistic — the paired difference is not. Attempt 1's
pipeline produced 130–145 y on this path.

**Residual: a systematic −2.7 y bias on clinical geometry.** It reproduces to within
0.1 y across two independent fits, so it is systematic, not sampling noise. Consistent, not noise, and
exactly what `calibrate.py` recovers from a leaderboard (MAE, r) pair. Pre-identified
target for attempt 3.

### The robustness fix broke the validator — caught before submission

First run of the official validator on `task3_brainage_v2.sif`: instance started, GPU
visible, and then `predict.py exited with rc=1`.

Cause: **the `background_threshold` guard itself.** The median+MAD rule assumes a
dominant background spike so the median sits inside background. The validator's fixture
is 32×32×16 of synthetic noise with *no* background — median 100, MAD 17 — so the
threshold landed at 226 against a max of 216, the foreground mask came out empty, and
`center_in_box` raised.

A fix for one unmodelled input created a new failure on another. Three layers, ordered
by how bad the outcome is:

1. `background_threshold` guards on foreground fraction: below 0.5% the volume is not
   background-dominated, so all of it is content (`arr.min() - 1`). Our 494 run 11–14%
   and even a very large field of view stays above 1%, so it cannot fire on real input.
2. `center_in_box` never raises — with no foreground it centres on the full grid.
3. `predict.py` catches everything and falls back to the training mean, shouting on
   stderr. **An invalid prediction is scored 100; the cohort mean scores ~13.6.** No
   input may cause a non-zero exit.

Re-verified: fixture runs rc=0 (age 95.00 — clamped garbage from noise, which is the
clamp working), **still bit-identical on all 494**, and the corrupted-background repair
still fires (U(0,1) → 56.0 against a clean 56.0).

The lesson is the one from attempt 1 restated: the validator prints implausible values
and passing it proves format, not correctness — but a *failure* is still real
information, and this one was worth an entire attempt.

### Pre-registered prediction for attempt 2

**MAE 6–9, r 0.82–0.90.** Anchored on augmented cohort transfer (5.9–6.0) plus a penalty
for shift the protocols cannot measure — scanner vendor, field strength, sequence
variants and pathology, none of which vary in a pool of 494 Boston research
reconstructions. Revised once, before submission, when stride-4 + rotation moved the
transfer anchor from 7.0–7.4 down to 5.9–6.0. **Not to be revised after seeing the
leaderboard** — that is the whole point of writing it down.

For scale: constant-mean baseline 13.6, current leader 9.56, FOMO25 methods-track best
10.96.

## Plan

### Stage 0 — verify the premise ✅ resolved

Confirmed by the user: all 494 cases are the official FOMO26 task-3 finetuning
release. (The design doc's "200" describes FOMO25; FOMO26 expanded the set and
the additional 294 cases fill in the young end FOMO25 lacked.) No local Synapse
manifest exists to cross-check — `~/.synapseCache` holds only BraTS wiki pages —
so this rests on the user's confirmation, which is sufficient.

### Stage 1 — data + evaluation harness ✅ done

`data.py` mirroring `task1_infarct/data.py`: case discovery, percentile
normalization to [-1,1] over the whole volume (air → −1, matching pretraining),
brain-bbox crop, pad/crop to a fixed patch-16-aligned **176×224×192 at native
1 mm** (11×14×12 = 1848 tokens). No resampling is needed — the grid is already
uniform, which makes this the cheapest preprocessing of any FOMO task.

Report **three** numbers for every experiment, always:

* random 5-fold CV over 494 — comparable across our own experiments, optimistic;
* **A → B and B → A cohort transfer** — the shift-robustness number, the one that
  predicts the leaderboard;
* prediction sd vs. label sd — the shrinkage diagnostic.

Optimising the first alone is how this task gets lost.

### Stage 2 — `physics.py`: morphometry anchor

Port the 12-feature extractor already written
(`scratchpad/t3_morph.py`): brain volume, WM-normalized CSF/GM/WM fractions,
a deep-interior ventricle proxy, surface-to-volume ratio, bbox extents, intensity
percentiles and skew. Ridge, CV MAE 6.58 / A→B 9.82. Serves as fallback,
ensemble member and regression test.

**Rules note:** these are intensity-threshold features with no learned model in
the loop. Deriving tissue volumes from SynthSeg or any pretrained segmenter
instead would be a methods-track violation — the rules forbid "models trained on
additional data to enrich the dataset with extra supervision". Skull-stripping
is explicitly allowed; pseudo-labelling is not. Keep it threshold-based.

### Stage 3 — `model.py`: finetuned 3Dino regressor

* Full-brain 176×224×192 at 1 mm through the ViT-L. Resolution is the measured
  lever; do not shrink the input to save memory, shrink the batch instead.
* Head over **spatially pooled** patch tokens (octant or learned attention pool),
  not CLS.
* **Partial unfreeze** — reuse `dense_taps_partial` from
  `task1_infarct/model.py`, which already implements a frozen prefix plus a
  trainable tail and lets a fold ensemble share the prefix at inference. Start
  at the last 4–8 blocks; 494 cases will not support a full unfreeze cleanly.
* **Loss: label-distribution learning.** Predict a softmax over 1-year age bins,
  train with KL against a Gaussian-smoothed target, read out the expectation,
  and add an L1 term on that expectation. This is standard practice in age
  estimation and structurally resists the mean-collapse that a plain L1/MSE head
  falls into — it is a principled version of the variance penalty the FOMO25
  runners-up bolted on. Compare against SmoothL1 (what the FOMO25 winner used)
  on the A→B protocol, not on random CV.
* **Age-balanced sampling** — measured at −1.5 MAE under shift. Non-negotiable.
* Augmentation: light. The FOMO25 paper explicitly reports that heavy
  augmentation hurt the classification and regression tasks. Left-right flip is
  safe here (unlike our segmentation harness, where flips destroyed laterality
  labels — brain age has no lateralised target), so use it for both training and
  test-time averaging.

### Stage 4 — calibration and ensembling

* 5-fold, **median** across folds (what the FOMO25 winner used; more robust than
  the mean to a single bad fold).
* **De-shrink**: fit `s = sd(y_train)/sd(p_train)` on training data only and
  apply it in the container. Worth 2.2 MAE on the ridge members; **check the
  shrinkage diagnostic first** — it does nothing for a head whose spread is
  already right, and applying it to a well-calibrated model is a small loss, not
  a wash. It is affine, so it can never change r.
* **Blend 50/50 with the morphometry ridge** — measured, and flat between 0.4
  and 0.6 in all three protocols. Weight by A→B, not by CV.
* Budget check: 1848 tokens through a ViT-L is ~1–2 s on an H100. Five folds ×
  8 flip-TTA is ~40 forwards — comfortably inside 120 s. **Spend the budget**;
  there is no reason to run a single forward here.

### Stage 5 — submission strategy

Three validation attempts, one shot at the test set.

1. **Best honest model.** Read back both MAE and r.
2. Use attempt 1 to decide whether a global bias shift is warranted — with the
   published val moments (46.5 ± 16.2) and the returned MAE/r you can estimate
   the sign and size of the residual bias. Only apply a shift if the evidence
   supports it; the A→B experiment shows an unjustified shift costs 3+ MAE.
3. Hold the third attempt for the calibrated variant.

Because ranking averages the MAE rank and the r rank, and because the field
separated far more on r (0.14–0.65) than on MAE, **r is the cheaper rank to
win**. De-shrinking does not change r at all (it is an affine map); improving r
requires better features. Do not trade r away for MAE.

## Open questions

* Stage 0: is the 494-case pool really all official finetuning data?
* Does the FOMO26 finetuning tarball ship T2w as the design doc claims? Only
  matters for training-time auxiliary signal — inference is T1-only regardless.
* Is the alldata_ssl_v2 backbone better here? Task 3 is brain-only T1w, which is
  squarely inside FOMO300K's domain, so the CT+body mixture may not help. Worth
  one frozen-probe comparison before committing the open-track entry — the same
  checkpoint must serve all tasks, so this decision is not local to task 3.

## Reproducing the validation result — attempt 2 is in span, attempt 3 is not

Done because the test set gets **one** attempt, so an offline instrument replaces the
probing we can no longer do. The bar set earlier was: *reproduce the known leaderboard
points before trusting any proxy.* Three points exist, and v2 → v3 is a controlled
experiment — the only difference is the **4 appearance conditions**.

| | MAE | r | implied \|bias\| at sd_p 18.0 |
| --- | --- | --- | --- |
| v1 (missing resample) | 34.506 | 0.215 | — |
| v2 (7 geometry conditions) | 15.146 | 0.483 | **7.3** |
| v3 (+4 appearance conditions) | 12.437 | 0.590 | **~0** |

The v2 → v3 gain of 2.71 y splits almost evenly: **1.37 y from better r, 1.20 y from
removing a ~7 y systematic bias**. Appearance augmentation fixed an offset as much as
it fixed a correlation.

### The reachable-set test

`scratchpad/t3_loo.py`, `t3_mix.py`. Grouped 5-fold over **cases**; fit on a set of
conditions, score on a held-out condition. A real cohort is heterogeneous, so the
honest comparison is against **per-case mixtures** of simulated shifts (each case
draws one condition, independently of the case).

| held-out condition | v2 (fit 7 geom) | v3_loo (fit geom + 3 other app) | oracle (fit incl. it) |
| --- | --- | --- | --- |
| noise | r 0.415, bias −29.9, MAE 35.31 | r **0.708**, MAE 9.95 | r 0.923 |
| gamma 0.7 | r 0.905, bias +8.1, MAE 9.40 | r 0.937, MAE 5.02 | r 0.942 |
| bias field 30 | r 0.878, bias +1.5, MAE 7.14 | r 0.933, MAE 4.98 | r 0.940 |
| clinical | r 0.544, bias −20.4, MAE 25.09 | r 0.933, MAE 5.10 | r 0.937 |

**Attempt 2 reproduces essentially exactly.** Mixture (noise 0.19, gamma 0.40,
bias30 0.31, clinical 0.09) → **MAE 15.25 / r 0.482** against the leaderboard's
15.146 / 0.483. Matched on 2 of 3 moments; the implied bias is −3.6 against ±7.3, and
the search targeted only MAE and r.

**Attempt 3 is OUTSIDE the reachable set.** The best any mixture can do is
**MAE 9.98 / r 0.708** — the optimizer runs to the corner (94% noise) trying to get
*worse* and cannot. The real 12.437 / 0.590 is unreachable. Every extreme point:

    noise 9.95/0.708   gamma 5.02/0.937   bias30 4.98/0.933   clinical 5.10/0.933

So the simulation space **contained** attempt 2's failure and does **not** contain
attempt 3's residual. Everything we know how to simulate is now accounted for; what
is left is a shift we have never generated.

### What the residual is, and why it is not the cohort

The FOMO25 **open-track** entry took BrainAgeNeXt off the shelf — 11,574 real
age-labelled T1w, no finetuning — and scored **6.80 / r 0.861** on this test-set
family. So the population supports r up to 0.861: the cohort is *not* the ceiling,
and the methods-track plateau at 0.669 is a property of **finetuning on 494 SynthSR
volumes**, not of the brains. Residual sd at optimal shrink is `sd_y·√(1−r²)`:

| | r | resid sd | share of our excess error **variance** over the open-track anchor |
| --- | --- | --- | --- |
| open track (11.6k real scans) | 0.861 | 8.25 | — |
| methods leader | 0.669 | 12.06 | **75% is methods-track structural** |
| us | 0.590 | 13.10 | **25% is ours vs the best methods team** |

The one **measured** SynthSR-vs-real discrepancy no condition covers is intensity
**skew**: real clinical T1 skew +1.10 and p99/p90 1.56, against SynthSR −0.39 / 1.12,
and no shipped condition moves skew past +0.05. That is the named candidate for the
unreachable residual — a heavy right tail we have never simulated.

**Not shipped, deliberately.** Closing the *entire* gap to the methods leader is worth
−0.83 y of MAE, and T3 carries 10% weight on a task that cannot change our overall
rank. Against that: a new condition needs re-extraction, a refit and a rebuild, this
repo has documented **negative transfer** from a poorly-chosen condition
(axis-2-only), and with one test attempt there is no recovery. The evidence *for*
trying is real — v2 → v3 is direct real-domain proof that appearance augmentation
helps — which is why this is recorded as a live lead rather than a closed question.

### Found while doing it: non-finite input wrote "nan" to the output file

Not a hypothetical. On a clean fixture, **50 NaN voxels inside the brain** — or a
single `+inf`, or a NaN-masked background — produced `nan` in the output file with
**exit code 0**. `np.clip(nan, lo, hi)` is `nan`, and the `try/except` fallback only
catches exceptions, so it never fired. Scoring treats an unparseable prediction as
100 against ~13.6 for emitting the cohort mean, so one such case costs more than the
whole calibration gains.

Fixed in two places: `data.load_standardized` replaces non-finite voxels with 0
*before* the resample (so interpolation cannot dilate them), and `predict.predict_one`
falls back to the cohort centre on any non-finite age. Verified:

* the three broken fixtures now return **33.56 / 33.58 / 33.55** against a clean
  reference of **33.56** — a recovery, not just a guard;
* **0 of 494** training volumes contain a non-finite voxel, so the guard provably
  never fires on the fitted pool and **no refit is required**;
* all 12 smoke fixtures re-run on the patched path give paired |clin − clean| mean
  **2.21**, which is **3.68** once the k=0.60 calibration is inverted — matching the
  pre-calibration 3.67 recorded above;
* the `predict_one` branch was force-executed with a stubbed member, since the
  `data.py` guard otherwise masks it: both the calibrated and no-calibration
  fallbacks return the right constant and there is no `NameError` on `sys`.

### The two remaining leads, both tested and both refuted (2026-08-25)

Same protocol throughout: grouped 5-fold over **cases**, fit a condition set, score a
**held-out** condition. Reference band from the shipped 11: in-domain clean **.944**;
covered conditions gamma0.7 **.937**, bias30 **.933**, clinical **.933**; the one weak
spot noise **.708**. A new condition landing near .93 is already covered.

**Control for "more augmentation is just better":** adding a *redundant duplicate* of an
existing condition changes held-out noise by **−0.0179**. So the null is slightly
negative, and any positive delta is specific rather than generic volume.

#### Lead 1 — intensity SKEW: refuted

Re-measured the target rather than trusting the recorded one, with `physics.morphometry`'s
own statistic, n=48 each:

| | skew | p99/p90 |
| --- | --- | --- |
| Task_3 SynthSR (ours) | −0.38 | 1.12 |
| Task_5 real clinical T1w, foreground | +1.13 | 1.49 |
| **…same, brain-core masked** | **+0.73** | **1.35** |

About a third of the raw gap is bright scalp/skull fat, which SynthSeg-stripped val/test
volumes do not have — so **+0.73 is the target, not +1.13**, and the previously recorded
+1.10 would have overshot. `v·(1 + 0.7·(v/p90)³)` hits +0.72 / 1.31. The best *shipped*
condition reaches only −0.18, so the hole is real as a statistic.

It is not a hole as a *feature* problem:

    A  held-out skew, fit shipped 11        r 0.901   (vs noise .708, gamma .937)
    C  marginal of 4th appearance cond      +0.3110
       marginal of 5th (skew)               +0.0027   (placebo -0.0179)
    B  delta on noise/gamma/bias30/clinical +0.0027 / -0.0018 / -0.0013 / +0.0003
    D  in-domain OOF                        0.944 -> 0.942,  MAE 4.64 -> 4.68

The features barely notice an intensity-shape shift calibrated to the measured real
discrepancy. The harness detects real effects when they exist (+0.31 for the 4th
condition), so +0.0027 is a null, not a lack of power. **Not shipped.**

#### Lead 2 — the SKULL-STRIP boundary: refuted as a hole

Better-evidenced going in: the CPU probe had morphometry swinging **+5.67 y per voxel of
erosion**, r decaying 0.744 → 0.693 → 0.593 → **0.493** at erode-3, against the v2
leaderboard's 0.483. Deep features at erode-1/-2 had been extracted on Aug 20 but never
evaluated, and no strip condition is in the shipped 11.

    A  held-out strip_e1, fit shipped 11    r 0.940  MAE 4.75  bias -0.27
       held-out strip_e2, fit shipped 11    r 0.935  MAE 4.96  bias -0.44

Both sit **at the covered band and level with in-domain clean (.944)**. The strip boundary
is not a hole.

**Why the probe looked alarming and was not:** it measured *morphometry alone, fitted
without augmentation*. Morphometry is 10% of the shipped blend, and the deep member plus
the 11-condition fit absorb the boundary shift entirely. This is the **third** time a
frightening number here was measured in a configuration we do not deploy — after the
fit-on-clean feature-normalization result and the un-augmented coarse-stride blend-weight
claim. Always re-measure a candidate in the shipped configuration before believing it.

**One genuine side effect, and the day's only positive signal.** A strip condition is a
useful *regularizer* even though the shift it models is already covered:

    C  + strip_e1, held-out noise        0.708 -> 0.742   (+0.0338, placebo -0.0179)
       + strip_e1, held-out clinical     0.933 -> 0.934   (+0.0002)
    B  + strip_e1, unseen erode-2        0.935 -> 0.941
    D  in-domain OOF, +e1 then +e1+e2    0.944 -> 0.944 -> 0.945;  MAE 4.64 -> 4.59 -> 4.57

No negative transfer anywhere, and it helps most exactly where the model is weakest.

**Still not shipped, on magnitude.** The only real-domain calibration available is
v2 → v3: a simulated +0.293 on held-out noise bought +0.107 on the leaderboard, a ratio of
**0.365**. Applying it, +0.0338 projects to **+0.012 real r** — MAE 10.46 → 10.34, about
0.12 y and roughly one CORR rank, from a single-observation extrapolation. Against that:
refitting both members, regenerating `model.json`, rebuilding and re-verifying the
calibration and guards, on a submission with one scoring attempt. Recorded as a real but
sub-threshold effect, not as a refuted one.

**Structural caveat on both strip results.** Erosion simulates only a *tighter* strip.
Our pool is already stripped, so the tissue a *looser* strip would retain has been deleted
and dilation is a no-op — which is why the probe's dilate rows are identical to as-is. If
SynthSeg leaves **more** tissue than SynthSR did, none of this can see it. Note also that
we never run SynthSeg ourselves: it is the organizers' preprocessing, and `physics.py`
deliberately keeps morphometry intensity-threshold based because a pretrained segmenter
would breach methods-track rules.

### SHIPPED: two skull-strip conditions added, 11 -> 13 (2026-08-25)

Reversing the "sub-threshold, don't ship" call above. The objection was magnitude; the
measured downside is zero, so magnitude alone was not a good enough reason.

**Provenance gate, passed before touching anything.** The strip features were extracted
Aug 20, the shipped model Aug 21, and `physics.py` was edited Aug 18 — so the design
matrix could have been silently inconsistent. Verified instead of assumed:

* cached morphometry for `t3_morph_axis` (pre-edit) recomputes **bit-identically**
  (max abs diff 0.000e+00 over 6 cases) — the Aug 18 edit did not touch `morphometry()`;
* cached deep `t3_strip_s4_e1` re-extracts **bit-identically** with today's code;
* refitting the shipped 11 reproduces `model.json` **exactly** — every coefficient and
  both `ref_scale` values — the only delta being the hand-written `calibration.note`,
  which `fit.py` does not emit. So the change below is a controlled single edit.

**Why e1+e2 rather than e1**, on held-out noise: `+e1` +0.0338, `+e1+e2` **+0.0446**
(bias also −0.93 → −0.16); on held-out clinical +0.0002 / +0.0003. Placebo for a
*redundant duplicate* condition is **−0.0179**, so this is specific, not augmentation
volume.

**Full evidence for the refit** (fit `--blend 0.1 --shrink_k 0.60`, 13 conditions):

| axis | shipped 11 | refit 13 |
| --- | --- | --- |
| held-out **noise** (target effect) | 0.708 | **0.753** |
| held-out geometry, mean of 3 | 0.9338 | **0.9350** |
| held-out clinical condition | 0.933 | 0.934 |
| in-domain OOF | 4.63 / .9437 | **4.57 / .9444** |
| A→B / B→A transfer | 5.43/.8856, **5.29/.8504** | **5.15/.8908**, 5.47/.8453 |
| dress rehearsal n=30, paired mean | **1.499** | 1.644 |
| dress rehearsal n=30, combined MAE | 1.570 | **1.565** |

**The apparent geometry regression was n=6 noise.** The 6 smoke fixtures showed paired
mean 3.67 → 4.14 and clinical MAE 3.97 → 4.35, which looked like a real trade. At n=30
on the dress rehearsal it evaporates: difference **+0.145, SE 0.119, 95% CI
[−0.089, +0.379], worse in 15/30 and better in 15/30, t p=0.234, Wilcoxon p=0.229**;
combined per-case accuracy −0.005, p=0.921. And held-out *geometry conditions*, measured
in the same units as the gain, move **+0.0013** — a small gain, not a cost. Cohort
transfer is a wash (A→B better, B→A worse by the same amount), which is expected: a
strip-boundary augmentation should not touch population shift.

**Projected effect.** The only real-domain calibration is v2 → v3: simulated +0.293 on
held-out noise bought +0.107 on the leaderboard, ratio **0.365**. Applying it to +0.0446
gives **+0.016 real r**, so r 0.590 → ~0.606 and MAE 10.50 → 10.33. That is leveraged by
the CORR field being dense right above us — 0.591, 0.595, 0.597, 0.598, then a gap — so
**+0.008 r is worth four CORR ranks**. Against the validation ladder (36 teams):

| | MAE | r | task rank | place |
| --- | --- | --- | --- | --- |
| v3 as submitted | 12.44 | 0.590 | 14.5 | 14/36 |
| v4 calibration only | 10.50 | 0.590 | 9.0 | **7/36** |
| v4 + strip refit | 10.33 | 0.606 | 7.0 | **6/36** |

(9/36 and 7/36 on the more conservative published-test-moments assumption. These are
validation ranks — they assume the field's test scores track its validation scores.)

**New smoke-gate values — do not read these as a regression.** clean MAE **1.04**
(was 1.09), clinical **4.35** (3.97), paired mean **4.14** (3.67), max **6.13** (5.78).
All inside the gates (5.0 / 7.0 / 5.0 / 12.0). `k` stays **0.60**: sd_p is still set by
the de-shrink to `age_sd` 17.43, and r 0.590 → 0.606 moves the optimum by ~0.01 on a
curve that is flat from 0.50 to 0.65.

Backups: `scratchpad/model_dir_SHIPPED_backup/` (the full 11-condition model dir) and
`scratchpad/model.json.SHIPPED.bak`. `exp/dress_rehearsal.py` now honours
`T3_MODEL_DIR`, `T3_REHEARSAL_DIR` and `T3_REHEARSAL_NPZ` so two models can be compared
head-to-head without racing on a shared fixture directory.

### Final pass before the test submission: no method change (2026-08-25)

**The field bounds what any redesign could buy.** Best-per-team CORR for the 15 teams
above r 0.55:

    0.669 0.666 0.652 0.640 0.617 0.613 0.607 0.598 0.597 0.595 0.591 0.590* 0.568 0.565 0.556
    spread 0.113   sd 0.035   IQR 0.591-0.629                                (* us)

No outlier; the top two agree at 0.669/0.666 and it decays smoothly. Across 36 teams
spanning presumably every architecture the track allows, **nobody found a step change** —
so method choice inside these constraints is worth at most ~0.11 r, and probably far less
at the margin. Our own record agrees: full unfreeze lost twice (11.71 vs 9.73 frozen,
degrading after epoch 20 — 494 scalars cannot constrain 341M params), MLP and LDL heads
lost to ridge + de-shrink, multi-scale concat lost to single scale, layer depth is flat
11–23, the alternative backbone is open-track only. Token resolution is spent: stride 4→2
is ~64× attention compute, past the 120 s budget, on decelerating returns
(−2.29, −0.58, −0.27 per halving).

**The bottleneck is the training distribution, not the model.** The only thing shown to
reach r 0.86 on this cohort is BrainAgeNeXt's 11,574 *real* age-labelled scans. FOMO300K
holds 6,649 usable real adult subjects with ages — the one lever of that size — and it is
**not taken**: FOMO300K is sanctioned for *pretraining*, so using its labels for supervised
finetuning is plausibly the "no additional data for finetuning" violation, which in the
methods track is a disqualification risk; it needs ~6,600 volumes skull-stripped first;
and there is no attempt left to validate it.

**Honest self-assessment.** We are **12th of the 15 serious teams on r**: the profile is
strong MAE calibration and mediocre correlation. And 18/36 teams leave >1.0 y on the table
against their own r-bound (median excess +0.99), so the jump to ~6th is largely collecting
free MAE that half the field dropped — not out-modelling them.

**Channel z-scoring, re-tested and refuted a second time.** It was rejected earlier as
redundant (−0.0003 in the shipped setting, +0.0379 only when appearance was genuinely
unseen). The reachable-set result made that worth revisiting, since the real shift IS
out-of-span. Under the correct held-out-*condition* protocol against the 13-condition
model:

    noise 0.753 -> 0.721 (-0.0319)   clinical -0.0025   gamma +0.0006
    t4.0 +0.0002                     rot-15 -0.0016

It is **actively harmful on the out-of-span condition** it was supposed to help — with
strip augmentation in the pool the invariance is already there, and z-scoring destroys the
global channel level, which carries age signal. Not shipped.
