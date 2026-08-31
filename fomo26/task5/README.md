# FOMO26 Task 5 — polymicrogyria classification

**Status: model built and verified; the `.sif` needs a host build, then submit.**
Acquisition-only leakage went from grouped-CV AUROC **0.954 to 0.665**; the
shipped model scores **0.841** cross-validated (**0.773** orthogonal to
acquisition, p = 0.000; **0.731** under a full clinical degradation). The frozen
backbone was measured and dropped — its advantage did not survive
orthogonalization. Nothing has been submitted to either track; 3 validation
attempts remain and the queue closes Aug 21.

Few-shot binary classification of **polymicrogyria (PMG)** — a malformation of
cortical development — from a **single T1w** brain MRI. Scored by **AUROC**.
Task weight in the unified leaderboard: **10%**. A task left unsubmitted is
scored at the worst possible rank, so a merely-competent entry is worth more
than the difference between competent and excellent.

Everything marked *(measured)* was computed here on the 48 volumes currently in
`~/data/FOMO300K-eval/Task_5` and on the raw
`Zhang_Lingfeng_2022_PPMR_Dataset.zip`; *(published)* comes from the BIAS design
doc (Zenodo 19714192), the challenge site, the Synapse API, or the cited
literature.

## Contract *(verified against the validator)*

```
apptainer run --nv container.sif --t1 /input/t1.nii.gz --output /output/output.txt
```

`container_validator/tasks.py::TASKS["task5"]`:

* single input `--t1`, single output `output.txt`, suite
  `classification_scalar_probability`;
* the output must parse as a float **in [0, 1]** — unlike task 3, there *is* a
  range check;
* 120 s per case on one H100, 32 CPUs.

Two contract details worth writing down:

* **The validator's `display_name` reads "Hemorrhagic Transformation
  Classification".** It is wrong. The challenge site, the design doc (p. 50) and
  the Synapse queue all say polymicrogyria. This is the same copy-paste leftover
  class as task 3's "Lesion Volume Regression" and task 4's `--t2`-vs-T1w. The
  *interface* is what runs, and the interface (`--t1` → probability) is right.
* AUROC is **rank-only**, so nothing needs calibrating. Any monotone score
  squashed into [0, 1] is the submission. Do not spend a day on calibration.

## Deadlines *(published, Synapse wiki 642958)*

| | when | what it means |
| --- | --- | --- |
| validation queue | **Aug 21, 23:59 PST** (= Aug 22, 08:59 CEST) | ~78 h from now. 3 attempts per track; after the deadline only **one** container per val queue per team is evaluated, on Aug 22 |
| test queue | **Aug 30, 23:59 PST** | **one** container per queue per track — this is the one that ranks |

We have used **0 of 3** validation attempts on task 5, on either track
*(measured, Synapse)*. The val leaderboard is a measurement instrument we have
not yet spent anything on.

## Where the bar is *(measured, Synapse API, 2026-08-19, re-queried 12:50 UTC)*

Validation leaderboard, best-per-team:

| track | teams | best | 5th | median | share below 0.55 | share below 0.50 |
| --- | --- | --- | --- | --- | --- | --- |
| Methods | 22 | **0.755** | 0.690 | 0.585 | 41% | **27%** |
| Open | 7 | **0.690** | 0.553 | 0.561 | 14% | 0% |

Method-track best-per-team, in full: 0.755 0.731 0.724 0.722 0.690 0.672 0.667
0.649 0.643 0.638 0.600 0.571 0.555 0.527 0.520 0.514 0.485 0.446 0.425 0.421
0.421 0.403 *(37 scored submissions across the 22 teams)*.

Open track, in full: 0.690 0.613 0.575 0.561 0.553 0.552 0.525 *(10 scored
submissions across 7 teams)*.

**The open track is the softer target and the one we are better positioned for.**
Its ceiling is 0.690, nobody has reached 0.70, and it has a third of the field.
Our simulated worst case (0.731) would lead it outright; the same number is
second on methods. The open track also permits any pretraining corpus, which is
where `alldata_ssl_v2` belongs. Submit both.

**Read this as: nobody has solved task 5.** A third of the methods-track field
is *below chance*, which is the signature of a model that learned something real
about the finetuning set and then met a test set where that something is
inverted or absent. That is the most informative fact on this page, and the
section below identifies what the something is.

### The leaderboard is much noisier than it looks

Validation is **37 cases**, test is **146**, both at equal class prevalence
*(published, design doc p. 57)*. Hanley–McNeil standard error of a single AUROC:

| set | n | SE at AUROC ≈ 0.75 |
| --- | --- | --- |
| validation | 37 (18/19) | **0.082** |
| test | 146 (73/73) | **0.040** |

So the gap between the leader (0.755) and 5th place (0.672) is **one standard
error**. Do not chase the val leaderboard; do not select a model on a 0.03 val
difference. Selection has to happen on our own cross-validation, and the val
attempts are for measuring the *domain gap*, not for ranking variants.

## What the task actually is *(published, design doc pp. 50–59)*

| | finetuning | validation + test |
| --- | --- | --- |
| n | **92** (23 PMG + 69 controls) | 37 / 146, equal prevalence |
| cohort | children **under 18** with a PMG diagnosis, plus **healthy** age- and sex-matched controls (3 per case) | subjects **over 1 year** with suspected epilepsy (ICD-10 **G40**) |
| site | Children's Hospital of Eastern Ontario, Canada | multiple hospitals, **Eastern Region of Denmark** (BrainDrugs WP5) |
| scanners | 3T Siemens Skyra, 1.5T GE Cigna | Siemens + GE + Philips, 1.5T and 3T |
| acquisition | coronal 3D T1 (MPRAGE / FSPGR BRAVO), 1.2 mm | routine clinical T1w, unspecified |
| organizer preprocessing | **source + RAS only** | **RAS + defacing (pydeface 2.0.2)** |
| labels | one pediatric neuroradiologist, 12 y experience | two raters reading **radiology reports**, consensus |

Three consequences that shape every design decision:

1. **The organizers ship no NIfTIs for this task.** The site's data table gives a
   link to the uOttawa source record and says "Source + RAS". The source is a
   zip of **JPEG slice exports from PACS**. Every team must reconstruct 3D
   volumes from 2D JPEGs themselves, guessing voxel spacing. That is an unusual
   amount of shared, uncontrolled variance across the field, and it is a place
   where careful work is worth real AUROC.
2. **The negatives change class between finetune and test.** We train against
   *healthy children*; we are scored against *epilepsy patients without PMG* —
   who will have FCDs, hippocampal sclerosis, tumours, gliosis, post-surgical
   change. A model that learned "something is wrong with this brain" scores well
   in cross-validation and near 0.5 on the test set. The target is
   PMG-**specific**, not abnormality-general.
3. **Test labels come from radiology reports, not from images** *(design doc,
   "sources of error")*. PMG on routine thick-slice clinical T1 is frequently
   under-called; some test positives will be radiologically subtle or invisible
   at the delivered resolution. There is a ceiling here that is not ours to move.

## What the data actually is *(measured)*

The raw zip, `PPMR/`, 15,056 JPEGs:

| | folders | files |
| --- | --- | --- |
| `PMGstudycaseslabelled` | **24** case subjects (`N/Ncor_1`) | 4,517 |
| `PMGControlsEditedDec2021` | **24 × 3 = 72** control subjects (`N/Ncontrol{1,2,3}`) | 10,539 |

The 3 controls per case folder are **three different people**, age- and
sex-matched to that case. 24 + 72 = 96 available subjects; the official
finetuning set of 92 is 23 cases + their 69 matched controls, i.e. the
organizers dropped one case triad.

**Our current build uses 24 cases + 24 controls = 48 subjects.** It keeps one
control per folder to force a 50/50 split. That discards **48 of the 72
controls — two-thirds of the negative class**, for a class-balance property that
AUROC does not care about and that the official set does not have. Recovering
them is free data.

### The filename digit is positional, not pathological *(measured — checked, and it matters)*

Case JPEGs are `14cor_1_100_1.jpg` = subject, slice 100, **digit 1**; control
JPEGs are `14control3_cor_0_044.jpg` = digit 0, slice 44. Case digits run
{1, 2, 3} with counts 2,256 / 1,386 / 875, which reproduces the "≈5:1
normal:anomaly" ratio quoted in the PPMR paper almost exactly — so it is
tempting to read the digit as a **per-slice PMG label** and treat 24 volumes as
2,261 labelled positive slices.

**It is not a PMG label.** Sorted by slice index, every case reads
`3…3 2…2 1…1 2…2 3…3` — a symmetric pattern that pathology cannot produce.
Rendering case 14 at slices 5/20/38/45/60/100/150/168/180/200 shows what the
digits mean:

| digit | content |
| --- | --- |
| 3 | pure noise / air / coil — **no head at all** |
| 2 | peripheral: face, orbits, occiput, vertex |
| 1 | central slices with full cerebrum |

So the digit is a slice-content code, there is no free localized supervision,
and — the useful part — **digit 3 marks junk slices that are currently being
stacked into the case volumes**.

### Two bugs in the current `data.py` *(measured)*

* `FILE_EXCLUSIONS` drops 14 `_2`-suffixed files from case 30 as "duplicate-position
  label-2 slices". They are not duplicates: **no case folder contains two files
  at the same slice index** — the check is 0 duplicates across all 24 cases. Those
  14 files are real slices, and dropping them is why `sub_40` is 122 slices and
  has the smallest AP extent of any case.
* `get_sorted_slices(dedup_by_slice_idx=True)` is therefore a no-op that would
  silently delete real data if the premise were ever true.

### Geometry of the 48 volumes we built *(measured)*

All RAS, coronal-derived, two families: Skyra 260×N×320 at 0.769 × 1.2 × 0.719 mm,
Cigna 512×N×512 at 0.430 × {0.7–1.2} × 0.527 mm. In-plane matrix is **balanced**
across classes (AUROC 0.479), so the scanner itself is not a confound — the
authors' matching worked.

## The confound *(measured — the single most important number on this page)*

Fit each acquisition-level property, on its own, as a classifier of PMG on the
48 built volumes:

| property | AUROC | controls | cases |
| --- | --- | --- | --- |
| **anterior–posterior FOV (mm)** | **0.925** | 151.2 | 198.7 |
| brain AP extent after naive trimming | 0.922 | 151.2 | 189.9 |
| number of slices | 0.842 | 142.2 | 187.6 |
| total voxel count | 0.632 | — | — |
| slice thickness | 0.482 | 1.1 | 1.1 |
| in-plane matrix | 0.479 | 407 | 397 |
| brain L–R extent | 0.448 | 181.1 | 180.5 |
| 99th-percentile intensity | 0.380 | 179.0 | 174.2 |
| brain S–I extent | 0.366 | 231.4 | 222.5 |

**The size of the image predicts the diagnosis at AUROC 0.925.** Control
folders were exported from PACS already trimmed to the brain (133–167 mm AP,
every single one); case folders were exported at the full acquisition FOV
including nose, occiput and the noise-only slices marked digit 3 (146–250 mm AP).
The foreground touches both AP edges in all 48 volumes, so this is an export
artifact, not anatomy.

A whole-volume model trained on this data can reach ~0.95 cross-validated by
counting slices, and will score ~0.5 on a Danish test set where FOV is set by a
different protocol and carries no class information. **This is the mechanism that
puts a third of the methods-track leaderboard below chance**, and removing it is
the highest-value single action available on this task.

Naive trimming does **not** fix it (0.925 → 0.922): the residual is the face and
occiput that the control exports had already cropped away, not the noise slices.
The fix has to be a positive construction — put every case in the same
**brain-referenced anatomical box** — not a subtraction.

## Why it is hard, beyond the confound

1. **The finding is a texture, and it is small.** PMG is diagnosed on three
   signs *(published, Radiopaedia / AJNR 24:788)*: an irregular outer cortical
   surface with too many small gyri, apparent cortical thickening (the ribbon is
   actually *thin* — the thickening is juxtaposed micro-folds), and an irregular
   or "stippled" grey–white junction. On thick slices the third sign degrades to
   simple GWM blurring. All three live at a spatial scale of **2–5 mm**. Our
   patch embed is a 16³ conv: resampled to 1 mm one native token spans 4096 mm³ —
   the entire signal is sub-token. This is the task-1 needle problem in texture
   form, and the answer is the same one that worked there and on task 3:
   **stride, not capacity** (`dense_intermediate_layers`, stride 8 or 4, zero new
   parameters).
2. **Location is a prior we actually have.** Perisylvian cortex is the most
   commonly affected site, and the finetuning cohort is explicitly *perisylvian*
   PMG (the source dataset is "PPMR" — pediatric *perisylvian* polymicrogyria).
   But "any region of the cortical mantle can be involved", and the Danish test
   cohort is an unselected G40 population, so a hard perisylvian gate is a
   sensitivity risk. It belongs as a *weighting*, tested against an unweighted arm.
3. **The training images are JPEGs.** 8-bit, PACS window/level already applied
   (highlights clipped), JPEG block artifacts, per-slice compression that breaks
   through-plane consistency, plus burned-in R/L markers that `data.py` zeroes —
   leaving holes. The test images are real T1 NIfTIs with none of this. The
   domain gap runs the *opposite* way from usual: we must make training look
   like test, by removing the artifact, not by adding it.
4. **The test volumes are defaced, ours are not.** pydeface zeroes the face and
   nose. Our case volumes contain a full face; our control volumes largely do
   not. So the face is simultaneously a class cue in training and absent at test
   — a confound and a domain gap in one. Cropping the face is mandatory, not
   optional.
5. **Age.** Finetune is under-18; test is over-1 and unselected, i.e. mostly
   adults. Cortical appearance, myelination and GWM contrast change enormously
   across that range — and AJNR 24:788 is specifically about PMG's MR appearance
   changing with myelination. A model keyed to pediatric cortex will not read
   adult cortex.
6. **92 cases, 23 of them positive.** Group structure matters: each case sits in
   a folder with its 3 matched controls. Cross-validation **must** split by
   folder id (24 groups), or a matched control leaks its partner case.

## What we already have that transfers

| asset | state | fits task 5? |
| --- | --- | --- |
| `common/backbone.py` — guarded teacher loading (RoPE repair, P2P workaround) | works | **yes**, unchanged |
| `common/io.py` — percentile norm, pretraining-axis assertion | works | yes, but the **normalization must be brain-referenced**, not whole-volume — our FOV varies by 2× across this cohort |
| `common/metrics.py::auroc_ci` — bootstrap CI | works | **yes**, and it is the selection statistic |
| `task3_brainage/extract.py` — stride-4 / tap-19 / 3³-pooled / flip-TTA dense features | works, tuned | **yes** — this is the feature extractor to reuse verbatim |
| `task3_brainage/fit.py` + `members.py` — grouped CV, ridge, ensembling | works | yes, swap ridge → L2 logistic |
| `task3_brainage/physics.py` + `exp/morph_features.py` — threshold-only morphometry, incl. surface-to-volume | works | **yes**, and see the anchor below |
| `task3_brainage/spec.py` / `container/package.py` — constants split so packaging needs no torch | works | yes, copy the pattern |
| `dinov3/eval/medical/seg/aug_nnunet.py` — nnU-Net-matched augmentation | works | **yes**, the main domain-shift lever |
| `work_dir/fomo300k/teacher_213799.pth` (Methods) / `alldata_ssl_v2` (Open) | trained | yes |
| `tools/fomo26_submit.py`, `tools/fomo26_leaderboard.py` | works | yes — T5 val queues 9619550 (method) / 9619552 (open) |

Findings from tasks 1–4 that pre-empt experiments here:

* **Resolution beats capacity for small targets** (task 1: 0.817 → 0.885 AUROC).
* **Token stride is the big lever and does not saturate; VRAM stays flat under
  SDPA** (task 3).
* **Finetuning loses when the supervision is one scalar per case** (task 3: full
  unfreeze peaks at epoch 20 then rots — 1 scalar cannot constrain 341M
  parameters). Task 5 gives one *bit* per case, 92 of them. Start frozen. The
  task-2 result that unfreezing is the whole ballgame came from *dense voxel*
  supervision and does not transfer here.
* **Hand-crafted volumetric features beat frozen deep features under
  distribution shift** (task 3: morphometry 9.82 MAE cohort-A→B vs 11.67 for the
  best deep feature). Task 5 is the most shifted task on the board.
* **Never trust a prior validated circularly** (task 2's extra-axial gate).
* **GPU P2P is broken on this box** — load on cuda:0, stage via CPU.
* **Launch long runs detached (`setsid`)**, not as agent background jobs.

## Progress

### Phase 0 — the confound *(done)*

`canon.py` puts every subject in the same anatomical box; `audit.py` measures
what that bought. The audit separates two kinds of cue and gates only one:
**acquisition** features describe how the picture was taken (field of view, voxel
count, in-brain intensity statistics, directional sharpness) and cannot carry
polymicrogyria, so any signal there is leakage; **anatomy** features describe the
brain and are reported without being gated.

Grouped-CV logistic regression on acquisition features alone:

| stage | n | acquisition-only AUROC |
| --- | --- | --- |
| raw volumes | 96 | **0.954** |
| canonical frame, float16 cache | 84 | 0.803 |
| canonical frame, **float32 cache** (final) | 84 | **0.665** |

**A model with no access to anatomy reaches 0.954 on the raw build.** That single
number explains a leaderboard where a third of the methods track scores below
chance. The final pipeline is: deepbet brain mask → fixed **176 × 96 × 152 mm**
box at 1 mm on the mask centroid → resolution standardization → Nyúl intensity
landmark standardization inside the mask.

Findings, each of which changed the pipeline:

* **The rules permit all of this.** The FAQ ("What preprocessing is allowed in
  the Methods Track?") explicitly allows skull-stripping — naming SynthStrip,
  HD-BET, ROBEX, BET — plus N4 and MNI152 registration, on both tracks. What is
  banned is using pretrained models to *generate supervision*. A mask used to
  place a box is preprocessing. `deepbet` was chosen over the named tools because
  its weights ship inside the wheel (17 MB, no runtime download) and it runs at
  1.5 s/case.
* **Hand-rolled masking is not good enough.** Threshold + erode + largest
  component + dilate, swept over four threshold rules and four erosion radii, gave
  brain volumes from **355 to 5177 mL**. deepbet gives 1001–2145 mL and its volume
  carries no class signal (AUROC 0.385). The hand-rolled version survives only as
  a fallback for a mask failure at test time.
* **The control brains are truncated, not merely padded.** All 24 controls in the
  original build report `edge_touch = (0, 2, 0)`: the export cut the brain at
  *both* anterior-posterior faces, so their apparent 133–167 mm AP extent is the
  field of view, not the anatomy. The AP box size is therefore a data trade-off,
  not an anatomical choice — 88 mm keeps 92 subjects, 96 mm keeps 82–84 with all
  24 cases, 116 mm keeps 66 with only 20. **96 mm is the largest box that keeps
  every positive**, and positives are the bottleneck at 24.
* **Zero-filling the box leaks.** At a 160 mm SI box a few subjects lost a sliver
  at the superior face and `zero_frac` immediately became the next cue (AUROC
  0.625). Fixed by shrinking SI to 152 mm and mirror-filling any residual gap;
  subjects needing more than zero fill are excluded outright, since mirror-filled
  anatomy is fabricated.
* **Appearance was the second confound.** In-mask intensity statistics jointly
  reached 0.685 (p = 0.005) with no single one above 0.574 — the PACS export
  fingerprint, and also exactly the train/test appearance gap. Nyúl landmark
  standardization removes it by construction and is *monotone*, so every edge and
  boundary position survives; uniformizing the histogram instead would have
  flattened the CSF/grey/white modes both the anchor and the backbone rely on.
* **The AP-spacing QC was itself a confound.** The per-subject slice-spacing
  overrides had been derived for 50% of cases but only 15% of controls
  (`ap_override_applied`, AUROC 0.675), leaving a through-plane sharpness
  signature at 0.649. Applying a correction asymmetrically is worse than not
  applying it: `data.py` now uses uniform scanner defaults by default, with
  `--ap-overrides` kept as an A/B arm. Keeping them scored 0.701 (p = 0.010)
  against 0.624 (p = 0.080) without.
* **Half precision was itself a leak channel.** The cache stored volumes as
  `float16` to save disk. Quantization error depends on the intensity
  distribution, which differs by class, and threshold-derived tissue boundaries
  move with it: switching the cache to `float32` dropped the acquisition floor
  from **0.803 to 0.665** and *raised* the residualized anchor from 0.742 to
  0.773. It was found by a train/inference drift check, not by looking for it —
  the container reads float32 straight from the NIfTI, so the model was being
  fitted on inputs it would never see. The check now reports exact agreement
  (`max|dvol| = 0`, `|dp| = 0`) on every subject tested.
* **Point-spread function is not voxel spacing.** Both PPMR scanners acquired at
  1.2 mm isotropic; the JPEGs are exports at a finer *display* matrix. Modelling
  the PSF as the spacing meant blurring a 0.43 mm in-plane axis harder than a
  0.85 mm through-plane one — the "resolution standardization" was manufacturing
  the anisotropy it was meant to remove. `equalize_resolution` now uses
  `max(spacing, 1.2 mm)`.

**Where the audit stopped being useful, and why that is the important part.**
Sweeping the subject-inclusion threshold gives acquisition-only AUROCs of 0.798,
0.712, 0.633, 0.733, 0.762 — **non-monotone**, against a permuted null whose 95th
percentile is ~0.65. That is the signature of a statistic dominated by sampling
noise at n ≈ 55–84, not of a confound responding to treatment. Continuing to tune
the pipeline against it would have been fitting the gate. Two disciplines came
out of that:

* every pipeline change kept here was motivated by an identified **mechanism**
  (asymmetric QC, a wrong PSF model, zero-fill) rather than by a p-value moving;
* selection moved to two statistics that are not noise-dominated — the
  **residualized** score below, and the **shifted** score in Phase 3.

Two notes on the gate machinery itself, both of which reversed a verdict:

* **The single-feature threshold is 0.75, not 0.60.** With 24 positives an AUROC
  has SE ≈ 0.06–0.085, so the maximum over ~15 features clears 0.75 about 5% of
  the time under the null. Gating at 0.60 fails on noise every run.
* **The first permutation null was degenerate and silently returned the observed
  value.** Permuting whole groups is the identity here — all 24 groups hold one
  case and three controls, so their label patterns are interchangeable. The
  correct null re-draws *which member of each group is the case*. Before the fix
  the null read mean = p95 = max = 0.652; after it, 0.497 / 0.651 / 0.765.

### Phase 0 — the dataset rebuild *(done)*

`data.py` now emits **all 96 subjects** (24 cases + 72 controls) instead of 48,
writes a `manifest.json` carrying label, group, source folder and slice count,
and no longer silently deletes data:

* `FILE_EXCLUSIONS` is empty and `dedup_by_slice_idx` is gone.
  `assert_no_duplicate_slices` *checks* the premise every run — there is not one
  repeated slice index in any of the 96 folders, so the old case-30 exclusion was
  deleting 14 real slices.
* `AP_OVERRIDES` is re-keyed by source folder name (`23control3`, `19cor_1`); the
  old `(label, orig_id)` key became ambiguous the moment a folder contributed
  three controls instead of one.
* `group` is the numeric folder id, shared by a case and its three matched
  controls. Every split from here on is a `GroupKFold` on it.

**Open issue: AP slice spacing.** QC-derived for only 20 of 96 subjects; the rest
fall back to the scanner default, and for Cigna that default was wrong for 7 of
the 14 previously-checked controls. It cannot be calibrated from anatomy on
controls because their AP extent is truncated, and applying QC to some subjects
and not others is itself class-correlated. Shipping recipe: uniform defaults plus
AP scale augmentation, with the overrides kept in the manifest as an A/B arm.

### Phase 1 — the learning-free anchor *(done, and it works)*

77 threshold-only morphometric features — gyrification (grey-matter
surface-to-volume), grey–white junction gradient statistics, ribbon thickness
distribution, high-frequency surface energy — each computed whole-brain, in four
anatomical halves, in a perisylvian region, and as a left–right asymmetry.
L2 logistic, `GroupKFold` on the 24 source folders, 84 subjects / 24 positives:

| | AUROC | 95% CI |
| --- | --- | --- |
| as fitted | 0.865 | [0.765, 0.953] |
| acquisition features only (the floor) | 0.665 | [0.539, 0.782] |
| **residualized against acquisition** | **0.773** | **[0.662, 0.877]** |

permuted null for the residualized model: mean 0.493, p95 0.633, max 0.721,
**p = 0.000**. The C sweep is flat (0.769 / 0.773 / 0.763 / 0.747 at C = 0.03 /
0.1 / 0.3 / 1.0); C = 0.1 ships, taking the more regularized end of a flat region
rather than its argmax.

**The middle row is why the third row exists.** A raw 0.866 sitting above a 0.803
acquisition floor is not evidence of anything. `residualize.py` therefore fits,
inside each fold and on training rows only, a linear map from the acquisition
covariates to every feature, and keeps the residual — so anything the acquisition
channel can explain is gone before the classifier sees it. **0.742 with p = 0.000
is the honest number**, and the 0.124 drop measures how much of the raw score was
acquisition-entangled.

That test was not optional. The anchor's strongest feature is `gwm_grad_sd`, the
dispersion of the grey–white junction gradient — and that is a *sharpness*
statistic, as is `aniso_ap`. They could have been the same number in different
clothing. They are not.

**Residualization is also the shipped model, not just a diagnostic.** The linear
map is fitted once and applies unchanged to a single unseen case, so the
orthogonality that made the cross-validated number honest holds at inference too.
A coefficient that cannot see the scanner cannot be misled by a new one — which
is the whole defence against a test set that differs from ours in vendor, field
strength, age, resolution and file format at once.

What the anchor reads is the encouraging part. Its strongest single features are
the textbook diagnostic signs, in the textbook location:

| feature | AUROC | what it is |
| --- | --- | --- |
| `peri.gwm_grad_sd` | **0.748** | dispersion of the grey–white junction gradient, **perisylvian** — the "stippled"/irregular junction, sign 3, at the site this cohort was selected for |
| `post.gwm_grad_sd` | 0.744 | the same junction sign, posteriorly |
| `sup.gwm_grad_sd` | 0.740 | and superiorly |
| `sup.wm_frac` | 0.266 (inverted) | less superior white matter in cases |
| `sup.gyr_norm` | 0.289 (inverted) | superior gyrification, normalized for brain size |
| `asym.wm_frac` | 0.695 | hemispheric asymmetry of white-matter fraction |

Junction irregularity, gyrification and hemispheric asymmetry — not one global
size or intensity statistic in the list, which is the outcome Phase 0 was for.

### Phase 2 — the frozen probe, and why it is not in the submission *(done)*

`extract.py` reuses task 3's construction — stride 8, layer 19, flip-TTA — with
one departure: tokens are weighted by how much **cortical grey matter** falls in
their receptive field, instead of averaged over the whole box. A global pool is
what a shortcut-hunting model wants, since it can read skull, scalp, neck and box
occupancy; ribbon pooling makes everything outside the cortex invisible.

30,240 features, same 84 subjects, same grouped CV:

| member | as fitted | residualized | null p95 | p |
| --- | --- | --- | --- | --- |
| morphometry anchor (77 features) | 0.866 | **0.742** | 0.633 | **0.000** |
| frozen probe (30,240 features) | 0.925 | 0.735 | 0.677 | 0.025 |

*(both measured on the float16 cache, before that bug was found; the anchor rose
to 0.773 on float32. The probe was not re-measured — the comparison had already
decided the submission, and re-running it costs a GPU hour that the deadline
needs elsewhere. It is the first thing to redo if the probe is reconsidered.)*

**The probe's 0.06 advantage is entirely acquisition-entangled.** It loses 0.190
to residualization against the anchor's 0.124, and the two land in the same
place — but the anchor gets there with a stronger p-value, 400× fewer features,
and a measured tolerance to domain shift the probe has not demonstrated.

Ensembling does not rescue it. Spearman correlation between the two residualized
scores is 0.570, so they are far from redundant, yet every blend is at or below
the anchor alone:

| combination | AUROC |
| --- | --- |
| anchor alone | **0.742** |
| probe alone | 0.679–0.735 (C-sensitive) |
| mean of probabilities | 0.731 |
| mean of ranks | 0.733 |
| rank blend, 25% probe | 0.741 |

**So the submission is the anchor alone**, and the container carries no backbone:
no 1.5 GB checkpoint, no `dinov3` import, ~15× smaller image, seconds per case.

This is worth stating plainly because it cuts against the project's premise: on
this task, our foundation model contributes nothing that survives being made
orthogonal to the scanner. That is not a statement about the backbone in general
— it is what 24 positives and a confound-dominated training set buy. It is the
same shape as task 3's finding that threshold-only morphometry beat every frozen
deep feature under cohort transfer, and it belongs in the follow-up paper.

Not yet run, and the obvious next moves if the first validation submission
justifies more work here: stride 4, taps 12 and 23, and the `--pool-mask brain`
/ `box` ablations that would say whether ribbon pooling is doing anything.

### Phase 3 — robustness to the shift, where two ideas died *(done)*

`shift_eval.py` fits on the **clean** features of the training folds and predicts
on **degraded** features of the held-out fold, recomputing the acquisition
covariates on the degraded volume — because that is what the container sees, and
residualizing a shifted case against covariates measured on its clean self would
be a leak. Every combination of feature form × residualization, priced on one
feature pass, selected on the **worst** column rather than the first:

| features | resid | clean | thick3 | thick5 | vendor | dejpeg | defaced | clinical | **worst** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| absolute | no | 0.865 | 0.825 | 0.774 | 0.737 | 0.863 | 0.865 | 0.725 | 0.725 |
| **relative** | **no** | 0.841 | 0.860 | 0.810 | 0.742 | 0.853 | 0.841 | **0.731** | **0.731** |
| both | no | 0.852 | 0.850 | 0.794 | 0.740 | 0.860 | 0.852 | 0.724 | 0.724 |
| absolute | yes | 0.763 | 0.631 | 0.620 | 0.632 | 0.649 | 0.763 | 0.585 | 0.585 |
| relative | yes | 0.781 | 0.650 | 0.644 | 0.640 | 0.665 | 0.781 | 0.591 | 0.591 |
| both | yes | 0.779 | 0.646 | 0.640 | 0.642 | 0.661 | 0.779 | 0.584 | 0.584 |

Two ideas died here, and both were mine.

**1. Residualization does not ship.** The protocol that made the clean estimate
honest is worse on *every* degradation — about 0.14 AUROC, and 0.585 in the worst
column against 0.731. The cause is mechanical: the acquisition covariates include
gradient magnitudes, a slice-thickness simulation moves them a long way, and a
linear correction fitted on sharp data extrapolates badly to blurred data.
**Removing a confound after the fact only works while the confound stays inside
the range it was fitted over.** It stays as the diagnostic that proved the signal
is real — 0.773, orthogonal to acquisition by construction, p = 0.000 — and that
is the number to quote when asking "is there anatomy here at all".

**2. The "scale-free" gradient ratio is not blur-invariant.** Expressing the
junction gradient relative to the brain's mean gradient was meant to make it
immune to scanner sharpness. Multiply every voxel's gradient by a constant and
the ratio indeed does not move — but blurring is not multiplication by a
constant. The junction is a high-frequency structure and blurs *faster* than the
brain-wide mean, so the ratio moves too. The reasoning was right about scaling
and wrong about the actual perturbation. It still wins the table, by 0.006 in the
worst column — which is noise, and the honest reading is that absolute and
relative are equivalent under shift while relative is less entangled on clean
data (gap to residualized 0.060 vs 0.092).

One result worth keeping: **`defaced` now equals `clean` exactly**. With a 96 mm
anterior-posterior box centred on the brain, pydeface cannot reach any voxel the
model reads. One of the five listed train/test differences is neutralized by
construction rather than by training.

*(An earlier version of this section reported the anchor losing only 0.020 under
`clinical`. That was measured on the previous build with the float16 cache and a
different subject set; it is not comparable, and the table above supersedes it.)*

### Phase 4 — the submission *(built, blocked on a host build)*

**The model.** 77 threshold-only morphometric features, relative gradient form,
L2 logistic at C = 0.3, no backbone, no residualization at inference.

```
grouped-CV AUROC   0.841   [0.724, 0.944]
permuted null      mean 0.508, p95 0.681, max 0.726     p = 0.000
acquisition floor  0.665
orthogonalized     0.773   (the honest "is there signal" number)
worst simulated    0.731   (full clinical degradation)
```

**What to expect on the leaderboard.** Not 0.841. That number is measured on
pediatric Canadian JPEG exports with healthy controls; the test set is Danish
adult clinical NIfTI whose negatives are epilepsy patients with other pathology.
The simulated-degradation column (0.73) is a better guide and is still optimistic,
because no simulation here reproduces the change in what a negative *is*. The
methods-track leader is at 0.755 on 37 validation cases, where the standard error
is 0.082 — so anything in the 0.65–0.80 band is a competitive submission and
nothing in that band is distinguishable from anything else in it.

**Verification done** (`container/smoke_test.py`, all passing):

* the validator's own fixture — a 32×32×16 noise cube — returns exactly 0.5
  through the plausibility guards, rather than the confident **1.0** it produced
  before those guards existed;
* a real finetuning case and an out-of-distribution adult clinical T1 both score
  sensibly, and 20 such clinical volumes produce 20 distinct scores spanning
  0.004–0.702 with no saturation, so the model still *ranks* out of domain;
* raw NIfTI → prediction reproduces the training features exactly
  (`max|dvol| = 0`, `|dp| = 0`).

**Remaining step, which cannot be done from here.** The `.sif` must be built on
the **host**: this dev container has `/.dockerenv` and no user namespaces, so
apptainer cannot even `exec` an existing image inside it
(`Failed to unshare root file system: Operation not permitted`). The host sysctls
are already correct and need no change.

```bash
bash fomo26/task5/container/build.sh
./env/bin/python -m fomo26.task5.container.smoke_test --sif task5_polymicrogyria.sif
python3 container-validator/container_validator/validate.py --task task5 --sif task5_polymicrogyria.sif
./env/bin/python tools/fomo26_submit.py --sif task5_polymicrogyria.sif \
    --name "task5 morphometry anchor v1" --queue 9619550 --entity new   # dry run
```

Validation queue closes **Aug 21, 23:59 PST**; 3 attempts, **0 used**. Spend one
as soon as the container builds — its job is to measure the domain gap, not to
rank. A CV of 0.84 next to a validation of 0.55 means a confound survived; 0.84
next to 0.72 means the pipeline transfers and the remaining time should go into
the open track.

## Plan

Phases 0 and 1 are done (see *Progress*). What remains, against ~70 h to the
validation deadline and ~11 days to the test deadline:

### Phase 2 — the frozen probe *(in progress)*

`extract.py` reuses task 3's stride/tap/flip-TTA construction with one
departure: tokens are weighted by how much **cortical grey matter** falls in
their receptive field, rather than averaged over the whole box. A global pool is
what a shortcut-hunting model wants — it can read skull, scalp, neck and box
occupancy. Ribbon pooling makes everything outside the cortex invisible, which is
the point on a task whose confound was field of view.

Ablations that have to be run, not assumed: `--pool-mask` ∈ {ribbon, brain, box}
(does restricting to cortex actually help?), stride ∈ {8, 4}, tap ∈ {12, 19, 23}.
Every candidate is scored with a within-group permuted null, because 30,240
features against 24 positives is enough freedom to fit noise convincingly.

### Phase 3 — select on the shifted score, not the clean one *(harness done)*

`shift_eval.py` fits on the clean features of the training folds and predicts on
**degraded** features of the held-out fold. That is the protocol that matches the
challenge: train on Canadian pediatric JPEG exports, score Danish adult clinical
NIfTI. A candidate reading 0.79 clean and 0.55 under `clinical` is worse than one
reading 0.74 clean and 0.70, and only this protocol separates them.

The `abnormal_not_pmg` preset is the one to watch: our negatives are healthy
children, the scored negatives are epilepsy patients carrying focal cortical
dysplasia, hippocampal sclerosis, gliosis and post-surgical change. A model that
learned "this brain is abnormal" cross-validates beautifully and scores 0.5.

### Phase 4 — ensemble, package, submit

* Members: the morphometry anchor (shift-resistant, zero parameters) and the
  frozen probe (stronger clean, unknown under shift). Combined by averaging
  probabilities — AUROC is rank-only, so no calibration is needed, and a single
  case at inference cannot be ranked against anything.
* `predict.py` never raises: every stage is wrapped and any failure returns 0.5.
  A crash is scored at the worst possible value on *every* test case; chance is
  scored at chance. The validator's classification fixture is a small synthetic
  volume with no head in it, and `container/smoke_test.py` runs exactly that,
  plus a real training volume and an out-of-distribution clinical T1.
* Build on the **host**, stage a clean per-task app tree (`container/package.py`
  refuses to ship stray files), run the container validator, then submit.
* **Spend validation attempt #1 as soon as a credible container exists.** Its job
  is to measure the domain gap, not to rank: a CV of 0.90 next to a validation of
  0.55 means a confound survived, while 0.80 next to 0.72 means the pipeline
  transfers. That measurement is worth more than another day of tuning, and we
  have three attempts and only ~70 hours.

### Open-track differentiation *(scoped, not started)*

Finetuning is restricted to the provided data on both tracks, but the Open track
allows any data for pretraining, and the open submission must use a *different*
foundation model from the methods one. `work_dir/alldata_ssl_v2` is present and
is a genuinely different backbone. On-target and legal: continue SSL pretraining
on a pediatric/epilepsy T1 corpus to close the age gap, or pretrain supervised on
public cortical-malformation data so the encoder learns ribbon geometry rather
than generic brain texture.

## Open questions

1. Did the organizers ever distribute NIfTIs for task 5, or is "source + RAS"
   the whole instruction? The site's data table implies the latter. **Ask** — if
   there is a canonical 92-case NIfTI build, using it removes the largest
   uncontrolled variable in the task, and our reconstruction becomes a liability
   rather than an edge.
2. Which case triad did the organizers drop to get 23 + 69? Matching them exactly
   removes a small selection difference at zero cost.
3. What is the test acquisition — 3D isotropic T1 or 2D thick-slice, and at what
   thickness? Determines how much of Phase 4's thick-slice arm is decisive.
   **Ask**; it is a legitimate question and the answer changes the design.
4. Are the `AP_OVERRIDES` in `data.py` — voxel spacings determined by
   SynthStrip/SynthSeg QC — a methods-track problem? Reading the rules,
   preprocessing and curation of finetuning data are explicitly allowed and
   resampling is explicitly permitted, so this is preprocessing rather than a
   pretrained-model component. Worth a sentence in the submission form either way.
5. Does FOMO300K contain pediatric brain MRI at all, and in what proportion? If
   the Methods-track backbone has essentially never seen a child's brain, the
   frozen-feature arm starts further back than the morphometry anchor, and the
   phase weighting should shift toward Phase 1.

## Phase 5 — fine-tuning the 3Dinov3 backbone

The project's premise is that the method should be the architecture we
pretrained. This phase tests that directly, with `finetune.py`. It is also the
arm with the worst prior odds: 84 subjects, 24 positive, one scalar label each,
against a task where acquisition alone reaches 0.665 after canonicalization.
A 341M-parameter network is far better at finding a shortcut than a 77-feature
logistic regression is, so the raw cross-validated number is not evidence.

Every row below is scored twice. **as fitted** is grouped-CV AUROC. **resid** is
the same score after fold-wise projection of the acquisition covariates out of
it — computed at the SCORE level, so that the operation is identical for a
logistic regression and a transformer and the two are genuinely comparable. The
anchor's score-level number is **0.787** (its feature-level number, 0.773, is
not comparable to a network and should not be used here).

### Depth sweep, stride 16, whole-brain pool

| unfrozen blocks | as fitted | resid |
| --- | --- | --- |
| anchor, 77 morphometric features | 0.841 | **0.787** |
| 0 | 0.874 | 0.761 |
| 2 | 0.872 | 0.762 |
| 4 | 0.869 | 0.752 |
| 8 | 0.886 | 0.764 |

Two readings, and the second is the one that matters.

**Depth is inert.** All four arms land within noise of each other, including
the one that trains no backbone parameters at all. Whatever the head is reading,
backbone gradients do not change it. That is unlike task 1 (turnover at 8–12
blocks) and unlike task 2 (full unfreeze was the whole ballgame), and it is
consistent with task 3, the other one-scalar-per-case task.

**The finetune beats the anchor on the reported metric and loses on the real
one.** 0.886 against 0.841 as fitted; 0.764 against 0.787 residualized. The
extra raw AUROC is acquisition-entangled — exactly the pattern the frozen probe
showed (0.925 → 0.735). Reporting the first pair without the second is how a
third of the methods-track field ended up below chance.

### Where the model may look beats how much of it trains

Same depth (8 blocks), stride 16, varying only the anti-shortcut measures. The
pool weight moves from the whole brain mask to the **cortical ribbon**, which is
what the frozen probe used.

| cell | clean | resid | clinical | thick5 |
| --- | --- | --- | --- | --- |
| whole-brain pool (previous table) | 0.886 | 0.764 | – | – |
| **ribbon pool** | 0.899 | **0.784** | 0.850 | 0.867 |
| ribbon + gradient-reversal adversary | 0.887 | 0.774 | 0.850 | 0.881 |
| ribbon + skull stripping | 0.868 | 0.760 | 0.842 | 0.841 |
| ribbon + both | 0.867 | 0.722 | 0.846 | 0.841 |

**Ribbon pooling is the only lever that helped** (+0.020 residualized), and it is
a constraint on *where the model may look*, not on capacity or training. A pool
over the whole brain is what a shortcut-hunting model wants: it can read skull,
scalp and neck through it.

**Skull stripping hurt** (−0.024), against the hypothesis that motivated it.
Removing the skull does close a confound channel, but the backbone was pretrained
on intact heads, so zeroing everything outside the brain is itself a domain
shift — a confound channel traded for a representation mismatch, at a loss.
Ribbon pooling suppresses the same voxels without touching the input
distribution.

**The gradient-reversal adversary was a wash** (−0.010). The reasoning behind it
was that a *trained-in* invariance should beat a *fitted* linear correction,
because it has nothing to extrapolate at test time — which is the exact failure
that disqualified residualization from shipping. That reasoning may hold
elsewhere; it bought nothing here.

Even at its best the finetune only ties the anchor (0.784 vs 0.787). It leads by
0.058 on the number everyone reports and trails by 0.003 on the number that
decides anything.

## Phase 6 — the augmentation the anchor was never given

This came out of checking a comparison for fairness rather than out of looking
for it. The finetuning runs train with random blur, bias field, gamma and noise,
which is the **same corruption family** as the `clinical` and `thick5` presets
they are then scored under. The anchor was fitted on clean features only. So the
shift columns above credit the backbone for something *augmentation* supplied.

Augmentation is a property of the training recipe, not of the architecture, and
either candidate is entitled to it. `aug_anchor.py` fits the same 77-feature
logistic on rows drawn from the identical `finetune.AUG` distribution, grouped so
a subject's augmented copies never cross its own split.

| condition | plain | K=3 draws | **K=6 draws** |
| --- | --- | --- | --- |
| clean | 0.841 | 0.840 | **0.871** |
| thick3 | 0.860 | 0.848 | 0.889 |
| thick5 | 0.810 | 0.787 | 0.831 |
| vendor | 0.742 | 0.779 | 0.797 |
| dejpeg | 0.853 | 0.872 | 0.894 |
| defaced | 0.841 | 0.840 | 0.871 |
| clinical | 0.731 | 0.809 | **0.828** |
| **worst case** | **0.731** | 0.779 | **0.797** |
| clean, residualized | 0.787 | 0.796 | **0.801** |

Permuted null at K=6: mean 0.512, p95 0.646, **p = 0.000**.

Two things to read here. **K=6 beats K=3 on every single condition**, including
the three where K=3 was *negative* — so those regressions were undersampling,
not a robustness/accuracy trade-off. And the gain is largest exactly where the
test set differs most: `clinical` (+0.097) and `vendor` (+0.054), the compound
appearance shifts, rather than pure blur.

The mechanism is not mysterious. 84 subjects against 77 features is data-starved,
and augmented rows both regularize the fit and push it toward features that
survive the corruption — implicit selection for robustness.

**This is a free upgrade to the shipped model.** Same container, same 77
features, same inference path; only the fitted coefficients differ
(`fit.py --augment 6`). It moves the number that predicts the leaderboard by
+0.066 and costs nothing measurable.

## Phase 7 — the shipped submission: a two-member blend

Both members frozen, both augmented, combined on percentile at equal weight.

| candidate | fitted | resid | worst simulated shift |
| --- | --- | --- | --- |
| *previously shipped anchor* | *0.841* | *0.787* | *0.731* |
| morphometry, augmented | 0.871 | 0.801 | 0.797 |
| frozen deep probe, augmented | 0.903 | 0.787 | **0.874** |
| **blend, w=0.5 (SHIPPED)** | 0.897 | **0.810** | 0.861 |

Per-condition, w=0.5:

| condition | morph | deep | blend |
| --- | --- | --- | --- |
| clean | 0.871 | 0.903 | 0.897 |
| thick3 | 0.889 | 0.890 | **0.931** |
| thick5 | 0.831 | 0.876 | **0.911** |
| vendor | 0.797 | 0.874 | 0.861 |
| dejpeg | 0.894 | 0.884 | 0.903 |
| defaced | 0.871 | 0.903 | 0.897 |
| clinical | 0.828 | 0.879 | **0.883** |

The members fail in *different places* — morphometry is weakest on `vendor`,
the deep probe on `thick3` — which is why the blend beats both on four of seven
conditions. Permuted null over 20 within-group shuffles: mean 0.517, p95 0.653,
**p = 0.000**.

**Why the blend and not the deep member alone**, which has the better worst case
(0.874 vs 0.861): the blend has the highest orthogonalized score, and the one
thing no simulation here models is the negative class changing from healthy
children to epilepsy patients with other pathology. Two members hedge that; one
does not. Note also that blending *raises* the residualized score above either
member (0.810 vs 0.801 / 0.787) — which only happens if what they share is
anatomy and their entanglements are partly independent.

**Frozen, not fine-tuned**, because the depth sweep found unfreezing 0/2/4/8
blocks indistinguishable. That also keeps the container at one checkpoint
(1.55 GB) instead of six sets of fine-tuned blocks (~2.7 GB), and reuses the
deep path `predict.py` already had.

### Verification, and three bugs it caught

* **Drift is exactly zero.** NIfTI -> canonicalize -> features -> models ->
  percentile -> blend reproduces the training path to `0.00e+00` on both members
  and on the final probability, for four subjects. The staged tree run gives
  `0.916667` for sub_01, matching.
* **Blend weights are keyed by NAME.** They were written positionally; a change
  in member order would have silently swapped them and still returned a valid
  probability.
* **Scores live in log-odds, not probability.** With 30240 features the deep
  logistic emits `1 - 1e-16`, which float64 rounds to exactly 1.0 — 9.5% of its
  out-of-fold values exceeded 0.99. AUROC is rank-only, so every saturated case
  ties. Log-odds are unbounded; AUROC is unchanged (0.897) because the transform
  is monotone, but ties are gone.
* **The backbone path is resolved as a SIBLING of the bundle.** `spec.py` records
  absolute host paths and `package.py` copies the checkpoint into the model dir;
  following the recorded path inside the container would have failed the load and
  returned 0.5 for every case — scoring exactly chance and reading like a weak
  model rather than a broken one. This one is invisible to the drift check,
  which passes explicit paths.

**Known limitation.** The plausibility guards catch the validator's 32x32x16
fixture (5 mL brain, 0.99 empty -> 0.5), but a 180^3 pure-noise volume produces a
2032 mL deepbet mask that passes every guard and scores 0.000. Benign for a
challenge whose inputs are real T1w brain MRI, and a confident *negative* is the
safer failure direction, but the guards are a sanity check and not a detector.

## Layout (planned)

| file | role |
| --- | --- |
| `data.py` | JPEG → volume reconstruction, brain-referenced canonicalization, cache, `--selftest` (confound gate) |
| `morphometry.py` | learning-free gyrification / GWM-sharpness / thickness features |
| `extract.py` | frozen dense features, ribbon-restricted pooling, flip TTA |
| `mil.py` | cortical-patch sampling + top-k / attention aggregation |
| `fit.py` | 24-group CV, L2 logistic, rank-average ensembling, bootstrap CI |
| `shift.py` | simulated test cohort (thick-slice, contrast, JPEG-removal, lesion injection) |
| `predict.py` | `--t1 … --output …` challenge entrypoint |
| `container/` | `Apptainer.def`, `package.py`, `build.sh` |
