# FOMO26 Task 4 — trigeminal nerve / vessel segmentation

**Status: Phase 0 done, Phase 1 done, Phase 2 running.** Methods track first.
See *Progress* near the bottom for what is measured and what is still open.

Multiclass segmentation of the **trigeminal nerve** and the **vessels** that
compress it, from a single high-resolution **T2w** brain MRI of a trigeminal
neuralgia (TN) patient. Scored by **per-class Dice and NSD**. Task weight in the
unified leaderboard: **25%** — joint-heaviest with Task 2, and worth more than
Tasks 1, 3, 5, 6 and 7 combined at 10% each. A task left unsubmitted is scored
at the **worst possible rank**.

Everything marked *(measured)* was computed on the 40 released finetuning cases
in `~/data/FOMO300K-eval/Task_4`; *(published)* comes from the BIAS design doc
(Zenodo 19714192), `github.com/fomo26/{container-validator,fomo-metrics}`, or
the cited literature.

## Contract *(verified against the validator)*

```
apptainer run --nv container.sif --t2 /input/t2w.nii.gz --output /output/output.nii.gz
```

`container_validator/tasks.py::TASKS["task4"]`:

* single input `--t2`, single output `--output`, suite
  `multiclass_segmentation_nifti`;
* output must be **3D, integer-valued, same shape as the input**, labels in
  **[0, 2]**, non-degenerate affine;
* 120 s per case on one H100, 32 CPUs.

Three contract details worth writing down now:

* **The design doc says T1w. The validator passes `--t2`.** Pages 45–47 of the
  BIAS doc repeatedly say "always including T1w images", but the released
  finetuning data is `t2w.nii.gz` only and the validator's `TaskDef` has exactly
  one input, `--t2`. The validator is what runs. Build a T2-only model. (Same
  class of doc/validator disagreement we already hit on Task 3.)
* The validator's `display_name` reads "Multiclass Tissue Segmentation" — a
  generic label, not a different task.
* **The validator's sample case is a 32×32×16, 1 mm, synthetic volume**
  (`container_validator/data/inputs/task4/case_001/t2w.nii.gz` — 57 kB, values
  11–212, identity affine). It contains no head. `predict.py` must survive a
  degenerate input with no brain, no cistern and a FOV smaller than one ROI, and
  still emit a valid same-shape mask. Task 2's pipeline would crash on it.

Unlike FOMO25 Task 2, **an all-zero mask passes validation** — `check_output_labels_in_range`
only tests `0 <= min` and `max <= 2`; it does not require labels 1 and 2 to be
present. It scores 0 on both metrics, so this is a scoring trap rather than a
submission trap.

## How it is scored *(published, `fomo26/fomo-metrics`)*

Per class ∈ {1, 2}, background excluded, classes present in the GT inferred from
the GT:

* **Dice**, exactly as usual, with two special cases: `pred=∅ ∧ gt=∅ → 1.0`,
  and `pred=∅ XOR gt=∅ → 0.0`.
* **NSD** = surface Dice at **tolerance 1.0 mm** (google-deepmind
  `surface_distance`), computed with the **native voxel spacing**. Both-empty
  returns **0.0**, not 1.0 — so the two metrics disagree about empty
  predictions, and never emitting empty is strictly the safer rule.

Per-task rank = mean of the two metric ranks. `compute_multiclass_dsc/nsd` are
documented in the fomo-metrics README but **not yet implemented in the repo** —
aggregation across the two classes is therefore an assumption (macro-average is
the obvious reading). Re-check before the final submission.

## Where the bar is

Task 4 is **new in 2026**; there is no prior-year leaderboard for it. Three
reference points instead:

| reference | number | what it is |
| --- | --- | --- |
| Halbert-Elliott et al., *J Neurosurg* 143(1):83–91, 2025 *(published)* | Dice **0.775 ± 0.015** | U-Net + SE-ResNet50, **50 in-domain JHU CISS cases**, 3-class incl. **background** — so per-structure Dice is materially lower than 0.775 |
| Hsu et al., *Int J Biomed Imaging*, 2025 *(published)* | nnU-Net, cisternal trigeminal nerve only | in-domain, single class |
| FOMO25 Task 2 (meningioma), winner *(published)* | Dice 0.261 / NSD 0.232 | the only calibration we have for *few-shot + out-of-domain* segmentation in this challenge |

The JHU number is the in-domain, in-cohort ceiling produced by the people who
annotated our test set — with supervised training on their own distribution. We
get 40 cases from a **different hospital, scanner vendor and sequence**. The
honest expectation band is well under 0.775 and well over 0.261: the target is
anatomically stereotyped (unlike a meningioma, which can be anywhere), which is
the one thing making this easier than Task 2.

FOMO25's published lessons that carry over *(arXiv:2604.11679)*:

* local SSL objectives (MAE-style) favour segmentation; spatial augmentation
  helped segmentation, excessive augmentation overall hurt;
* the winning entry across FOMO25 + SSL3D was a **U-Net CNN with anatomical
  priors**, 10× smaller and 1–2 orders of magnitude faster to train than the
  transformer entries (arXiv:2601.13166). We are entering a ViT. The
  counter-lever is that our ViT is the *only* part we can pretrain at scale, and
  anatomical priors are ours to add too.
* no single method won all three tasks — per-task tuning is the norm, not a
  smell.

## What the data actually is *(measured, all 40 cases)*

| property | value |
| --- | --- |
| cases | 40, one session each, `t2w.nii.gz` + `seg.nii.gz` |
| shape | **(360, 512, 512)** in *every* case |
| spacing | **0.5 × 0.488 × 0.488 mm**, every case |
| orientation | RAS, every case |
| coverage | **whole head**, incl. orbits and upper neck; defaced; not skull-stripped |
| label 1 volume | median **36 mm³**, range 9 – 122 mm³ (**both sides together**) |
| label 2 volume | median **104 mm³**, range 11 – 180 mm³ |
| label 1 components | **exactly 2 in 39/40 cases** (3 in one) |
| label 2 components | 2 – 7 (median 3) |
| laterality | **both labels bilateral in 40/40 cases** |
| target location | cerebellopontine-angle cistern, bilateral |
| label vs. local background | label median intensity **0.55–0.75×** the median of a 4-voxel shell around it — the targets are *dark structures inside bright CSF* |

**Label semantics: 1 = nerve, 2 = vessel** — strongly supported, not yet
confirmed by the organizers. Evidence: label 1 has exactly one component per
side in 39/40 cases (a nerve does; vessels branch and loop), label 2 has 2–7 and
is 3× the volume, and label 2 is the darker of the two in most cases (a flow
void is darker than a nerve on heavily T2w). Confirm before shipping — swapping
them costs the entire score.

Source of the finetuning cases *(published)*: OpenNeuro **ds005713**, Federal
Neurosurgical Center, **Novosibirsk**, 2022–2025; Philips **3D T2w** (SPACE/VISTA
class); the 40 released are the MVD-surgery subset. Test cohort: **private Johns
Hopkins** cohort, 200 patients, **CISS** (per the two annotation-protocol
references). Validation 40 / test 160.

### The preprocessing ceiling *(measured — the single most important number here)*

Round-trip of the *ground-truth label itself* through resample-and-back, mean
per-class Dice over 10 cases:

| target spacing | label interp | nerve | vessel |
| --- | --- | --- | --- |
| 0.5 mm iso | nearest | 0.598 | 0.490 |
| **0.5 mm iso** | **trilinear + 0.5** | **0.983** | **0.973** |
| 0.75 mm iso | trilinear | 0.772 | 0.743 |
| 1.0 mm iso | trilinear | 0.646 | 0.579 |
| 1.0 mm iso | nearest | 0.380 | 0.285 |

Two hard consequences:

* **Never resample the label with nearest neighbour.** Even the near-identity
  0.488 → 0.5 mm step destroys 40% of the nerve by point sampling. Task 2 already
  paid a smaller version of this (0.890 → 0.972); here it is catastrophic
  because the structures are 2–4 voxels thick.
* **Never work at 1 mm.** Tasks 1 and 2 both resample to 1 mm; doing that here
  caps a *perfect* model at Dice 0.65 / 0.58. The ROI must stay on (or very near)
  the native 0.5 mm grid, which means the ROI must be small, which means a
  cascade is not an optimization — it is the only affordable design.

## Why it is hard

1. **Scale.** The nerve is ~18 mm³ per side — ~150 voxels — inside a 94 M-voxel
   volume. That is 3 parts in 10⁷. Our SSL patch embed is a 16³ conv: at 0.5 mm
   one stride-16 token spans 8 mm of anatomy ≈ 512 mm³, i.e. **the entire
   bilateral nerve is ~7% of one token**. At stride 8 the token *grid* doubles
   but the receptive field is unchanged — the RF is set by spacing, and 0.5 mm is
   already the native floor. This is the Task 1 sub-token-needle problem again,
   one notch worse, and it is why the ROI has to be cropped rather than
   downsampled.
2. **Domain shift, and it is a real one.** Philips 3D T2w SPACE, whole head,
   defaced, 0.5 mm → Siemens CISS, Johns Hopkins, unknown FOV. CISS/FIESTA is a
   different contrast mechanism (bSSFP) from T2 SPACE (TSE): CSF is bright in
   both, but tissue contrast, banding artefact, fat behaviour and noise
   statistics differ. If the JHU acquisition is a **targeted posterior-fossa
   slab** rather than a whole head — which is the norm for a TN protocol — then
   any step that depends on whole-head geometry breaks silently.
3. **Our normalization is FOV-dependent.** `common/io.percentile_norm` takes
   whole-volume percentiles, and >50% of a whole-head volume is air. On a
   posterior-fossa slab there is far less air and much more bright CSF, so the
   same anatomy lands at a different intensity. This is not a hypothetical
   robustness worry; it is a computable mismatch and it needs an explicit
   FOV-invariant normalization branch plus an A/B.
4. **NSD at 1 mm on a 2-voxel-thick structure.** The tolerance is 2 native
   voxels. For a tube 4 voxels across, a uniform half-voxel boundary bias moves
   NSD a lot. Boundary quality is not a polish step here, it is half the metric.
5. **40 cases.** Same statistics trap as Tasks 1 and 2: a 40-case mean Dice has a
   CI wide enough to hide the whole decision. But unlike Task 1 there are ~80
   independent side-ROIs and ~200 GT components, so per-component detection rate
   is the stable selection statistic.

## What we already have that transfers

| asset | state | fits Task 4 as-is? |
| --- | --- | --- |
| `common/io.py` — invertible `prepare_case` / `Transform` / `invert_to_native` | works, tested | **no** — `prepare_case` binarizes `seg > 0.5`, killing multiclass; and its 1 mm default is fatal here |
| `common/backbone.py` — guarded teacher loading (RoPE repair, P2P workaround) | works | **yes**, unchanged |
| `common/metrics.py` | works | needs per-class Dice + NSD@1 mm via the organizers' `surface_distance` |
| `task1_infarct/model.py::MultiModalDenseLesionNet` | works, `n_classes=1` + BCE | needs a 3-class softmax head + DiceCE |
| `seg/model_dense.py::DinoDenseSeg` + `dense_intermediate_layers` | works, arbitrary stride, anisotropic ROI, RoPE-3D regenerates | **yes** — this is the head to use |
| `task1_infarct/cascade.py` — propose → ROI-extract → high-res | works, DWI/ADC-specific proposals | **structure yes, proposer no** (there is no DWI here) |
| `task1_infarct/inference.py::EnsemblePredictor` — shared-backbone sliding window | works | **yes** |
| `task2_meningioma/{train,evaluate,postproc}.py` — K-fold, OOF maps, decision-rule sweep scored in native space | works | **yes**, generalize to per-class rules |
| `dinov3/eval/medical/seg/aug_nnunet.py` — nnU-Net-matched augmentation | works | **yes**, and it is the main domain-shift lever |
| `work_dir/fomo300k/teacher_213799.pth` (Methods) / `alldata_ssl_v2` (Open) | trained | yes |

Findings from Tasks 1–3 that pre-empt experiments here:

* **Resolution beats capacity** for small targets (Task 1: whole-brain frozen
  0.817 → cascade 0.885 AUROC).
* **Unfreezing the encoder is the big lever for segmentation** (Task 2: CV Dice
  0.146 frozen → **0.576** fully unfrozen; a wider decoder did nothing). Task 1's
  depth curve turned over at ~12 blocks on 21 cases; with 40 cases and dense
  voxel supervision the optimum should sit deeper.
* **`DiceLoss(batch=True)` starves small structures** (Task 2). Every structure
  here is small; this must stay off, and it should be re-verified rather than
  assumed, because with two classes the failure mode moves to the *class*
  weighting.
* **Never nearest-resample a label** (Task 2, and now quantified above).
* **Never trust a prior that was validated circularly** (Task 2's extra-axial
  depth premise). Any anatomical gate here gets an honest negative-sampling test.
* **GPU P2P is broken on this box** — load on cuda:0, stage via CPU
  (`common/backbone.py` already does).
* **Launch long runs detached (`setsid`)**, not as agent background jobs.

## Plan

### Phase 0 — unblock and build the ground truth *(≈1 day)*

* **CUDA is currently down on this box.** `nvidia-smi` → "Failed to initialize
  NVML", `torch.cuda.is_available() == False`, while `/proc/driver/nvidia`
  reports two GPUs and driver 595.71.05. Looks like a post-upgrade
  userspace/kernel mismatch — reload the modules or reboot before anything else.
* `task4_trigeminal/data.py`: case discovery, **multiclass-safe** preprocessing
  (per-class trilinear + 0.5, never nearest), disk cache, and a `--selftest`
  that asserts the per-class native round-trip Dice ≥ 0.97. Extend
  `common/io.prepare_case` with a `n_label_classes` path rather than forking it.
* **Confirm label semantics.** Programmatic check: nerve = exactly one component
  per side, contacts the pons surface, runs postero-medial → antero-lateral
  toward Meckel's cave; vessel = darker, more components, higher curvature.
  Write it down in this README with the numbers.

### Phase 1 — the localizer, and a learning-free anchor *(≈2 days)*

The whole task reduces to "find two 4 cm boxes, then segment inside them at
native resolution". Getting the boxes right is worth more than anything in the
decoder.

* *(measured)* Relative to the head foreground centroid, the 80 side-ROIs sit at
  A **+2.3 ± 3.7 mm**, S **−6.2 ± 5.0 mm**, R **±18 mm**. So a centroid + fixed
  offset localizer already works **on this cohort** — and depends entirely on the
  FOV being a whole head, which is exactly what will change at test time. Ship it
  only as a fallback.
* Primary localizer: a **coarse net at 1–1.5 mm over the whole volume**
  predicting a 2-channel (left/right ROI) heatmap, trained on the GT centroids.
  Cheap, FOV-agnostic, and it is the only part of the pipeline that ever sees the
  whole volume.
* **Learning-free anchor** (house rule — every task gets a 0-parameter baseline
  that the learned model has to beat): the targets are *dark tubes inside bright
  CSF*. Segment the CSF cistern by upper-percentile thresholding, take dark
  connected components inside it with a tubularity (Frangi-style) response, and
  score. This is the Task 1 `physics.py` equivalent; it gives an honest floor,
  it doubles as a **hard-negative proposer** for training, and it survives domain
  shift better than anything learned.
* **Gate metric**: fraction of GT voxels captured by the proposed ROIs, per
  class, worst case over 40. This is Task 2's intracranial-gate discipline, and
  it must be ~1.000 before any decoder work starts.

### Phase 2 — the segmenter *(≈3–4 days)*

* ROI **96³ at 0.5 mm** = a 48 mm cube per side, which comfortably contains the
  cisternal segment from root entry zone to Meckel's cave. Native grid, no
  resample of the label ever.
* `DinoDenseSeg` with `n_classes=3` (bg / nerve / vessel), **stride 8** → 12³
  tokens. Sweep **stride 4** (24³ tokens): Task 3 found token stride is the big
  lever and VRAM stays flat under SDPA, and here it is the only way to raise
  feature resolution at fixed spacing.
* Loss: **DiceCE, `batch=False`**, per-class Dice, deep supervision. Add a
  boundary term (surface loss or `NSD`-shaped) once the overlap term plateaus —
  half the metric is boundary.
* **Left/right canonicalization.** Mirror every left ROI onto the right, train one
  model on **80 ROIs instead of 40 volumes**. The classes are not lateralized
  (nerve is nerve on both sides), so the `seg-pipeline-audit` warning about flip
  augmentation destroying laterality classes does **not** apply — but A/B it
  rather than assume it.
* **Unfreeze sweep** {0, 4, 12, all}, 5-fold. Task 2's answer was "all"; Task 1's
  was 12 at 21 cases. Expect deep-to-full here.

### Phase 3 — domain shift, which is where this task is actually won *(≈3 days)*

Every item below is a testable hypothesis, not a precaution:

* **FOV-invariant normalization.** Renormalize *inside the ROI* (or inside a
  CSF-referenced window) instead of over the whole volume. A/B on a simulated
  slab: crop the 40 whole-head volumes to a posterior-fossa slab and measure the
  drop with each normalization. If whole-volume percentile loses more than a few
  Dice points on the simulated slab, it cannot ship.
* **Contrast simulation SPACE → CISS.** Gamma, bias field, banding-like
  low-frequency modulation, noise, and CSF/tissue contrast rescaling, on top of
  `aug_nnunet.py`. The nnU-Net-port memo's lesson applies directly: get the
  *units* right, or the augmentation is 6–12× too strong.
* **Resolution simulation.** Blur + downsample + upsample to mimic a coarser or
  anisotropic CISS acquisition, since we do not know the test resolution.
* **FOV-crop augmentation** for the coarse localizer specifically, so it never
  learns "the ROI is 6 mm below the head centroid".
* **Sanity submission early.** With 3 validation submissions per track, spend
  **one** as soon as a merely-competent model exists — its only job is to
  measure the size of the domain gap and confirm the container runs on their
  data. Two remain for real decisions.

### Phase 4 — decision rule, packaging, submission *(≈2 days)*

* Sweep per-class threshold × component rule × minimum size on cached
  out-of-fold probability maps, **inverted to the native grid** — that is what is
  scored. Two priors worth encoding: **exactly one nerve component per side**,
  and **never emit an empty class** (NSD returns 0.0 even when both are empty).
* Argmax-vs-per-class-threshold is a real choice here: the two classes touch
  (that is the pathology), and argmax couples their errors.
* Runtime: 2 ROIs × 96³ × a K-fold ensemble is small — the whole-volume coarse
  pass will dominate. Budget is 120 s; measure on the A6000 and assume the H100
  is faster.
* `predict.py` must degrade gracefully on the validator's 32×32×16 dummy.

### Open-track lever *(worth a separate look)*

The rules *(published, p.7)*: "Participants must use only the provided finetune
data if they choose to finetune", but the Open track allows **any data for
pretraining**, explicitly including "segmentation maps obtained through manual
labor ... during pretraining". So for the Open submission we may legally:

* continue SSL pretraining on **ds005713 in full** (119 patients + 53 controls +
  64 follow-ups, CC0) — exactly the finetuning distribution, and ~5× more of it;
* continue SSL pretraining on any public high-resolution posterior-fossa
  **CISS/FIESTA** collection — this attacks the actual test-time domain gap;
* pretrain the decoder **supervised** on any external labelled cranial-nerve or
  cerebrovascular data.

Finetuning stays on the 40 released cases in both tracks. This is the highest-
leverage difference between our two tracks and should be scoped before Phase 3,
because a CISS-pretrained backbone would change what Phase 3 needs to simulate.

## Progress

### Phase 0 — ground truth *(done)*

**Label semantics settled: 1 = nerve, 2 = vessel.** Seven independent
geometry/intensity discriminators, `data.py --semantics`, all 40 cases:

| metric | label 1 | label 2 |
| --- | --- | --- |
| components per side | **1.01 ± 0.08** | 1.63 ± 0.68 |
| PCA linearity λ1/Σλ | 0.885 | 0.807 |
| elongation √(λ1/λ2) | 3.83 | 2.71 |
| thickness proxy | 1.59 mm | 1.90 mm |
| L–R mirror asymmetry | 4.27 mm | 6.50 mm |
| intensity / local CSF | 0.688 | **0.627** |
| principal axis \|R\|,\|A\|,\|S\| | [0.14, **0.95**, 0.20] | [0.38, 0.70, 0.41] |

Label 1 is one straight thin tube per side running almost purely
antero-posteriorly — the cisternal trigeminal course, pons → Meckel's cave.
Label 2 is thicker, branchier, darker (a flow void) and less symmetric. Vessel
lies within 1 mm of nerve in **31/40** cases, i.e. neurovascular contact, which is
what a TN cohort should show. Still worth confirming with the organizers, since a
swap costs the whole score.

**The preprocessing ceiling is gone.** `data.py` crops on the native grid and does
not resample, so inversion is exact rather than merely good. `--selftest` asserts
it on all 40 cases: **round-trip Dice 1.0000 and ROI capture 1.0000 for both
classes**, for the centred window *and* for a randomly jittered + flipped one.
Compare the resampling options this replaces: 1 mm trilinear would have capped a
perfect model at 0.646/0.579, and 0.5 mm *nearest* at 0.598/0.490.

Per-side target extent is at most 13.0 × 20.5 × 17.1 mm (mean 7.7 × 13.4 × 9.1),
against a 48 mm ROI — so there is ~13 mm of localizer slack.

### Phase 1 — localizer *(done for the anchor)*

The learning-free anchor (head foreground centroid + a 3-number offset, refit per
fold so no case localizes itself) achieves, over 40 cases:

```
centre error   mean 5.78 mm   median 5.21   max 14.26
ROI capture    nerve  1.0000 (min 1.0000)   cases <100%: 0/40
               vessel 1.0000 (min 1.0000)   cases <100%: 0/40
```

**On whole-head data, localization is solved by three numbers.** But the anchor's
input is the centroid of the image *foreground*, which is a property of the FOV
rather than of the head — and `localize.py --fov` shows that this matters:

| simulated FOV | shape | centre err | nerve capture | vessel capture | cases losing target |
| --- | --- | --- | --- | --- | --- |
| whole head (as released) | (360, 512, 512) | 5.78 mm | 1.0000 | 1.0000 | 0 |
| **no neck** (drop lowest 25% of S) | (360, 512, 384) | **13.49 mm** | 0.9750 | 0.9583 | **2** |
| slab 80 mm | (360, 512, 164) | 5.58 mm | 1.0000 | 1.0000 | 0 |
| slab 50 mm | (360, 512, 102) | 6.78 mm | 1.0000 | 1.0000 | 0 |
| posterior fossa box | (280, 246, 144) | 6.57 mm | 1.0000 | 1.0000 | 0 |

**Read only the `no_neck` row.** The `slab_*` and `posterior_fossa` crops are
centred on the ground-truth target, so they hand the anchor a foreground centroid
that already sits near the answer — they are optimistic by construction and prove
nothing. `no_neck` is the one rule that uses no label information, and under it
the anchor's error more than doubles and it begins dropping target voxels.

So the anchor ships as a **fallback on whole-head input only**, and the
`HeatmapLocalizer` is justified by measurement rather than caution.

> **Watch item.** Anchor centre error reaches 14.26 mm, while the training runs
> now in flight jitter the ROI by only ±10 voxels (±5 mm) — and the 128³ cache
> context caps jitter at ±16 voxels (±7.8 mm) anyway. The unfreeze sweep is still
> a valid *relative* comparison (jitter is constant across arms), but the shipping
> recipe needs a 160³ context with jitter matched to the localizer's error
> distribution, or the model meets off-centre targets it never trained on.

### Phase 2 — segmenter *(running)*

Sanity first: the net **memorizes 4 sides** (nerve Dice 0.75–0.84, vessel
0.51–0.64, predicted voxel counts within a few percent of ground truth), which is
the guard that the label geometry is right and not merely plausible. Peak VRAM
6.6 GiB at unfreeze-4 and 12.9 GiB at full unfreeze, batch 2, ROI 96³, stride 8 —
so a 47 GiB A6000 has room for stride 4 or a larger batch later.

Encoder-depth sweep (`tools/run_task4_unfreeze.sh`, ~0.75 s/it, ≈3.5 h/arm):
frozen / unfreeze-12 / unfreeze-24, 5-fold, 3000 iters, Methods-track backbone.
Task 2 says full unfreeze wins; Task 1's curve turned over at 12 on 21 cases. 40
cases and 80 dense-supervised side ROIs sit between those, so this was meant to
settle it rather than be a formality.

**It did not, and the run was discarded — see *Cross-fold leakage* below.** Only
fold 1 of it is usable.

Vessel scored below nerve even in the overfit run — consistent with it being the
branchier, more variable class, and worth watching as the per-class gap rather
than treating mean Dice as the number.

#### Fold 1: what the error actually is

Both arms, same 8 held-out cases, argmax with no post-processing:

| | nerve Dice | nerve NSD@1 | vessel Dice | vessel NSD@1 |
| --- | --- | --- | --- | --- |
| frozen | 0.181 | ~0.62 | 0.105 | ~0.34 |
| unfreeze-12 | 0.166 | — | 0.095 | — |
| unfreeze-24 | 0.196 | 0.643 | 0.107 | 0.370 |

**Indistinguishable on this fold** (0.030 across all three arms, per-case sd ≈0.13,
SE ≈0.046). Read this as *underpowered*, not as settled: 8 cases cannot separate
arms this close, and the budget confound below means all three may simply be
undertrained by the same amount.

NSD@1 runs 3–5× Dice throughout, which is itself a warning: on a tube ~1.6 mm
thick, "surface within 1 mm" is nearly free, so **NSD flatters and Dice binds**.
Four hypotheses were tested against the out-of-fold maps and three died:

| hypothesis | test | verdict |
| --- | --- | --- |
| over-segmentation / bad threshold | pred/GT volume ratio 1.39 (nerve), 1.23 (vessel); *oracle per-case* threshold lifts Dice 0.196→0.208 | **dead** — calibration is worth ~0.01 |
| systematic displacement | mean signed offset (R,A,S) = (−0.48, 0.04, 0.11) mm | **dead** — under half a voxel |
| sub-voxel jitter | Dice vs GT dilated 1 vox = 0.240, 2 vox = 0.226 | **dead** — dilation does not rescue it |
| misidentifying a look-alike (CN VII/VIII, AICA) | only **2.0%** of predicted nerve lies >3 mm from the true nerve; 6.7% on the other class | **dead** — it is not confusing structures |

What survives: of every 100 predicted nerve voxels, **21 are correct and 70 sit
within 3 mm but outside** the target, median false-positive distance 1.09 mm. The
model resolves the nerve's *location* to ~3 mm and cannot resolve its 2 mm-thick
*boundary* inside that. Mean predicted probability inside the true nerve is only
0.23 while `pmax` is 1.000 somewhere in every case.

**Leading hypothesis, with a number behind it:** at stride 8 and 0.5 mm the token
grid spacing is **4 mm** — larger than the structure and matching the observed
error scale — and the decoder interpolates every boundary up 8× from an 11³ grid.
The overfit control (0.84) does *not* refute this: memorization can hard-code
positions in decoder capacity without the feature grid generalizing at that
precision. `tools/run_task4_stride.sh` tests it at matched token count (ROI 64³ @
stride 4 = 13³ = 2,197 tokens vs ROI 96³ @ stride 8 = 11³ = 1,331), with ROI 64³ @ stride 8 as the
control that separates the ROI change from the stride change.

The queued unfreeze-12 arm is **dropped**: it interpolates between two arms that
cannot be told apart, so it would cost 3.5 h to learn nothing.

## Open questions

1. Is label 1 the nerve? (Phase 0 answers it geometrically; ask the organizers to
   be sure.)
2. What is the JHU test acquisition — whole head or posterior-fossa slab, and at
   what resolution? Determines how much of Phase 3 is needed. **Ask the
   organizers**; it is a legitimate question and the answer changes the design.
3. How are the two classes aggregated into the task score (macro-average
   assumed), and are cases where a class is absent in the GT excluded?
4. Does FOMO300K contain any high-resolution cisternographic T2 at all? If the
   backbone has never seen this contrast, the Methods track is starting further
   back than the Open track and the phase order should reflect that.

## Layout (planned)

| file | role |
| --- | --- |
| `data.py` | case discovery, multiclass-safe preprocessing, cache, `--selftest` |
| `anatomy.py` | CSF-cistern segmentation, dark-tube anchor, ROI proposal + gate |
| `localize.py` | coarse whole-volume ROI heatmap net |
| `model.py` | `DinoDenseSeg` with a 3-class head |
| `train.py` | 5-fold CV over side-ROIs, out-of-fold probability maps |
| `postproc.py` | probability maps → submitted `{0,1,2}` mask |
| `evaluate.py` | per-class Dice + NSD@1 mm on the **native** grid, decision sweep |
| `predict.py` | `--t2 … --output …` challenge entrypoint |
| `container/` | `Apptainer.def`, `package.py`, `build.sh` |
