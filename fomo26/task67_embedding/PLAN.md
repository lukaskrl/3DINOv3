# FOMO26 Tasks 6 + 7 — Linear Probing & Fairness

One container scores **both** tasks = **20 %** of the unified leaderboard, and it needs
**no finetuning at all**. This is the highest points-per-hour item left in the challenge.

Researched 2026-08-21. Sources: challenge site, the MICCAI/BIAS design document
(Zenodo 19714192, pp. 62-76), `github.com/fomo26/fomo-lp` (the *actual* evaluation
pipeline), `github.com/fomo26/fomo-metrics`, `container-validator`, and the live
Synapse leaderboard.

---

## 1. What the task actually is

| | |
| --- | --- |
| interface | `predict.py --input <one .nii.gz> --output <output.npy>` |
| output | one **1-D finite float array**, *same dimension for every subject* |
| input | **a single scan of undisclosed modality**, RAS-reoriented, **not** skull-stripped, **not** coregistered |
| queue | **9619553** (Methods) / **9619554** (Open) — one submission scores T6 *and* T7 |
| budget | 120 s per case, 80 GB H100 |
| rules | no finetuning; same pretrained checkpoint as tasks 1-5 |

**Validation set**: 500 cases from an undisclosed *public* dataset.
**Test set**: 5000 cases from multiple Danish hospitals, labels derived from **ICD-10
codes** and QC'd with recon-all-clinical. Neurological + psychiatric diagnoses plus a
control group, real-world class balance, every label has >100 test cases, and
*"a case can have multiple values"* (multi-label). Classification targets stay secret.

### The probe they run (`fomo-lp/pipeline/lp_fomo.py`) — this is the whole game

1. Split **per class**: `n_train=80`, `n_val=20`, `n_test=100`, stratified by
   *age decade*, `seed=42`.
2. Train `asparagus.LinearProbeModule`: DINOv2-style **multi-head SGD**, 13-15 heads at
   LR `1e-5 … 0.1`, **20 epochs**, batch 64, cosine annealing. Best head picked on
   **val AUROC** (60 samples).
3. Metrics: **OvR macro AUROC** and **OvR macro F1** (argmax).
4. Fairness (T7): `FairnessScore(M) = mean_v (1 - D_v(M))`, `D_v = max_g M_g - min_g M_g`,
   over **two** grouping variables — one continuous (binned; the stratifier is age, so
   feature1 is almost certainly age) and one categorical (sex or scanner). Undisclosed.
5. Per-task leaderboard rank = mean of the ranks over that task's two metrics.

**240 training samples and ~80 total SGD steps.** The probe is deliberately weak. That
means *feature conditioning* — scale, per-dimension anisotropy, dimensionality — decides
the score as much as feature content does. This is the lever almost nobody will pull.

---

## 2. Leaderboard reality (queried 2026-08-20 23:49 UTC)

| track | teams | T6 AUROC | T6 F1 | T7 AUROC | T7 F1 |
| --- | --- | --- | --- | --- | --- |
| Methods | 26 | 0.448 – **0.690** (median ~0.58) | 0.165 – 0.516 | 0.834 – 0.986 | 0.844 – 0.988 |
| Open | ~15 | 0.515 – **0.685** | 0.167 – 0.495 | 0.846 – 0.970 | 0.844 – 0.960 |

Six submissions came back **INVALID**. Container correctness is worth real rank.

### Two things the numbers give away

**(a) The validation probe has exactly 3 balanced classes.** A dozen submissions score
F1 = **0.167** — that is `2/(C(C+1))` for `C=3`, the exact macro-F1 of a *constant*
predictor on a balanced 3-class test set. So: 3 classes, ~100/class in the probe test
split, chance AUROC 0.5. Those teams' embeddings were not learnable by a 20-epoch SGD
probe at all — again, conditioning, not content.

**(b) Task 7 is a trap.** The teams stuck at F1 = 0.167 score **T7 ≈ 0.95** — a constant
prediction has zero group disparity, so it looks perfectly "fair". Pure noise would score
~0.97. We must not optimise T7 directly (it would gut T6); we win T7 the honest way, by
*reducing probe variance*, since group disparity is dominated by small-group noise.
The current T6 leader (0.690) sits at T7 0.930/0.934 — mid-pack. A submission that is
top-3 on T6 *and* top-third on T7 takes both tasks.

---

## 3. Design

### A. Preprocessing — must survive Danish clinical routine
Unknown sequence (T1/T2/FLAIR/DWI/T2*), thick-slice 2D acquisitions, intact skull, odd
FOV. Reuse `fomo26/common/io.py`: RAS → 1 mm isotropic → whole-volume percentile
`[-1,1]` (the *verified* pretraining normalisation, see `pretraining-normalization`
memory) → brain-centred fixed box (`160×192×176`, as task 3). No skull-stripping —
task 5 measured that stripping *hurts* a backbone pretrained on intact heads.

### B. Feature construction
Start from the task-3 recipe, which is already measured and already containerised
(`fomo26/task3_brainage/extract.py`): re-run the pretrained 16³ patch-embed conv at
**reduced stride** (zero new parameters), tap a late block, **pool into a spatial grid**,
average with the left-right flip (TTA). Task 3 found stride is the single biggest lever
and does not saturate; 3³ regional pooling beats global mean pooling.

Axes to sweep: stride {16, 8, 6}, tap {15, 19, 23}, pool {1³, 2³, 3³}, ±CLS token,
±multi-layer concat.

### C. Conditioning — the differentiator
A fixed-LR SGD probe is *not* scale-invariant per dimension. Ship inside the container:
1. a **fixed mean/std** and **PCA-whitening matrix** fitted on FOMO300K embeddings
   (unsupervised, in-track, no labels — this is pretraining-data statistics, not finetuning),
2. reduce to **1024-2048 dims** (competitors are visibly converging on 2048),
3. **unit-norm** the result so `‖x‖² ≈ 1` lands the useful learning rates in the middle
   of their 1e-5…0.1 grid.
Whitening makes the covariance isotropic, so every direction learns at the same rate in
80 SGD steps. This should move both T6 metrics *and* T7 (a lower-variance probe has
smaller group-to-group spread).

### D. Optional learning-free morphometry block
On tasks 3 and 5, hand-built morphometry **beat** the deep features. We already have
that code (`fomo26/task5/morphometry.py`, 77 relative features). Appending a small
scalar block (ventricle fraction, brain volume, tissue-intensity histogram, asymmetry,
sharpness) costs nothing, is fitting-free, and directly encodes the atrophy signal that
separates the kind of cohorts a 3-class public dataset is likely to be. Test as a variant.

### E. Failure policy
Never raise. The validator fixture is a **32×32×16 noise cube**; task 5 learned that a
"working" pipeline will happily emit a confident answer on it. On any failure, emit a
deterministic finite vector of the correct dimension (zeros or the FOMO300K mean).
A missing/inconsistent embedding is scored at the worst possible value.

---

## 4. Local proxy benchmark — the part that makes this winnable

Port `lp_fomo.py` verbatim (13 LRs, 20 epochs, bs 64, 80/20/100 per class, seed 42,
stratified by age decade) and score every variant offline before spending a submission.

Proxy label sets, built **only from data we are already allowed to use**:

| proxy | labels | fairness vars | source |
| --- | --- | --- | --- |
| FOMO300K cohort (3-class) | `group` ∈ {Control, Brain Tumor, Stroke} etc. | sex, age-decade, Manufacturer, field strength | `~/data/FOMO300K/participants.tsv` + `mri_info.tsv` — restrict to the **SSL holdout** subjects |
| brain-age tertiles (3-class) | age tertile | sex | FOMO26 task-3 finetuning set |
| task-1 / task-5 cohorts | infarct / PMG | — | secondary sanity checks |

Selection rule: maximise the mean rank of (OvR AUROC, OvR F1) subject to the fairness
score not collapsing. Report both, always — the leaderboard ranks on both.

---

## 5. Schedule — the validation window closes in ~31 h

**Validation submission deadline: 2026-08-21 23:59 PST = 2026-08-22 08:59 CEST.**
**Test deadline: 2026-08-30 23:59 PST.**

Today is the **only** chance to measure anything on tasks 6/7 before the test
submission. Validation attempts are free (3 per task per track, only TEST counts for
ranking) and scoring turnaround is 3-18 h — so the correct play is to spend
**3 Methods + 3 Open validation attempts today on deliberately different variants**,
read the results tomorrow, and ship the winner for test.

| window | work |
| --- | --- |
| T+0 – 4 h | `fomo26/task67_embedding/{data,extract,predict,container}`; port `lp_fomo` locally; build the FOMO300K holdout proxy CSV |
| T+4 – 10 h | sweep stride × tap × pool × conditioning on the proxy; pick 3 maximally *different* variants (e.g. `s8/L19/3³/whitened-2048`, `s16/L23/1³/raw-1080`, `whitened-1024 + morphometry`) |
| T+10 – 16 h | package in the dev container, `apptainer build` **on the host**, run the official validator, test on real volumes of ≥3 modalities |
| T+16 – 20 h | submit 3 Methods + 3 Open VAL |
| Aug 22 – 29 | read the six measurements; refine; build the TEST submission |
| Aug 30 | TEST submission, both tracks |

Backbones (unchanged, per the single-checkpoint rule):
Methods → `work_dir/fomo300k/teacher_213799.pth`; Open → `work_dir/alldata_ssl_v2/eval/training_299999/teacher_checkpoint.pth`.

---

## 6. Known gotchas (already paid for once — see memory)

* **Package in the dev container, `apptainer build` on the HOST.** Data path differs
  (`/mnt/storage/FOMO300K-eval` vs `~/data/FOMO300K-eval`); `env/bin/python` dangles on
  the host.
* Validator needs **both** `APPTAINER_NVCCLI=0` and `APPTAINER_USERNS=1`, plus a
  throwaway venv with `nibabel numpy pyyaml`.
* **GPU P2P is broken on this box** — load the backbone on `cuda:0`, stage via CPU
  (`fomo26/common/backbone.py` already does this and repairs the RoPE-periods zeroing).
* `pkill -f <pat>` matches the agent's own shell. Kill by PID.
* `predict.py` must `destroy_process_group()` at exit.
* Stage a **clean** app tree (`package.py`) — `%files` on a source dir has silently
  shipped a sibling task's 7 GB checkpoint before.

## 7. Open question to settle with the organizers

`fomo26@di.ku.dk` explicitly invites preprocessing rulings. Worth one email:
*is a fixed PCA/whitening matrix fitted on FOMO300K embeddings (unsupervised, no labels)
considered part of the pretrained model, or does it count as finetuning?*
Our primary variants use only unsupervised statistics, so a "no" costs us nothing —
but a "yes" would additionally unlock supervised de-biasing against FOMO300K's own
sex/age columns for T7. (Task 5 measured that fitted de-biasing extrapolates badly under
shift, so this is a low-priority upside anyway.)

---

# RESULTS (measured 2026-08-21) — what actually got shipped

**SHIPPED: `bundle_triple1024.npz`** — tap 19, stride 8, `3³` pooling, +CLS, +flip-TTA,
then a concat of three whitening arms, each unit-normed, the whole vector rescaled to
unit norm:

| block | dims | | |
| --- | --- | --- | --- |
| whiten α=1.0 drop_first=0 | 512 | isotropic covariance | AUROC-leaning |
| whiten α=0.5 drop_first=4 | 256 | partial whitening | balanced |
| whiten α=0.0 drop_first=16 | 256 | plain PCA, 16 leading components dropped | F1-leaning |

Fitted on 908 FOMO300K volumes from datasets appearing in **no** proxy. Unsupervised,
no labels, no downstream adaptation. 1024 dims, 6–7 s/case of the 120 s budget.

## The one lever that matters: conditioning

The organizers' probe is one `nn.Linear` trained by SGD for 20 epochs (~80 steps) on
~240 samples, at learning rates from a **fixed** 1e-5…0.1 grid, best head picked on
validation AUROC. SGD is not scale-invariant, so how the embedding is conditioned
decides how far those 80 steps travel — independently of what the embedding contains.

BrainLat (AD/CN/FTD, 507 subjects), 5 reseeds, at the same feature construction:

| | OvR AUROC | OvR F1 |
| --- | --- | --- |
| raw pooled features (30240-d) | 0.714 ± 0.021 | 0.338 |
| per-dimension standardization | 0.694 ± 0.042 | 0.348 |
| whitening (mean over 60 cells) | ~0.73 | ~0.33 |
| best whitening cells | **0.78** | **0.42** |

Replicated on OASIS2 (nondemented/demented, 336 subjects): raw 0.596 → whitening best
0.711. Two independent cohorts, same direction.

`alpha` trades the two task-6 metrics against each other and does **not** have a
best value (BrainLat, 15 reseeds): α=1.0 → 0.788 AUROC / 0.291 F1; α=0.0 → 0.758 /
0.371. Concatenating arms is what resolves it — see the shipped stack above, 0.776 /
0.393: about one standard error of AUROC given up for five of F1.

## Why pool 3³ and not the peak

Global (`1³`) pooling won BrainLat outright — `p1 whiten256 α0.5` scored 0.792, the
best single number measured anywhere — and then **collapsed to 0.632 on OASIS2**, the
largest swing of any candidate. `p3 triple` scored 0.776 / 0.674. OASIS2 dementia is a
focal medial-temporal signal and a global mean pool averages it away, which is exactly
the kind of failure a hidden clinical cohort can inflict. Shipping the stable
candidate, not the peak one.

Three candidates tied at mean rank 4.00 across both proxies × both metrics. The
tie-break is an axis **neither proxy can measure**: both are single-sequence, so a
feature that mostly reports "this is a FLAIR" costs nothing there and everything on a
test set whose sequence mix is not controlled. On the 14 BrainLat subjects with both
T1w and FLAIR, does a subject's FLAIR retrieve its own T1 (chance 1/14)?

| | retrieval |
| --- | --- |
| raw pooled | 5/14 |
| **p3 triple (shipped)** | **13/14** |
| p3 whiten512 α1.0 | 13/14 |
| p1 t19 mid | 12/14 |
| p1 whiten256 α0.5 (the BrainLat peak) | 10/14 |

Raw features are largely a sequence detector; conditioning turns them into something
that carries identity across a sequence change. `alpha ≥ 0.5` is the operative factor
(α=0, drop 0 scores 3/14). The pool1 candidates lose here too, which is what settled
the tie.

## Things that did NOT pay off (don't re-derive)

* **Feature construction is nearly inert.** Across 48 configs, marginals: tap
  11/15/19/23 → 0.747/0.754/0.741/0.728; pool 1³/2³/3³ → 0.746/0.737/0.744; ±CLS and
  ±flip-TTA both within noise. Conditioning moves the metric 5× further than any of
  these.
* **Multi-tap concatenation.** At α=1.0 it stabilizes AUROC slightly (best single tap
  0.779 → 4-tap 0.784, se 0.008). At α=0.5 tap 19 alone (0.774/0.455) beats every
  concat. Not worth the width.
* **`std` conditioning as a block.** Best F1 of anything measured (0.455 alone) but
  worst AUROC (0.734) and last on the combined ranking; adding it as a fourth block
  (`p1 sharp+mid+std`, 1848-d) did not survive the OASIS2 check.

## Stride 8 vs 16

Stride 8 wins on 6/10 candidates for AUROC (mean +0.007) and 8/10 for F1
(mean **+0.039**), for 3.5 s/case against 1.15 s. Consistent with task 3, where token
resolution was the single biggest lever and did not saturate — **stride 4 is the
obvious thing to test for the Aug 30 TEST submission** (task 3 measured 2.2→4.3 GiB
peak VRAM going 8→4, so it fits; it costs ~10 s/forward, still inside 120 s).

## Method notes

* Cell-level differences at 5 reseeds are **not** trustworthy: the probe's LR is
  chosen on ~36 validation samples and the choice flips between seeds, so neighbouring
  configs differ by 0.03–0.06 AUROC for no reason. Read marginals at 5 seeds; run the
  shortlist at 15 and quote standard errors (`finalists.py`).
* The vendored `compute_ovr_auroc` **cannot score a 2-class task** — sklearn rejects a
  binary target with a 2-column score matrix under `multi_class="ovr"`. That is itself
  supporting evidence for the C=3 reading of the leaderboard. `probe.ovr_auroc` shims
  it for the binary proxy only.
* OASIS2's 3-class form is noise (0.52–0.56): `converted` is a **longitudinal** label,
  so those subjects were nondemented at the scan being read, and its 37 members drag
  the per-class split to 15/4/18. Use `oasis2bin`.
* `bundle.py` stores `spec_json` as **uint8**, not a numpy string: `np.asarray(str)`
  is stored as UTF-32, and `package.py` must read it back without numpy on the build
  host. The first version brace-hunted and matched the `.npy` header's own dict.
* `package.py` rewrites `FALLBACK_DIM` in the **staged** `spec.py` to the bundle's
  output width. A failed case must still emit a vector of the right length —
  `lp_fomo.py` raises on inconsistent feature dimensions, so one wrong-length case
  costs the whole submission rather than one subject.

## Verified before handover

Staged tree run from a foreign cwd (`/tmp`), which is how the harness invokes it:
1024-d float32, unit norm, **bit-identical across three runs**, 6–7 s/case.
Train/inference drift vs the offline pipeline: cosine 0.9999997 (float16 feature cache
vs float32 inference). Validator-style 32×32×16 noise cube → rc=0, finite 1024-d
output. Corrupt (non-NIfTI) input → rc=0, deterministic 1024-d zero vector.

---

# ATTEMPT #2 — diagnosis and plan (2026-08-21, after val #1 scored)

Val #1 (`id 9777064`) scored **T6 AUROC 0.672 (rank 2/30), F1 0.481 (rank 4/30),
T7 AUROC 0.934 (rank 15), T7 F1 0.932 (rank 20)**. Per-task rank is the mean of that
task's two metric ranks, so we are **rank 3 on task 6 and rank 17.5 on task 7**.
Task 6 is nearly maxed; task 7 is where the leaderboard points are.

## What the 56 scored submissions say about task 7

| | |
| --- | --- |
| Spearman(T6 AUROC, T7 AUROC) | **+0.13** |
| Spearman(T6 F1, T7 F1) | **-0.30** |
| constant-predictor cluster (14 subs at F1 0.167) mean T7 AUROC | 0.931 |
| all-submission mean T7 AUROC | 0.922 |

Two conclusions, and the first **corrects section 2(b) above**:

* **T7 is not an "be uninformative" trap.** The F1 = 0.167 teams score 0.931 on T7,
  which is the field average, not the ceiling. The earlier reasoning (a constant
  predictor has zero disparity) fails because those teams are not constant in
  *score* -- only in argmax -- so their per-group AUROC still moves.
* **T7 is noise.** Disparity is `max - min` of per-group OvR AUROC over ~300 test
  cases split into 2-5 groups, i.e. ~60-150 per group, where se(AUROC) ~ 0.05. The
  expected max-min of four such draws is ~0.10; our measured disparity is 0.066. We
  are already *below* the noise floor of the estimator. **Do not spend an attempt
  optimising T7 directly** -- there is nothing there to optimise.
* The one usable signal: **AUROC is the only metric that helps both tasks.** F1 is
  close to zero-sum across them (rho -0.30). The 3-arm stack was chosen by trading
  AUROC for F1; on the leaderboard's own correlations that trade is roughly neutral
  at best. Push AUROC.

## Defect 1 — the conditioner was tuned at 61 % of the real training size

`finalists.cohort` scales the official 80/20/100 down to the smallest class, which on
BrainLat gives 49/12/61 per class: **147 training samples where the real probe trains
on 240**. How much regularization (dim, `alpha`, `drop_first`) is optimal depends on
n_train, so the whole shortlist was ranked in the wrong regime.

Re-run at the official `--n-train 80 --n-val 20` (15 seeds), the picture does move:

| candidate | BrainLat A / F1 | OASIS2bin A / F1 | mean rank (4 cells) |
| --- | --- | --- | --- |
| **p3 triple (shipped)** | 0.790 / 0.499 | 0.708 / 0.396 | **3.00** |
| p1 whiten256 a0.5 d4 | **0.808 / 0.532** | 0.650 / 0.392 | 3.50 |
| p3 whiten512 a1.0 | 0.796 / 0.446 | 0.707 / 0.415 | 3.75 |

The `alpha=1.0` F1 penalty **halves** at the real training size (BrainLat 0.291 ->
0.446), which was the entire justification for stacking three arms. The shipped
candidate still wins on the two proxies combined, so this did not cost us the
decision -- but the recorded *reason* for it was measured in the wrong regime, and
**every future selection must pass `--n-train 80 --n-val 20`**.

## Defect 2 — the whitening basis is 85 % T1w and the eval modality is undisclosed

The shipped basis was fitted on 908 FOMO300K volumes: **776 T1w, 80 T2w, 9 FLAIR**.
`fitset.py` refits the same conditioner on differently-composed subsets of those same
908 volumes and re-probes BrainLat (T1w) at n_train=80. The controlled pair is
`t1w_80` vs `nonT1w_all` -- identical fit-set size (132), different sequence mix:

| candidate | fit set | n | AUROC | F1 |
| --- | --- | --- | --- | --- |
| p3 triple | t1w_80 | 132 | 0.780 | 0.487 |
| p3 triple | **nonT1w_all** | 132 | **0.733** | **0.442** |
| p1 whiten256 a0.5 d4 | t1w_80 | 132 | 0.806 | 0.524 |
| p1 whiten256 a0.5 d4 | **nonT1w_all** | 132 | **0.770** | **0.493** |

**An off-sequence basis costs 0.036-0.047 AUROC** -- about five standard errors, and
larger than our entire gap to first place. By symmetry, our T1w-fitted basis is
expected to give up a comparable amount on any cohort that is not T1w. The val set is
one undisclosed public dataset (probably T1w); the **TEST set is 5,000 Danish clinical
routine cases**, where a single sequence is not a reasonable assumption.

FOMO300K holds 33,781 T2w and 21,949 FLAIR volumes, so this is fixable outright:
`proxy.build_modality_whiten` builds a sequence-stratified fit set (`whiten_mod.csv`,
1033 volumes: 300 T1w / 271 FLAIR / 255 T1c / 207 T2w, spread across datasets).

Two new **cross-sequence proxies** make the effect measurable rather than assumed --
every proxy up to now was T1w, so none of them could see this axis at all:

* `fcd_flair` — OpenNeuro ds004199, focal cortical dysplasia vs control, **170 FLAIR**
* `nigerian_t2` — PT002, dementia/control/parkinson, **110 T2w/FLAIR**

## Stride 4 — measured, affordable

35.5 s/case for both TTA planes at `(192, 224, 192)` = 129,024 tokens, **6.27 GiB**
peak (stride 8: 1.1 s, 2.57 GiB). Comfortably inside the 120 s/case container budget.
Extrapolating task 3's s16 -> s8 -> s4 curve (MAE 9.73 -> 7.44 -> 6.59), the s8 -> s4
step is worth ~40 % of the s16 -> s8 step, i.e. **~+0.003 AUROC / +0.015 F1**. Modest,
but it is the only feature-side lever that has ever moved this task.

## The untested lever with the best track record: morphometry

PLAN section 3D proposed a learning-free morphometry block and it was **never
measured**. On task 3 hand-built volumetrics beat every frozen deep feature under
cohort transfer (MAE 9.82 vs 11.67), and on task 5 threshold morphometry beat both the
frozen and the fine-tuned backbone. A weak linear probe (240 samples, ~80 SGD steps)
is exactly the consumer that benefits most from a handful of high-information scalars.
Caveat: intensity-threshold tissue features are sequence-dependent, so only the
mask-geometry subset (volume, ventricle fraction, asymmetry, surface-to-volume) is
safe under an undisclosed modality.

## Plan

**Phase 0 — running, costs no attempt** (started 21:30, ETA ~07:00)
* GPU0: `whiten_mod` (1033), `fcd_flair` (170), `nigerian_t2` (110) at stride 8.
* Both GPUs: stride-4 supersets for `whiten` (908), `brainlat` (507), `oasis2bin` (373).

**Phase 1 — three A/Bs, all at `--n-train 80 --n-val 20`, 15 seeds**
1. **Modality basis**: `whiten` vs `whiten_mod` on 4 proxies (BrainLat, OASIS2bin =
   T1w; fcd_flair, nigerian_t2 = non-T1w). Reads out both the cost on T1w and the
   gain off it.
2. **Stride**: 8 vs 4 on BrainLat + OASIS2bin, conditioner held fixed.
3. **Morphometry**: mask-geometry block appended as a fourth arm, A/B against the
   same stack without it.

**Phase 2 — decision rules, fixed in advance**
* Ship stride 4 iff it wins AUROC on **both** T1w proxies by >1 se.
* Ship `whiten_mod` iff it costs **<1 se** on the T1w proxies; if it costs more, keep
  the T1w basis for the VAL attempt and ship `whiten_mod` for the **TEST** submission
  regardless -- the test cohort is clinical routine and the val cohort is not.
* Ship morphometry iff it wins AUROC on both T1w proxies **and** does not lose on the
  cross-sequence proxies.
* Break ties on **AUROC**, not F1 (rho -0.30 makes F1 near zero-sum across the two
  tasks).

**Expected outcome, stated honestly.** No single lever here plausibly closes the 0.018
AUROC gap to first; morphometry is the only one with a track record of doing so.
The realistic aim for attempt #2 is to hold rank 2 on T6 AUROC, move F1 from rank 4,
and -- the larger prize -- arrive at the Aug 30 TEST submission with a basis that is
not fitted to one sequence. Attempt #3 stays in reserve for whatever Phase 1 leaves
genuinely uncertain.

---

# SCREEN RESULTS (night of 2026-08-21) — what to put in the two Methods slots

The round closes **2026-08-22 07:59 UTC** with **2 Methods attempts left** (TOTAL
limit 3, one spent). Everything below was settled locally so that neither slot has
to be spent on it.

## Morphometry is the lever — confirmed on two cohorts, and de-confounded

At the official `n_train=80`, 15 reseeds, morphometry appended as a fourth
unit-normed arm:

| | BrainLat A / F1 | OASIS2bin A / F1 |
| --- | --- | --- |
| deep stack (the scored submission) | 0.790 / 0.499 | 0.708 / 0.396 |
| deep + morph40 | 0.800 / 0.504 | 0.717 / 0.389 |
| **deep + morph34 (acquisition dropped)** | **0.810 / 0.527** | **0.721 / 0.407** |
| morph34 alone | 0.789 / 0.517 | 0.611 / 0.432 |
| mask geometry alone (17) | 0.626 / 0.278 | 0.524 / 0.455 |
| **acquisition alone (6)** | **0.713 / 0.462** | **0.488 / 0.348** |

Two things to keep:

* **The acquisition descriptors were a shortcut and dropping them made everything
  better** -- AUROC, F1 *and* fairness all improved. Six features carrying no anatomy
  (slice spacing, gradient sharpness, FOV fill) score 0.713 on BrainLat by themselves,
  the same failure mode that scored 0.954 on raw task-5 data. If task 7's undisclosed
  categorical variable is the scanner, shipping them would have fed disparity directly.
* **OASIS2 proves the rest is anatomy.** Acquisition alone scores 0.488 there -- exactly
  chance, as expected for a single-site cohort -- while morph34 still adds +0.013. The
  gain cannot be a site artifact.

## Width and alpha: settled, no slot needed

Reference is the triple stack, all arms carrying morphometry:

| candidate | dim | BrainLat A / F1 | OASIS2bin A / F1 |
| --- | --- | --- | --- |
| **triple (reference)** | 1058 | **0.810 / 0.527** | **0.721 / 0.407** |
| wide | 1965 | 0.797 / 0.506 | 0.655 / 0.411 |
| sharp512 only | 546 | 0.813 / 0.532 | 0.693 / 0.420 |
| mid256 only | 290 | 0.799 / 0.490 | 0.681 / 0.399 |

Wider is worse on both. `sharp512` ties on BrainLat and gives up 0.028 on OASIS2 --
the same peak-versus-stable trap that the pool-1 candidate set earlier. Keep triple.

## The sequence-stratified basis does NOT pay -- hypothesis refuted

This was the "Defect 2" fix, and it does not survive contact with a non-T1w cohort.
Same conditioner, two fit sets, four cohorts:

| proxy | sequence | `whiten` (908, 85 % T1w) | `whiten_mod` (1027, stratified) | delta |
| --- | --- | --- | --- | --- |
| brainlat | T1w | 0.790 | 0.788 | -0.002 |
| oasis2bin | T1w | **0.708** | 0.649 | **-0.059** |
| fcd_flair | FLAIR | **0.839** | 0.822 | -0.017 |
| nigerian_t2 | T2w | 0.572 | **0.656** | **+0.084** |

A wash on average (+0.006 summed) with enormous cohort-to-cohort variance, and it
loses on the FLAIR cohort -- the exact case it was built for. **This corrects the
symmetric reading of `fitset.py` recorded above**: a basis fitted on 132 non-T1w
volumes losing 0.047 on a T1w cohort was about fit-set homogeneity and estimation
quality, not about matching the sequence. With one test attempt, insurance that can
cost 0.059 is not insurance. **Keep the existing basis.**

## The two slots

* **Slot 1 (tonight, `task67_morph.sif`)** -- triple + morph34, stride 8, 1058-d.
  The single largest measured improvement, replicated, de-confounded. Submitted as
  early as possible so its score returns (~6.4 h) BEFORE slot 2 has to be committed.
* **Slot 2 (~06:30)** -- the exact configuration intended for the single TEST attempt,
  chosen with slot 1's real score in hand. Currently that is slot 1 plus stride 4 if
  the stride A/B (features land ~04:20) supports it.

Deliberately NOT spending a slot on: width, alpha, or the whitening basis -- all
three are settled above; and on task 7, which is noise-dominated (see the correlation
analysis in "ATTEMPT #2").

## Five more axes tested overnight — all rejected, none cost an attempt

With one Methods attempt left, the point of these was to find anything that could
justify it. Nothing did, which is itself the useful result: it means the last slot
should go to the only live candidate (stride 4) or not be spent at all.

| axis | result (BrainLat / OASIS2bin, n_train=80, 15 seeds) | verdict |
| --- | --- | --- |
| width 1965 | 0.797 / 0.655 vs 0.810 / 0.721 | reject |
| `sharp512` only | 0.813 / 0.693 | reject (peak-vs-stable again) |
| sequence-stratified basis | wash on average, loses on FLAIR | reject |
| **block weight** | see below | keep 0.25 |
| **morphometry v2 (57 features)** | 0.799 vs 0.810 | reject |
| **multi-scale (stride 8 + 16)** | 0.805 vs 0.810 | reject |

**Block weighting was worth checking and is already right.** `compose` gives the 34
morphometry scalars 25 % of the squared norm against 1024 deep dimensions, purely as
a consequence of the equal-blocks stacking convention -- never a measured choice, and
it matters because the probe sweeps a FIXED learning-rate grid. Sweeping the share:

| morph share | BrainLat AUROC | OASIS2bin AUROC |
| --- | --- | --- |
| 0.00 (deep only) | 0.790 | 0.708 |
| 0.10 | 0.796 | 0.710 |
| **0.25 (current)** | **0.810** | **0.721** |
| 0.40 | 0.800 | 0.694 |
| 0.65 | 0.792 | 0.675 |
| 1.00 (morph only) | 0.773 | 0.611 |

Flat from 0.10-0.50 on BrainLat, a clear peak at 0.25 on OASIS2, and both fall away
above 0.5. The default was the right value.

**Morphometry v2 does not help.** Adding 23 features -- distance-to-surface depth
statistics, a cortical rim-vs-core contrast, eight octant mass fractions, hemispheric
intensity asymmetry, brain-to-head shell -- moved BrainLat from 0.810 to **0.799**.
The 34-feature block is not under-parameterised; it is at the point where more
hand-built columns cost more in probe variance than they add in signal. `morph.py`
keeps all 63 (the first 40 indices unchanged, so `ACQ_IDX` still slices either cache)
but only the 34-feature subset ships.

**Multi-scale does not help.** Concatenating a stride-16 conditioned stack alongside
the stride-8 one, morphometry pinned at 0.25 so the comparison isolates resolution:
0.805 against 0.810 for stride 8 alone, at twice the width. Consistent with the
earlier multi-tap result -- this readout does not want more views of itself, it wants
a different KIND of information, which is what the morphometry block supplies.

## Stride 4: measured, and it is a WASH once morphometry is in

The lever that was expected to justify the last attempt does not.

| | BrainLat AUROC / F1 | inference |
| --- | --- | --- |
| deep only, stride 8 | 0.790 / 0.499 | 6-7 s/case |
| deep only, stride 4 | 0.793 / 0.512 | 64 s/case |
| **deep + morph34, stride 8** | **0.810 / 0.527** | 6-7 s/case |
| deep + morph34, stride 4 | 0.809 / 0.528 | 64 s/case |

Stride 4 does improve the deep block on its own (+0.003 AUROC, +0.013 F1) -- but the
improvement **disappears once the morphometry arm is present**. The extra token
resolution and the hand-built geometry were supplying the same information, and the
34 scalars supply more of it for 1/10th of the dimensions.

This makes stride 4 an easy reject, and not only on the metric: 64 s/case against a
120 s budget, over a 5,000-case test set, is ~89 GPU-hours instead of ~10, for
nothing. Stride 8 stays.

It also closes the loop on the earlier multi-tap and multi-scale results. Four
separate attempts to give this readout more of ITSELF -- more taps, more scales,
more tokens, more dimensions -- have now all returned nothing, while the one attempt
to give it a different KIND of information returned +0.020. That is the finding.

## Task 7 is noise-dominated: the F1 "regression" is 0.4 sd (2026-08-26)

The val round scored both containers and the result inverted the prediction: morph34
moved **T6 by nothing (-0.002 AUROC, -0.010 F1) and T7_AUROC by +0.041**, while
T7_F1 fell 0.932 -> 0.919. Before treating that fall as a defect, `fairnoise.py`
measures what the metric reports when there is **nothing to report**.

**The null.** 3 balanced classes x 100 test each (the official split), latent scores
calibrated to our own v1 AUROC/F1, and fairness variables drawn INDEPENDENTLY of the
label and of the scores -- so the true disparity is exactly zero by construction.
`compute_max_disparity` is `max - min` over groups, an extreme-value statistic, so it
reads well above zero anyway:

| statistic | null mean | null sd |
|---|---|---|
| T7_AUROC | 0.930 | 0.026 |
| T7_F1 | 0.916 | 0.031 |

**The null reproduces the leaderboard.** Informative teams (n=28) average T7_AUROC
0.912 (sd 0.033) and T7_F1 **0.918 (sd 0.037)** -- the F1 mean matches the null to
0.002. Removing the null spread in quadrature leaves an **excess sd of only 0.021**
on both: roughly two thirds of the between-team variance in task 7 is the metric
sampling itself.

**Paired deltas.** v1 and v2 are the same backbone differing by one 34-dim block, so
their errors are correlated; sharing a fraction `rho` of the latent noise models that.
Across rho 0.7-0.99 (66-93% argmax agreement) and 2-6 age bins:

| observed | null sd | in sd |
|---|---|---|
| T7_AUROC **+0.041** | 0.011-0.027 | **2.3 - 5.9 sd** |
| T7_F1 -0.013 | 0.020-0.039 | 0.3 - 0.6 sd |
| T6_AUROC -0.002 | 0.008 | 0.24 sd |
| T6_F1 -0.010 | 0.019 | 0.54 sd |

**So the only distinguishable difference between our two containers is the T7_AUROC
gain.** The T7_F1 loss, and both T6 losses, are inside the noise. T7_F1 is the noisiest
of the four by 2-3x because it is argmax-based: a small logit shift flips predictions
in bulk, where AUROC only re-ranks.

**There is no T7_F1 defect to fix**, and the one lever that would genuinely raise it is
becoming less informative -- a constant predictor has D=0 by construction, which is why
the 6 degenerate teams average T7_F1 0.934 against 0.918 for the 28 informative ones,
and why rho(T6_F1, T7_F1) = -0.25 across the field. Not a trade worth taking.

**Where the real headroom is:** the gap to the T6 leader is 0.018 AUROC (**2.1 sd**) and
0.035 F1 (1.9 sd). That is the only gap in tasks 6+7 that is larger than the noise.

### Proxy defects found on the way
1. `morphab.py` printed `fairA` and **never printed `fair_ovr_f1`** -- the metric that
   regressed was the one metric never displayed. `fairab.py` prints all four plus the
   per-variable disparities.
2. `stratified_split` gives every class ALL of its leftovers as training data, so on
   BrainLat the probe trains on 80 FTD against 185 AD while the organizers' cohort is
   balanced (80+20+100 = 200/class). That imbalance biases the argmax boundary and
   manufactures per-group F1 spread. `fairab.py --balance` subsamples first; it lifts
   BrainLat F1 0.473 -> 0.585 and cuts sex disparity 0.114 -> 0.087.
3. Even balanced, the proxy CANNOT resolve task-7 F1: BrainLat leaves 22 test cases per
   class, so 4 age bins hold ~5 subjects each and the age disparity reads **0.44**
   against 0.068 on the real val. Local fairF is not a usable signal.

### Mechanism, for the record
The morph block encodes both likely fairness variables strongly: size features track
sex (r up to **0.54** for `brain_ml` on OASIS2, 0.33 on BrainLat), intensity features
track age (r up to **0.55** for `dark_frac`). That is the coherent story for why it
raised AUROC fairness while (nominally) lowering F1 fairness -- better within-group
ranking, plus a group-dependent mean offset that a single shared argmax threshold
cannot follow. The effect size on F1 is simply too small to separate from noise.

## What the BIAS document says about tasks 6+7 (read 2026-08-26)

Mined from the cached challenge design doc. Several of these change the picture:

* **Val and test are DIFFERENT DATASETS.** "The validation dataset is sourced from an
  undisclosed public dataset. The test dataset is a large private dataset with labels
  derived from ICD-10 codes and verified by clinical experts." **Validation cases: 500.
  Test cases: 5000.** So val results transfer to test only as far as the two cohorts
  resemble each other -- ours is a 500-case public set, theirs 5000 private Danish
  hospital cases.
* **Classes are IMBALANCED, and multi-label.** "The balance between cases and controls
  is chosen according to the real-world distribution... All labels have more than 100
  cases in the test set. **A case can have multiple values.**" This complicates the
  earlier "3 balanced classes" reading -- that deduction came from the F1=0.167 cluster
  and still fits the *evaluated* split, because the probe subsamples per class.
* **Targets are neurological and psychiatric diagnoses plus a control group**, scanned
  in routine clinical practice, multiple scanners (GE/Siemens/Philips), "the exact
  sequence types remain undisclosed".
* **Fairness variables are demographics "such as sex"**, exact set undisclosed. The
  null in `fairnoise.py` (sex + a binned continuous) is therefore the right shape.
* No finetuning allowed. The doc says **15** learning rates; our port uses 13.

**Consequence for n_train.** `_stratified_split` gives each class `len - n_test - n_val`
training samples. With 500 val cases over ~3 classes that is roughly **47 per class**,
not the 80 we tuned at; and the 5000-case test set could train the head on several
hundred per class. Every conditioning choice was made at n_train=80, so the regime we
optimised for is probably not the regime either round actually runs in.

### n_train x width sweep (BrainLat, balanced, 20 seeds) -- does width want more data?

deep-stack AUROC:

| n_train | triple (1024) | wide (1931) |
|---|---|---|
| 30 | 0.762 | 0.750 |
| 50 | 0.793 | 0.768 |
| 80 | 0.801 | 0.788 |

**Triple wins at every n_train and the gap does not trend toward closing** (+0.012,
+0.025, +0.013). Same with morphometry appended (0.774/0.791/0.809 vs 0.762/0.778/
0.800). So there is no evidence that a bigger test-round training set would favour the
wider stack -- which de-risks shipping the configuration we already measured.

### T7_F1 falls as the head fits BETTER -- structural, nothing to do with morphometry

fairF for the deep stack: **0.812 (n_train=30) -> 0.764 (50) -> 0.725 (80)**, with the
age-bin disparity climbing 0.309 -> 0.399 -> 0.454. The better the probe fits, the more
its errors concentrate in particular groups. This is the same force that gives constant
predictors D=0, seen from the other side, and it is the strongest single piece of
evidence that T7_F1 penalises informativeness rather than measuring a fixable defect.

### The morphometry fairF effect is NOT consistently signed

Across eight measurements -- BrainLat triple at n_train 30/50/80 (-0.011, +0.022,
-0.006), BrainLat wide at 30/50/80 (+0.007, -0.014, -0.028), OASIS2bin balanced
(-0.009) and the real val (-0.013) -- the sign flips. An earlier reading of three
same-signed values did not survive the extra data. **Confirms the null analysis: the
T7_F1 movement is noise.**

### The morphometry T6 gain does NOT transfer, and we now know why

Proxies say +0.009 (BrainLat balanced) to +0.053 (OASIS2bin balanced); the val round
said **-0.002**. Both proxies are dementia/atrophy cohorts, where brain volume and
ventricular intensity are *directly* diagnostic -- exactly what the 34 morphometry
features measure. The val task is neurological/psychiatric diagnosis from routine
clinical MRI, where they evidently are not. **Proxy T6 deltas from morphometry-like
blocks should be treated as an upper bound, not a prediction.**

## Is there Danish data anywhere we could test against? (2026-08-26)

**No, and the reason is structural.** The BIAS document shows the same design in every
task: the fine-tuning data we receive is foreign and the Danish cohort is the val/test
half we never see.

| task | finetuning data (we have) | val/test data (we never see) |
|---|---|---|
| 1 infarct | Bodyscan Diagnostics, Indore, **India** | Rigshospitalet, Bispebjerg, Nordsjaellands, Bornholms, Amager & Hvidovre, Herlev & Gentofte, Region Sjaelland |
| 3 brain age | **Boston** | multiple hospitals in Denmark, 2019 |
| 5 polymicrogyria | Children's Hospital of Eastern **Ontario** | Eastern Region of Denmark (BrainDrugs WP5) |
| 6+7 | n/a (no finetuning allowed) | **5000 private Danish cases, ICD-10 labels** |

**And it would not help even if we had it:** patient context for tasks 1-5 is
"Finetune, Validation, and Testing: **None**" -- only the PRETRAIN corpus carries
"age, gender, MRI metadata, and patients' group". So no task-1..5 data can support a
fairness proxy at all, Danish or otherwise. **FOMO300K is the only labelled source with
demographics**, which is why every proxy already lives there.

### The real mismatch is not geography, it is DIAGNOSIS TYPE

Task 6 targets "neurological and psychiatric diagnoses, and a control group". Both our
proxies are dementia/atrophy cohorts. Searching `participants.tsv` (81,195 rows) for
datasets with **>=2 diagnosis groups AND age+sex inside ONE dataset** (so class is not
confounded with site) turns up the cohorts we should have been using:

| proxy | dataset | groups (with age+sex) | why |
|---|---|---|---|
| `cnp` | ds000030 | control 125, schz 50, bipolar 49, adhd 41 | UCLA Consortium for Neuropsychiatric Phenomics -- **4-class psychiatric, one site, complete demographics**, age 21-50 so age cannot dominate |
| `cnp3` | ds000030 | control/schz/bipolar | 3-class arm, matching the deduced C=3 |
| `psych_ill` | ds005237 | psychiatric illness 146, control 91 | most subjects per class |
| `mdd` | ds005917 | MDD 135, HC 86 | single-diagnosis case/control |
| `neuro_mix` | ds005366 | neurological 66, control 92 | the *neurological* half of the target description |

Built: 1103 subjects across the five. Contamination check: exactly **one** subject from
each of these datasets appears in `whiten.csv` (5 of 908) -- excluded at fit time rather
than rebuilding the basis.

**The experiment this enables.** Morphometry predicted +0.009 (BrainLat) to +0.053
(OASIS2bin) on task 6 and delivered **-0.002**. The hypothesis is that this is a
task-content mismatch: brain volume and ventricular intensity are directly diagnostic
for dementia and useless for psychiatric diagnosis. If the psychiatric proxies show
morph ~= 0 while the dementia proxies show a large gain, the hypothesis is confirmed and
we finally have a proxy that PREDICTS the hidden task rather than flattering it -- which
is the prerequisite for attacking T6, the only supra-noise headroom left (2.1 sd).

Morphometry extracted on CPU (cnp complete, 265/265). Deep features are queued behind
task 2's stride-4 run: `extract_psych.sh` polls cuda:1 and starts when it drops below
8 GB. Both launched with `setsid` so they survive session teardown.

## Psychiatric proxies confirm the task-content hypothesis (2026-08-26)

Morphometry's effect on the task-6 metric, paired delta over 30 seeds, balanced:

| proxy | kind | n_train | dAUROC (morph34 - deep) |
|---|---|---|---|
| OASIS2bin | dementia | 80 | **+0.053 +- 0.020** |
| BrainLat | dementia | 80 | **+0.009 +- 0.004** |
| psych_ill (ds005237) | psychiatric | 50 | +0.011 +- 0.018 |
| cnp (ds000030) | psychiatric, 4-class | 20 | **-0.014 +- 0.013** |
| neuro_mix (ds005366) | neurological | 36 | -0.014 +- 0.010 |
| mdd (ds005917) | psychiatric | 46 | **-0.057 +- 0.022** |
| **REAL val** | **clinical dx** | ~47 | **-0.002** |

**Morphometry pays only where the pathology is atrophy.** On psychiatric and mixed
neurological cohorts it is neutral to harmful, and the real val (-0.002) sits inside
that range, nowhere near the dementia range. The +0.020 we predicted before submitting
came entirely from choosing dementia cohorts as proxies.

### `cnp` is the best proxy we have had for task 6

ds000030 (UCLA CNP) matches the hidden task on every axis we can check:

* **4 psychiatric classes plus a control group** -- the doc's "neurological and
  psychiatric diagnoses, and a control group";
* **deep-stack AUROC 0.658** against the real val's **0.672** -- nearly identical
  difficulty, where BrainLat reads 0.80 and flatters everything;
* **morph delta -0.014** against the real **-0.002** -- it reproduces the one
  ground-truth comparison we have, which no previous proxy did;
* one site (class cannot be site), complete age and sex, age 21-50 so age cannot
  dominate the fairness split.

**Use `cnp` as the primary instrument for any future T6 work**, with `psych_ill` and
`mdd` as binary replications. Keep BrainLat/OASIS2bin only as atrophy-sensitivity
controls -- they answer a different question than the one being asked.

### Caveats
* `neuro_mix` reads deep AUROC **0.920** over an age range of 6-89 with an age-bin
  disparity of 0.518: it is very likely separating age, not neurology. Do not rank on it.
* `psych_ill` deep AUROC is **0.523** -- chance. The frozen features cannot separate
  psychiatric illness from control there at all, which is consistent with the whole
  field topping out at 0.690 on the real task.
* `cnp3` failed to run (empty feature stack via `--feat`); redundant with `cnp`, not chased.

### Recurring bug, now fixed at source
`morph.py` grew 40 -> 63 features and both cache generations coexist: the fit set and
older proxies are 40 wide, everything extracted today is 63. Deriving the keep-indices
from `KEEP_IDX` (sized for DIM=63) has produced the same `IndexError: index 40 is out
of bounds` in **blockw.py, bundle.py, morphab.py and now fairab.py**. Added
`morph.keep_indices(*widths)`, which takes the narrowest cache in play; route every
call site through it.

Also: `BINS` had no entry for the new cohorts, so `_bin` returned None for every
subject, the age variable was silently dropped from `compute_fairness_score`, and the
fairness columns collapsed to sex alone -- visible only as `dF1age = nan`. Entries added.

## T6 headroom: the readout is SATURATED (2026-08-26)

Every knob in the shipped spec was originally chosen by ranking on dementia proxies.
Re-tuned on `cnp`, the validated psychiatric proxy (40 seeds unless noted):

| axis | span on cnp | se | verdict |
|---|---|---|---|
| tap (block 11/15/19/23) | 0.591 / 0.588 / **0.593** / 0.573 | 0.013 | flat |
| pool (1/2/3) x CLS (0/1) | 0.580 - 0.603 | 0.010 | flat |
| conditioning, 36 cells (dim x alpha x drop_first) | 0.536 - 0.619 (shipped-equivalent 0.603) | 0.010 | flat |
| norm volume vs brain | see below | - | **not established** |
| 3-arm stack vs single arm | **0.658 vs ~0.60** | - | the one choice that survives |

The tap is historically the single biggest lever in linear probing and it is noise here.
**The frozen features are the bottleneck, not the readout.** Same conclusion as task 2 --
except there the fix was unfreezing the encoder, and task 6 forbids finetuning outright.

### norm="brain" -- a 2.2 se result on one cohort that did not replicate

Paired, shared seeds, AUROC, brain minus volume:

| proxy | deep alone | deep+morph34 | probe vs chance |
|---|---|---|---|
| cnp | -0.031 (1.7 se) | **+0.029 (2.2 se)** | 11.8 se |
| mdd | -0.016 (0.9 se) | +0.008 (0.4 se) | 7.3 se |
| psych_ill | +0.015 (0.9 se) | **-0.024 (1.6 se)** | 3.0 se |

Inverse-variance pooled: **+0.007 +- 0.009 (0.8 se)** over all three; +0.022 +- 0.011
(2.1 se) if psych_ill is dropped. But psych_ill is 3.0 se above chance, so there is no
principled ground to exclude it -- and choosing the subset after seeing the signs would
be exactly the forking path that manufactures findings. **Rejected**: the sign flips
across cohorts and even the most favourable defensible subset is 2.1 se, well short of
what should move a shipped configuration we can no longer validate against the real val.

This closes the last axis PLAN section 3A ever flagged. Every readout axis is now
measured on an instrument that reproduces the real val, and all of them are flat.

### Multi-sequence fusion is NOT available
`fomo-lp/pipeline/embed_all.py` iterates the subjects CSV with one `ptid` and one
`nifti_path` per row and writes one `.npy` per ptid. However many sequences a session
holds, the harness hands the container exactly ONE scan. No fusion is possible.

### Where the remaining headroom actually is
The doc: "a **Method track, restricting participants to challenge-provided data only**,
and an **Open track, permitting the use of external or private data**." Our Methods
backbone is the single `work_dir/fomo300k/teacher_213799.pth` (ViT-L, patch 16). We also
hold `alldata_ssl_v2` (**ViT-B, patch 8**, 300k iters, much larger corpus) -- Open track
only, and a different tradeoff rather than a strict upgrade. With the readout saturated
it is the only untested lever with real room in it, and `cnp` can now price it.
