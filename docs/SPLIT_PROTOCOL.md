# Splitting protocol for WSI → TMB training, validation and test

Status: v1, 2026-12-06. Applies to the five cohorts in `processed/` (2,076 slides, 1,737 patients,
1,664 labelled). Generated splits are in `processed/splits/` and reproducible with
`scripts/make_splits.py --seed 20261206`.

## 1. What this protocol has to prevent

TMB models fail in two different ways, and this protocol addresses both:

1. **Optimistic numbers from leakage.** The same patient appearing in train and test, or a
   preprocessing step fitted on the whole dataset, produces scores that do not survive a new cohort.
   The 2026 review of TMB-from-WSI (Ma et al., Appl Sci 16(3):1340) reports a typical external drop
   from 0.88 to 0.58 AUROC across 17 studies, and only 24% at low risk of bias.
2. **Silent cohort shortcut.** With five cohorts that differ in scanner, tissue sampling, annotation
   coverage and TMB estimator, a model can learn "which cohort is this" and use it as a proxy for the
   label. That inflates internal scores and collapses on a genuinely new site.

The protocol therefore fixes three things: the unit of splitting, the role of each cohort, and the
rules for anything fitted from data.

## 2. Evidence base

These are the sources the choices below rest on. Citations and annotations follow the project
literature index (`studies/LITERATURE_INDEX.md`), which records each paper's cohort, task and result.

| Decision | Evidence |
|---|---|
| Split by patient, never by slide | Standard practice in the MIL benchmarking line this project follows: CLAM, Lu et al., Nat Biomed Eng 5:555 (2021), doi:10.1038/s41551-020-00682-w. Also required by our own data: 164 patients hold 2 to 5 slides each, so a slide-level split would move roughly 10% of patients across splits. |
| Train on TCGA-UCEC, test on CPTAC-UCEC as the headline external result | Nahhas et al. 2024 (literature index, biomarker_discovery 12) report TMB AUROC 0.96 [0.93-0.98] on CPTAC-UCEC after training on a 7-cohort TCGA pan-cancer set that includes UCEC. The npj Precision Oncology 2026 EC study, doi:10.1038/s41698-026-01522-x, uses the same pair (TCGA-UCEC n=454 plus CPTAC-UCEC) and then adds real-world and PORTEC-3 cohorts. Two independent groups validating on this pair makes it the defensible primary split. |
| Report continuous TMB, with the 10 mut/Mb threshold as a secondary task | Ma et al. 2026: cut-off heterogeneity across studies is a primary reason published AUCs are not comparable. DeepHE (Liu et al., Front Oncol 12:906888) also handles the label by patient-level quantile thresholding rather than a single fixed cut. |
| Multi-organ cohorts may help rather than hurt | PAMA (Wang et al., arXiv:2407.07504) reports multi-organ pre-training on Endometrium-3k raising AUC 0.837 → 0.877 and ACC 38.67 → 50.12 over single-organ pre-training. Nahhas 2024 used 7 TCGA cohorts. This justifies a pooled track as a secondary experiment, not as the primary one. |
| Benchmark against external cohorts, not just internal folds | Neidlinger et al., Nat Biomed Eng (2025), doi:10.1038/s41551-025-01516-3: 19 foundation models x 31 tasks x 13 external cohorts. External cohorts are the only setting in which their ranking is meaningful. |
| Five-fold patient-grouped CV for the development cohort | This project's own first experiment used exactly that on 474 TCGA-UCEC patients (172 TMB-high), reaching Spearman 0.29-0.38 and AUROC 0.69-0.74. The new protocol keeps the structure so results remain comparable to that baseline. |
| MSI-H morphology is a legitimate signal, so do not "correct it away" | Kather et al., Nat Med 25:1054 (2019): mismatch-repair deficiency is visible in H&E. In endometrial cancer MSI-H and TMB-high are coupled, so a model using lymphocyte-rich morphology is doing the intended job. The risk is mistaking MSI status for TMB; that is handled by the subtype stratification below, not by removing the feature. |

## 3. What the labels support

Measured from `dataset_index.parquet` (1,664 labelled patients, 73 with no public WES):

| cohort | labelled patients | TMB-high (≥10 mut/Mb) | share | usable for evaluation |
|---|---:|---:|---:|---|
| TCGA-UCEC | 534 | 191 | 35.8% | yes |
| CPTAC-UCEC | 238 | 84 | 35.3% | yes |
| TCGA-CESC | 298 | 31 | 10.4% | yes, marginal |
| TCGA-OV | 537 | 5 | 0.9% | no |
| TCGA-UCS | 57 | 2 | 3.5% | no |

Five positives cannot support a test split. A 15% test set of TCGA-OV gives one positive patient, and
TCGA-UCS gives zero. Any AUROC computed there would be noise presented as a result. Both cohorts are
therefore **train-only**: they may contribute tiles to a pooled training set, and they may be
described, but no per-cohort classification metric is reported for them. TCGA-CESC with 31 positives
gives 5 positives in a 15% test split, which is thin but reportable if the confidence interval is
shown.

## 4. The tracks

### Track A, primary: development on TCGA-UCEC, external test on CPTAC-UCEC

This is the protocol to report as the main result.

| split | patients | TMB-high | disposition |
|---|---:|---:|---|
| train | 376 | 135 | fit weights |
| val | 79 | 28 | early stopping, model selection |
| test | 79 | 28 | touched once, at the end |
| CPTAC-UCEC external | 238 | 84 | never used for any decision |

Rules:

- The 70/15/15 split is stratified by TMB class crossed with molecular subtype
  (POLE, MSI, CN_HIGH, CN_LOW, and a no-subtype bucket), so POLE cases with extreme TMB do not pile
  into one split.
- Model selection uses the validation split or the 5-fold CV below. The TCGA-UCEC test split exists
  to give one number under the same distribution as training; the CPTAC split is the number that
  counts.
- CPTAC-UCEC must not appear in any hyperparameter search, threshold choice, feature selection, or
  early stopping.

For the CV variant (comparable to the earlier 474-patient experiment): 5-fold, patient-grouped,
stratified the same way, folds recorded in `track_a_...csv` as `fold = 0..4`. Report mean ± sd
across folds, not the best fold.

### Track B, secondary: pooled multi-organ training

| cohort | train | val | test | note |
|---|---:|---:|---:|---|
| TCGA-UCEC | 376 (135) | 79 (28) | 79 (28) | |
| CPTAC-UCEC | 166 (58) | 36 (13) | 36 (13) | |
| TCGA-CESC | 208 (21) | 45 (5) | 45 (5) | |
| TCGA-OV | 537 (5) | 0 | 0 | train-only |
| TCGA-UCS | 57 (2) | 0 | 0 | train-only |

Numbers in brackets are TMB-high patients. Purpose: test whether extra gynaecological tissue improves
uterine performance, as PAMA suggests. Report per-cohort metrics next to the pooled metric. A pooled
number alone hides the site gap, which is exactly what the external-drop literature warns about.

### Track C, generalisation: leave one cohort out

| held-out cohort | train patients (TMB-high) | test patients (TMB-high) |
|---|---:|---:|
| TCGA-UCEC | 1,130 (122) | 534 (191) |
| CPTAC-UCEC | 1,426 (229) | 238 (84) |
| TCGA-CESC | 1,366 (282) | 298 (31) |

This answers a different question from Track A: how a model trained on four sites behaves on a fifth.
It is expected to be worse and should be reported as such. OV and UCS are absent because they cannot
be evaluated.

### Track D, maximum training samples with a clean external test

Train on everything except CPTAC, keep CPTAC untouched as the external cohort. A small validation
slice is carved out of the development pool so early stopping and threshold checks do not consume
test data or a cross-validation fold.

| role | patients | TMB-high | use |
|---|---:|---:|---|
| development (UCEC 482, CESC 268, OV 484, UCS 51) | 1,285 | 208 | 5-fold grouped CV for architecture and hyperparameters |
| validation (UCEC 52, CESC 30, OV 53, UCS 6) | 141 | 21 | early stopping, final model selection after refit |
| external test (CPTAC-UCEC) | 238 | 84 | touched once |

Validation is 10% rather than larger because every patient there is a patient missing from training,
and at this sample size that trade is real. The cost is that validation holds only 21 TMB-high
patients (18 of them UCEC), so a decision threshold tuned on it would be noisy. If a threshold is
required, derive it from the out-of-fold predictions of the five CV folds and report the validation
threshold separately as a check.

Workflow: select architecture and hyperparameters with the five folds, refit on all 1,285 development
patients while early stopping on the 141 validation patients, then evaluate once on the 238 CPTAC
patients.

### Which track to use

| track | development patients | TMB-high in development | external test | use it for |
|---|---:|---:|---|---|
| A | 534 (376 train, 79 val, 79 test) | 191 | CPTAC 238 | the number that is directly comparable to the published TCGA→CPTAC result |
| B | 749 train | 214 | none, internal test splits | the ablation: does adding organs help, measured per cohort |
| C | 1,130 to 1,426 | 122 to 229 | one cohort at a time | robustness check on cross-site transfer |
| D | 1,285 train + 141 val | 208 | CPTAC 238 | **the default when the goal is the most training data plus a defensible external score** |

Track D is the recommendation. It gives 3.4x the training patients of Track A's training split and
1.5x its positives, while CPTAC stays completely unseen. Track A remains worth reporting as the
like-for-like comparison against Nahhas 2024 and the earlier 474-patient experiment; the two numbers
answer different questions (how good is this cohort, versus how good is this pipeline).

One cost of Track D is label dilution. TCGA-OV and TCGA-UCS add 594 of the 1,426 development
patients but only 7 of the 229 positives, which drops the TMB-high base rate from 35.8% to 16.1%.
That is acceptable for the primary continuous task and adds the domain diversity PAMA argues for.
For the secondary TMB-high classification, either weight the classes or restrict training to
TCGA-UCEC plus TCGA-CESC (837 patients, 222 positives) and use OV and UCS only for unsupervised
pre-training.

A second, unavoidable cost: CPTAC has no pathology tumour masks, so its tiles are tissue-only while
90% of the UCEC tiles are tumour-filtered. The external score will therefore include a tissue-mixture
shift that has nothing to do with biology. Pre-specify one sensitivity analysis (a UCEC subset tiled
without annotation, compared on the same model) and report it next to the headline number.

## 5. Leakage controls

These are binding. Each one has a verification step, because a rule nobody checks is a preference.

**Grouping**

- One patient, one split. Enforced in `make_splits.py` by asserting every patient appears exactly once
  and that no patient id maps to two split labels.
- A patient's multiple slides (up to 5 in CPTAC) stay together. So do repeated diagnostic slides of
  the same tumour.
- No patient appears in two cohorts. Verified on the current index: zero patients shared across
  cohorts, so a cohort-level holdout cannot silently test a patient that was trained on.

**Fitting**

- Every data-dependent transformation is fitted on training data only: stain normalisation
  references, feature standardisation, PCA, tile subsampling statistics, class weights, and any feature-selection step (GA, PSO, LASSO).
- With 5-fold CV, the transformation is refitted inside each fold. Fitting once on all patients,
  then cross-validating, is the most common silent leak in this literature.
- Tile-level augmentation belongs to training folds only. No augmentation is applied before a
  validation or test forward pass.

**Selection**

- The test split is evaluated once. Repeated test evaluation with reported best-of-N is not
  acceptable and is the main mechanism behind the optimistic numbers the 2026 review catalogues.
- Early stopping, learning-rate choice, epoch count and threshold selection use validation data. The
  10 mut/Mb threshold is fixed by the clinical definition, not tuned.
- If a threshold is nevertheless tuned (for a balanced-accuracy variant), it is tuned on validation
  and reported as such.

**Features**

- `cohort`, `tmb_estimator`, `tmb_sample_id` and slide identifiers are metadata. They must not enter
  the model as inputs. They are allowed as stratifiers and as columns in the result tables.
- Tile counts per patient range from 3 to 36,435. Sample a fixed tile budget per patient per epoch
  (start with 1,000 to 4,000 and record the choice), otherwise patients with large slides dominate the
  gradient by magnitude alone.

**Batch effects, handled explicitly rather than wished away**

- Annotation coverage differs by cohort: 90% of UCEC patients have a tumour mask, 87% of CESC, 18% of
  OV, and 0% of CPTAC and UCS. Masked tiling keeps tumour and drops stroma; unmasked tiling keeps both.
  A model trained on UCEC and tested on CPTAC therefore sees a different tissue mixture. Pre-specify
  one sensitivity analysis on the annotated-only subset (UCEC, CESC, OV) and report it next to the
  headline number. Do not choose the subset after seeing the scores.
- The TMB column mixes three estimators (1,388 PanCanAtlas, 38 GDC recount, 238 CPTAC recount). Within
  Track A this is not an issue, since each split is single-estimator. In Track B and C, report metrics
  stratified by `tmb_estimator` and note the 38-patient GDC group as a known inconsistency.

## 6. Metrics and reporting

- Primary task: continuous TMB. Report Spearman ρ and MAE, with 95% bootstrap CIs over patients
  (1,000 resamples, resampling patients not slides).
- Secondary task: TMB-high at 10 mut/Mb. Report AUROC and AUPRC. With 28 positives in the UCEC test
  split, the AUROC CI is roughly ±0.10, so differences smaller than that are not interpretable.
- Always report: per-cohort metrics for Track B and C, the pooled metric, and the gap between the
  internal UCEC test and the external CPTAC test. That gap is a first-class result, not an
  embarrassment.
- Report the estimator mix and the exclusion count (73 patients with no WES) in every table caption.
- Fix and report the seed (20261206), the tile budget, and the feature extractor version alongside
  the metrics.

## 7. Files

| File | Contents |
|---|---|
| `splits/track_a_ucec_development_cptac_external.csv` | patient_id, cohort, tmb, tmb_high, tmb_estimator, subtype, n_slides, track, split, fold, role |
| `splits/track_b_pooled.csv` | same columns, split in {train, val, test, train_only} |
| `splits/track_c_leave_one_cohort_out.csv` | same columns, plus held_out |
| `splits/track_d_all_but_cptac_external_test.csv` | same columns; `role` is development or external_test, `fold` 0..4 for development |

Regenerate with:

```
python scripts/make_splits.py --index dataset_index.parquet --out splits/ --seed 20261206
```

Any change to these files is a protocol version bump. Splits are a contract: a model result is only
comparable to another result on the same split file, which is why the file and the seed are committed
rather than regenerated silently.

## 8. Limits of this protocol

- 73 patients have no public WES and stay unlabelled. They may be used for unsupervised pre-training,
  never for supervised fitting or evaluation.
- TCGA-CESC's 5 test positives support a coarse statement about transfer, not a precise AUROC.
- TCGA-OV and TCGA-UCS cannot be evaluated for TMB-high at all. Their value here is training signal
  and a qualitative check on whether the model keys on carcinoma epithelium only, which is the reason
  UCS was downloaded in the first place.
- The 30 Mb territory assumption behind the 38 GDC and 238 CPTAC recount labels is unchanged by this
  document. Splitting does not fix a label definition; if those rows are used in a headline result,
  calibrate the recount against published CPTAC TMB first.
