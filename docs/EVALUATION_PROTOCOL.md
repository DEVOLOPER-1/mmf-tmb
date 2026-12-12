# Evaluation protocol: one split, one metric set, many models

Status: v1, 2026-12-06. Applies to every model in `notebooks/benchmarking/` and to the proposed
approach. Split assignments: `processed/splits/track_d_all_but_cptac_external_test.csv`.
Implementation: `mmf_tmb/evaluation.py`. Split rules: `SPLIT_PROTOCOL.md`.

## 1. The rule

Every model sees the same patients in the same roles, and every score is computed by the same code.
What a model does internally is its own business: architecture, loss, optimizer, learning rate,
batch size, epochs and feature extractor stay faithful to the paper being replicated. What it cannot
choose is which patients it trains on, which patients it is tested on, or which numbers get
reported.

This is the same principle the large pathology benchmarks apply. Neidlinger et al.
(Nat Biomed Eng, 2025) compare 19 foundation models across 31 tasks on 13 external cohorts, and
Bareja et al. (Nat Commun, 2026) enforce a single split and scoring protocol across competitors. In
both cases the claim being supported is a ranking of models, which only holds if the data partition
and the metric definition are held fixed. If each paper is re-run on its own splits, a 0.05
difference in AUROC is uninterpretable: it can come from a different test set, a different positive
rate, or leakage in the original protocol.

## 2. The partition

Track D, from `SPLIT_PROTOCOL.md`:

| role | patients | TMB-high | what it is for |
|---|---:|---:|---|
| development | 1,285 | 208 | five patient-grouped folds, hyperparameters and architecture selection |
| validation | 141 | 21 | early stopping on the final refit |
| external test | 238 | 84 | CPTAC-UCEC, scored once |

Patient-level grouping is mandatory. Forty-one percent of CPTAC patients have more than one slide,
so a slide-level split would move patients across the boundary. `mmf_tmb/evaluation.py` asserts
disjointness on every fold and refuses a split file with a duplicated patient.

## 3. The metric set

Both papers report some of these; the set is the union of what is scientifically necessary, so every
model, including the proposed approach, lands in one table.

**Regression** (for any model with a continuous TMB output in mut/Mb):

| metric | why |
|---|---|
| Spearman rho | primary. Rank-based, so the POLE ultramutators (TMB > 200) cannot dominate |
| Pearson r | secondary. Nahhas 2024 reports it, so the replication is comparable on its own terms |
| MAE | absolute error in mut/Mb, interpretable to a clinician |
| R squared | variance explained, for readers who expect it |

**Classification** (the continuous output thresholded at 10 mut/Mb, or the model's own probability):

| metric | why |
|---|---|
| AUROC | primary. Both papers report it, and it is the one number every TMB paper quotes |
| AUPRC | positive rate is 8 to 36% depending on cohort, so AUROC alone overstates performance |
| sensitivity, specificity | the operating point a clinician would ask about |
| F1, balanced accuracy | single-number summaries that survive a 0.9% positive rate (TCGA-OV) |

**Uncertainty**: 95% CIs from 1,000 patient-level bootstrap resamples. Resampling is over patients,
never over slides or tiles, because the patient is the unit of independence.

Reported numbers are per fold (mean with standard deviation across the five folds), plus one
external number on CPTAC. The external number is computed once per model and is not used for any
selection decision.

## 4. What each paper reported, and what we report instead

| | Nahhas 2024 (CAMIL) | Zhang 2025 (DTFD) | unified protocol |
|---|---|---|---|
| split | site-aware StratifiedGroupKFold, seed 1337 | StratifiedKFold(5), seed unset, **train and test both undersampled** | Track D folds, seed 20261206 |
| regression | Pearson r, R squared, MAE | not applicable | Spearman (primary), Pearson, MAE, R squared |
| classification | AUROC at 10 mut/Mb and at the median | AUC at the Youden-optimal threshold | AUROC and AUPRC at 10 mut/Mb |
| operating point | ensemble median | per-fold optimal threshold | fixed 10 mut/Mb, plus sensitivity and specificity there |
| CI | DeLong | none | patient bootstrap, same method for every model |
| ensemble | median over folds | not used | model's own choice, recorded in the report |

## 5. Deliberate deviations, and why

These are changes to the original protocols. Each one is a decision that makes the comparison valid,
and each will make our numbers differ from the published ones. Say so in the paper rather than
hiding it.

1. **DTFD's test-set undersampling is removed.** The original `train_test_splitter.py` downsamples
   both the training and the test fold to the minority class. That changes the test distribution and
   inflates AUC relative to the population a clinic would see. We keep undersampling (if any) inside
   the training fold only. This alone will lower DTFD's AUC compared with the paper.
2. **The optimal-threshold metrics are replaced by a fixed clinical threshold.** Choosing the
   threshold that maximises Youden on the same fold you report from is optimistic and varies per
   fold, so two models' F1 scores would not be comparable. We report at 10 mut/Mb, the FDA-relevant
   cut, and additionally report the Youden threshold as a descriptive statistic.
3. **DeLong is replaced by a patient bootstrap.** One method across regression and classification
   metrics beats two.
4. **Splits are replaced entirely.** This is the point of the exercise, and it is what makes a
   ranking meaningful.
5. **The two class definitions are unified at 10 mut/Mb.** Nahhas also reports a median split; that
   is kept only as a secondary diagnostic because it moves with the cohort's own distribution.

## 6. Fidelity inside the fold

Unchanged from each paper, and recorded in every run manifest:

| | CAMIL | DTFD |
|---|---|---|
| features | RETCCL ResNet50, 2048-d, sha256 pinned | DTFD's own pipeline, 256 px tiles |
| head | CAMIL attention-MIL with auxiliary classifier | DTFD double-tier MIL |
| loss | as published | as published |
| optimizer | as published (lr 1e-4) | Adam, lr 1e-4 |
| batch | one patient per step | one slide per step |
| epochs / early stopping | as published, on our validation split | as published, on our validation split |
| seed | 1337 for model init | 32 for model init |

Only the seed's role changes: it initialises the model as the paper does, but it no longer decides
the split.

## 7. Running it

Each replication writes one prediction file per fold with columns `patient_id, y_true, y_score`, then
the shared scorer produces the table:

```
python -m mmf_tmb.evaluation \
  --preds runs/camil/patient_preds.csv \
  --splits track_d_all_but_cptac_external_test.csv \
  --role external_test --out runs/camil/metrics_external.json

# per fold, for the mean and standard deviation across the development set
for k in 0 1 2 3 4; do
  python -m mmf_tmb.evaluation --preds runs/camil/patient_preds.csv \
    --splits track_d_all_but_cptac_external_test.csv --fold "$k" --out runs/camil/metrics_fold$k.json
done
```

`y_score` is mut/Mb for regression models and the positive-class probability for classifiers. The
scorer applies the 10 mut/Mb threshold itself, so a classifier and a regressor are scored the same
way.

## 8. Live tracking

Every run opens a Trackio run before training and streams what the trainer prints, so a supervisor
can watch a fold without waiting for the job to end. The wrapper is `mmf_tmb/tracking.py`; it is a
no-op when `TRACKIO_PROJECT` is unset or Trackio is not installed, so a local run never breaks on
missing telemetry.

```
TRACKIO_PROJECT=mmf-tmb-benchmarks
TRACKIO_SPACE_ID=seeker20th/mmf-tmb-trackio    # public static Space (free tier)
TRACKIO_SPACE_SDK=static                        # 'gradio' needs a paid HF plan
TRACKIO_PRIVATE=0                               # 1 keeps the Space closed
HF_TOKEN                                        # at ~/.cache/huggingface/token on the cluster
```

Dashboard: https://huggingface.co/spaces/seeker20th/mmf-tmb-trackio

Two things decide that shape. Gradio Spaces on a free account fail with HTTP 402 ("hosting Gradio
and Docker Spaces on free cpu-basic requires a PRO subscription"), so publishing uses `sdk="static"`,
a bucket-backed snapshot that is free and is refreshed by re-running
`scripts/sync_trackio_static.sbatch`. And because a static Space is a snapshot rather than a live
socket, "live" here means: re-sync on a schedule, or read the local store directly with
`sqlite3`/`trackio list` while the job runs. Both are in the protocol because both are real.

Each model-fold gets one run named `<model>-f<fold>`, carrying the config that makes it
reproducible: architecture, optimizer, learning rate, batch size, epochs, seed, and the split file.

Two properties matter on this cluster. The store is NFS-safe (Trackio writes append-only JSONL
fragments rather than SQLite over the network), and job logs are the only history that survives,
because there is no slurmdbd and `sacct` does not work.

Per-epoch curves come from parsing the trainer's own stdout. Neither marugoto (CAMIL) nor
`main1.py` (DTFD) writes to a tracker, so `tracking.stream()` runs the subprocess line by line,
echoes it, extracts `name: value` pairs and logs them. That is instrumentation of their console
output, not a change to their training code: the loss, optimizer and schedule stay theirs. When
`TRACKIO_PROJECT` is unset the wrapper falls back to `subprocess.run`, so the notebooks behave
exactly as before.

## 9. Reporting rules

- Every table row names the model, the split file hash, the seed, the feature extractor and the
  number of patients. A row without those is not reproducible.
- Report mean ± sd over the five development folds and the single external number. Never report the
  best fold.
- If a model is trained on the external cohort for any purpose, it cannot be scored there. Track D
  exists to make that impossible for CPTAC.
- A model that cannot produce a continuous score (DTFD) is scored on the classification metrics only;
  its row is marked `regression: n/a` rather than filled with a number derived from a binarised
  output, which would be meaningless as MAE.

## 10. What this protocol does not fix

It fixes the partition and the scoring. It does not remove batch effects between cohorts: CPTAC has
no tumour masks while 90% of TCGA-UCEC tiles are tumour-filtered, so part of the external gap is
tissue mixture, not model quality. That is why `SPLIT_PROTOCOL.md` requires the annotated-subset
sensitivity analysis to be reported next to the headline external number.

## Feature extractors are not shared between the two replications

Verified from the notebooks, not assumed:

| model | encoder | dim | tile geometry |
|---|---|---|---|
| CAMIL (Nahhas 2024) | RetCCL ResNet50 | 2048 | 256 px, `stitch_2x2_to_256um`, Macenko + Canny reject |
| DTFD-Cell (Zhang 2025) | CLAM `resnet50_baseline` (truncate at layer3 + avgpool) | 1024 | patch 256, CLAM convention |

The two models therefore do **not** consume identical feature tensors, and each needs its own
embedding pass over the same 2,003 slides. Sharing one feature store would silently change one
paper's method. What is held identical is the data contract: the same split file, the same
patient-level folds, the same tile corpus, and the same metric harness. Any comparison table must
state the encoder per row, because a difference in AUROC between these two models is partly a
difference in representation, not only in aggregation architecture.
