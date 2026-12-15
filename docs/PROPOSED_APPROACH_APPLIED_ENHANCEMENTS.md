# Multimodal NIC Continuous TMB Regression: Architecture, Decisions, and Commit Plan

## 1. Objective and Evolution

This document summarizes what was diagnosed, redesigned, and targeted across the migration prompts for `TCGA_UCEC_Multimodal_NIC_TMB_Regression.py` (originally run on a `474`-patient `TCGA-UCEC` pilot cohort with `172` TMB-high patients and seed `42`).

The target is a modular, pure **marimo** DAG pipeline developed and verified locally offline (with synthetic fixtures and no Google Drive or GPU access) and executed later on HPC/cloud infrastructure, keeping nature-inspired optimization central to multimodal Tumor Mutational Burden (TMB) regression (`y_log = log10(TMB + 1e-3)`).

Four project shifts shaped the final design:

1. Adoption of **Splitting Protocol v1 (`2026-12-06`, `--seed 20261206`)** across five gynaecological cohorts (`1,737` total patients: `1,664` labelled with `313` TMB-high at `>= 10.0` mut/Mb, plus `73` unlabelled patients lacking public WES).
2. Removal of raw tile decoding and online model inference from this repository: both foundation-model slide embeddings and the `20`-d HoVer-Net nuclear features (completed separately by a teammate) are consumed as **precomputed artifacts**.
3. Replacement of standalone `768`-d Prov-GigaPath slide embeddings with **ELF** (*Ensemble Learning of Foundation models*), combining five independently pretrained tile encoders (`uni`, `conch_v1_5`, `gigapath`, `virchow2`, and `h0`).
4. Integration of the repository's existing `BINARY` (`10` selectors) and `CONTINUOUS` (`4` tuners) optimizer registries under a matched inner evaluation budget and atomic checkpoint resume.

## 2. Diagnosis of the Pilot Run (`T1` to `T7`)

In the `474`-patient pilot (`379` training patients in four folds and `380` in one fold), the fused default MLP (`T4`, `log10` MAE `0.54480`) improved over HoVer-Net alone (`T1`, `0.56405`, gain `0.01925`) and Prov-GigaPath alone (`T2`, `0.56384`, gain `0.01904`), while the unrefined bilevel ACO+PSO search (`T5` to `T7`) degraded out-of-fold generalization. Four mathematical flaws explained that drop:

| Pilot issue | Observed mechanism | Quantitative impact |
| :--- | :--- | :--- |
| Oversized sparsity penalty | `0.05 * |S| / D` rewarded dropping coordinates linearly toward zero | Pruning `788` features to the observed `24.4` average gave a `0.04845` loss discount (`0.05000 -> 0.00155`), equal to `2.52x` the entire `0.01925` multimodal gain of `T4` over `T1` |
| Missing post-mask re-equalization | Each modality was divided once by `sqrt(d_block)` before search | Keeping `19.6 / 768` GigaPath dims vs `4.8 / 20` HoVer-Net dims dropped expected squared norm to `0.0255` vs `0.2400` (a `9.40x` imbalance); allowing `alpha_hover` up to `5.0` scaled that ratio by `25x` up to `235.1x` |
| Raw coordinate bit-masking | Individual bits flipped across dense foundation embeddings | `2^788` (`~ 10^237.2`) subsets on `379` training samples destroyed distributed additive embedding signal |
| Single inner split and loose decay | One inner validation split with `weight_decay` free down to `1e-6` | Alternating cycles (`3` cycles, `12` particles x `10` iterations = `360` PSO evaluations/fold) overfit fold noise |

## 3. Splitting Protocol v1 Alignment (`2026-12-06`)

All development, validation, and external testing bind directly to committed CSVs under `processed/splits/` generated with `--seed 20261206` (never silently regenerated inside notebooks):

| Track | File under `processed/splits/` | Role in study |
| :--- | :--- | :--- |
| `D` (default) | `track_d_all_but_cptac_external_test.csv` | Maximum training sample count (`1,285` development with `208` TMB-high; `141` validation with `21` TMB-high for refit early stopping; `238` untouched `CPTAC-UCEC` external test with `84` TMB-high) |
| `A` | `track_a_ucec_development_cptac_external.csv` | Direct benchmark against the `474`-patient pilot and published `TCGA-UCEC -> CPTAC-UCEC` studies (`534` labelled `TCGA-UCEC` with `191` TMB-high; `376/79/79` train/val/test and `5`-fold CV; `238` untouched `CPTAC-UCEC`) |
| `B` | `track_b_pooled.csv` | Secondary multi-organ pooled ablation reported per cohort alongside pooled metrics |
| `C` | `track_c_leave_one_cohort_out.csv` | Leave-one-cohort-out transfer check (`held_out` column required) |

Binding rules enforced by runtime assertions:

* **Dynamic row counts:** Derive cohort and split counts directly from the loaded CSVs rather than hardcoding prose numbers (`TCGA-UCEC + TCGA-CESC` sums to `534 + 298 = 832` labelled patients with `222` positives rather than `837`, and Track B non-train-only training rows sum to `376 + 166 + 208 = 750` rather than `749`, or `1,344` including `TCGA-OV` and `TCGA-UCS`).
* **Patient grouping and exclusions:** One split per `patient_id` (keeping multi-slide patients together), zero cross-cohort patient sharing, and complete exclusion of the `73` unlabelled patients lacking public WES.
* **Metadata isolation:** Forbid `patient_id`, `cohort`, `tmb`, `tmb_high`, `tmb_estimator`, `tmb_sample_id`, `slide_id`, `slide_key`, `filename`, `subtype`, `split`, `fold`, `role`, and `held_out` from entering feature matrices.
* **Train-only cohorts:** Keep `TCGA-OV` (`537` labelled, `5` TMB-high) and `TCGA-UCS` (`57` labelled, `2` TMB-high) strictly train-only; raise `ValueError` if per-cohort binary classification metrics are requested on them.
* **Untouched external test:** Keep `CPTAC-UCEC` (`external_test`) out of all fold workers, scaling, group partitioning, feature selection, hyperparameter tuning, and early stopping.
* **Pre-specified sensitivity slices:** Report unmasked `TCGA-UCEC` vs unmasked `CPTAC-UCEC`, annotated-only (`TCGA-UCEC`, `TCGA-CESC`, `TCGA-OV`), and metrics stratified by `tmb_estimator` (`PanCanAtlas`, `GDC recount`, `CPTAC recount`, noting the `38`-patient GDC recount subset and `30 Mb` territory assumption).

## 4. Representation Shift: Standalone Prov-GigaPath to Precomputed ELF + HoVer-Net

Raw tile seeking (`tiles.tar`, `tile_index.parquet`, `slide_meta.json`, `2 x 2` stitching) and online feature extraction were scoped out once upstream embedding generation was separated from this pipeline. The model consumes precomputed `5`-backbone ELF vectors alongside optional precomputed `20`-d HoVer-Net features:

| Block | Native `features_dim` (`elf_repr="features_dim"`) | Shared `features` (`elf_repr="features"`) | Fold-isolated group structure |
| :--- | :---: | :---: | :--- |
| `uni` (log-weight anchor `0.0`) | `1,024` | `768` | `4` disjoint coordinate bands (`256`-d or `192`-d each) |
| `conch_v1_5` | `768` | `768` | `4` disjoint coordinate bands (`192`-d each) |
| `gigapath` | `1,536` | `768` | `4` disjoint coordinate bands (`384`-d or `192`-d each) |
| `virchow2` (CLS + patch mean averaged upstream) | `1,280` | `768` | `4` disjoint coordinate bands (`320`-d or `192`-d each) |
| `h0` (`H-optimus-0`) | `1,536` | `768` | `4` disjoint coordinate bands (`384`-d or `192`-d each) |
| `hovernet` (optional; omitted in `elf_only`) | `20` | `20` | `4` disjoint semantic blocks (`8`, `4`, `3`, `5` features) |
| **Total multimodal** | **`6,164`** (`6,144` FM + `20`) | **`3,860`** (`3,840` FM + `20`) | **`24` groups** (`2^24 = 16,777,216 ~ 10^7.22`; `20` groups in `elf_only`) |

The `4` exhaustive, pairwise-disjoint HoVer-Net semantic groups map all `20` columns with zero overlap and zero omission:

* `hv_size_area` (`8`): `hv_morph_area`, `hv_morph_area_eq_diff`, `hv_morph_eq_diam`, `hv_morph_feret_diam`, `hv_morph_perimeter`, `hv_morph_bbox_w`, `hv_morph_bbox_h`, `hv_morph_bbox_half_perim`
* `hv_shape_extent` (`4`): `hv_morph_aspect_hw`, `hv_morph_aspect_wh`, `hv_morph_extent`, `hv_morph_solidity`
* `hv_centroid_type` (`3`): `hv_morph_centroid_dist_mean`, `hv_morph_centroid_dist_std`, `hv_morph_mean_type_id`
* `hv_cell_proportions` (`5`): `hv_prop_neoplastic`, `hv_prop_epithelial`, `hv_prop_connective`, `hv_prop_dead`, `hv_prop_inflammatory`

Multi-slide patients aggregate slide embeddings to `patient_id` via positive tile-count weights (falling back to unweighted mean when tile counts are absent), joining strictly on exact IDs. Inside each training split only, each block is standardized, masked/gated, normalized (`fold_rms` default so each active block contributes unit expected squared norm), and scaled by `exp(log_alpha_b)` with `"uni"` fixed at `0.0` and the `5` free log-weights bounded to `[-ln(2), +ln(2)]` (`[-0.693147, +0.693147]`, i.e., `[0.5, 2.0]`).

## 5. Metaheuristic Search Space, Objectives, and Ablation Schedules

The pipeline wraps the repository's existing optimizer registries without altering upstream optimizer implementations:

* `BINARY` (`10` selectors):
  * Single-objective (`8`): `gwo` (`GreyWolf`), `bgwo2` (`CrossoverBinaryGreyWolf`), `gsk` (`GainingSharingKnowledge`), `agsk` (`AdaptiveGSK`), `aco` (`AntColony`), `ga` (`GeneticAlgorithm`), `aga` (`AdaptiveGeneticAlgorithm`), `woa` (`WhaleOptimization`).
  * Multi-objective (`2`): `imowoa` (`ImprovedMultiObjectiveWOA`), `emofs` (`EvolutionaryMultiObjectiveFS`).
* `CONTINUOUS` (`4` tuners): `pso` (`ParticleSwarm`), `gwo` (`ContinuousGreyWolf`), `gsk` (`ContinuousGSK`), `agsk` (`ContinuousAGSK`).

Continuous optimization searches `9` dimensions in multimodal mode (`8` in `elf_only`): `log10_weight_decay in [-3.0, -0.5]`, `dropout in [0.2, 0.5]`, `log10_lr in [-4.0, -2.5]`, `h1_idx` mapped to `{32, 64, 96, 128}`, plus `5` free block log-weights (`4` in `elf_only`).

Every candidate is evaluated on a fixed `3`-split repeated patient-grouped inner CV stratified by `cohort x tmb_high x subtype` (`POLE` balanced), with cohort weighting favoring `TCGA-UCEC` and `TCGA-CESC` under budget `B = 300` evaluations per outer fold (`2` alternating cycles of `150` evaluations) and selectable fidelity (`mlp` default, or `two_stage` Ridge screening plus top-`20%` MLP promotion):

* Single-objective selectors minimize:
  `J(m, c) = mean(MAE_inner) + 0.5 * std(MAE_inner) + lambda_s * (sum(m) / len(m)) + band_hinge(m) + prior`
  with `lambda_s = 0.003` (capping maximum linear deletion discount at `0.00288` for `24` groups and `0.00285` for `20` groups), `band_hinge(m) = 0.0` inside active fraction `[0.15, 0.50]` (`[4, 12]` of `24` groups; `[3, 10]` of `20` groups) and `0.01 * distance_to_interval^2` outside, and `prior = 0.001 * sum(log_alpha_b^2)` (at most `0.002402` when all `5` free weights hit `+/- ln(2)`).
* Multi-objective selectors (`imowoa`, `emofs`) optimize `(mean(MAE_inner) + 0.5 * std(MAE_inner) + prior, sum(m) / len(m))` with no scalar `lambda_s`, selecting one deployable mask via deterministic knee-point choice inside `[0.15, 0.50]`.

| Ablation mode | Configurations | Outer-fold units (`5` folds) | Total checkpoint units (incl. `1` refit/config) | Inner model fits (`B = 300`, `3` inner splits) |
| :--- | :---: | :---: | :---: | :---: |
| `star` (default) | `14` (`M0` + `10` binary x `pso` + `3` continuous x `agsk`) | `70` | `84` | `58,500` |
| `cartesian` | `41` (`M0` + `10 x 4` pairs) | `205` | `246` | `180,000` |
| `custom` smoke (`agsk:pso,imowoa:pso`, `B = 6`) | `3` (`M0` + `2` pairs) | `15` | `18` | `180` |

## 6. Commit Sequence and Deliverables

Large edits were chunked into context-safe commits so each stage could be tested offline before moving to the next:

| Commit | Status | Scope |
| :--- | :--- | :--- |
| Commit 1 | Active | Protocol v1 split contracts (`A`, `B`, `C`, `D`), dynamic schema validation, leakage assertions, path resolver, optimizer key constants, and synthetic offline fixtures |
| Commit 2 | Skipped | Raw `tiles.tar` `seek` reader, `slide_meta.json` gating, `2 x 2` `10x` stitching, and online feature extraction (removed once precomputed embeddings became the contract) |
| Commit 3 | Active | Precomputed `5`-backbone ELF (`features_dim` and `features`) and optional `20`-d HoVer-Net loaders, exact ID joining, weighted multi-slide aggregation, fold-fit `24`/`20`-group partitioning, and `6`-block equalization |
| Commit 4 | Active | `BINARY` (`10`) and `CONTINUOUS` (`4`) registry adapters, `star`/`cartesian`/`custom` schedules, `3`-split inner CV evaluator, Pareto routing for `imowoa`/`emofs`, `1,000`-resample `patient_id` bootstrap `95%` CIs, sensitivity slices, and `6`-block `|SHAP|` reporting |
| Commit 5 | Active | Pure **marimo** DAG entrypoint (`mo.cli_args()` > env vars > defaults), single-thread BLAS/OpenMP worker pinning, `blake2b` + `SeedSequence` determinism, atomic temp-file + `os.replace` checkpointing (`--resume`), and end-to-end offline smoke tests |

Plain output artifacts produced per run under `--out-dir`:

* `ablation_results_summary.csv`: per-config development CV mean +/- SD, internal `TCGA-UCEC` test metrics, untouched external `CPTAC-UCEC` metrics, generalization gap (`external - internal`), and `patient_id` bootstrap `95%` CIs.
* `oof_predictions_all_trials.parquet`: per-patient predictions with `patient_id`, `cohort`, `tmb_estimator`, `subtype`, `fold`, `role`, `config_id`, `binary_key`, `continuous_key`, `y_true_tmb`, `y_true_log`, `y_pred_log`, and `y_pred_tmb`.
* `sensitivity_results.csv`: unmasked `TCGA-UCEC` vs unmasked `CPTAC-UCEC`, annotated-only cohorts, and `tmb_estimator` strata.
* `shap_modality_attribution.csv`: per-fold and pooled normalized `|SHAP|` shares across all `6` blocks (`5` in `elf_only`), summing to `1.0`.
* `group_selection_stability.csv`: per-config selection frequencies and mean pairwise Jaccard similarity across the `5` outer folds.
* `run_manifest.json`: provenance record (`seed = 20261206`, `protocol_version = "v1_2026-12-06"`, `track`, `elf_repr`, `modality_mode`, `ablation_mode`, `budget`, `fidelity`, `n_bootstrap`, `precomputed_inputs_only = true`, excluded unlabelled patient count, `tmb_estimator` counts and `30 Mb` note, all `5` ELF tile-encoder names, ELF slide-encoder checkpoint metadata, and upstream self-supervised pretraining overlap disclosure).
