# Multimodal NIC Continuous TMB Regression: Experiment, Ablation, and Artifact Documentation

**Project:** Ensemble Learning of Foundation Models (ELF) + HoVer-Net Nuclear Morphometrics with Nature-Inspired Optimization (NIC) for Continuous TMB Regression and TMB-High Screening  
**Repository / Branch:** `mmf-tmb` (`feat/mourad/proposed_model`)  
**Notebook:** `download/TCGA_UCEC_Proposed_ELF_HoverNet_NIC_Molab.py` (marimo DAG)  
**Primary Benchmark Protocol:** Splitting Protocol v1 (`2026-12-06`, `track_d.csv`, seed `20261206`)  
**Last Documented Analysis Pass:** December 26, 2026 (corrected statistics and audits)

---

## 1. Study Objective and Experimental Progression

This pipeline evaluates whether Nature-Inspired Computing (NIC) binary feature selection, continuous MLP head tuning, or alternating bilevel optimization improves continuous Tumor Mutational Burden (TMB) prediction and TMB-high classification (`>= 10.0 mut/Mb`) over strong non-search baselines and equal-budget random-search controls on precomputed digital pathology slide representations.

The final benchmark emerged through four deliberate stages:

1. **Pilot (`2026-12-01`, `TCGA-UCEC`, `n = 474`):** Identified mathematical failure modes in naive bilevel search (oversized sparsity penalty, missing post-mask norm re-equalization, raw bit-masking on small `n`, single inner split).
2. **Heuristic 59-Arm Run #1 (`2026-12-18`, `6,164-d` native ELF + HoVer-Net):** Broad screening over 19 registered arms + 40 grid pairings. Exposed a 3x budget bug, multi-organ shortcut confounding, random controls rivaling metaheuristics, duplicate model collapses, default-head fallbacks, and underpowered `n = 5` Wilcoxon testing.
3. **Heuristic 59-Arm Run #2 (`2026-12-19/20`, `3,860-d` uniform 768-d ELF + HoVer-Net):** Controlled A/B comparison confirming that uniform `768-d` backbones outperform native `6,164-d` externally (`+0.0199` CPTAC Spearman, `+0.0118` CPTAC AUROC, Wilcoxon `p = 0.0039` across 58 arms). Used to prune 55 unique arms down to a curated ~14-15 arm suite.
4. **Final Bugsafe Experiment (`2026-12-26` re-analysis, 15 arms, `3,860-d`, `budget = 1000`, `repeats = 5`, `prefilter = False` on search arms):** Consolidated five engineering fixes on branch `feat/mourad/proposed_model` (commit `0e01c1510ae2c1183af75c162438c99bc7c7c176`), added warm-start transfer (`warmstart_bgwo2_gwo_l2sp`), and replaced pseudo-replicated/underpowered stats with patient-level paired bootstrap and fast DeLong inference.

---

## 2. Dataset, Cohorts, and Leakage Controls (Splitting Protocol v1)

All Track D runs bind to the same committed split file (`track_d.csv`, `split_sha256: 35ae3e880ec15d92...8e55`, `--seed 20261206`). Out of `1,737` total patients across five gynaecological cohorts, `73` unlabelled patients lacking public WES are excluded, leaving **`1,664` labelled patients** (`313` TMB-high at `>= 10.0 mut/Mb`).

### 2.1 Cohort Composition

| Cohort | Labelled Patients | TMB-High (`>= 10 mut/Mb`) | TMB-High Rate | Track D Role |
| :--- | :---: | :---: | :---: | :--- |
| `TCGA-UCEC` | 534 | 191 | 35.8% | Development + Validation |
| `TCGA-CESC` | 298 | 31 | 10.4% | Development |
| `TCGA-OV` | 537 | 5 | 0.9% | Train-only (excluded from binary terms) |
| `TCGA-UCS` | 57 | 2 | 3.5% | Train-only (excluded from binary terms) |
| `CPTAC-UCEC` | 238 | 84 | 35.3% | Untouched External Test |
| **Total** | **1,664** | **313** | **18.8%** | **Track D** |

### 2.2 Track D Split Geometry and Multi-Organ Shortcut Imbalance

| Evaluation Slice | Total `n` | TMB-High (`+`) | Positive Rate | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `development_all` (5-fold CV) | 1,285 | 208 | 16.2% | Fold sizes: `263, 261, 257, 254, 250` (`45, 45, 41, 39, 38` positives) |
| `development_ucec` (subset) | 482 | 173 | 35.9% | 37.5% of dev patients, **83.2% of dev positives** |
| Non-UCEC development subset | 803 | 35 | 4.4% | Drives severe organ-ID shortcut on pooled metrics |
| `validation` (internal holdout) | 141 | 21 | 14.9% | Sanity check only; too few positives for fine ranking |
| `external_test` (`CPTAC-UCEC`) | 238 | 84 | 35.3% | Strictly isolated from all training, tuning, and calibration |

**Rationale for Track D vs other tracks:** Track D maximizes training count (`1,285` vs `376` train in Track A `TCGA-UCEC` alone) while holding out `CPTAC-UCEC` as a clean external cohort. Sibling protocol tracks exist in the split spec for reference (`track_a_ucec_development_cptac_external.csv`, `track_b_pooled.csv`, `track_c_leave_one_cohort_out.csv`).

### 2.3 Hard Leakage Guards

* **Patient grouping:** One split per `patient_id` (multi-slide patients stay together), zero cross-cohort patient overlap, and complete exclusion of the `73` unlabelled patients.
* **Forbidden feature columns:** `patient_id`, `cohort`, `tmb`, `tmb_high`, `tmb_estimator`, `tmb_sample_id`, `slide_id`, `slide_key`, `filename`, `subtype`, `split`, `fold`, `role`, `held_out`.
* **Train-only cohorts:** `TCGA-OV` (`5` positives) and `TCGA-UCS` (`2` positives) cannot be used to compute per-cohort binary classification metrics (`ValueError` raised if requested).
* **Checkpoint isolation:** `head.py` early-stops every `5` epochs (default patience `40`) and restores the best validation-loss checkpoint using an internal `15%` holdout of each training fold; `validation` and `CPTAC-UCEC` are never used for checkpoint selection.
* **Sensitivity slices in protocol:** Unmasked `TCGA-UCEC` vs `CPTAC-UCEC`, annotated-only (`TCGA-UCEC`, `TCGA-CESC`, `TCGA-OV`), and `tmb_estimator` strata (`PanCanAtlas`, `GDC recount`, `CPTAC recount`; noting a `38`-patient GDC recount subset and `30 Mb` territory assumption).

---

## 3. Input Representations and Dimensionality Selection

Raw tile seeking and online extraction were decoupled into upstream precomputed artifacts. The regression pipeline consumes **5-backbone ELF slide embeddings** concatenated with **20-d HoVer-Net nuclear morphometrics** from `Zhang_2025_DTFD_Cell_MIL_Replication` (`ucec_hovernet_20d.parquet` preferred; fallbacks: `ucec_hovernet_full_bundle.pt`, `ucec_hovernet_20d.h5`, `hovernet_json/cell_features.csv`).

### 3.1 Feature Block Schema

| Block | Native `features_dim` (`elf_patient_embeddings_10x.parquet`, 37.50 MiB) | Uniform `features_768` (`elf_patient_embeddings_10x_768.parquet`, 23.38 MiB) | Notes |
| :--- | :---: | :---: | :--- |
| `uni` | 1,024 | 768 | Tile encoder block |
| `conch` (`conch_v1_5`) | 768 | 768 | Tile encoder block |
| `gigapath` | 1,536 | 768 | Tile encoder block |
| `virchow2` | 1,280 | 768 | CLS + patch mean averaged upstream |
| `h0` (`H-optimus-0`) | 1,536 | 768 | Tile encoder block |
| `hovernet` | 20 | 20 | Nuclear morphometrics (exempt from masking) |
| **Total multimodal** | **6,164** (`dev n/p = 0.208`, `UCEC n/p = 0.078`) | **3,860** (`dev n/p = 0.333`, `UCEC n/p = 0.125`) | **-37.5% FM dimensions** |

The 20 HoVer-Net features partition into four disjoint semantic groups:
* `hv_size_area` (8): `hv_morph_area`, `hv_morph_area_eq_diff`, `hv_morph_eq_diam`, `hv_morph_feret_diam`, `hv_morph_perimeter`, `hv_morph_bbox_w`, `hv_morph_bbox_h`, `hv_morph_bbox_half_perim`
* `hv_shape_extent` (4): `hv_morph_aspect_hw`, `hv_morph_aspect_wh`, `hv_morph_extent`, `hv_morph_solidity`
* `hv_centroid_type` (3): `hv_morph_centroid_dist_mean`, `hv_morph_centroid_dist_std`, `hv_morph_mean_type_id`
* `hv_cell_proportions` (5): `hv_prop_neoplastic`, `hv_prop_epithelial`, `hv_prop_connective`, `hv_prop_dead`, `hv_prop_inflammatory`

`embeddings_sha256` for the uniform `768-d` file used in the Dec 19/20, v3, and final runs is `735c6c5a3ea2...c2d5`. `hovernet_sha256` is recorded as `null` in run manifests (explicitly excluded from the engineering update scope).

### 3.2 Controlled 58-Arm A/B Justification for Uniform `768-d` (`3,860-d`)

Comparing Dec 18 (`6,164-d`) vs Dec 19/20 (`3,860-d`) under identical splits, seeds (`20261206`), budgets (`600`), epochs (`120 / 400`), `prefilter_k = 1024`, and identical `hovernet_only` output across all `58` non-HoVer-Net arms (`delta = 768-d - Native`):

| Metric | Native `6,164-d` Mean (Median) | Uniform `3,860-d` Mean (Median) | Delta Mean (Median) | W / L / T | Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CPTAC Spearman | 0.1803 (0.1809) | **0.2002 (0.2048)** | **+0.0199 (+0.0222)** | **36 / 22 / 0** | **0.0039** |
| CPTAC AUROC | 0.6189 (0.6200) | **0.6308 (0.6354)** | **+0.0118 (+0.0191)** | **41 / 17 / 0** | **0.0039** |
| CPTAC AUPRC | 0.5182 (0.5185) | 0.5268 (0.5240) | +0.0086 (+0.0063) | 32 / 26 / 0 | 0.0756 |
| CPTAC MAE | 18.2367 (18.0295) | 18.1704 (18.1327) | -0.0663 (-0.0094) | 30 / 28 / 0 | 0.8013 |
| Dev fold-mean Spearman | 0.3782 (0.3834) | 0.3763 (0.3791) | -0.0019 (-0.0036) | 22 / 36 / 0 | 0.1082 |
| Dev fold-mean AUROC | 0.8447 (0.8499) | 0.8431 (0.8476) | -0.0016 (-0.0014) | 25 / 33 / 0 | 0.1920 |
| Dev OOF Spearman | 0.3736 (0.3792) | 0.3712 (0.3738) | -0.0024 (-0.0044) | 20 / 38 / 0 | 0.0822 |
| UCEC OOF Spearman | 0.3780 (0.3816) | 0.3793 (0.3809) | +0.0013 (+0.0014) | 30 / 28 / 0 | 0.6958 |
| Dev fold SD Spearman (lower better) | **0.0249 (0.0235)** | 0.0302 (0.0305) | +0.0053 (+0.0040) | 23 / 35 / 0 | 0.0140 |
| Jaccard stability | 0.1362 (0.0662) | 0.1459 (0.0759) | +0.0097 (+0.0093) | 43 / 13 / 2 | < 0.0001 |

**Why uniform `768-d` wins (`vanilla/shap_modality_attribution.csv`, 5-fold mean):**

| Block | Native Dims | Native % SHAP | Native \|SHAP\|/feat | `768-d` Dims | `768-d` % SHAP | `768-d` \|SHAP\|/feat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `uni` | 1,024 | 18.27% | 0.00136 | 768 | **19.77%** | 0.00187 |
| `conch` | 768 | 15.24% | 0.00151 | 768 | **19.05%** | 0.00180 |
| `gigapath` | 1,536 | 22.16% | 0.00110 | 768 | **19.29%** | 0.00182 |
| `virchow2` | 1,280 | 20.24% | 0.00120 | 768 | **19.80%** | 0.00188 |
| `h0` | 1,536 | 21.87% | 0.00108 | 768 | **19.36%** | 0.00183 |
| `hovernet` | 20 | 2.22% | 0.00844 | 20 | **2.73%** | 0.00987 |

Equalizing backbone width shrank FM SHAP-share spread from **6.92 percentage points (1.45x)** down to **0.75 percentage points (1.04x)**, eliminated `vanilla` `fold_3` collapse (sens `0.0513 -> 0.2564`, F1 `0.0909 -> 0.3846`, AUROC `0.8153 -> 0.8791`), and raised HoVer-Net's per-feature efficiency to **5.36x** the average FM dimension. By arm family, baselines (`n = 3`: `+0.0241` UCEC OOF Spearman, `filter` sole regression), `hp_*` (`n = 4`: `4/4` CPTAC Spearman `+0.0308`), `fs_*` (`n = 7`: `+0.0342` mean / `+0.0654` median CPTAC Spearman), and `grid_*` (`n = 40`: `30/40` CPTAC AUROC `+0.0129`) all favored `768-d`; only `bilevel_*` (`n = 4`) dipped slightly (`-0.0117` CPTAC Spearman). Note that part of the raw Jaccard rise reflects drawing `~1,024-1,025` features from a smaller pool (`filter` stability rose `0.4341 -> 0.4889`).

---

## 4. Pipeline Design, Optimizers, and Engineering Updates

### 4.1 Pilot Failure Modes That Shaped Track D (`2026-12-01`)

In the `474`-patient `TCGA-UCEC` pilot (seed `42`, `768-d` Prov-GigaPath + `20-d` HoVer-Net = `788-d`, 5-fold patient-grouped CV):
* `T1` (`hovernet`, default MLP): Spearman `0.292`, Pearson `0.325`, log MAE `0.564`, AUROC `0.689`, AUPRC `0.571`
* `T2` (`gigapath`, default MLP): Spearman `0.358`, Pearson `0.378`, log MAE `0.564`, AUROC `0.725`, AUPRC `0.610`
* `T3` (`gigapath`, PSO-tuned MLP): Spearman `0.379`, Pearson `0.398`, log MAE `0.548`, AUROC `0.723`, AUPRC `0.633`
* `T4` (`fused`, default MLP): Spearman **`0.383`**, Pearson **`0.420`**, log MAE **`0.545`**, AUROC **`0.735`**, AUPRC **`0.650`**
* `T5` (`fused`, PSO-only MLP + `alpha_hover`): Spearman `0.365`, Pearson `0.401`, log MAE `0.550`, AUROC `0.717`, AUPRC `0.611`
* `T6` (`fused`, ACO+PSO bilevel MLP): Spearman `0.336`, Pearson `0.372`, log MAE `0.555`, AUROC `0.700`, AUPRC `0.598`
* `T7` (`fused`, ACO+PSO bilevel RBF-SVR): Spearman `0.305`, Pearson `0.321`, log MAE `0.577`, AUROC `0.675`, AUPRC `0.539`

Four causes explained `T6`/`T7` trailing `T4`:
1. Sparsity penalty `0.05 * |S|/D` discounted loss by `0.04845` when pruning `788 -> 24.4` features (`2.52x` the entire `0.01925` multimodal gain of `T4` over `T1`).
2. Missing post-mask re-equalization created a `9.40x` expected squared-norm imbalance (`19.6/768` vs `4.8/20`), amplified up to `235.1x` by `alpha_hover <= 5.0`.
3. Raw bit-masking (`2^788 ~ 10^237.2` subsets) on `379` training patients shattered distributed dense embedding signal.
4. Single inner validation split + loose `weight_decay` down to `1e-6` overfit fold noise (`n_cycles = 3`, PSO `12 x 10 = 360` evals/fold).

*Implementation divergence note:* An early design draft specified `24` fixed coordinate/semantic groups (`lambda_s = 0.003`, `B = 300`, `3` inner splits, `star` 14-config / `cartesian` 41-config schedules). The actual `mmf-tmb` Track D codebase instead implemented coordinate-level binary masking (with the `20-d` HoVer-Net block exempted from masking in the final version), `inner_k = 5`, `cycles = 2`, `lam = 0.05`, and the `ARMS` registry below.

### 4.2 Optimizer Registries and Arm Families

* **Binary mask selectors (`10`):**
  * Single-objective (`8`): `gwo`, `bgwo2`, `gsk`, `agsk`, `aco`, `ga`, `aga`, `woa`
  * Multi-objective (`2`): `imowoa`, `emofs` (two-stage 70/30 coarse/fine split)
* **Continuous head tuners (`4`):** `pso`, `gwo`, `gsk`, `agsk`
* **Baselines (`4`):**
  * `vanilla`: all features (`6,164` or `3,860`), default compact MLP head (`hidden = 64, dropout = 0.20, lr = 3e-4, weight_decay = 0.01, alpha_hover = 1.0`), `0` search evals
  * `filter`: within-cohort `top-1,024` block-stratified pre-filter only (`1,024` on `6,164-d`; `1,025 = 5 x 201 + 20` on `3,860-d` in legacy runs; `1,024` in the final run), default head, `0` search evals
  * `transfer_l2sp`: all features, organ-centered multi-organ warm-start followed by L2-SP fine-tuning onto `TCGA-UCEC` (`l2sp_lambda = 0.01`, stage-2 `lr = 0.5 * base_lr = 0.00015`), `0` search evals
  * `hovernet_only`: `20-d` HoVer-Net block alone, default head, `0` search evals
* **Random-search null controls (`2`):** `control_fs_random` (equal-budget random binary masks) and `control_hp_random` (equal-budget random head `phi`)
* **Single-level NIC (`14` in full suite):** `fs_*` (`10` binary selectors, default head) and `hp_*` (`4` continuous tuners, fixed mask set)
* **Alternating bilevel (`cycles = 2`, 4 frozen-target stages):** `budget` split evenly as `budget // (2 * cycles)` (remainder assigned to early stages: `600 -> [150, 150, 150, 150]`, `1000 -> [250, 250, 250, 250]`). Output folders name grid pairs `grid_<mask>__<head>`, while notebook `arms_field` input syntax uses `bilevel:<mask>+<head>`. In the 59-arm runs, `4` registered `bilevel_*` arms are exact aliases of grid pairs (`bilevel_agsk == grid_agsk__agsk`, `bilevel_bgwo2 == grid_bgwo2__pso`, `bilevel_imowoa == grid_imowoa__pso`, `bilevel_aco == grid_aco__pso`).
* **Stretch transfer arm (final run only):** `warmstart_bgwo2_gwo_l2sp` inherits the exact selected masks and tuned head of `bilevel_bgwo2_gwo_unfiltered` (with `stage-2 lr = 0.5 * parent_lr = 0.0003273`) and applies L2-SP (`lambda = 0.01`) fine-tuning onto `TCGA-UCEC`.

### 4.3 Five Targeted Engineering Updates (Legacy Contract vs Final Bugsafe Contract)

| Component | Legacy Runs (`6,164-d`, `3,860-d` Dec 19/20, `v3`) | Final Bugsafe Contract (`0e01c151`) | Rationale |
| :--- | :--- | :--- | :--- |
| **1. Search budget** | `bilevel_bgwo2` ran `600` while `grid_agsk__agsk` & `grid_ga__agsk` ran `200` (Dec 18); `emofs` could stop early | Single `config.budget` (`1000`), exact runtime assertion `search_evals == budget` (`0` for baselines); `emofs` runs to cap (no padding) | Prevents uncontrolled 3x budget confounding |
| **2. Search objective & reference** | `pooled_stratified` (`mean MAE - 0.3 * mean rho + lam * density`), reference `filter` | `organ_centered` (per-cohort train target centering; training mean added back before `from_transformed` and metrics; macro-averaged within-cohort validation excluding OV/UCS binary terms), reference `transfer_l2sp` | Breaks multi-organ shortcut where `TCGA-UCEC` holds 83.2% of dev positives |
| **3. Paired inference & repeats** | `repeats = 1` (5 folds); Wilcoxon floor `2/2^5 = 0.0625`, Holm clipped to `1.0` across 58 arms | Patient-level paired bootstrap (`n_bootstrap = 5000`, two-sided floor `2/5001 = 0.00040`) for delta Spearman/MAE/R2/AUPRC + exact paired fast DeLong (Sun & Xu 2014) for delta AUROC; Holm-Bonferroni (`m = 14`); `repeats = 5`; Wilcoxon gated at `n_paired_folds >= 15` | Restores statistical power and eliminates `n = 5` Wilcoxon floor |
| **4. Target transform, loss & thresholds** | Effective `log10(TMB + 1e-3)` (creates `-3.0` cliff at `TMB = 0`) + `SmoothL1` (`delta = 1.0`); fixed `>= 10.0 mut/Mb` cutoff | `target_transform = "log1p"` (`expm1` clipped to training-fold `max_cap = 2.0 * max(y_train_tmb)`), `loss = "huber"` (`huber_delta = 1.0`), plus inner-CV Youden & max-F1 thresholds fitted on winning incumbent's train inner-OOF predictions (frozen for test) | Removes zero-TMB discontinuity, limits hypermutator gradient dominance, rescues collapsed raw-10 sensitivity |
| **5. HoVer-Net exemption & widened `phi` bounds** | HoVer-Net maskable (dropped to `0` feats in `bilevel_bgwo2` folds 2 & 4); actual clamping `dropout <= 0.5`, `lr in [1e-4, 0.01]`, `wd in [1e-5, 0.1]`, `alpha_hover in [0.2, 5.0]` | FM-only binary chromosome (`n_fm = len(cols) - 20`), unconditional `mask_hover = ones(20)`, sparsity penalty `lam * mean(mask_fm)` (no PCA/SVD/projection added). Widened `phi`: `hidden in {16,32,64,128,256}`, `dropout in [0.05, 0.70]`, `lr in log10[3.162e-5, 0.01]`, `wd in log10[1e-7, 1.0]`, `alpha_hover in log10[0.10, 10.0]` | Protects highest-efficiency modality (`~3-8x` SHAP/feat); removes artificial pinning and puts `alpha_hover` on symmetric log scale |

**Exact `phi in [0, 1]^5` parameterization (default head -> `u0`):**
* `hidden`: `{16, 32, 64, 128, 256}`, `idx = min(4, int(u * 5))`, inverse `(idx + 0.5) / 5.0` (default `64` -> `u0 = 0.5000`)
* `dropout`: `0.05 + u * 0.65` (default `0.20` -> `u0 = 0.2308`)
* `lr`: `10 ** (-4.5 + u * 2.5)` (default `3e-4` -> `u0 = 0.3908`)
* `weight_decay`: `10 ** (-7.0 + u * 7.0)` (default `0.01` -> `u0 = 0.7143`)
* `alpha_hover`: `10 ** (-1.0 + u * 2.0)` (default `1.0` -> `u0 = 0.5000`)

**Explicit exclusions enforced during implementation:** No `git_sha` logging changes, no `hovernet_sha256` hashing, no optimizer modification to investigate duplicate masks, and no dimensionality-reduction projections (PCA/SVD/Ridge/Elastic-Net) before search.

---

## 5. Run Chronology and Heuristic 59-Arm Experiments

| Run Folder | Date | Commit | Embeddings | Arms | Budget | Repeats | Effective Transform / Loss | Prefilter (Search Arms) | Status / Role |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| `Multimodal_NIC_TMB_Bilevel` | 2026-12-01 | pilot | 788-d | 7 | 360 PSO | 1 | `log10_eps` | off | Pilot diagnosis (`n=474`) |
| `nic_20261218_1608_seed20261206` | 2026-12-18 | unknown | 6,164-d | 59 | 200/600* | 1 | `log10_eps` / `SmoothL1` | `top-1024` (1,024) | Heuristic run #1 (native dims) |
| `nic_20261219_1934_seed20261206` | 2026-12-19/20 | `f67cf0ba` | 3,860-d | 59 (55 unique) | 600 | 1 | `log10_eps`** / `SmoothL1` | `top-1024` (1,025) | Heuristic run #2 (shortlist source) |
| `nic_768d_v3_b600_s20261222` | 2026-12-22 | `9971849a` | 3,860-d | 14 | 600 | 1 (req 3) | `log10_eps`** / `SmoothL1` | `top-1024` (1,025) | Caught pinned old commit; verified `l2sp=0.01` |
| `nic_768d_final14_b1000_r5_s20261222` | 2026-12-22+ | `84c88e66` | 3,860-d | 16 | 1000 | 1 (req 5) | `log1p` / `huber` | `top-1024` | Audit flagged sign/CI/repeats bugs |
| `nic_768d_final16_b1000_r5_prefilter=false_s20261206` | 2026-12-22+ | `0e01c151` | 3,860-d | 15 (no `grid_bgwo2__gwo`) | 1000 | 1 (req 5) | `log1p` / `huber` | off | Audit flagged missing arm + parent switch |
| **Final Bugsafe Experiment** | **2026-12-26** | `0e01c151` | **3,860-d** | **15** | **1000** | **5** | **`log1p` / `huber(1.0)`** | **off** | **Primary reportable run** |

*\*Dec 18 `bilevel_bgwo2` executed 600 evals while `grid_agsk__agsk` and `grid_ga__agsk` executed 200 evals despite prose claiming 200 across `bilevel_*`.*  
*\*\*`run_settings.json` requested `log1p`, but older pinned commits did not implement the transform switch and actually executed `log10(TMB + 1e-3)`.*

### 5.1 Heuristic 59-Arm Run #1: Native `6,164-d` (`nic_20261218_1608_seed20261206`)

Fixed config: `prefilter_k = 1024`, `inner_k = 5`, `search_epochs = 120`, `final_epochs = 400`, `lam = 0.05`, `cycles = 2`, `seed = 20261206`. Key arms (selected from 59 total):

| Arm | Evals (verified) | Dev Fold ρ (mean ± SD) | Dev All OOF ρ / AUROC | Dev UCEC OOF ρ / AUROC | CPTAC ρ / AUROC / AUPRC / MAE | `n_final` | Jaccard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | 0 | 0.377 ± 0.031 | 0.3728 / 0.8468 | 0.3615 / 0.7489 | 0.1944 / 0.6412 / 0.4936 / 19.40 | 6,164 | 1.000 |
| `filter` (ref) | 0 | 0.368 ± 0.017 | 0.3633 / 0.8535 | 0.3803 / 0.7722 | 0.2277 / 0.6411 / 0.5364 / 18.19 | 1,024 | 0.434 |
| `hovernet_only` | 0* | 0.175 ± 0.064 | 0.1719 / 0.7023 | 0.1366 / 0.6298 | 0.1708 / 0.6000 / 0.4948 / 18.06 | 20 | 1.000 |
| `transfer_l2sp` | 0 | 0.196 ± 0.062 | 0.1936 / 0.6635 | **0.4070** / 0.7805 | **0.2359** / 0.6479 / 0.5385 / 18.01 | 6,164 | 1.000 |
| `control_fs_random` | -* | 0.389 ± 0.019 | 0.3862 / 0.8489 | 0.4055 / 0.7666 | 0.1360 / 0.5806 / 0.5077 / 18.11 | 180 | 0.063 |
| `fs_bgwo2` | -* | 0.382 ± 0.029 | 0.3730 / 0.8529 | 0.3854 / 0.7767 | 0.2104 / 0.6494 / 0.5392 / 18.35 | 145 | 0.052 |
| `fs_agsk` | -* | 0.389 ± 0.019 | 0.3837 / 0.8475 | 0.3852 / 0.7629 | 0.1828 / 0.6034 / 0.4852 / 18.55 | 226 | 0.064 |
| `fs_aco` | -* | 0.363 ± 0.015 | 0.3587 / 0.8246 | 0.3294 / 0.7378 | 0.1834 / 0.6270 / 0.5288 / 17.93 | 35 | 0.066 |
| `control_hp_random` | -* | 0.392 ± 0.022 | **0.3905** / 0.8508 | 0.4047 / 0.7751 | 0.2127 / 0.6541 / **0.5561** / 18.43 | 1,024 | 0.434 |
| `hp_gwo` | -* | 0.395 ± 0.019 | **0.3905** / 0.8543 | 0.4064 / 0.7719 | 0.1861 / 0.6220 / 0.5173 / 18.00 | 1,024 | 0.434 |
| `hp_pso` | -* | 0.386 ± 0.024 | 0.3814 / 0.8519 | 0.3846 / 0.7654 | 0.2241 / **0.6569** / 0.5206 / 17.99 | 1,024 | 0.434 |
| `bilevel_bgwo2` | **600** | **0.397 ± 0.019** | **0.3909** / 0.8531 | 0.4019 / 0.7793 | 0.1542 / 0.6150 / 0.5103 / 17.86 | 158 | 0.054 |
| `bilevel_agsk` | -* | 0.396 ± 0.027 | 0.3887 / 0.8452 | 0.3853 / 0.7692 | 0.2083 / 0.6303 / 0.5205 / 17.86 | 193 | 0.063 |
| `grid_aga__gwo` | 200 | 0.390 ± 0.022 | 0.3863 / 0.8485 | 0.3884 / 0.7756 | **0.2396** / 0.6528 / 0.5358 / 17.98 | 220 | 0.104 |
| `grid_bgwo2__gwo` | 200 | 0.393 ± 0.009 | 0.3870 / 0.8457 | 0.3771 / 0.7607 | 0.2280 / 0.6550 / 0.5310 / 18.47 | 201 | 0.059 |
| `grid_woa__pso` | 200 | 0.392 ± 0.023 | 0.3876 / 0.8529 | **0.4117** / **0.7823** | 0.2092 / 0.6361 / 0.5475 / 17.84 | 199 | 0.049 |
| `grid_gwo__pso` | 200 | 0.391 ± 0.034 | 0.3859 / 0.8434 | 0.3810 / 0.7601 | 0.1907 / 0.6331 / **0.5628** / 17.83 | 190 | 0.064 |
| `grid_aco__pso` | 200 | 0.383 ± 0.040 | 0.3768 / 0.8440 | 0.3688 / 0.7654 | 0.1917 / 0.6146 / 0.5497 / **17.77** | 90 | 0.097 |
| `grid_bgwo2__pso` | 200 | 0.377 ± 0.023 | 0.3712 / 0.8375 | 0.3689 / 0.7493 | 0.1562 / 0.5984 / 0.5144 / 17.88 | 201 | 0.060 |

*\*Individual manifests not opened during audit; `grid_agsk__agsk` and `grid_ga__agsk` verified at 200 evals.*

**Diagnostic red flags uncovered in Run #1:**
* **3x budget overfitting:** `bilevel_bgwo2` (600 evals) vs identical pairing `grid_bgwo2__pso` (200 evals) raised dev fold ρ `+0.0199` and UCEC OOF ρ `+0.0330`, shrank `n_final` `201 -> 158`, and hurt CPTAC ρ (`0.1562 -> 0.1542`).
* **Random controls matched NIC:** `control_fs_random` beat all six `fs_*` optimizers on dev fold mean ρ (`0.3893`) and UCEC OOF ρ (`0.4055`); `control_hp_random` beat all 40 grid arms on pooled dev OOF ρ (`0.3905`) and ranked #2 on CPTAC AUPRC (`0.5561`).
* **Exact duplicate CPTAC collapses:** 4-way exact tie (`grid_agsk__agsk`, `grid_gsk__agsk`, `grid_gsk__gsk`, `grid_agsk__gsk` at ρ `0.175900`, AUROC `0.626082`, `n_final = 193`) and 2-way exact tie (`grid_agsk__pso`, `grid_gsk__pso` at ρ `0.183708`, AUROC `0.625155`, `n_final = 193`).
* **Zero surviving Wilcoxon tests:** All 58 comparisons vs `filter` clipped to `wilcoxon_holm_p = 1.0`.
* **Sensitivity collapse & negative R²:** `bilevel_bgwo2` and `grid_ga__agsk` `fold_1` collapsed to `sensitivity = 0.0, specificity = 1.0` (0/45 detected); CPTAC `R²` was negative for `bilevel_bgwo2` (`-0.0531`), `vanilla` (`-0.0383`), and `grid_ga__agsk` (`-0.0586`), vs positive `+0.0383` for `transfer_l2sp`.
* **HoVer-Net starvation:** `bilevel_bgwo2` dropped HoVer-Net to `3, 2, 0, 5, 0` features across folds despite carrying `2.5-5x` higher `|SHAP|/feature` than FM blocks.
* **Stagnation, default fallback, and boundary pinning:** `grid_agsk__agsk/final` stalled for `188/200` evals (94%), `fold_3` for `190/200` (95%); `bilevel_bgwo2/fold_3`, `grid_agsk__agsk/fold_3,4`, and `grid_ga__agsk/fold_0` reverted to exact default head; `alpha_hover` pinned at `0.2`, `dropout` at `0.5`, `weight_decay` at `1e-5`.

### 5.2 Heuristic 59-Arm Run #2: Uniform `3,860-d` (`nic_20261219_1934_seed20261206`)

Fixed config: `budget = 600`, `prefilter_k = 1024` (actual **1,025** = `5 x 201 + 20`), `repeats = 1`, `seed = 20261206`, `commit = f67cf0ba`, effective `log10_eps` + `SmoothL1`. Deduplicating the 4 `bilevel_*` aliases yields **55 unique arms** (`49` searched + `4` baselines + `2` controls).

**Key arms ranked by `ucec_fold_mean_spearman` (selected from 55 unique arms):**

| Arm | Family | UCEC Dev FM ρ | UCEC OOF ρ | UCEC AUROC | Val ρ (`n=141`) | Val AUROC | CPTAC ρ (`n=238`) | CPTAC AUROC | `n_final` | Jaccard |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `transfer_l2sp` | baseline | **0.4479** | **0.4456** | **0.7943** | 0.4577 | 0.7750 | 0.2466 | 0.6685 | 3,860 | 1.000 |
| `grid_agsk__gsk` | grid | 0.4140 | 0.4081 | 0.7816 | 0.4355 | 0.8242 | 0.1529 | 0.5835 | 195 | 0.073 |
| `grid_bgwo2__gwo` | grid | 0.4139 | 0.4087 | 0.7704 | 0.4827 | 0.8413 | 0.2582 | **0.6869** | 139 | 0.058 |
| `grid_aga__pso` | grid | 0.4114 | 0.4150 | 0.7717 | 0.4859 | 0.8516 | 0.2452 | 0.6690 | 220 | 0.097 |
| `control_hp_random` | control | 0.4114 | 0.4063 | 0.7762 | 0.4716 | 0.8595 | 0.2164 | 0.6502 | 1,025 | 0.489 |
| `grid_woa__agsk` | grid | 0.4105 | 0.3998 | 0.7720 | 0.4846 | **0.8956** | 0.1404 | 0.6044 | 213 | 0.068 |
| `grid_gsk__gwo` | grid | 0.4098 | 0.3924 | 0.7668 | 0.4882 | 0.8500 | 0.2527 | 0.6614 | 276 | 0.078 |
| `grid_emofs__gwo` | grid | 0.4024 | 0.3920 | 0.7660 | 0.4811 | 0.8226 | 0.2388 | 0.6343 | 138 | 0.099 |
| `hp_gwo` | hp_only | 0.4010 | 0.4077 | 0.7766 | 0.4773 | 0.8500 | 0.2382 | 0.6473 | 1,025 | 0.489 |
| `fs_emofs` | fs_only | 0.3928 | 0.3908 | 0.7653 | - | - | 0.1978 | 0.6337 | 163 | 0.055 |
| `vanilla` | baseline | 0.3883 | 0.3894 | 0.7759 | **0.5011** | 0.8500 | 0.2314 | 0.6586 | 3,860 | 1.000 |
| `filter` | baseline | 0.3821 | 0.3862 | 0.7714 | 0.4471 | 0.8599 | 0.1923 | 0.6115 | 1,025 | 0.489 |
| `grid_aga__gsk` | grid | 0.3799 | 0.3718 | 0.7507 | 0.4948 | 0.8230 | 0.2920 | 0.6727 | 222 | 0.094 |
| `control_fs_random` | control | 0.3746 | 0.3692 | 0.7616 | 0.4064 | 0.7734 | 0.1072 | 0.5847 | 219 | 0.065 |
| `fs_bgwo2` | fs_only | 0.3568 | 0.3533 | 0.7579 | 0.4684 | 0.8250 | **0.2982** | 0.6831 | 118 | 0.052 |
| `hovernet_only` | baseline | 0.1504 | 0.1366 | 0.6298 | 0.3949 | 0.8401 | 0.1708 | 0.6000 | 20 | 1.000 |

**Key findings that drove pruning & the final run config:**
* **Ranking metric rationale:** Do NOT shortlist on `CPTAC` (data leakage / winner's curse; across 53 arms, rank correlation with UCEC dev ρ is only `0.072`), NOT on `pooled_all` (rewards organ shortcut; `-0.026` with CPTAC), and NOT on `validation` (`21` positives; `-0.026` with UCEC dev). Shortlist strictly on internal `development_ucec` CV (`ucec_fold_mean_spearman`) plus arm-family representation.
* **Top-1,024 pre-filter hurt `768-d` generalization:** `filter` (1,025 cols) underperformed `vanilla` (3,860 cols) across every major metric: Dev All OOF ρ `0.3956 -> 0.3770` (`-0.0186`), Dev UCEC OOF ρ `0.3894 -> 0.3862`, Val ρ `0.5011 -> 0.4471` (`-0.0540`), CPTAC ρ `0.2314 -> 0.1923` (`-0.0391`), CPTAC AUROC `0.6586 -> 0.6115` (`-0.0471`), CPTAC AUPRC `0.5565 -> 0.4902` (`-0.0663`), CPTAC MAE `18.10 -> 18.52`, CPTAC R² `-0.005 -> -0.055`. This motivated removing pre-filtering from search arms in the final run.
* **Bound-mismatch & fallback audit:** Actual runs clamped `dropout <= 0.5` (`13/48` arms hit it), `weight_decay in [1e-5, 0.1]` (`8/48`), `alpha_hover in [0.2, 5.0]` (`4/48`), `lr in [1e-4, 0.01]` (`1/48` at `0.01`), and `hidden = 16` (`14/48`), while `phi_bounds_reference.json` declared wider ranges. Three grid arms (`grid_gwo__agsk`, `grid_woa__agsk`, `grid_woa__pso`) returned exact default heads on `final`.
* **Head-optimizer pattern:** Across top mask families (`bgwo2`, `aco`, `aga`, `gsk`), pairing with `gwo` consistently yielded the highest CPTAC AUROC over `gsk`, `agsk`, and `pso` siblings (e.g., `bgwo2`: `0.6869` vs `0.6481` / `0.6348` / `0.5871`).
* **Initial shortlist & final 15-arm evolution:** Recommended 14-arm shortlist was `vanilla`, `filter`, `transfer_l2sp`, `hovernet_only`, `control_fs_random`, `control_hp_random`, `fs_bgwo2`, `fs_emofs`, `hp_gwo`, `bilevel:bgwo2+gwo`, `bilevel:aga+gwo`, `bilevel:aga+pso`, `bilevel:agsk+gsk`, `bilevel:emofs+gwo`. The final executed 15-arm run replaced `aga+gwo` and `emofs+gwo` with `grid_woa__agsk` and `grid_imowoa__gwo` and added `warmstart_bgwo2_gwo_l2sp`.

### 5.3 Transitional Audit Runs (Brief Record)

* **`nic_768d_v3_b600_s20261222` (commit `9971849a`, 14 arms):** Exposed that the notebook still pinned the older commit, causing `repeats = 3` and `log1p` to be ignored (replaying Dec 20 metrics to 4 decimals). Confirmed `transfer_l2sp` actually applied `l2sp_lambda = 0.01` despite logging `0.0`.
* **`nic_768d_final14_b1000_r5_s20261222` (`84c88e66`, 16 arms, pre-filtered, actually `seed = 20261206`, `repeats = 1`) vs `nic_768d_final16_b1000_r5_prefilter=false_s20261206` (`0e01c151`, 15 arms missing `grid_bgwo2__gwo`, unfiltered, `repeats = 1`):** Confirmed HoVer-Net exemption, `l2sp_lambda = 0.01` logging, non-default heads, and bound matching, while catching four blockers subsequently resolved in the final run: (1) missing `grid_bgwo2__gwo` + commit drift + silent `warmstart_bgwo2_gwo_l2sp` parent switch (`170` pre-filtered feats -> `637` unfiltered feats), (2) inconsistent `arm - ref` vs `ref - arm` sign flips and swapped `auroc_ref`/`auroc_arm` columns in `paired_vs_reference.csv`, (3) test-slice threshold re-fitting inside `scores.json` bootstrap CIs, and (4) `repeats = 5` claimed in `run_settings.json` vs `1` executed.

---

## 6. Final Bugsafe Experiment Configuration and Results

### 6.1 Exact Configuration (`commit 0e01c1510ae2c1183af75c162438c99bc7c7c176`)

| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| `embeddings_file` | `elf_patient_embeddings_10x_768.parquet` (`3,860-d` incl. HoVer-Net) | Proven superior on CPTAC across 58-arm A/B (`p = 0.0039`) |
| `split_file` / `seed` | `track_d.csv` / `20261206` | Protocol v1 (`n = 1,664`: `1,285` dev, `141` val, `238` CPTAC) |
| `prefilter` | `False` on all search arms (`filter` arm only keeps `1,024`) | Avoids `-0.0391` CPTAC Spearman / `-0.0471` AUROC pre-filter loss |
| `budget` | `1000` (`[250, 250, 250, 250]` across 4 stages, `cycles = 2`) | Dec 20 curves (`grid_woa__pso`) still improved past eval `550` |
| `search_epochs` / `final_epochs` | `200` / `600` (early stopping every `5` ep, patience `40`, 15% train holdout) | Headroom for slow regularized heads (`lr = 1e-4`, `dropout = 0.5-0.7`) |
| `repeats` | `5` (`rep0..rep3` + `fold_0..fold_4` + `final` = `26` fits/arm) | Reduces variance across seed perturbations (see Caveat in §6.6) |
| `search_objective` | `organ_centered` | Eliminates pan-cancer organ-ID shortcut during search |
| `reference_arm` | `transfer_l2sp` (`l2sp_lambda = 0.01`, stage-2 `lr = 0.00015`) | Shortcut-resistant TCGA-UCEC transfer baseline |
| `target_transform` | `log1p` (`max_cap = 2.0 * max(y_train_tmb)`) | Eliminates `-3.0` cliff at `TMB = 0` |
| `loss` / `huber_delta` | `huber` / `1.0` | Caps gradient pull of rare ultra-mutated UCEC outliers |
| `n_bootstrap` / `n_boot` | `5000` (paired tests) / `1000` (per-arm CIs) | Deterministic patient-level paired CIs and p-values |
| `collect_shap` | `True` | Full 25+1 fold SHAP attribution for interpretability |

### 6.2 All 15 Arms Performance Summary (Dec 26 CSVs, Sorted by CPTAC Spearman)

| Arm | Dev All ρ | Dev All AUROC | Dev All MAE | UCEC ρ | UCEC AUROC* | UCEC AUPRC | CPTAC ρ | CPTAC AUROC | CPTAC AUPRC | CPTAC MAE | `n_final` | Jaccard** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bilevel_bgwo2_gwo_unfiltered` | 0.3855 | 0.8722 | 13.92 | 0.4239 | 0.7672 | 0.6621 | **0.3641** | **0.7144** | **0.6199** | 17.60 | 721 | 0.1042 |
| `fs_bgwo2` | 0.3712 | 0.8579 | 14.14 | 0.3671 | 0.7516 | 0.6445 | 0.3492 | 0.7040 | 0.5846 | 17.73 | 427 | 0.0930 |
| `vanilla` | 0.3813 | 0.8521 | 14.10 | 0.4108 | 0.7689 | 0.6592 | 0.3447 | 0.7057 | 0.6041 | 17.60 | 3,860 | 1.0000 |
| `control_hp_random` | 0.3914 | 0.8730 | 13.99 | 0.4182 | 0.7635 | 0.6477 | 0.3363 | 0.6873 | 0.5821 | 17.72 | 3,860 | 1.0000 |
| `grid_woa__agsk` | 0.3832 | 0.8711 | 14.05 | 0.4052 | 0.7573 | 0.6436 | 0.3309 | 0.7016 | 0.5851 | 17.55 | 865 | 0.1089 |
| `fs_emofs` | 0.3859 | 0.8692 | 14.07 | 0.4207 | 0.7766 | 0.6667 | 0.3231 | 0.6835 | 0.5828 | 17.80 | 939 | 0.0961 |
| `hp_gwo` | 0.3918 | **0.8773** | **13.91** | 0.4154 | 0.7682 | 0.6470 | 0.3216 | 0.7081 | 0.6034 | **17.45** | 3,860 | 1.0000 |
| `filter` | **0.3925** | 0.8650 | 14.06 | 0.4002 | 0.7701 | 0.6460 | 0.3134 | 0.6855 | 0.5952 | 17.72 | 1,024 | 0.4890 |
| `grid_imowoa__gwo` | 0.3771 | 0.8587 | 14.17 | 0.3607 | 0.7396 | 0.6158 | 0.3120 | 0.6885 | 0.5914 | 17.63 | 594 | 0.0887 |
| `control_fs_random` | 0.3844 | 0.8647 | 14.06 | 0.3412 | 0.7384 | 0.6094 | 0.2903 | 0.6933 | 0.5875 | 17.94 | 744 | 0.1253 |
| `grid_aga__pso` | 0.3913 | 0.8700 | 14.06 | 0.4052 | 0.7720 | 0.6459 | 0.2755 | 0.6740 | 0.5980 | 17.77 | 749 | 0.1456 |
| `grid_agsk__gsk` | 0.3816 | 0.8607 | 14.07 | 0.3922 | 0.7433 | 0.6177 | 0.2663 | 0.6533 | 0.5365 | 17.79 | 1,128 | 0.1347 |
| `transfer_l2sp` | 0.2969 | 0.7895 | 14.73 | **0.4508** | **0.8108** | **0.7241** | 0.2499 | 0.6572 | 0.5605 | 17.84 | 3,860 | 1.0000 |
| `warmstart_bgwo2_gwo_l2sp` | 0.1920 | 0.6683 | 15.61 | 0.4373 | 0.7878 | 0.6960 | 0.2477 | 0.6591 | 0.5410 | 17.90 | 721 | 0.1042 |
| `hovernet_only` | 0.3238 | 0.8324 | 14.33 | 0.2023 | 0.6228 | 0.5058 | 0.1546 | 0.5803 | 0.4452 | 18.19 | 20 | 1.0000 |

*\*`development_ucec` AUROC from `ablation_results_summary.csv` and `threshold_calibration_summary.csv` (see §6.6 discrepancy vs `paired_vs_reference.csv`).*  
*\*\*`jaccard_stability` from `ablation_results_summary.csv`; `optimizer_combinations.csv` reports slightly different values for bilevel arms (`0.1029`, `0.1226`, `0.1023`, `0.1417`, `0.1445`).*

Key 95% CIs on `CPTAC-UCEC` (`n = 238`): `bilevel_bgwo2_gwo_unfiltered` achieves ρ `0.3641 [0.2415, 0.4794]`, AUROC `0.7144 [0.6440, 0.7817]`, AUPRC `0.6199 [0.5162, 0.7170]`.

### 6.3 Corrected Paired Hypothesis Tests (`paired_vs_reference.csv`, Dec 26 Re-Analysis)

Reference arm: `transfer_l2sp`. Direction: `arm - reference`. Holm-Bonferroni family: `m = 14`. Bootstrap: `5,000` resamples (two-sided floor `2/5001 = 0.00040`).

**External Test (`CPTAC-UCEC`, `n = 238`):**

| Arm vs `transfer_l2sp` | Delta ρ | 95% CI | Raw `p` | Holm `p` | Delta AUROC (DeLong `p`) | Delta R² (raw `p`) | Delta MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bilevel_bgwo2_gwo_unfiltered` | +0.1142 | [+0.0114, +0.2182] | 0.0308 | 0.4311 | +0.0572 (0.0791) | -0.0435 (0.0036) | -0.2392 |
| `fs_bgwo2` | +0.0993 | [+0.0009, +0.1955] | 0.0472 | 0.6135 | +0.0468 (0.1223) | -0.0573 (0.0004) | -0.1144 |
| `vanilla` | +0.0948 | [-0.0140, +0.2052] | 0.0904 | 1.0000 | +0.0485 (0.1485) | -0.0536 (0.0004) | -0.2387 |
| `control_hp_random` | +0.0864 | [-0.0287, +0.1999] | 0.1348 | 1.0000 | +0.0301 (0.3971) | -0.0502 (0.0008) | -0.1238 |
| `grid_woa__agsk` | +0.0810 | [-0.0279, +0.1900] | 0.1380 | 1.0000 | +0.0444 (0.1986) | -0.0414 (0.0192) | -0.2949 |
| `fs_emofs` | +0.0732 | [-0.0478, +0.1902] | 0.2340 | 1.0000 | +0.0264 (0.4688) | -0.0558 (0.0004) | -0.0396 |
| `hp_gwo` | +0.0717 | [-0.0164, +0.1600] | 0.1172 | 1.0000 | +0.0509 (0.0635) | -0.0321 (0.0084) | -0.3891 |
| `filter` | +0.0635 | [-0.0472, +0.1695] | 0.2595 | 1.0000 | +0.0284 (0.4131) | -0.0528 (0.0004) | -0.1231 |
| `warmstart_bgwo2_gwo_l2sp` | -0.0022 | [-0.0924, +0.0888] | 0.9622 | 1.0000 | +0.0019 (0.9427) | -0.0362 (0.0028) | +0.0580 |

* **No arm survives Holm adjustment on `CPTAC-UCEC` Spearman** (or on `external_test` DeLong AUROC if Holm-adjusted across 14 arms: `hp_gwo -> 0.8896`, `bilevel_bgwo2_gwo_unfiltered -> 1.0000`).
* **Scale/calibration effect on R²:** Every arm shows lower CPTAC R² than `transfer_l2sp` (`raw p = 0.0004` to `0.0192`; `0.0004` adjusts to `0.0056`), while achieving slightly lower MAE (`-0.04` to `-0.39`).
* **In-domain `development_ucec` (`n = 482`):** Only `hovernet_only` differs significantly from `transfer_l2sp` on Spearman after Holm (`Delta ρ = -0.2573`, Holm `p = 0.0056`); `grid_imowoa__gwo` drops from raw `p = 0.0164` to Holm `p = 0.2132`; all other arms are `>= 0.9838`.
* **Pooled `development_all` (`n = 1,285`):** All 12 non-transfer, non-HoVer-Net arms significantly beat `transfer_l2sp` (`+0.0788` to `+0.0901`, Holm `p = 0.0056`), whereas `warmstart_bgwo2_gwo_l2sp` collapses (`-0.1046` ρ, `-0.1200` AUROC). This reflects the UCEC fine-tuning calibration shift, not superior intra-UCEC generalization.
* **`paired_vs_filter.csv`:** Maximum pooled fold-mean Spearman delta over `filter` is `grid_aga__pso` at `+0.0022` (`wilcoxon_holm_p = 1.0`). Fold-level Wilcoxon (`n = 5`, floor `0.0625`, Holm `0.875`) is tagged `underpowered_n_lt_15`.
* **Direct transfer negative result:** `warmstart_bgwo2_gwo_l2sp` vs its exact parent `bilevel_bgwo2_gwo_unfiltered` gained `+0.0134` ρ / `+0.0206` AUROC on `TCGA-UCEC` while collapsing `-0.1935` ρ / `-0.2039` AUROC on pan-cancer dev (`R²_y: +0.2776 -> -0.0984`) and dropping `-0.1164` ρ / `-0.0553` AUROC on `CPTAC-UCEC`.

### 6.4 Feature-Selection Stability vs Random Chance & SHAP Attribution

Expected random Jaccard assumes `20` locked HoVer-Net features plus `k - 20` drawn uniformly from `3,840` FM dims (`k = n_selected_final`; Monte Carlo check at `k = 744` yields `0.1193 ± 0.0081`):

| Arm | `k = n_final` | Observed Jaccard | Expected Random | Obs / Rand |
| :--- | :---: | :---: | :---: | :---: |
| `filter` | 1,024 | 0.4890 | 0.1600 | 3.06x |
| `grid_aga__pso` | 749 | 0.1456 | 0.1182 | 1.23x |
| `grid_agsk__gsk` | 1,128 | 0.1347 | 0.1773 | 0.76x |
| `control_fs_random` | 744 | 0.1253 | 0.1175 | 1.07x |
| `grid_woa__agsk` | 865 | 0.1089 | 0.1351 | 0.81x |
| `bilevel_bgwo2_gwo_unfiltered` | 721 | 0.1042 | 0.1143 | 0.91x |
| `warmstart_bgwo2_gwo_l2sp` | 721 | 0.1042 | 0.1143 | 0.91x |
| `fs_emofs` | 939 | 0.0961 | 0.1465 | 0.66x |
| `fs_bgwo2` | 427 | 0.0930 | 0.0798 | 1.17x |
| `grid_imowoa__gwo` | 594 | 0.0887 | 0.0978 | 0.91x |

**Interpretation:** Wrapper/bilevel masks act as **stochastic subspace regularization**, not discovery of a unique sparse biomarker signature. Across 25 folds, `bilevel_bgwo2_gwo_unfiltered` selected `632.7 ± 68.6` features uniformly across FM blocks (`uni = 119.2`, `conch = 123.8`, `gigapath = 121.8`, `virchow2 = 125.3`, `h0 = 122.6`, `~15.5-16.3%` each).

**SHAP findings (`shap_modality_attribution.csv`):**
* **HoVer-Net disproportionate value:** `2.77%` of `bilevel_bgwo2_gwo_unfiltered` final dims -> **5.58% mean SHAP mass** across 25 folds (median `4.12%`, spiking to `30.33%` in `rep0_fold_3`); `warmstart_bgwo2_gwo_l2sp` -> **4.82%** (`19.48%` in `rep0_fold_3`); `transfer_l2sp` (`0.52%` of dims) -> **2.22%** (`~3.6x` higher `|SHAP|/feature` than FM blocks in `rep0_fold_0`).
* **Top single feature:** `hv_prop_inflammatory` ranked #1 by cumulative `|SHAP|` in all three inspected arms (`0.810`, `1.162`, `0.894`).
* **Weakest FM block:** `conch` averaged `15.6-16.2%` SHAP mass vs `~19-21%` for each of the other four FM backbones.
* **Outlier fold to inspect:** `bilevel_bgwo2_gwo_unfiltered` `fold_4` total `|SHAP|` mass dropped to `0.94` vs `5.69` on `rep0_fold_0`.

### 6.5 Audits and Threshold Calibration Summary

* **`hovernet_mask_audit.csv`:** PASS on all 15 arms (`26/26` fits checked each, `0` dropped HoVer-Net fits).
* **`head_incumbent_audit.csv`:** PASS on all 8 tuned arms (`final_is_default_head = False`, `26/26` distinct heads everywhere except `grid_aga__pso` at `25/26`).
* **`l2sp_lambda_audit.csv`:** PASS (`logged == applied == 0.01` on `transfer_l2sp` [stage-2 LR `0.00015`] and `warmstart_bgwo2_gwo_l2sp` [stage-2 LR `0.0003273`, exactly half of `bilevel`'s `0.0006545`]).
* **`phi_bounds_audit.csv`:** `bounds_match_reference = True` on all 15 arms. Four arms hit active final boundaries: `control_hp_random` (`hidden = 16`), `grid_agsk__gsk` (`hidden = 16`, `weight_decay = 1.0`), `grid_woa__agsk` (`dropout = 0.70`, `weight_decay = 1.0`), `grid_imowoa__gwo` (`hidden = 16`). `bilevel_bgwo2_gwo_unfiltered` and `hp_gwo` were unpinned.
* **`threshold_calibration_summary.csv` (CPTAC-UCEC):** Raw `>= 10.0 mut/Mb` sensitivity collapses to `0.1429` (`bilevel_bgwo2_gwo_unfiltered`), `0.167` (`hp_gwo`), `0.107` (`vanilla`), and `0.0000` (`control_fs_random`, `hovernet_only`), vs `0.3333` (`transfer_l2sp`), while raw-TMB `R²` is negative everywhere (`-0.014` to `-0.069` on CPTAC; `-0.041` to `-0.094` on TCGA-UCEC; log-space `R²_y` reaches `+0.0742` for `hp_gwo`, `+0.0088` for `bilevel`, `-0.0378` for `vanilla`). Dev-derived Youden thresholds (`3.45-4.14` mut/Mb) lift CPTAC F1 to `0.5632` (`hp_gwo`, sens `0.58`), `0.5455` (`grid_imowoa__gwo`), `0.5366` (`transfer_l2sp`), `0.5180` (`vanilla`), and `0.5103` (`bilevel_bgwo2_gwo_unfiltered`, sens `0.44`).

### 6.6 Known Minor Discrepancies to Disclose or Reconcile

1. **Shared outer splits across repeats:** `max_cap` in `run_manifest.json` equals `1036.8667` in `fold_3` across every repeat (`rep0_fold_3..rep3_fold_3`, `fold_3`) vs `1723.7333` in all other folds, meaning the 5 repeats vary training/search RNG seeds over the same 5 outer patient splits rather than drawing 5 independent fold partitions.
2. **`development_ucec` AUROC mismatch between summary files:** `ablation_results_summary.csv` and `threshold_calibration_summary.csv` report lower `development_ucec` AUROCs than `paired_vs_reference.csv` by `+0.0059` to `+0.0545` across all 15 arms (e.g., `bilevel_bgwo2_gwo_unfiltered`: `0.7672` vs `0.7999`; `transfer_l2sp`: `0.8108` vs `0.8167`; `control_fs_random`: `0.7384` vs `0.7929`). `external_test` matches identically across files.
3. **Uncorrected secondary p-values & `n_paired_folds` display:** `paired_vs_reference.csv` lacks `_holm` columns for `d_auroc_p`, `d_auprc_p`, `d_mae_p`, and `d_r2_p`, and still prints `n_paired_folds = 5` on `external_test` rows where fold-level Wilcoxon cells are blanked.
4. **Metadata hygiene:** `git_sha` is `"unknown"` and `hovernet_sha256` is `null` inside per-arm `run_manifest.json` (commit hash lives only in `run_settings.json`); `ablation_entries.csv` retains outdated prose from earlier pre-filtered templates; Google Sheet mirror `ablation_results_summary` is stale (Dec 23) relative to the Dec 26 `.csv` files; `f1_raw10` and `ppv_raw10` are blank (`NA`, 0 predicted positives) for `hovernet_only` and `control_fs_random` on `external_test`.

---

## 7. Generated Artifacts Structure and Descriptions

Runs are written to `<output_drive_dest>/<experiment_folder_name>/<run_id>/` (default Drive root: `uterus_tmb_data/nature_inspired_project/phase_2/Proposed_ELF_NIC_TrackD/benchmarks/<run_id>/`).

```text
<run_id>/
├── run_settings.json                    # Notebook form inputs + effective package switches + commit pin
├── ablation_entries.csv                 # Verbose arm registry metadata (16 columns: purpose, spaces, budget, DOIs)
├── phi_bounds_reference.json            # Declared widened 5-d head bounds & default u0 mapping
├── phi_bounds_active.json               # Probed active bounds from runtime (v3+ runs)
├── ablation_results_summary.csv         # Primary cross-arm summary (dev_all, dev_ucec, CPTAC, k_final, Jaccard)
├── optimizer_combinations.csv           # Grid/bilevel optimizer pairing summary & stability metrics
├── paired_vs_reference.csv              # Patient-level paired bootstrap, fast DeLong, Holm vs reference_arm
├── paired_vs_filter.csv                 # Secondary paired fold-level comparison vs filter baseline
├── selected_feature_stability.csv       # Per-feature cross-fold selection frequency matrix (~4.3 MB on 59 arms)
├── threshold_calibration_summary.csv    # Raw-10, Youden, and max-F1 operating metrics across slices
├── hovernet_mask_audit.csv              # Verifies 20/20 HoVer-Net cols retained in all mask fits (final runs)
├── head_incumbent_audit.csv             # Checks distinct non-default tuned heads across folds/final (final runs)
├── l2sp_lambda_audit.csv                # Verifies logged == applied L2-SP lambda & stage-2 LR (final runs)
├── phi_bounds_audit.csv                 # Boundary-pinning flags & bounds_match_reference (final runs)
├── bilevel_convergence.png              # Search fitness trajectory plot (root)
├── parity_scatter.png                   # Predicted vs true TMB parity plot (root)
├── optimizer_combinations.png           # Grid/optimizer heatmap or comparison figure (root)
└── <arm>/                               # One subfolder per arm (15 in final, 59 in heuristic runs)
    ├── run_manifest.json                # Provenance, split/embeddings SHAs, max_cap, config, phi_bounds
    ├── scores.json                      # Per-slice & per-fold regression + raw10/Youden/maxF1 metrics + CIs
    ├── fit_reports.json                 # search_evals, history trace, selected counts, tuned head, thresholds
    ├── patient_preds.csv                # Per-patient predictions aligned on patient_id (source: rep{r}_fold_{k} / fold_{k})
    ├── shap_modality_attribution.csv    # Per-fold & pooled |SHAP| mass by block and top features (if collect_shap=True)
    └── training_curves/                 # Loss/metric trajectories per epoch (fold_0..fold_5; 26 CSVs when repeats=5)
```

*Notes on artifact variations across run generations:*
* The Dec 18/19-20 heuristic runs omit `run_settings.json` (Dec 18), `phi_bounds_active.json`, `threshold_calibration_summary.csv`, and the four `*_audit.csv` files added for the final contract; Dec 18/19-20 also contain Google Sheet mirrors (on the final run folder, ignore the Dec 23 Sheet copy of `ablation_results_summary` and cite the Dec 26 `.csv` files).
* The original `2026-12-01` pilot folder used a flat layout (`ablation_results_summary.csv`, `oof_predictions_all_trials.parquet`, `selected_feature_stability.csv`, `shap_modality_attribution.csv`, `run_manifest.json`, `folds.json`, `bilevel_convergence.png`, `parity_scatter_all_trials.png`, `pso_phi_trajectories.png`, `shap_beeswarm_bar.png`).
* In `patient_preds.csv` under `repeats = 5`, repeats `0..3` write `source = rep{r}_fold_{k}` and the final repeat writes `source = fold_{k}` so single-repeat OOF consumers remain compatible.
* During `v3` (`collect_shap = False`), each arm uploaded `10` files (`training_curves/` + JSON/CSV arm outputs without SHAP).

### 7.1 Artifact Reference Table

| File | Granularity | Key Fields / Purpose |
| :--- | :--- | :--- |
| `run_settings.json` | Run | Exact UI parameters, `mmf_tmb_commit`, `effective` runtime flags (`target_transform`, `loss`, `repeats_implemented`, `l2sp_applied`). |
| `ablation_entries.csv` | Arm | Human-readable registry (16 columns): `purpose`, `search_spaces`, `prefilter`, `transfer`, `mask_optimizer`, `head_optimizer`, `bilevel`, `budget`, `citations`. |
| `ablation_results_summary.csv` | Arm | Headline metrics (`pooled_all_*`, `ucec_*`, `cptac_*`), `n_selected_final`, `jaccard_stability`. |
| `paired_vs_reference.csv` | Arm x Slice | `d_spearman`, 95% CI, raw `p`, `p_holm` (`m = 14`), `delong_z`, `d_auroc_p`, `d_auprc`, `d_mae`, `d_r2`, `wilcoxon_fold_p`, `wilcoxon_status`. |
| `paired_vs_filter.csv` | Arm | Secondary fold-level delta vs `filter` and Holm-adjusted Wilcoxon p-value. |
| `threshold_calibration_summary.csv` | Arm x Slice | `*_raw10`, `*_youden`, `*_maxf1` (`sensitivity`, `specificity`, `f1`, `ppv`, `npv`, `threshold`). |
| `hovernet_mask_audit.csv` | Arm | Confirms `20` HoVer-Net columns kept across every mask (`0` dropped fits). |
| `head_incumbent_audit.csv` | Arm | `final_is_default_head`, `all_fits_default_head`, count of distinct heads out of `26`. |
| `l2sp_lambda_audit.csv` | Arm | Compares `logged` vs `applied` `l2sp_lambda` and stage-2 learning rate. |
| `phi_bounds_audit.csv` | Arm | Compares active decoded heads against `phi_bounds_reference.json` for boundary pinning. |
| `<arm>/run_manifest.json` | Arm | `seed`, `repeats`, `budget`, `prefilter`, `target_transform`, `loss`, `huber_delta`, `max_cap`, `split_sha256`, `embeddings_sha256`, `phi_bounds`. |
| `<arm>/scores.json` | Arm | Fold-level, OOF, `development_ucec`, `validation`, and `external_test` metrics with bootstrap 95% CIs (fixed dev thresholds in final run). |
| `<arm>/fit_reports.json` | Arm x Fit | `search_evals`, evaluation `history`, `n_selected_fm`, `n_selected_hovernet`, `n_selected_total`, winning head params, calibrated thresholds. |
| `<arm>/patient_preds.csv` | Patient x Source | `patient_id`, `source`, true TMB, predicted continuous TMB/transformed output for paired inference and post-hoc recalibration. |
| `<arm>/shap_modality_attribution.csv` | Arm x Fold x Block/Feature | Normalized SHAP shares and per-feature magnitudes across all 6 blocks (`uni`, `conch`, `gigapath`, `virchow2`, `h0`, `hovernet`). |

---

## 8. Key Reproducibility & Manuscript Framing Checkpoints

1. **Always cite Dec 26 `.csv` files**, never the stale Dec 23 Google Sheet mirror or earlier heuristic runs mixed into the same table without explicit protocol separation.
2. **State the null hypothesis verdict plainly:** `bilevel_bgwo2_gwo_unfiltered` leads all external `CPTAC-UCEC` point estimates (`Spearman = 0.3641`, `AUROC = 0.7144`, `AUPRC = 0.6199`), yet **no arm beats `transfer_l2sp` significantly on `CPTAC-UCEC` Spearman after Holm correction (`p_holm = 0.4311`)**, pooled gains over `filter` and `vanilla` are marginal, `R²` degrades relative to `transfer_l2sp`, and low cross-fold Jaccard (`0.089-0.146`, near random `0.080-0.177`) rules out sparse biomarker-discovery claims.
3. **Report the transfer negative result as a primary finding:** Naive `TCGA-UCEC` L2-SP fine-tuning boosts in-domain `TCGA-UCEC` (`+0.0134` ρ / `+0.0206` AUROC over its parent) while collapsing pan-cancer discrimination (`-0.2039` AUROC) and degrading external `CPTAC-UCEC` transfer (`-0.1164` ρ / `-0.0553` AUROC).