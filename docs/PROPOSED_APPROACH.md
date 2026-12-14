# Proposed approach: ELF embeddings, HoVer-Net fusion, and nature-inspired search

The proposed method predicts continuous TMB from H&E slides alone. Each patient is represented by
concatenated ELF slide vectors from five tile backbones (6,144 features), with optional 20-d
HoVer-Net nuclear morphology features derived from the same H&E tile corpus (6,164 features total).
A compact MLP maps that representation to `log10(TMB + 0.001)`. Nature-inspired algorithms select
feature subsets, tune head hyperparameters, or alternate between both at equal evaluation budget.
Every variant is scored under Track D by `mmf_tmb/evaluation.py`, alongside CAMIL and DTFD-Cell.

## Inputs and 10x field of view

| Source | Directory / prefix | Width |
|---|---|---|
| UNI | `uni` | 1024 |
| CONCH v1.5 | `conch` (ELF flag `conch_v1_5`) | 768 |
| Prov-GigaPath | `gigapath` | 1536 |
| Virchow2 | `virchow2` | 1280 |
| H-optimus-0 | `h0` | 1536 |
| HoVer-Net (optional) | `hovernet` (`hv_*`) | 20 |

Upstream ELF (Luo et al. 2026) pretrained `elf_slide_encoder.pth` on 10x patches (256 um field of
view). Track A tiles are 256 px at 0.50 um/px (20x, 128 um field of view, 8,926,677 kept tiles
across 2,003 slides). `scripts/extract_elf_tile_features.py` defaults to `--fov 10x`, stitching
adjacent 2x2 tiles into 512x512 canvases and downsampling to 256x256 at 1.0 um/px (`track_d_10x`).
That matches ELF's pretrained field of view and cuts patch count and single-GPU compute roughly 4x,
while `--fov 20x` (`track_d`) remains available without colliding with cached 20x files.

ELF is GPL-3.0 and this repository is MIT, so ELF's slide pooling runs outside the repository.
`scripts/embed_elf.py` reads per-slide `.npy` or `.h5` (`features_dim`) vectors, mean-pools slides
to patients via `manifests/dataset_index.parquet`, and fails closed if any split patient lacks any
backbone.

HoVer-Net 20-d nuclear features (5 PanNuke cell-type proportions plus 15 polygon contour morphology
means) are derived solely from H&E nuclear segmentation, so they comply with the H&E-only contract.
`mmf_tmb/proposed/hovernet.py` and `scripts/assemble_hovernet.py` assemble them from Drive folder
`1WBacUFLaej-L_z_nkLyRhuDd3kwkn9d9` (`cell_features.csv`, `<barcode>/cell_vec.json`, or
`<barcode>/json.tar.gz`), drop zero-nuclei or non-finite rows, map IDs to canonical `patient_id`,
and mean-pool multi-slide patients.

## Protocol and organ-shortcut defense

Folds, roles, and scoring follow the Track D contract in `splits/track_d.csv`.

1. During 5-fold development CV, each outer fold trains on the other four folds and early-stops on
   an internal stratified 15% split inside its training rows. The 141 `validation` patients stay
   untouched until the final 1,285-patient refit, matching CAMIL and DTFD-Cell.
2. `BlockNormalizer` fits on full backbone blocks before slicing selected columns. ELF blocks use
   standardisation divided by `sqrt(W_b)`. The HoVer-Net block uses Yeo-Johnson `PowerTransformer`,
   standardisation, division by `sqrt(20)`, and `alpha_hover` scaling.
3. On Track D, a zero-feature organ-mean lookup achieves Spearman 0.2729 and AUROC 0.8009 on pooled
   development OOF because UCEC has 35.8% TMB-high versus 0.9% in OV, yet scores AUROC 0.5000 on
   external CPTAC-UCEC. To counter this shortcut, inner CV folds stratify by `cohort x tmb_high`,
   pre-filtering and ACO heuristics rank columns by within-cohort absolute Spearman, small blocks
   (`width <= 32`, including HoVer-Net) are exempt from proportional truncation, and every run
   reports within-`TCGA-UCEC` OOF alongside pooled development OOF and external `CPTAC-UCEC`.
4. Final refit trains on all 1,285 development patients, early-stops on the 141 `validation`
   patients, and predicts the 238 `CPTAC-UCEC` external test patients once.

Inner-CV fitness in log10(TMB + 0.001) space is:

`F = MAE - 0.3 * Spearman + 0.05 * (selected / available)`

`InnerCV` evaluates candidate populations in parallel via `torch.bmm` (`fit_predict_batched`),
evaluating `pop x inner_k` compact MLPs together with per-member early stopping on a pre-split
85/15 inner training partition.

## Benchmark arms

| Arm | Search space | Algorithm |
|---|---|---|
| `vanilla` | none, all features | default MLP |
| `filter` | none, within-cohort top 1,024 (+ all 20 HoVer-Net if present) | default MLP |
| `transfer_l2sp` | none, organ-centered warm-start + L2-SP onto UCEC | two-stage MLP |
| `fs_gwo`, `fs_gsk`, `fs_aco`, `fs_ga`, `fs_woa` | binary mask over pre-filtered columns | Grey Wolf, GSK, ACO, GA, WOA |
| `control_fs_random` | binary mask | random search |
| `hp_pso`, `hp_gwo`, `hp_gsk` | hidden, dropout, lr, weight decay (plus `alpha_hover`) | PSO, GWO, GSK |
| `control_hp_random` | continuous head space | random search |
| `bilevel_gwo`, `bilevel_gsk`, `bilevel_aco` | stateful alternating mask and hyperparameters | GWO/GSK/ACO + PSO |
| `hovernet_only` | none, 20-d HoVer-Net block only (when provided) | default MLP |

Every searched arm gets the same fitness budget (600 evaluations by default) and minimum feature
support (`min_features=8`). Bilevel runs keep persistent optimiser instances across cycles so ACO
pheromones and PSO velocities carry forward without regressing past the global incumbent.

## Code layout

```
mmf_tmb/nic/            modular optimisers behind Optimizer.run(fitness)
  base.py               BudgetedFitness (with evaluate_batch), repair_mask
  binary/               gwo.py gsk.py aco.py ga.py woa.py
  continuous/           pso.py gwo_cont.py gsk_cont.py
  random_search.py      matched budget controls
  bilevel.py            stateful alternating mask / hyperparameter cycles
  registry.py           name-to-class lookup
mmf_tmb/proposed/       data, hovernet, normalize, head, fitness, pipeline, report, stats, explain
scripts/                extract_elf_tile_features.py, embed_elf.py, assemble_hovernet.py, upload_proposed.py
notebooks/benchmarking/Proposed_ELF_NIC/elf_nic_benchmark.py   thin marimo front end
```

## Running and telemetry

```bash
uv sync --extra proposed --extra elf --extra drive --extra dev
pytest tests/ -q
make check
UTERUS_HEADLESS=1 UTERUS_ELF_EMBEDDINGS=elf_patient_embeddings_10x.parquet \
  marimo export html --no-sandbox notebooks/benchmarking/Proposed_ELF_NIC/elf_nic_benchmark.py -o run.html
```

Each arm writes `patient_preds.csv`, `scores.json` (strictly valid JSON, no NaN), `fit_reports.json`,
and `run_manifest.json` (hash-checked resume). Cross-arm outputs write `ablation_results_summary.csv`,
`paired_vs_reference.csv`, `selected_feature_stability.csv`, `shap_modality_attribution.csv`,
`shap_beeswarm_bar.png`, `bilevel_convergence.png`, and `parity_scatter.png`.

Live progress logs to `mmf_tmb.tracking` per fold (`inner_best_fitness`, `train_loss`, `val_loss`)
and per arm summary. Both `scripts/run_embed_elf.sbatch` and `scripts/run_benchmark_proposed.sbatch`
run a 5-minute background `tracking.publish()` and Drive `phase_2` sync loop on the compute node.

## Verified audit of colleague results

Auditing the colleague's 5-fold `TCGA-UCEC` benchmark (N = 474 patients) showed why HoVer-Net
merits inclusion alongside foundation-model embeddings:

| Trial | Configuration | Spearman (mean +/- SD) | Pearson r | AUROC (mean +/- SD) | AUPRC (mean +/- SD) |
|---:|---|---:|---:|---:|---:|
| T1 | HoVer-Net 20-d, default MLP | 0.2921 +/- 0.0214 | 0.3252 | 0.6893 +/- 0.0183 | 0.5708 +/- 0.0509 |
| T2 | Prov-GigaPath 768-d, default MLP | 0.3580 +/- 0.0694 | 0.3785 | 0.7250 +/- 0.0446 | 0.6101 +/- 0.0599 |
| T3 | Prov-GigaPath 768-d, PSO MLP | 0.3793 +/- 0.0459 | 0.3983 | 0.7232 +/- 0.0182 | 0.6331 +/- 0.0595 |
| T4 | Multimodal 788-d block-equalized fusion, default MLP | 0.3833 +/- 0.0499 | 0.4200 | 0.7349 +/- 0.0490 | 0.6498 +/- 0.0688 |
| T5 | Multimodal 788-d, PSO MLP (+ alpha_hover) | 0.3650 +/- 0.0567 | 0.4013 | 0.7171 +/- 0.0382 | 0.6111 +/- 0.0450 |
| T6 | Multimodal 788-d, ACO+PSO bilevel MLP | 0.3363 +/- 0.0497 | 0.3725 | 0.7005 +/- 0.0319 | 0.5978 +/- 0.0206 |
| T7 | Multimodal 788-d, ACO+PSO bilevel RBF-SVR | 0.3047 +/- 0.0890 | 0.3206 | 0.6750 +/- 0.0299 | 0.5389 +/- 0.0414 |

**Block-equalized fusion (T4) scored highest across all seven trials**, gaining +0.0253 Spearman,
+0.0415 Pearson, and +0.0398 AUPRC over standalone GigaPath (T2) with less than half the fold
variance on HoVer-Net. On held-out SHAP (`shap_modality_attribution.csv`), the 20 HoVer-Net features
carried 29.45% of total `|SHAP|` mass (65.01% in Fold 4), or 16.03x higher attribution per feature
than GigaPath, with 9 of the top 20 features coming from HoVer-Net (`hv_morph_bbox_w` #3,
`hv_morph_area` #4).

The colleague's T5 and T6 arms dropped below T4 because their inner CV early-stopped and scored on
the same inner validation fold while fitting the normaliser outside inner CV, collapsing T6 to 24.4
features per fold (1 stable feature across 5 folds). Our `InnerCV` refits `BlockNormalizer` strictly
inside each inner fold and holds out a separate 15% early-stopping slice inside each inner training
fold.
