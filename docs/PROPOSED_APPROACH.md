# Proposed approach: ELF embeddings, HoVer-Net fusion, and nature-inspired search

The proposed method predicts continuous TMB from H&E slides alone. Each patient is represented by
concatenated ELF slide vectors from five tile backbones (6,144 features), with optional 20-d
HoVer-Net nuclear morphology features derived from the same H&E tile corpus (6,164 features total).
A compact MLP maps that representation to a configurable transformed TMB target (`log1p` by
default, or `log10_eps`). Nature-inspired algorithms select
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
view). The source tiles are 256 px at 0.50 um/px (20x, 128 um field of view). The 2,003 Track D slides
contain 8,926,677 tiles in total (sum of `n_tiles` over the 1,664 Track D patients in the index). `scripts/extract_elf_tile_features.py` defaults to `--fov 10x`, stitching
adjacent 2x2 tiles into 512x512 canvases and downsampling to 256x256 at 1.0 um/px (`track_d_10x`).
That matches ELF's pretrained field of view and cuts patch count and single-GPU compute roughly 4x,
while `--fov 20x` (`track_d`) remains available without colliding with cached 20x files.

ELF is GPL-3.0 and this repository is MIT, so ELF's slide pooling runs outside the repository.
`scripts/embed_elf.py` reads per-slide `.npy` or `.h5` (`features_dim`) vectors, mean-pools slides
to patients via `manifests/dataset_index.parquet`, and fails closed if any split patient lacks any
backbone.

HoVer-Net 20-d nuclear features (5 PanNuke cell-type proportions plus 15 polygon contour morphology
means) are derived solely from H&E nuclear segmentation, so they comply with the H&E-only contract.
`mmf_tmb/proposed/hovernet.py` and `scripts/assemble_hovernet.py` assemble them from the Drive folder
named by `UTERUS_HOVERNET_FOLDER_ID` (`cell_features.csv`, `<barcode>/cell_vec.json`, or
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
4. Final refit trains and early-stops on development patients only, predicts the 141 `validation`
   patients, and predicts the 238 `CPTAC-UCEC` external test patients once. External predictions
   use the median threshold calibrated from the outer training-fold inner-OOF predictions.

Inner-CV fitness defaults to organ-centered training targets and macro-averaged within-cohort
validation metrics. `search_objective="ucec_only"` scores validation rows only in TCGA-UCEC while
keeping pooled development training; `"pooled_stratified"` retains the pooled ablation formula:

`F = mean(inner MAE) - 0.3 * mean(inner Spearman) + lambda * (selected FM / available FM)`

All three objectives use development patients only; validation and CPTAC rows are excluded from
inner folds and threshold calibration. Fixed TMB-high reporting remains at 10 mut/Mb, with
Youden and max-F1 thresholds calibrated from training-side inner OOF predictions.

`InnerCV` evaluates candidate populations in parallel via `torch.bmm` (`fit_predict_batched`),
evaluating `pop x inner_k` compact MLPs together with per-member early stopping on a pre-split
85/15 inner training partition.
The head uses Huber loss (`delta=1`) by default, with MSE available as an ablation. Search bounds
are hidden width `{16, 32, 64, 128, 256}`, dropout `[0.05, 0.70]`, learning rate
`[10^-4.5, 10^-2]`, weight decay `[10^-7, 1]`, and (when HoVer-Net is present)
`alpha_hover` `[0.1, 10]`.

## Benchmark arms

`PRIMARY_ARMS` selects the literature-upgraded variants as the default benchmark suite, while all
base algorithms remain registered in `ARMS` and `mmf_tmb/nic/registry.py` for direct variant
comparison via `UTERUS_ARMS` or the notebook selector.

| Arm | Search space | Algorithm |
|---|---|---|
| `vanilla` | none, all features | default MLP |
| `filter` | none, within-cohort top 1,024 (+ all 20 HoVer-Net if present) | default MLP |
| `transfer_l2sp` | none, organ-centered warm-start + L2-SP onto UCEC | two-stage MLP |
| `fs_imowoa`, `fs_emofs`, `fs_aga`, `fs_bgwo2`, `fs_agsk`, `fs_aco` | binary mask over pre-filtered columns (primary suite) | IMOWOA, EMOFS-FFH, AGA, bGWO2, AGSK, MMAS-ACO |
| `fs_woa`, `fs_ga`, `fs_gwo`, `fs_gsk` | binary mask (base comparators) | vanilla WOA, GA, bGWO1, GSK |
| `control_fs_random` | binary mask | random search |
| `hp_pso`, `hp_gwo`, `hp_agsk`, `hp_gsk` | hidden, dropout, lr, weight decay (plus `alpha_hover`) | PSO, GWO, AGSK (primary), GSK |
| `control_hp_random` | continuous head space | random search |
| `bilevel_imowoa`, `bilevel_agsk`, `bilevel_bgwo2`, `bilevel_emofs`, `bilevel_aco` | stateful alternating mask and hyperparameters (primary suite) | IMOWOA/bGWO2/EMOFS/ACO + PSO; AGSK + AGSK |
| `bilevel_gwo`, `bilevel_gsk` | stateful alternating mask and hyperparameters (base comparators) | bGWO1/GSK + PSO |
| `hovernet_only` | none, 20-d HoVer-Net block only (when provided) | default MLP |

Every searched arm gets exactly the same fitness budget (600 evaluations by default) and minimum feature
support (`min_features=8`); bilevel stages distribute any remainder to earlier stages. With
HoVer-Net present, binary chromosomes cover FM columns only and all 20 HoVer-Net columns remain
included outside the sparsity penalty. Multi-objective variants (`imowoa`, `emofs`) decompose the already
evaluated scalar fitness into `(MAE - 0.3 * Spearman, selected / available)` with zero extra model
fits, keeping evaluation counts identical across every arm. Bilevel runs keep persistent optimiser
instances across cycles so ACO pheromones, Pareto archives, and PSO velocities carry forward
without regressing past the global incumbent.

## Algorithm variants and citations

Single-objective wrappers on high-dimensional pathology features often collapse onto one noisy
subset or stagnate under fixed mutation rates. **Each primary feature-selection arm uses a
published multi-objective, adaptive, or crossover variant** while keeping its base algorithm
available in `mmf_tmb/nic/registry.py`. Every arm writes its resolved bibliographic records into
`run_manifest.json` from `mmf_tmb/nic/citations.py`.

| Registry key | Variant | Key upgrade over base form | Citation |
|---|---|---|---|
| `imowoa` | IMOWOA | Bi-objective Pareto archive (`priority_set_1, 2, ...`), crowding-distance truncation, diverse leader roulette selection | Sharma, R., Sharma, K. & Bala, M. *Scientific Reports* 14, 25163 (2024). `doi:10.1038/s41598-024-75842-y` |
| `woa` | Vanilla binary WOA | Single-leader encircling and spiral baseline comparator | Mirjalili, S. & Lewis, A. *Adv. Eng. Softw.* 95, 51-67 (2016). `doi:10.1016/j.advengsoft.2016.01.008` |
| `emofs` | Two-stage EMOFS-FFH | Cardinality box constraint (`#F <= CF`), multi-run coarse Pareto search, Frequent Features Histogram (FFH) subspace refinement | Asilian Bidgoli, A., Rahnamayan, S., Dehkharghanian, T., Riasatian, A. & Tizhoosh, H. R. *IEEE Trans. Evol. Comput.* 27(1), 52-66 (2023). `doi:10.1109/TEVC.2022.3178299`; Deb, K. & Jain, H. *IEEE Trans. Evol. Comput.* 18(4), 577-601 (2014). `doi:10.1109/TEVC.2013.2281535` |
| `aga` | Adaptive GA | Linearly increasing mutation schedule, rank-scaled roulette selection, double-point/uniform crossover, top-2 elitism, optional filter seeding | Roy, A., Saha, P., Gautam, N., Schwenker, F. & Sarkar, R. *Scientific Reports* 15, 4803 (2025). `doi:10.1038/s41598-025-86362-8`; Do, D. T. et al. *Scientific Reports* 12, 13412 (2022). `doi:10.1038/s41598-022-17707-w` |
| `ga` | Standard binary GA | Tournament selection, uniform crossover, fixed `1/D` bit flips | Holland, J. H. *Adaptation in Natural and Artificial Systems*, MIT Press (1992). `doi:10.7551/mitpress/1090.001.0001` |
| `bgwo2` | Crossover binary GWO | Independent per-leader binary moves, fitness-weighted 3-leader stochastic crossover, cosine decay, personal-best memory | Emary, E., Zawbaa, H. M. & Grosan, C. *Neurocomputing* 172, 371-381 (2016). `doi:10.1016/j.neucom.2015.06.083`; Hu, P., Pan, J.-S. & Chu, S.-C. *Knowledge-Based Systems* 195, 105746 (2020). `doi:10.1016/j.knosys.2020.105746` |
| `gwo` | Base GWO / bGWO1 | Continuous alpha/beta/delta pack averaging | Mirjalili, S., Mirjalili, S. M. & Lewis, A. *Adv. Eng. Softw.* 69, 46-61 (2014). `doi:10.1016/j.advengsoft.2013.12.007` |
| `agsk` | Adaptive GSK (binary & continuous) | Self-adaptive 4-setting `(Kf, Kr)` pool, heterogeneous per-individual `k_i`, `p = 0.05` senior partition, Linear Population Size Reduction | Mohamed, A. W., Hadi, A. A., Mohamed, A. K. & Awad, N. H. *IEEE CEC*, 1-8 (2020). `doi:10.1109/CEC48606.2020.9185901`; Agrawal, P., Ganesh, T. & Mohamed, A. W. *Neural Comput. Appl.* 33, 5989-6008 (2021). `doi:10.1007/s00521-020-05375-8` |
| `gsk` | Base GSK (binary & continuous) | Fixed `kf = 0.5, kr = 0.9, k = 10` junior/senior knowledge sharing | Mohamed, A. W., Hadi, A. A. & Mohamed, A. K. *Int. J. Mach. Learn. Cybern.* 11, 1501-1529 (2020). `doi:10.1007/s13042-019-01053-x` |
| `aco` | Node-wise MMAS-ACO | Bounded pheromones with within-cohort block-equalized Spearman heuristic | Stutzle, T. & Hoos, H. H. *Future Gener. Comput. Syst.* 16(8), 889-914 (2000). `doi:10.1016/S0167-739X(00)00043-1` |
| `pso` | Inertia-clamped PSO | Velocity-clamped continuous hyperparameter swarm | Kennedy, J. & Eberhart, R. *Proc. ICNN'95* 4, 1942-1948 (1995). `doi:10.1109/ICNN.1995.488968`; Shi, Y. & Eberhart, R. *Proc. IEEE ICEC*, 69-73 (1998). `doi:10.1109/ICEC.1998.699146` |
| `random` | Random search control | Matched-budget uniform sampling | Bergstra, J. & Bengio, Y. *JMLR* 13(10), 281-305 (2012). `doi:10.5555/2188385.2188395` |

The hybrid filter-then-wrapper design follows Almugren & Alshamlan (2019, *IEEE Access* 7,
78533-78548, `doi:10.1109/ACCESS.2019.2922987`). Supervised linear projection methods such as OKEN
(Oskouei et al. 2025, *Bioengineering* 12(7), 733, `doi:10.3390/bioengineering12070733`) were
reviewed and left out of the discrete mask arms because dense projection matrices mix backbones and
nuclear features, removing direct per-feature SHAP attribution.

## Code layout

```
mmf_tmb/nic/            modular optimisers behind Optimizer.run(fitness)
  base.py               BudgetedFitness (with evaluate_batch), repair_mask
  pareto.py             non-dominated sorting, crowding distance, roulette leader selection
  citations.py          structured bibliographic metadata and DOIs per optimiser key
  binary/               imowoa.py emofs.py aga.py bgwo2.py agsk.py aco.py gwo.py gsk.py ga.py woa.py
  continuous/           pso.py gwo_cont.py gsk_cont.py agsk_cont.py
  random_search.py      matched budget controls
  bilevel.py            stateful alternating mask / hyperparameter cycles
  registry.py           name-to-class lookup
mmf_tmb/proposed/       data, hovernet, normalize, head, fitness, pipeline, report, stats, explain
scripts/                extract_elf_tile_features.py, embed_elf.py, assemble_hovernet.py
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
