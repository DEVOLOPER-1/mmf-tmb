# Proposed approach: ELF embeddings and nature-inspired search

The proposed method predicts continuous TMB from H&E alone. Each patient is represented by the
concatenated ELF slide vectors of five tile backbones (6,144 numbers). A small MLP maps that vector
to log10(TMB + 0.001). Nature-inspired algorithms choose which of the 6,144 features the head sees,
or which hyperparameters it trains with. Every variant is scored under Track D by
`mmf_tmb/evaluation.py`, next to CAMIL and DTFD-Cell.

## Inputs

| Backbone | ELF flag | Slide-vector width |
|---|---|---|
| UNI | `uni` | 1024 |
| CONCH v1.5 | `conch_v1_5` | 768 |
| Prov-GigaPath | `gigapath` | 1536 |
| Virchow2 | `virchow2` | 1280 |
| H-optimus-0 | `h0` | 1536 |

The ELF flag for CONCH v1.5 is `conch_v1_5`, but the embedding-store directory and the parquet
column prefix used by `data.py` and `embed_elf.py` is `conch` (the other four keys match their
flags). Keep the two consistent when staging slide vectors.

Access to all five checkpoints and the ELF aggregator is documented in `ELF_MODEL_ACCESS.md`. ELF
is GPL-3.0 and this repository is MIT, so ELF's inference scripts run outside the repository and
only their per-slide `.npy` outputs enter it. `scripts/embed_elf.py` mean-pools slides to patients
and writes one parquet (`patient_id` plus `<backbone>_<i>` columns). It stops if any of the 1,664
Track D patients lacks a vector for any backbone.

The five checkpoints total about 17 GB. On the cluster, point `HF_HOME` and `UTERUS_FEATURE_DIR` at
node-local `/tmp`; the home quota is 30 GB.

## Protocol

Folds, roles and scoring are the Track D contract, unchanged.

1. For each of the five development folds, the training rows are the other four folds. The
   pre-filter, the normaliser and every optimiser fitness call see those rows only.
2. The head early-stops on the 141 validation patients.
3. The held-out fold is predicted once.
4. The whole procedure is repeated on all 1,285 development patients and predicts the 238 CPTAC
   patients once.

Fitness is an inner five-fold CV on the training rows, in log space:

`F = MAE - 0.3 * Spearman + 0.05 * (selected / available)`

Inner folds are patient-level and stratified by TMB class and log-TMB quintile. Each inner fold
refits its own normaliser.

## Arms

| Arm | What is searched | Algorithm |
|---|---|---|
| `vanilla` | nothing, all 6,144 features | none |
| `filter` | nothing, top 1,024 by absolute Spearman | none |
| `fs_gwo`, `fs_gsk`, `fs_aco`, `fs_ga`, `fs_woa` | feature mask over the 1,024 | Grey Wolf, Gaining-Sharing Knowledge, Ant Colony, Genetic, Whale |
| `hp_pso` | hidden size, dropout, learning rate, weight decay | Particle Swarm |
| `bilevel_gwo` | mask and hyperparameters, alternating | Grey Wolf and Particle Swarm |
| `control_fs_random`, `control_hp_random` | same spaces | random search |

Every search gets the same number of fitness calls (600 by default). The pre-filter is part of
every searched arm, so `filter` is the baseline a search has to beat, and the random-search controls
show whether a gain comes from the algorithm or from searching at all. The pre-filter keeps the
top-k columns in each backbone block in proportion to block width, so no backbone is dropped by
construction.

## Code layout

```
mmf_tmb/nic/            one module per algorithm behind Optimizer.run(fitness)
  base.py               budget enforcement, SearchSpace, OptimizeResult
  binary/               gwo.py gsk.py aco.py ga.py woa.py
  continuous/pso.py
  random_search.py      the control
  bilevel.py            alternating mask / hyperparameter cycles
  registry.py           name to class
mmf_tmb/proposed/       data, normalize, head, fitness, pipeline, report, stats
scripts/embed_elf.py    per-slide ELF vectors to the patient parquet
notebooks/benchmarking/Proposed_ELF_NIC/elf_nic_benchmark.py   thin marimo front end
```

The optimisers know nothing about pathology. They receive a callable and a budget, so a new
algorithm is one file plus one line in `registry.py`.

## Running

```bash
uv sync --extra proposed --extra dev
pytest tests/ -q
UTERUS_HEADLESS=1 UTERUS_ELF_EMBEDDINGS=elf_patient_embeddings.parquet \
  marimo export html notebooks/benchmarking/Proposed_ELF_NIC/elf_nic_benchmark.py -o run.html
```

Each arm writes `patient_preds.csv`, `scores.json`, `fit_reports.json` and `run_manifest.json`
(split-file hash, embedding-file hash, seed, budget, git SHA) under `runs/proposed_elf_nic/<arm>/`.

## What the statistics can and cannot say

- With five folds the smallest two-sided Wilcoxon p-value is 0.0625, so the Holm-corrected pairwise
  test is descriptive. Judge arms by effect size and by the CPTAC bootstrap intervals.
- The Friedman test needs at least three arms.
- Selection stability (mean pairwise Jaccard across folds) and the share of selected features per
  backbone are reported next to accuracy, because a mask that changes every fold is not a finding.

## Differences from the colleague fork

The fork's search ideas are kept: node-wise ACO with a block-balanced heuristic, PSO over head
hyperparameters, alternating freeze-and-sync cycles, block-wise L2 equalisation. These are changed:

- Folds come from `splits/track_d.csv`, not a notebook-local `StratifiedKFold`.
- The cohort is 1,664 patients across five cohorts with an external CPTAC test, not 474 UCEC patients.
- HoVer-Net features are not used. They are absent for the other cohorts and the contract is H&E
  features from the shared tile corpus.
- Metrics come from `mmf_tmb/evaluation.py`, with patient-level bootstrap intervals.
- Algorithms live in `mmf_tmb/nic/` and are unit-tested, not defined inside the notebook.

The fork is fold-isolated and leak-proof within its own protocol (its normaliser, inner CV and
early stopping all fit on training rows only); the differences above are protocol-level, not
leakage. Its head recipe (Linear -> LayerNorm -> GELU -> Dropout -> Linear, Huber loss, full-batch
AdamW) is already matched by `mmf_tmb/proposed/head.py`. The fork's bilevel arm scored below its
unoptimized fused baseline (CV Spearman 0.336 vs 0.383), which is why every arm here gets an equal
fitness budget, a `filter` baseline it must beat, and matched random-search controls.
