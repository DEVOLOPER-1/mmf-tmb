# mmf-tmb

Predicting continuous tumor mutational burden (TMB) from endometrial cancer whole-slide images,
with a leakage-free replication benchmark of two published MIL models.

The input is an H&E image and the target is a number (mutations per megabase). No other modality
enters a model: no RNA, no gene expression. TMB labels come from public whole-exome data and are
used only as targets.

Team: Youssef Mohamed and Mohamed Mourad, Zewail City of Science and Technology.
Course: NIC (Nature Inspired Computation), a continuation of DSAI 305.

## What this repository contains

The preprocessing pipeline, the cohort and split contract, and faithful replications of two
image-only TMB models, all scored under one splitting protocol:

| Model | Reference | Features | Aggregation |
|---|---|---|---|
| CAMIL | Nahhas et al. 2024 | RetCCL ResNet50, 2048-d | attention MIL + auxiliary classifier |
| DTFD-Cell | Zhang et al. 2025 | CLAM `resnet50_baseline`, 1024-d | double-tier MIL |

Each model keeps its own architecture, loss, optimizer, and hyperparameters. What is shared is the
data partition and the scoring, so a difference in a metric comes from the model rather than the
split. The two models use different feature extractors and do not share a feature store.

The headline protocol is Track D: fit on 1,285 TCGA development patients (UCEC, CESC, OV, UCS),
early-stop on 141 validation patients, then score 238 CPTAC-UCEC patients once. CPTAC is never used
for fitting or model selection. `docs/SPLIT_PROTOCOL.md` defines all tracks;
`docs/EVALUATION_PROTOCOL.md` defines the metrics and leakage controls.

## Technology

Python 3.12, managed with `uv` (locked in `uv.lock`). Notebooks are `marimo` apps, not Jupyter.
Deep learning is PyTorch (CUDA). Dataframes are `polars`. Feature extractors are RetCCL and CLAM
(`resnet50_baseline`). Metrics and patient-level bootstrap CIs are in `mmf_tmb/evaluation.py`
(NumPy, no sklearn dependency for the rank metrics). Experiment telemetry goes to Trackio (a static
Hugging Face Space). Batch runs use Slurm; the cluster wrappers are kept on disk but untracked.

## Data

No data is stored here, and running the code does not download data into the repository. Slides,
tile shards, indexes, and checkpoints live outside git. `.gitignore` rejects the file types those
artefacts use, so a slide or a matrix cannot be committed by accident. The one exception is
`manifests/dataset_index.parquet`, the small authoritative map of which slides were tiled.

| Input | Source | Access |
|---|---|---|
| Diagnostic H&E slides (`.svs`) | GDC, projects TCGA-UCEC / CESC / OV / UCS | open, no dbGaP token |
| CPTAC uterus slides (DICOM) | NCI Imaging Data Commons, collection `cptac_ucec` | open |
| Tumour outlines | Zenodo 5320076, doi:10.5281/zenodo.5320076 | CC BY 4.0 |
| TMB, MSI, subtype (labels only, never inputs) | cBioPortal `ucec_tcga_pan_can_atlas_2018`; GDC/CPTAC recounts | open |

Outputs are written to the directory named in the run config (default `~/uterus_tmb_data`), outside
the repository. `docs/DATA_LAYOUT.md` describes the tree.

## Pipeline

1. Build the job list from the GDC and IDC manifests in `manifests/`.
2. Per slide: download, detect tissue on a 2048 px thumbnail, cut 256 px tiles at 0.5 µm/px, run four
   QC stages, keep tiles inside the pathologist outline, write one `tiles.tar` plus one
   `tile_index.parquet`, upload, then delete the source image.
3. Join surviving slides to TMB, MSI, and subtype in `dataset_index.parquet`.
4. Embed tiles with each model's extractor, then fit and score under Track D.

The four QC stages are tumour region (`tumor_frac >= 0.50`), slide mask (HSV saturation on a
median-blurred thumbnail), tile content (`tissue_frac >= 0.50`), and artifacts (pen ink, folds,
focus, edge density, contrast). Every candidate tile is logged with its metrics, so thresholds can
be re-tuned without re-downloading a slide.

## Layout

```
mmf_tmb/     shared package: cohort, splits, evaluation, tracking, progress
notebooks/   marimo apps: tiling, CAMIL replication, DTFD replication
splits/      track_d.csv, the patient-level split contract
manifests/   cohort manifests + dataset_index.parquet
scripts/     make_splits.py, rebuild_dataset_index.py
docs/        split protocol, evaluation protocol, data layout, manifests, annotations
tests/       unit tests for the shared package
configs/     cohort configs + machine-config examples
```

HPC orchestration (Slurm wrappers, the progress dashboard, cluster runbooks) is kept on disk but
untracked; it is infrastructure, not part of the replication. See `AGENT.md`.

## Quick start

```bash
uv sync
make check          # compile notebooks + marimo check
pytest tests/
```

Open a notebook interactively:

```bash
marimo edit notebooks/01_wsi_tiling.py
```

For a batch run, point `$UTERUS_CONFIG` at a config and export (export executes every cell and
exits; `marimo run` waits for a browser and executes nothing on a scheduler):

```bash
cp configs/hpc.example.json configs/hpc.json
UTERUS_CONFIG=configs/hpc.json marimo export html notebooks/01_wsi_tiling.py -o run.html
```

Regenerate the split and the index:

```bash
python scripts/make_splits.py --index manifests/dataset_index.parquet --out splits/ --seed 20261206
python scripts/rebuild_dataset_index.py
```

## Cohort

2,076 tiled slides across 1,737 patients; 1,664 carry a TMB label. Track D uses 1,285 development
patients (208 TMB-high), 141 validation, and 238 CPTAC-UCEC external patients (84 TMB-high).
TCGA-OV and TCGA-UCS are train-only: too few TMB-high patients to evaluate. `docs/MANIFESTS.md`
lists every manifest with its row count; `docs/SPLIT_PROTOCOL.md` gives the per-cohort label counts.

## Citation

If you use this code, cite the software record in `CITATION.cff`. The manuscript is in preparation.
Cite the annotation dataset as Loeffler and Kather (2021), doi:10.5281/zenodo.5320076. The two
replicated models are cited in `docs/EVALUATION_PROTOCOL.md`.

## License

MIT. See `LICENSE`.
