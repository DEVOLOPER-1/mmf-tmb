# mmf-tmb

Multi-model fusion for continuous tumor mutational burden regression from endometrial cancer
whole-slide images.

This repository holds the preprocessing code and the cohort manifests for a study on predicting
TMB in TCGA-UCEC. Slides are tiled and quality-filtered, RNA-seq counts are assembled into
aligned matrices, and both modalities join one row per patient.

Team: Youssef Mohamed and Mohamed Mourad, Zewail City of Science and Technology.
Course: DSAI 305.

## Data

No data is stored in this repository, and running the code does not download data into it.

Every slide, tile shard, expression matrix and checkpoint lives outside git: on the shared Drive
folder, or in the public archives listed below. The repository tracks 18 files and 0.1 MB. The
`.gitignore` rejects the file types those artefacts use, so a slide or a matrix cannot be
committed by accident.

What the pipeline reads, and where it comes from:

| Input | Source | Access |
|---|---|---|
| Diagnostic H&E slides (`.svs`) | GDC, project `TCGA-UCEC` | open, no dbGaP token |
| STAR gene counts (`.tsv`) | GDC, harmonized GRCh38 / GENCODE v36 | open |
| CPTAC uterus slides (DICOM) | NCI Imaging Data Commons, collection `cptac_ucec` | open |
| Tumour outlines | Zenodo 5320076, doi 10.5281/zenodo.5320076 | CC BY 4.0 |
| TMB, MSI, molecular subtype | cBioPortal, `ucec_tcga_pan_can_atlas_2018` | open |

Outputs are written to a directory named in the run configuration, which defaults to
`~/uterus_tmb_data`, outside the repository. `docs/DATA_LAYOUT.md` describes the tree they land in.

## What runs

| Piece | State |
|---|---|
| `notebooks/01_wsi_tiling.py` | runs. 256 px tiles at 0.5 µm/px, four QC stages, tumour-outline filter, resumable |
| DICOM slides (CPTAC) | runs. Same notebook, different reader |
| Tumour annotations | runs. Nine Zenodo cohort archives wired in |
| Slurm submission | runs. `scripts/run_pipeline.sbatch`, 8 workers, wall-clock budget, progress files |
| Baselines and models | not in this repository yet |
| RNA-seq assembly | matrices are built and on Drive; the notebook that produced them is not here |

## Pipeline

1. Build the job list from the GDC and IDC manifests in the cohort folder.
2. For each slide: download, detect tissue on a 2048 px thumbnail, cut 256 px tiles at
   0.5 µm/px, run four QC stages, keep the tiles inside the pathologist outline, write one
   `tiles.tar` plus one `tile_index.parquet`, upload, then delete the source image.
3. Join the surviving slides to TMB, MSI, subtype and survival in `dataset_index.parquet`.

The four stages are tumour region (`tumor_frac >= 0.50`), slide mask (HSV saturation on a
median-blurred thumbnail), tile content (`tissue_frac >= 0.50`) and artifacts (pen ink, folds,
focus, edge density, contrast). Every candidate tile is logged with its metrics, so thresholds
can be re-tuned without downloading a slide again.

## Layout

```
notebooks/   marimo apps. the working code
configs/     run configuration, one file per machine class
scripts/     Slurm wrapper
docs/        runbook, manifests, annotation coverage, data layout, meeting notes
```

Everything is a marimo app, so there is no importable package and no `main.py`. A notebook runs
directly and takes its configuration from a JSON file.

## Quick start

```bash
uv sync
marimo edit notebooks/01_wsi_tiling.py
```

For a batch run the configuration path goes in `$UTERUS_CONFIG`:

```bash
cp configs/hpc.example.json configs/hpc.json
UTERUS_CONFIG=configs/hpc.json marimo export html notebooks/01_wsi_tiling.py -o run.html
```

`marimo run` is not used here. It starts a server and waits for a browser, so nothing executes on
a scheduler. `marimo export` runs every cell and exits.

## Cohort

486 patients have one diagnostic slide, one STAR count file and a non-synonymous TMB value. 476
of the 486 slides carry a pathologist outline; the other ten fall back to tissue-only filtering
and are flagged `tumor_annotated = false` in `slide_meta.json`. The wider manifest holds 1,348
eligible TCGA-UCEC slides for work that wants the extra diagnostic slides. `docs/MANIFESTS.md`
lists every manifest with its row count and byte size.

## Citation

If you use this code, cite the software record in `CITATION.cff`. The manuscript is in
preparation. The annotation dataset should be cited as Loeffler and Kather (2021), doi
10.5281/zenodo.5320076.

## License

MIT. See `LICENSE`.
