# Notebooks

Each file is a marimo app. Numbering is the order a run goes in.

| File | Does | State |
|---|---|---|
| `01_wsi_tiling.py` | builds the job list from the manifests, downloads each slide, tiles and QC-filters it, writes `tiles.tar` plus `tile_index.parquet`, uploads, deletes the source | working, tested on one CPTAC series end to end |
| `proposed_protocol_v1.py` | runs Protocol v1 outer-fold optimizer search, refits, isolated internal/external evaluation, and plain-table reporting from precomputed ELF/HoVer-Net features | offline/headless runner |
| `02_features.py` | tile features for the MIL and tabular heads | not written |
| `03_baselines.py` | the fixed regressor set on the assembled design matrix | not written |
| `04_selection.py` | gene and pathology feature selection, the comparison the meeting settled on | not written |

Run them from the repo root so the relative config paths resolve:

```bash
marimo edit notebooks/01_wsi_tiling.py
```

Run the Protocol v1 experiment headlessly from precomputed local artifacts:

```bash
UTERUS_HEADLESS=1 python notebooks/proposed_protocol_v1.py \
  --track D --source-root /path/to/uterus_tmb_data \
  --elf-path /path/to/elf_embeddings \
  --hovernet-features-path /path/to/hovernet.parquet \
  --out-dir /scratch/protocol-v1/run
```

The same options are available to `marimo run notebooks/proposed_protocol_v1.py -- ...`.
Without a HoVer-Net path the runner selects the ELF-only five-block mode.

Notebooks that import `mmf_tmb` list it in their PEP 723 metadata as
`mmf-tmb @ git+https://github.com/DEVOLOPER-1/mmf-tmb@<commit>`. The package is not on PyPI;
cloud runners such as molab install the inline dependencies from that block. When something in
`mmf_tmb/` changes, bump that commit in the notebook headers.

The replication notebooks read the Track D split and the dataset index from `UTERUS_SPLIT_FILE`
and `UTERUS_INDEX_FILE` when those are set (cluster launchers do this). If they are not set, the
config cell looks for `splits/track_d.csv` and `manifests/dataset_index.parquet` next to the
notebook or its parent, and otherwise downloads both from the repository on GitHub at a pinned
commit into `<work_dir>/repo_files` (molab has no checkout). The Drive authorization cell asks
for `GOOGLE_OAUTH_CLIENT_ID` and `GOOGLE_OAUTH_CLIENT_SECRET` only when no cached credentials
exist at `~/.config/pydata/pydata_google_credentials.json`.

Batch runs read their config from `$UTERUS_CONFIG` and use `marimo export html` (see the
runbook in `docs/`). Configuration keys are the ones in `configs/hpc.example.json`:

| Key | Meaning |
|---|---|
| `cohorts` | which sources to process: `TCGA-UCEC`, `TCGA-UCS`, `TCGA-CESC`, `TCGA-OV`, `CPTAC-UCEC`, `PAN-CANCER` |
| `storage` | `local folder (HPC)`, `Google Drive (Molab)`, or the local laptop option |
| `overwrite` | `skip existing (resume)` or `overwrite existing` |
| `slide_limit` | cap on slides this run, 0 for no cap |
| `max_gb` | stop before this many GB of downloads, 0 for no cap |
| `workers` | slide workers. Capped at 8 on the cluster |
| `time_budget_hours` | stop cleanly before the wall clock runs out |
| `gdc_processes` | parallel `gdc-client` downloads |
| `dashboard_every` | slides between `dashboard.html` pushes |
