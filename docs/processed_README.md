# processed/: tiled whole-slide images for uterine and gynaecological cohorts

Outputs of the tiling pipeline in `notebooks/01_wsi_tiling.py` (pipeline v7). Every slide comes
from a public source: GDC for the TCGA cohorts, NCI Imaging Data Commons for CPTAC. Nothing here
is patient-identifying beyond the public case identifiers.

Counts in this document were measured on 2026-12-04 from each slide's `slide_meta.json` on Drive,
not copied from the manifests. Numbers in older versions of this file came from the v6 run and no
longer describe the folder.

How these slides are divided into training, validation and test sets is specified in
`SPLIT_PROTOCOL.md`, with the patient-level assignments in `splits/`.

## Inventory

| cohort | source | slides | patients | tiles | tile payload | slides with a tumor mask |
|---|---|---:|---:|---:|---:|---:|
| TCGA-UCEC | GDC, SVS | 545 | 545 | 3,126,434 | 186.2 GB | 492 |
| TCGA-OV | GDC, SVS | 590 | 590 | 2,422,196 | 115.2 GB | 106 |
| CPTAC-UCEC | IDC, DICOM SM | 577 | 238 | 1,481,013 | 73.9 GB | 0 |
| TCGA-CESC | GDC, SVS | 307 | 307 | 1,327,641 | 79.9 GB | 267 |
| TCGA-UCS | GDC, SVS | 57 | 57 | 885,314 | 51.8 GB | 0 |
| **total** | | **2,076** | **1,737** | **9,242,598** | **507.0 GB** | **865** |

Tile payload is the sum of `tar_bytes` from each `slide_meta.json`. Drive reports folder usage
separately and counts block overhead, so the two figures differ slightly.

The 545 TCGA-UCEC slides are two runs: 486 tiled in 2026-10 by the v6 script, 59 tiled again in
v7. The 486 have an older `slide_meta.json` schema that lacks `slide_key`, `cohort`, `reader` and
`source_backend`; the rebuild below fills those from the folder name.

## Layout

```
processed/
├── dataset_index.parquet            one row per patient: tiles, labels, paths
├── dataset_index_slides.parquet     one row per slide: geometry, QC, counts, patient TMB
├── tiling_config.json               settings used for this tile set, plus fingerprint
├── rnaseq/                          TCGA-UCEC STAR counts (v6, 486 patients)
│   ├── expression_counts.npy        float32 [486, 60660]
│   ├── expression_tpm.npy           float32 [486, 60660]
│   ├── samples.parquet              row index to patient and GDC file id
│   ├── genes.parquet                column index to gene id, name, type
│   └── raw_star_counts.tar          original GDC TSV files
├── progress.json                    last run's live counters
├── status.txt                       one-line summary plus a per-cohort line
├── dashboard.html                   static snapshot of the same numbers
└── wsi_tiles/tile256_mpp0.50_jpg95_tum50/
    └── slides/<slide_key>/
        ├── tiles.tar                kept tiles, JPEG q95
        ├── tile_index.parquet       every candidate tile with QC metrics
        ├── rejected_samples.tar     up to 8 rejects per reason, for visual audit
        ├── thumbnail.jpg            QC overlay: green kept, red artifact, blue non-tumor
        └── slide_meta.json          written and uploaded last: the completion marker
```

`slide_key` is `<COHORT>__<patient>__<source id>`, for example
`CPTAC-UCEC__C3L-00006__096623456220`. The 486 v6 UCEC folders use the bare patient id instead.

## What a slide folder contains

`tiles.tar` is an uncompressed USTAR archive of 256x256 JPEG tiles named `<x>_<y>.jpg`, where x
and y are level-0 pixel coordinates. `tile_index.parquet` has one row per candidate tile:
coordinates, the QC metrics used to judge it, `kept`, `reject_reason`, and `tar_offset` plus
`tar_nbytes` for the tiles that made it into the archive. Those two offsets allow random access to
a single tile with one `seek`.

`slide_meta.json` records the geometry and provenance for the slide: `width0`, `height0`,
`mpp0`, `mpp_source`, `objective_power`, `level`, `level_ds`, `read_px`, `step0`, `tile_px`,
`target_mpp`, `effective_mpp`, `n_candidates`, `n_kept`, `n_rejected`, `rejected_by_reason`,
`tar_bytes`, `seconds`, `reader` (`openslide` or `dicom`), `source_backend`, `source_id`,
`tumor_annot_status`, `tumor_annotated` and `config_fingerprint`. The fingerprint is the SHA-1
prefix of the full `TilingConfig` and is the authoritative record of which settings produced the
slide.

## How the pipeline runs

The notebook is a marimo app that works both interactively and headless. Headless runs read a
JSON config from `--config` or `$UTERUS_CONFIG`:

```json
{
  "cohorts": ["CPTAC-UCEC", "TCGA-UCEC", "TCGA-UCS", "TCGA-CESC", "TCGA-OV"],
  "storage": "Google Drive (Molab)",
  "drive_root_id": "<shared data folder id>",
  "overwrite": "skip existing (resume)",
  "workers": 5,
  "work_dir": "/tmp/uterus_scratch",
  "dashboard_every": 5,
  "prune_empty_folders": false
}
```

On the MOHESR cluster:

```
sbatch ~/uterus_tmb/scripts/run_compute.sbatch ~/uterus_tmb/configs/full.json
```

The batch script builds a Python 3.12 environment with `uv` in `/tmp`, exports the notebook with
`marimo export html`, and starts a Cloudflare quick tunnel so the dashboard is reachable while the
job runs. Slides and tars live in node-local `/tmp`; only the five output files per slide and the
progress files go to Drive.

Resume works on one rule: a slide is skipped when its `slide_meta.json` exists. That file is
written before its upload and uploaded last, so a crash leaves a folder without it and the slide
is retried. Do not write `slide_meta.json` by hand.

Two details matter when re-running:

- `workers` is capped at the Slurm core count. Each worker handles one slide at a time.
- IDC downloads are serialised with a file lock. Concurrent `idc-index` downloads from several
  workers deadlock, so only one runs at a time; tiling still proceeds in parallel.

## Loading the data

```python
import polars as pl, numpy as np, io, tarfile
from PIL import Image

idx = pl.read_parquet("dataset_index.parquet")
row = idx.filter(pl.col("patient_id") == "C3L-00006").row(0, named=True)

sidx = pl.read_parquet(f"{row['slide_dirs']}/tile_index.parquet").filter(pl.col("kept"))
t = sidx.row(0, named=True)
with open(f"{row['slide_dirs']}/tiles.tar", "rb") as fh:
    fh.seek(t["tar_offset"])
    tile = np.asarray(Image.open(io.BytesIO(fh.read(t["tar_nbytes"]))).convert("RGB"))
```

Copy a `tiles.tar` to local disk before training on it. Random reads over the Drive mount are
slow enough to starve a data loader.

## Labels

Labels sit on the patient and are repeated on every slide row, so a tile loader can read pixels and
target from one record.

| cohort | patients | labelled | TMB basis | unlabelled |
|---|---:|---:|---|---:|
| TCGA-UCEC | 545 | 534 | PanCanAtlas 517, GDC recount 17 | 11 |
| TCGA-CESC | 307 | 298 | PanCanAtlas 291, GDC recount 7 | 9 |
| TCGA-OV | 590 | 537 | PanCanAtlas 523, GDC recount 14 | 53 |
| TCGA-UCS | 57 | 57 | PanCanAtlas 57 | 0 |
| CPTAC-UCEC | 238 | 238 | CPTAC WES MAF recount 238 | 0 |

1,664 of 1,737 patients carry a label, which covers 2,003 of the 2,076 slides.

Three bases are in play, and `tmb_estimator` names the one used for each row:

- `tcga_pancan_atlas_2018(TMB_NONSYNONYMOUS)`, 1,388 patients. Consortium MC3 calls over the
  consortium's own callable territory. Pulled from the cBioPortal study API and checked against the
  previous UCEC table: all 474 overlapping values match to six decimals.
- `tcga_gdc_masked_maf_30Mb`, 38 patients. These are cases added to TCGA after the 2018 atlas, so
  they have no PanCanAtlas row. Counted from the GDC masked MAF (MuTect2) as non-synonymous
  variants divided by an assumed 30 Mb territory.
- `cptac_wes_masked_maf_30Mb`, 238 patients. Same recount on CPTAC WES MAFs, one aliquot per
  patient taken by maximum non-synonymous count rather than summed, since some patients have two.

The 38 GDC rows are 2.7% of the TCGA patients. Mixing them with the atlas rows puts two callers in
one column, so a model trained on `tmb` without filtering can pick up caller behaviour. Either
restrict to `tmb_estimator == "tcga_pancan_atlas_2018(TMB_NONSYNONYMOUS)"`, or recompute every
cohort on the GDC basis and accept that the values will shift away from published PanCanAtlas
numbers.

73 patients carry no label: 11 TCGA-UCEC, 9 TCGA-CESC, 53 TCGA-OV. They have no WES in public data,
so no TMB can be derived without new sequencing.

TMB distribution per cohort, for a quick plausibility check:

| cohort | median | maximum | share at or above 10 mut/Mb |
|---|---:|---:|---:|
| TCGA-UCEC | 2.53 | 861.9 | 35.8% |
| CPTAC-UCEC | 2.35 | 508.7 | 35.3% |
| TCGA-CESC | 2.83 | 379.2 | 10.4% |
| TCGA-UCS | 1.57 | 122.4 | 3.5% |
| TCGA-OV | 1.87 | 63.4 | 0.9% |

The UCEC and CPTAC figures agree closely on the clinical threshold, which is the expected result
for two uterine cohorts. OV is a serous cancer with few mutations per megabase, so its 0.9% is
normal rather than a defect.

## Known gaps

- Tumor masks exist for 865 of 2,076 slides. Coverage is 90% for TCGA-UCEC, 87% for TCGA-CESC and
  18% for TCGA-OV. TCGA-UCS and CPTAC-UCEC have none: the CPTAC annotation release is radiology
  (CT/MR/PT RTSTRUCT), not pathology.
- Slides without a mask are tiled across the whole tissue foreground and flagged
  `tumor_annotated = false`. They are usable, but their tiles include stroma and normal glands.
- Tile counts per slide range from 3 to 36,435, median 3,175. Some slides are near-empty; check
  `n_kept` before treating a slide as informative.
- Only TCGA-UCEC has RNA-seq matrices here. The other cohorts need their own expression pull
  before a multimodal model can use them.
- Slide-level rejection is not uniform across scanners. `rejected_by_reason` in each
  `slide_meta.json` shows what was dropped.

## Regenerating the index

`scripts/rebuild_dataset_index.py` in the pipeline repo rebuilds both parquet files from the
`slide_meta.json` files under `wsi_tiles/.../slides/`, joins the UCEC labels from the v6 index and
the CPTAC labels from the GDC MAF files, and writes `tiling_config.json`. Run it after a large
tiling run; it takes a few minutes because it reads one small file per slide.

`slide_registry.parquet` is no longer written. It dates from the v6 script (2026-10-30) and is
superseded by `dataset_index_slides.parquet`. It is kept in place for reference only.
