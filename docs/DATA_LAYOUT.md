# Data layout

Nothing here is in git. Sizes are the current ones on Drive.

```
uterus_tmb_data/
├── cbioportal/
│   ├── ucec_tcga_pan_can_atlas_2018/          clinical, TMB, MSI, subtype tables
│   └── ucec_tcga_pan_can_atlas_2018.tar.gz    1.0 GB, the original download
├── cohort_manifests/
│   ├── 00_MANIFEST_INDEX.md                   which file is which
│   ├── 01_tier0_ucec_wsi_eligible.txt         1,348 slides, 1,054.0 GB
│   ├── 02_tier0_ucec_maf_masked.txt           519 files, 0.19 GB
│   ├── 03_tier0_ucec_maf_annotated_extra.txt  302 files, 2.87 GB
│   ├── 10..13, 20..23, 30..31                 UCS, CPTAC, CESC, OV, pan-cancer
│   ├── 14_cptac_clinical.tsv
│   ├── 15_cptac_idc_sm_tumor.csv              577 IDC series, 113.5 GB
│   ├── 16_cptac_idc_sm_normal.csv             270 series, 45.1 GB
│   ├── 40..44_cohort_T*.tsv                   GDC portal exports, one per tier
│   └── zenodo_5320076/                        annotation archives, one per cohort
└── processed/
    ├── dataset_index.parquet                  77,652 B. one row per patient
    ├── rnaseq/
    │   ├── expression_counts.npy              117,923,168 B. float32 [486, 60660]
    │   ├── expression_tpm.npy                 117,923,168 B. float32 [486, 60660]
    │   ├── samples.parquet                    25,518 B. row to patient and sample id
    │   ├── genes.parquet                      483,124 B. column to gene id and name
    │   ├── raw/                               486 original STAR .tsv files
    │   └── raw_star_counts.tar                2.05 GB. the same files in one archive
    └── wsi_tiles/
        └── tile256_mpp0.50_jpg95_tum50/       geometry and filters in the folder name
            ├── tiling_config.json             parameters plus a SHA-1 fingerprint
            ├── slide_registry.parquet         one row per slide
            └── slides/<COHORT>__<PATIENT>__<SLIDE>/
                ├── tiles.tar                  kept tiles, JPEG q95, <x>_<y>.jpg
                ├── tile_index.parquet         every candidate with QC metrics and tar offsets
                ├── rejected_samples.tar       up to 8 rejects per reason, for eyeballing
                ├── thumbnail.jpg              QC overlay: green kept, red artifact, blue non-tumour
                └── slide_meta.json            written last, so its presence means done
```

## Notes on reading it

`slide_meta.json` is the completion marker. A slide without one is either unfinished or failed,
and the notebook will redo it. `tile_index.parquet` keeps level-0 `(x, y)` for every tile and the
byte offset into `tiles.tar`, so a single tile can be read with a `seek` instead of extracting the archive.

Tiles are stored per slide rather than per patient because a patient can end up with more than one
slide. The patient id and cohort are in the folder name and in `slide_registry.parquet`.

`dataset_index.parquet` is the join point: TMB, MSI scores, molecular subtype, survival, the
`tumor_annotated` flag, the RNA row index, and the slide folder. Read it first.
