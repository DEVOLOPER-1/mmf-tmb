# Tumour annotations: the real inventory

**Correction to an earlier note in this folder.** I previously wrote that only TCGA-UCEC had pathology
tumour annotations. That was wrong: Zenodo 5320076 is *"Manual tumor annotations in TCGA"* and ships
**23 cohort ZIPs**, not one. Verified from the Zenodo API on 2026-12-03.

## What the record contains

`https://zenodo.org/records/5320076`, doi 10.5281/zenodo.5320076, CC BY 4.0, Loeffler & Kather.
Files: `SKCM BLCA BRCA CESC CRC ESCA GBM HNSC KIRC KIRP LGG LIHC LUAD LUSC OV PAAD PCPG PRAD SARC STAD
THCA THYM UCEC` (23 ZIPs).

There is **no `UCS` ZIP**, and CPTAC is not a TCGA cohort, so neither has a pathology tumour mask.

## Coverage against our manifests (patient level, measured)

Per-slide coverage understates this badly because a patient's extra `DX2…DX8` slides are unannotated but
their `DX1` usually is. Patient-level numbers:

| Cohort | Patients in manifest | Annotated | Coverage |
|---|---|---|---|
| TCGA-UCEC | 544 | 501 | **92.1%** |
| TCGA-CESC | 307 | 269 | **87.6%** |
| TCGA-OV | 590 | 106 | **18.0%** |
| TCGA-UCS | 57 | 0 | 0% |
| PAN-CANCER (8 projects) | 4,107 | 3,518 | **85.7%** |

Consequences for the experiment design:

- **CESC is now a usable annotated sibling cohort**: 88% of patients have a mask, same organ
  system, same annotation protocol. It is a stronger Tier-2 asset than OV.
- **OV should not be used for tumour-filtered training.** At 18% coverage the annotated subset is a biased
  sample of 106 patients; use it tissue-only, or drop it. Do not report OV numbers as if they shared the
  UCEC selection rule.
- **UCS stays tissue-only.** State that in the paper; it is also the honest hard-transfer test.

## Format (identical across all 23 ZIPs, verified)

QuPath multi-ring export: repeated `X_base,Y_base` header blocks, level-0 pixel coordinates.

| ZIP | CSVs | Empty | Unparseable | Median outlines | Median tile-boxes |
|---|---|---|---|---|---|
| UCEC | 566 | 13 | 0 | 2 | 1,358 |
| CESC | 279 | 2 | 0 | 2 | 0 |
| OV | 107 | 0 | 0 | 4 | 1,737 |
| BRCA | 1,133 | 22 | 0 | 1 | 0 |
| CRC | 625 | 13 | 0 | 1 | 0 |
| GBM | 860 | 47 | 0 | 3 | 0 |
| LUAD | 539 | 0 | 0 | 1 | 0 |
| LUSC | 323 | 0 | 0 | 1 | 0 |
| PAAD | 209 | 17 | 0 | 4 | 0 |

Two operational notes learned the hard way:

1. The ZIPs contain macOS resource forks under `__MACOSX/` (`._*.csv`). These are binary and make the
   parser raise. Skip any path containing `__MACOSX` or whose basename starts with `._`; the notebook
   does this and counts unparseable files separately instead of aborting.
2. UCEC and OV carry thousands of 4-vertex axis-aligned rectangles, which the annotator used as
   "consistency tiles", alongside the real outlines. Taking rectangles as tumour area inflates the mask. The parser separates
   them into `tile_boxes` and only rasterises true outlines.

## How the notebook uses them

`TCGA-UCEC → UCEC.zip`, `TCGA-CESC → CESC.zip`, `TCGA-OV → OV.zip`,
`PAN-CANCER → UCEC+BRCA+CRC+GBM+LUAD+LUSC+PAAD.zip`. Each ZIP is cached on Drive under
`cohort_manifests/zenodo_5320076/`, parsed once, and merged into one barcode→outlines dict. A slide whose
barcode has no usable outline falls back to tissue-only filtering and is tagged
`tumor_annot_status = no_annotation` in its `slide_meta.json`, so the two selection rules never get mixed
silently.
