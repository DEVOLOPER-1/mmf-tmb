# Manifest index: pipeline inputs

Folder renamed from `tcga/` to **`cohort_manifests/`** and files renumbered so the order matches the
enrichment tiers. All counts and byte sizes were summed from the GDC/IDC file records on 2026-12-03.

## What to read first

| File | Why |
|---|---|
| `00_MANIFEST_INDEX.md` | this file |
| `HPC_RUNBOOK.md` | how to submit on MOHESR-HPC, with timing arithmetic |
| `run_pipeline.sbatch` | the Slurm wrapper |
| `hpc_config.example.json` | copy to `hpc_config.json`, edit, submit |
| `00_annotation_registry.json` | written by the notebook: per-cohort annotation availability |
| `zenodo_5320076/` | cached annotation ZIPs (one per TCGA cohort) |

## WSI + label manifests

| File | Contents | Rows | Size | Source |
|---|---|---|---|---|
| `01_tier0_ucec_wsi_eligible.txt` | TCGA-UCEC slides, patients with a usable MAF | 1,348 | 1,054.0 GB | GDC |
| `02_tier0_ucec_maf_masked.txt` | TCGA-UCEC masked MAF | 519 | 0.19 GB | GDC |
| `03_tier0_ucec_maf_annotated_extra.txt` | annotated MAF for the 32 patients masked lacks | 302 | 2.87 GB | GDC |
| `10_tier1_ucs_wsi.txt` | TCGA-UCS slides | 154 | 162.4 GB | GDC |
| `11_tier1_ucs_maf.txt` | TCGA-UCS masked MAF | 57 | ~0 | GDC |
| `12_cptac_maf_masked.txt` | CPTAC-3 uterus masked MAF | 265 | 0.066 GB | GDC |
| `13_cptac_maf_aggregated.txt` | CPTAC-3 uterus aggregated MAF | 265 | 0.251 GB | GDC |
| `14_cptac_clinical.tsv` | CPTAC grade / stage / T / N / age | 241 | n/a | GDC |
| `15_cptac_idc_sm_tumor.csv` | IDC `HE tumor` series, MAF-positive patients | 577 series | 113.5 GB | IDC |
| `16_cptac_idc_sm_normal.csv` | IDC `HE normal` series | 270 series | 45.1 GB | IDC |
| `20_tier2_cesc_wsi.txt` / `21_tier2_cesc_maf.txt` | TCGA-CESC | 604 / 289 | 314.5 GB / 0.02 GB | GDC |
| `22_tier2_ov_wsi.txt` / `23_tier2_ov_maf.txt` | TCGA-OV | 1,481 / 482 | 470.0 GB / 0.01 GB | GDC |
| `30_tier3_pancancer_wsi.txt` | BRCA+COAD+READ+GBM+LUAD+LUSC+PAAD+UCEC | 12,194 | 5,455.8 GB | GDC |
| `31_tier3_pancancer_maf.txt` | same projects, masked MAF | 3,940 | 0.46 GB | GDC |

All GDC manifests carry the `id / filename / md5 / size / state` header; feed them to
`gdc-client download -m`. IDC CSVs are **not** gdc-client manifests. Pass the `SeriesInstanceUID`
column to `idc_index.IDCClient().download_from_selection(...)`; `download_from_manifest` silently
downloads nothing with them.

## Cohort audit trail

`40_cohort_T0_UCEC.tsv`, `41_cohort_T1_UCS.tsv`, `42_cohort_T2_CESC.tsv`, `43_cohort_T2_OV.tsv`,
`44_cohort_T3_PANCANCER.tsv`: case UUIDs exported from the GDC portal, verified identical to the generated
definitions. These record which cases each manifest covers.

## Tumour annotations

See `ANNOTATIONS_INDEX.md` in the annotations folder. Headline: Zenodo 5320076 ships 23 cohort ZIPs, so
CESC (87.6% of patients) and pan-cancer (85.7%) are annotated too, not only UCEC (92.1%). OV is only
18.0% and UCS has no ZIP at all.

## Corrections made this round

1. **Manifests were headerless.** Fixed. Every GDC manifest now starts with the column header, which both
   `gdc-client` and the notebook require.
2. **"Only UCEC has annotations" was wrong.** Zenodo 5320076 has 23 cohorts; the notebook now fetches the
   ZIPs each selected cohort needs.
3. **The folder layout changed** (`tcga/` -> `cohort_manifests/`, numbered files). The notebook auto-detects
   the new name and still falls back to `tcga/` for older copies.
