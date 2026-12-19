# ELF slide-embedding pipeline (Track D, 10x)

This folder (`slide_npy`) holds the per-slide pooled embeddings produced by the ELF
foundation-model extraction stage of the TMB-regression benchmark. This document explains how
the embeddings are produced, where the code lives, the exact output formats and shapes, and what
happens next.

## 1. What is being computed

The proposed regressor is a shallow MLP that predicts `log10(TMB + 1e-3)` from one vector per
patient. That vector is built from five pathology foundation models (FMs). Each FM encodes a
slide's tiles into per-tile features; ELF's slide encoder then pools those tiles into a single
slide vector; the five slide vectors are concatenated (6,144-d) and mean-pooled across a
patient's slides. An optional 20-d HoVer-Net nuclear-morphology block can be appended (6,164-d).

The unit of work is a slide. Track D contains 2,003 slides from 1,664 patients. TCGA patients have
exactly one slide each, so the 1,426 TCGA slides are the 1,285 development and 141 validation
patients. The 577 CPTAC-UCEC slides come from 238 external-test patients, and 164 of those patients
have more than one slide. Counts are checked against `manifests/dataset_index.parquet` by
`scripts/elf_completeness.py`.

## 2. Pipeline stages

The launcher `scripts/run_embed_elf.sbatch` runs these stages on one GPU node (gpu1), in
resumable sub-batches of `SUB=20` slides:

1. **Stage tiles.** A cluster helper (not in this repository) downloads each slide's `tiles.tar` from the
   source Drive folder into a node-local cache (`/tmp/elf_tiles`). Resumable; 8 I/O workers
   (`STAGE_WORKERS`), independent of the single-GPU extraction.
2. **Extract tile features.** `scripts/extract_elf_tile_features.py --fm all` keeps all five FM
   encoders resident on the GPU (~7 GB fp16 total) and encodes every tile of a slide through each
   model, reading the tiles once. Writes one patch-feature h5 per slide per FM.
3. **ELF slide pooling.** ELF's `inference/extract_multiple_model_slide_embedding.py` (outside
   this repo, see §6) loads `elf_slide_encoder.pth` and pools each slide's patch features into one
   slide vector. Writes one slide h5 per slide per FM.
4. **Convert.** `scripts/elf_h5_to_npy.py` reads the ELF slide h5 (`features_dim`) and writes the
   per-slide `.npy` you see in this folder. Skips slides already converted.
5. **Upload + prune.** A cluster helper (not in this repository) pushes the new `.npy` to this Drive
   folder (size-dedup, resumable). The patch h5 and slide h5 are then pruned from node-local disk;
   the `.npy` store is the durable output.

Steps 2–5 repeat per sub-batch, so this folder fills every ~15 minutes rather than only at the end
of a chunk. A slide counts as done once its pooled `.npy` exists, which is what makes pruning safe
and the run resumable across jobs.

## 3. Modules to look for in the repo

| Path | Role |
| --- | --- |
| `mmf_tmb/elf_features/specs.py` | FM registry: HF repo, loader, input size, patch/slide widths, normalization. |
| `mmf_tmb/elf_features/encoders.py` | `load_encoder(fm)` — timm / TRIDENT loaders, fp16, eval transforms. |
| `mmf_tmb/elf_features/tiles.py` | Tile collection from `tiles.tar`, 10x 2x2 stitching, per-FM transforms. |
| `mmf_tmb/elf_features/io.py` | `write_patch_h5`, `read_elf_features_dim`, `elf_dir_to_npy` (h5 → npy). |
| `mmf_tmb/elf_features/drive.py` | Drive download helpers for staging. |
| `scripts/extract_elf_tile_features.py` | Tile encoding, `--fm all` resident mode, `--store-dir` skip logic. |
| `scripts/elf_h5_to_npy.py` | ELF slide h5 → per-slide `.npy`. |
| `scripts/embed_elf.py` | Assemble per-slide vectors into the patient-level parquet. |
| `scripts/run_embed_elf.sbatch` | The Slurm launcher orchestrating the sub-batch loop. |
| `mmf_tmb/proposed/data.py` | `BACKBONES` widths, log-TMB target, joins embeddings to the Track D split. |
| `mmf_tmb/proposed/pipeline.py` | The MLP head + per-fold training/evaluation. |
| `mmf_tmb/nic/` | Nature-inspired optimizers (GWO, GSK, ACO, GA, WOA, PSO, random search). |
| `manifests/dataset_index.parquet` | Patient → slide-key mapping used for assembly. |
| `splits/track_d.csv` | The frozen Track D split (development / validation / external_test). |

## 4. Output formats and shapes

### 4.1 Patch features (intermediate, node-local, pruned)

Path: `/tmp/elf_patch/<elf_flag>/track_d_10x/h5_files/<slide_key>.h5`. HDF5 datasets:

- `features`: float32 `[N_tiles, patch_dim]` — one row per tile.
- `coords`: int64 `[N_tiles, 2]` — tile coordinates.

`patch_dim` per FM: uni 1024, conch 768, gigapath 1536, virchow2 **2560**, h0 1536. Virchow2 is
written at its raw 2560 width (class token concatenated with the mean of the register tokens);
ELF reduces it to 1280 internally.

### 4.2 ELF slide output (intermediate, node-local, pruned)

Path: `/tmp/elf_slide/<elf_flag>_elf/<slide_key>.h5`. HDF5 datasets written by ELF's
`extract_multiple_model_slide_embedding.py`:

- `features_dim` float32 `[1, slide_dim]` — attention-pooled in the backbone's native space (the "ensemble" vector),
- `features` float32 `[1, 768]` — the same attention pooled in the interpolate→LayerNorm 768-d space,
- `attention_weights` float32 `[1, 1, N_tiles]` — the ABMIL attention over the tiles.

The HPC converter reads only `features_dim` (§6.3). The Molab notebook's dual-output version stores both
embedding outputs (§4.5).

### 4.3 Per-slide npy (this Drive folder, durable)

Path: `slide_npy/<fm>/<slide_key>.npy` (features_dim). A single float32 vector of shape `(slide_dim,)`:

| FM (`<fm>`) | ELF flag (`<elf_flag>`) | slide_dim |
| --- | --- | --- |
| uni | uni | 1024 |
| conch | conch_v1_5 | 768 |
| gigapath | gigapath | 1536 |
| virchow2 | virchow2 | 1280 |
| h0 | h0 | 1536 |

`<slide_key>` is the slide identifier from the manifest (e.g.
`CPTAC-UCEC__C3L-00771__096888052320` or a TCGA barcode). One file per slide per FM; a slide is
complete when all five exist.

### 4.4 Patient-level parquet (final, produced at the end)

`scripts/embed_elf.py` mean-pools a patient's slide vectors per FM, then concatenates the five
blocks in `BACKBONES` order (uni, conch, gigapath, virchow2, h0):

- Shape: one row per patient, `patient_id` + 6,144 feature columns named `<fm>_<i>`
  (`uni_0 … uni_1023`, `conch_0 … conch_767`, `gigapath_0 …`, `virchow2_0 … virchow2_1279`,
  `h0_0 … h0_1535`).
- 1024 + 768 + 1536 + 1280 + 1536 = **6,144**. With HoVer-Net appended: 6,164 (`hv_*` columns).
- Fails closed if any labelled Track D patient lacks any backbone.
- Written to `work/elf/elf_patient_embeddings_10x.parquet` and uploaded by a cluster helper (not in this repository).

The model target is `y = log10(TMB + 1e-3)`; the inverse is `max(0, 10**y - 1e-3)`. The fixed
clinical TMB-high cutoff is 10 mut/Mb (never tuned).

### 4.5 Second output — `features_768` (dual-output store)

The `ELFSlideEncoder` forward returns `(features_dim, features_768, attention)`. Both embedding
outputs are stored for every slide:

- per slide: `slide_npy/<fm>/<slide_key>.npy` (features_dim, `(slide_dim,)`) and
  `slide_npy_768/<fm>/<slide_key>.npy` (features_768, `(768,)`);
- per patient: `elf_patient_embeddings_10x.parquet` (features_dim concat, **6,144-d**) and
  `elf_patient_embeddings_10x_768.parquet` (features_768 concat, 5 × 768 = **3,840-d**, columns
  `<fm>_0 … <fm>_767` per backbone in `FM_ORDER`), same mean-pool-per-backbone rule, each with a
  `<stem>.sha256` sidecar.

The Molab notebook (`notebooks/molab/TCGA_UCEC_ELF_Molab.py`) writes both outputs; the cluster
path writes `features_dim` by default and both with `scripts/elf_h5_to_npy.py --out-dir-768`
(`scripts/embed_elf.py --mode 768` for the 3,840-d parquet). `scripts/run_finish_elf_768.sbatch`
used that path on gpu1 (2026-12-19) to complete the 25 CPTAC slides the Molab run had left
missing in `slide_npy_768` (all five backbones).

A (slide, fm) pair counts as done only when both outputs exist on Drive. The paper's ensemble is
the `features_dim` concatenation (6,144-d); the 768-d output is the shared interpolated space in
which the ABMIL attention is computed.

## 5. The five backbones

| FM | HF repo | Loader | Input px | patch_dim | slide_dim | Normalization |
| --- | --- | --- | --- | --- | --- | --- |
| uni | MahmoodLab/UNI | timm | 224 | 1024 | 1024 | ImageNet |
| conch | MahmoodLab/conchv1_5 | TRIDENT `conch_v15` | 448 | 768 | 768 | ImageNet |
| gigapath | prov-gigapath/prov-gigapath | timm | 256→224 | 1536 | 1536 | ImageNet |
| virchow2 | paige-ai/Virchow2 | timm | 224 | 2560 | 1280 | ImageNet |
| h0 | bioptimus/H-optimus-0 | timm | 224 | 1536 | 1536 | H0 mean/std |

All five are gated HF repos; access is granted for the cluster account. CONCH v1.5 uses TRIDENT's
author-recommended encoder (ViT-L/16 at 448 px with an attentional pooler) and requires the
encoder's own `eval_transforms`; it runs under fp16 autocast. The loaders and transforms are
centralized in `encoders.py` / `specs.py` so the extraction matches each model's published recipe.

## 6. How the features get into ELF

ELF (`lilab-stanford/ELF`) is GPL-3.0; this repo is MIT. To keep the licenses separate, no ELF
code is copied into the repo. ELF lives at `~/ELF` on the cluster and is invoked as an external
step:

1. The repo extracts tile features with the HF encoders and writes patch h5 with a `features`
   dataset `[N_tiles, patch_dim]` — exactly the input ELF expects.
2. ELF's `extract_multiple_model_slide_embedding.py` reads those h5, runs
   `preprocess_patch_features` (which performs the virchow2 2560→1280 reduction), and feeds the
   tile set to the slide encoder (`elf_slide_encoder.pth`).
3. The slide encoder is an attention pooling model: `model(x[1,N,C], lens)` returns
   `features_dim [1, slide_dim]` (the pooled slide vector), a 768-d vector
   (`features_768`), and attention weights over the tiles. The converter writes `features_dim` by
   default and both outputs with `--out-dir-768` (§4.5).
4. The repo converts the pooled outputs to per-slide `.npy` here.

So the handoff is the patch-feature h5: the repo produces them, ELF pools them, the repo consumes
the pooled result. The only ELF artifact used is the pretrained slide-encoder checkpoint.

## 7. Field of view (10x)

The source tiles are 256×256 at 0.5 µm/px (20x). The default `FOV=10x` stitches 2×2 of these tiles
into a 256 µm field, downsampled to 256×256 at 1.0 µm/px (dataset `track_d_10x`). This matches the
field of view ELF's slide encoder was pretrained on and cuts single-GPU compute roughly 4× versus
encoding raw 20x tiles (`FOV=20x`, dataset `track_d`). The stitching lives in `tiles.py`.

## 8. Verification and remaining stages

- Per-slide completeness, per backbone and per output, against the frozen index:

  ```
  PYTHONPATH=. python scripts/elf_completeness.py --store <dir containing slide_npy/ and slide_npy_768/>
  ```

- Sanity check of `features_768` against `features_dim` for a few slides (cosine, norm, finiteness):

  ```
  PYTHONPATH=. python scripts/elf_sanity_check.py --dim-dir <dir>/slide_npy/conch --768-dir <dir>/slide_npy_768/conch --slides <slide_key> ...
  ```

- Patient-level assembly (`scripts/embed_elf.py`) and the NIC benchmark (`mmf_tmb/proposed/pipeline.py`)
  run after both outputs are complete for every slide. Stage order and budgets are in
  `docs/PROPOSED_APPROACH.md`.

## 9. Logs

`extraction_log.jsonl` is an append-only record of per-slide extraction calls. It is not a
completeness record: a slide with no line is not necessarily missing, and a line does not prove both
outputs were written. Records on Drive store numeric fields as strings (`"sec": "45.9"`, `"n_patches": "1132"`, and `"fms"`
as a string list). The molab notebook writes JSON numbers and lists. No tracked code produces the
string form, so its writer is unidentified (TODO(verify)). Parse with `float()` and `int()`, and
derive completeness from the files on disk.

## 10. Current run layout

- Compute: gpu1, one A100 MIG `1g.20gb` slice per job (account cap), QOS allows one running job.
- Node-local stores on gpu1 `/tmp`: `elf_tiles` (staged tiles), `elf_patch` (transient patch h5),
  `elf_slide` (transient slide h5), `elf_store` (durable per-slide npy, mirrored here).
- Drive: `phase_2/Proposed_ELF_NIC_TrackD/embeddings/slide_npy/<fm>/` (this folder) for per-slide
  vectors; the patient parquet and benchmark artifacts land in `Proposed_ELF_NIC_TrackD` at the end.
- Progress: a cluster dashboard (not in this repository) served over a Cloudflare tunnel; the headline counts cumulative
  pooled npy (min across the five FMs), with patch h5 shown separately as in-flight.
