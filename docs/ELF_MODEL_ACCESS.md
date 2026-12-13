# ELF model access and inventory

`lilab-stanford/ELF` ensembles 5 pathology tile foundation models through 1 pretrained slide-level ABMIL aggregator (`luoxd96/ELF`), making 6 Hugging Face repositories in total. Checked on `2026-12-12` under Hugging Face account `seeker20th`: **all 6 models are unlocked** (`luoxd96/ELF` is open and ungated, and all 5 tile foundation models are granted with repository files downloadable).

## Model inventory and access status

In `inference/extract_multiple_model_slide_embedding.py`, `VALID_FMS` defines five active tile encoders: `uni`, `gigapath`, `h0`, `virchow2`, and `conch_v1_5`. The slide encoder `ELFSlideEncoder` (`inference/model.py`) interpolates per-patch embeddings (`C` in `{768, 1024, 1280, 1536}`) to `embed_dim=768`, applies `LayerNorm(768)`, and runs an 8-head gated `BatchedABMIL` pooling block producing `features_dim [1, C]`, `features_768 [1, 768]`, and `attention_weights [1, 1, N]`.

| Model | ELF flag and role | Embedding dim | Hugging Face repository | License | Status on 2026-12-12 |
|---|---|---|---|---|---|
| ELF Slide Encoder | Slide ABMIL aggregator (`elf_slide_encoder.pth`, 622 kB) | `C` and `768` | https://huggingface.co/luoxd96/ELF | GPL-3.0 | **Open / Ungated** |
| Prov-GigaPath | `--fm gigapath` tile encoder (`5.31 GB` repo) | `1536` | https://huggingface.co/prov-gigapath/prov-gigapath | Apache-2.0 | Granted |
| H-optimus-0 | `--fm h0` tile encoder (`4.54 GB` repo) | `1536` | https://huggingface.co/bioptimus/H-optimus-0 | Apache-2.0 | Granted |
| UNI | `--fm uni` tile encoder (`1.21 GB` repo) | `1024` | https://huggingface.co/MahmoodLab/UNI | CC-BY-NC-ND-4.0 | Granted |
| CONCH v1.5 | `--fm conch_v1_5` ViT-L/16 CoCa vision tower (`1.23 GB` repo) | `768` | https://huggingface.co/MahmoodLab/conchv1_5 | CC-BY-NC-ND-4.0 | Granted |
| Virchow2 | `--fm virchow2` tile encoder (`2560` CLS+mean averaged to `1280`; `5.05 GB` repo) | `1280` | https://huggingface.co/paige-ai/Virchow2 | CC-BY-NC-ND-4.0 | Granted |

Virchow2 outputs 2560-d embeddings that ELF reduces via `0.5 * (x[..., :1280] + x[..., 1280:2560])` before slide pooling, giving a concatenated five-backbone slide vector of `6144` dimensions (`1024 + 768 + 1536 + 1280 + 1536`). Three other tools mentioned in `lilab-stanford/ELF` are not part of the five-encoder ensemble: `phikon_v2` appears only on a commented-out line in `pretrain/pretrain_attention_weight_multiple_model.py`, `CLAM` (`mahmoodlab/CLAM`) is used only for WSI patching in ELF's own preprocessing scripts, and `CHIEF` (`hms-dbmi/CHIEF`) plus `TITAN` (`MahmoodLab/TITAN`) are comparison baselines in `evaluation/`.

## Browser session log

All checks were run through the browser on `2026-12-12` while signed into Hugging Face as `seeker20th`. No GitHub Releases or Zenodo links exist in `lilab-stanford/ELF` (`README.md` only links Google Drive folders with pre-extracted EBRAINS patch features and evaluation slide embeddings).

1. Inspected `https://github.com/lilab-stanford/ELF` (`README.md`, `inference/model.py`, `inference/extract_multiple_model_slide_embedding.py`, `inference/extract_multiple_model.sh`, and `pretrain/pretrain_attention_weight_multiple_model.py`).
2. Verified `https://huggingface.co/luoxd96/ELF` is open and ungated, with `elf_slide_encoder.pth` (622 kB), `modeling_elf.py`, `config.json`, and `requirements.txt` downloadable directly.
3. Accepted the click-through repository agreement on `https://huggingface.co/prov-gigapath/prov-gigapath`, which unlocked the `5.31 GB` repository immediately.
4. Paused on the four remaining gated models (`bioptimus/H-optimus-0`, `MahmoodLab/UNI`, `MahmoodLab/conchv1_5`, `paige-ai/Virchow2`) because all four required personal and institutional form fields.
5. After the user submitted the `bioptimus/H-optimus-0` form, re-verified all six repositories. `bioptimus/H-optimus-0` showed `"Gated model · You have been granted access to this model"` with `/tree/main` (`4.54 GB`) unlocked, while `MahmoodLab/UNI`, `MahmoodLab/conchv1_5`, and `paige-ai/Virchow2` remained unsubmitted, so those three pages were opened in separate tabs.
6. After the user filled and submitted the `MahmoodLab/UNI`, `MahmoodLab/conchv1_5`, and `paige-ai/Virchow2` forms, re-verified both the model cards and `/tree/main` for all three. Each model card displayed `"Gated model · You have been granted access to this model"`, and each `/tree/main` listing had no gating form and unlocked files (`1.21 GB`, `1.23 GB`, and `5.05 GB`).

## Operational notes for mmf-tmb

Any Track D experiment using ELF in `mmf-tmb` stays bound to the rules in `AGENT.md` and `docs/EVALUATION_PROTOCOL.md`:

- **H&E-only input and fixed splits:** Only tile images enter each backbone (for `conch_v1_5`, only the vision tower runs, with no text or RNA inputs). Patient splits come strictly from `splits/track_d.csv`, CPTAC-UCEC stays untouched until final evaluation, and scoring runs through `mmf_tmb/evaluation.py` at the fixed 10 mut/Mb cutoff.
- Per-backbone feature passes: Each encoder maps the same tiled slides into a separate embedding store before ELF slide pooling, just as CAMIL (RetCCL) and DTFD-Cell (CLAM `resnet50_baseline`) keep separate feature directories. `inference/extract_multiple_model.sh` also accepts subsets via the `FMS` environment variable for ablation runs.
- Cluster authentication and storage: Export a read-scoped `HF_TOKEN` for `seeker20th` on Slurm compute nodes, and point both `HF_HOME` and `UTERUS_FEATURE_DIR` at node-local `/tmp`. The five tile foundation model repositories total `17.34 GB` (`5.31 + 4.54 + 1.21 + 1.23 + 5.05 GB`), which combined with per-slide tile embeddings exceeds the 30 GB NFS home quota.
- Licensing separation: `mmf-tmb` is MIT (`LICENSE`), whereas `luoxd96/ELF` is GPL-3.0 and `UNI`, `conchv1_5`, and `Virchow2` are CC-BY-NC-ND-4.0 (non-commercial academic use only, no weight redistribution). Keep downloaded weights out of git and call ELF scripts externally rather than copying GPL-3.0 code into the MIT `mmf_tmb` package.
