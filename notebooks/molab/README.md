# Molab GPU notebooks

Standalone marimo notebooks that run a stage of the Track D pipeline on a hosted Molab GPU
sandbox (NVIDIA RTX PRO 6000 Blackwell), interoperating with the HPC pipeline through the
shared Google Drive feature store.

## TCGA_UCEC_ELF_Molab.py

The ELF five-foundation-model slide-embedding stage (`mmf_tmb/elf_features` +
`scripts/{extract_elf_tile_features,elf_h5_to_npy,embed_elf,upload_elf_embeddings}.py`) ported to
the tested Molab transport: marimo-UI Drive OAuth, thread-local Drive v3 helpers, shard prefetch,
atomic write then immediate upload, listing-based resume. Semantics match the HPC stage: same FM
recipes, same 10x 2x2 stitching, same patch-h5 / slide_npy layout, same BACKBONES order and widths
(uni 1024, conch 768, gigapath 1536, virchow2 1280, h0 1536 = 6,144), same role ordering, same
fail-closed patient assembly.

Outputs land at the same Drive path the HPC uploader writes:
`phase_2/Proposed_ELF_NIC_TrackD/embeddings/slide_npy/<fm>/<SLIDE_FOLDER>.npy`, plus
`elf_slide_completeness.csv`, `elf_patient_embeddings_10x.parquet` and `extraction_log.jsonl`.

### Running alongside the HPC pipeline (no re-extraction, no collision)

A slide/fm is done once its pooled npy exists on Drive. The notebook enforces this at three
layers: a full startup listing, a re-list every `resume_check_every_n` slides, and a fresh
per-(slide, fm) Drive probe immediately before each GPU pass. The HPC side's done-check is local
(`/tmp/elf_store`), so `scripts/sync_elf_store.py` (run periodically inside the live HPC job by
`scripts/elf_store_sync_loop.sh`) pulls the shared Drive npy into that store, making the HPC
extract skip the Molab account's finished work. Set `role_order=external-first` on the Molab
account so it takes the CPTAC tail while the HPC chain works development-first from the head;
the two frontiers stay apart and the done-set interlock covers the rest.

### Headless / agent-driven launch

Set `ELF_MOLAB_CONFIG` to a JSON file of settings (merged over the form defaults) to run without
the interactive form. This is how a marimo pair / MCP driver launches it on a GPU sandbox.

### Licensing

The notebook embeds two third-party files verbatim as compressed bitstrings:
`lilab-stanford/ELF inference/model.py` (GPL-3.0) and `mahmoodlab/TRIDENT conchv1_5.py`
(CC-BY-NC-ND-4.0, with one documented mechanical import shim). The ELF-pooling portion therefore
inherits GPL-3.0 and the CONCH portion is non-commercial; keep this notebook out of any MIT-only
redistribution of the repository. The five tile-FM weights are gated and downloaded from Hugging
Face into the session-local cache; they are never copied to Drive. The Google OAuth client is an
installed-app (desktop) client. Its secret is not committed (the repo's secret-scanning push
protection blocks it); paste it into the settings form's `gdrive_client_secret` field for first-run
Drive consent, or set `GDRIVE_CLIENT_SECRET` for headless runs. Once consent completes the
credentials are cached at `~/.config/pydata/pydata_google_credentials.json` and the field can be
left empty.
