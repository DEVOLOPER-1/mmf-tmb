# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.13.0",
#     "torch>=2.1",
#     "torchvision",
#     "timm==1.0.32",
#     "einops",
#     "huggingface-hub==2.8.0",
#     "safetensors",
#     "numpy",
#     "polars",
#     "h5py==3.16.0",
#     "pillow",
#     "fsspec==2026.9.0",
#     "gdrive-fsspec==0.4.1",
#     "universal-pathlib==0.3.11",
#     "google-api-python-client==2.204.1",
#     "google-auth-oauthlib==1.6.0",
#     "pydata-google-auth==1.10.0",
# ]
# ///
#
# TCGA-UCEC · ELF 5-foundation-model slide embeddings — standalone marimo notebook
# for Molab's NVIDIA RTX PRO 6000 Blackwell (4 vCPUs / 160 GB container RAM).
#
#   marimo edit TCGA_UCEC_ELF_Molab.py          (or `marimo run …`)
#
# Standalone re-implementation of the HPC ELF extraction stage of DEVOLOPER-1/mmf-tmb
# (docs/ELF_EMBEDDING_PIPELINE.md + mmf_tmb/elf_features/* + scripts/extract_elf_tile_features.py
# + scripts/elf_h5_to_npy.py + scripts/embed_elf.py), following the same molab architecture as
# the tested TCGA_UCEC_HoverNet_Molab.py (marimo-UI Drive OAuth, thread-local Drive v3 helpers,
# shard prefetch, atomic write → immediate upload, listing-based resume sets).
#
# For each Track D slide, on the same pre-tiled Drive shards
# (uterus_tmb_data/processed/wsi_tiles/tile256_mpp0.50_jpg95_tum50/slides/<SLIDE_FOLDER>/tiles.tar,
# kept tiles as <x>_<y>.jpg at 0.5 µm/px), this notebook:
#
#   1. authorizes Google Drive once through the marimo UI OAuth cell (pydata-google-auth
#      compatible cache) and Hugging Face once with a token that has the five gated
#      pathology repos granted (account `seeker20th` per docs/ELF_MODEL_ACCESS.md),
#   2. runs a PREFLIGHT before any extraction: GPU + VRAM probe, scratch disk check,
#      Drive cohort/tile-shard discovery, HF gated-access probe for all 6 repos
#      (5 tile FMs + luoxd96/ELF), runtime-module compilation, and the first full
#      listing of the remote done-set,
#   3. prefetches slides' tiles.tar 4 ahead onto the scratch dir with a
#      ThreadPoolExecutor(max_workers=4) and deletes each local tiles.tar immediately
#      after its tiles are materialized (kept tiles decoded straight out of the tar —
#      tile_index.parquet is not needed for ELF),
#   4. stitches 2×2 kept 20x tiles into 10x (256 µm FoV) 256 px patches
#      (default FOV=10x, dataset track_d_10x — matches upstream ELF pretraining),
#   5. encodes the slide's patches through each pending foundation model, with all
#      encoders resident on the GPU (fp16; ~7 GB — recipes pinned per HF model cards),
#   6. pools each slide's patch features through the pretrained ELF slide encoder
#      (luoxd96/ELF `elf_slide_encoder.pth`): interpolate → LayerNorm → 8-head gated
#      ABMIL, with Virchow2's 2560-d patch features reduced 2560 → 1280 exactly as
#      ELF's preprocess_patch_features does. ONE forward returns BOTH slide outputs:
#        features_dim  [1, C]   attention-weighted mean in the native FM space
#                               (C = uni 1024 · conch 768 · gigapath 1536 · virchow2 1280 · h0 1536)
#        features_768  [1, 768] the same attention pooled in the interpolated 768-d space
#   7. checkpoints BOTH slide npy to Drive IMMEDIATELY (atomic local write → resumable
#      update-in-place upload) and prunes the transient patch h5:
#        slide_npy/<fm>/<SLIDE_FOLDER>.npy       features_dim  (native width)
#        slide_npy_768/<fm>/<SLIDE_FOLDER>.npy   features_768 (768-d)
#   8. assembles the two patient-level parquets (embed_elf.py convention): one row per
#      patient, `patient_id` + <fm>_<i> columns in BACKBONES order, fail-closed:
#        elf_patient_embeddings_10x.parquet      6,144-d = features_dim concat
#        elf_patient_embeddings_10x_768.parquet  3,840-d = features_768 concat (5 × 768)
#
# Output destination (Drive): …/nature_inspired_project/phase_2/Proposed_ELF_NIC_TrackD/embeddings/
#   ├── README.md                              folder map, output shapes, file listing, how to load
#   ├── slide_npy/<fm>/<SLIDE_FOLDER>.npy      features_dim, float32 (C,) — HPC uploader layout
#   ├── slide_npy_768/<fm>/<SLIDE_FOLDER>.npy  features_768, float32 (768,)
#   ├── elf_patient_embeddings_10x.parquet     6,144-d patient-level (features_dim concat)
#   ├── elf_patient_embeddings_10x_768.parquet 3,840-d patient-level (features_768 concat)
#   ├── elf_slide_completeness.csv             per-slide per-fm done status
#   └── extraction_log.jsonl                   per-slide timings and errors
#
# ── The dual-output done-set (BOTH outputs required per slide/fm) ─────────────────────────
# A (slide, fm) counts as done only once BOTH npy exist on Drive: slide_npy/<fm>/<key>.npy
# (features_dim) AND slide_npy_768/<fm>/<key>.npy (features_768). The earlier single-output
# run left 2,003 × 5 features_dim npy on Drive; this version therefore finds every slide
# pending for the missing features_768 output and re-encodes tiles (both outputs come from
# the same forward pass), then fills whichever of the two is missing without touching the
# one already on Drive.
#
# ── The hard no-re-extraction guarantee (multiple accounts may run concurrently) ─────────
# A slide/fm counts as done once BOTH outputs exist on Drive — slide_npy/<fm>/<key>.npy
# (features_dim) AND slide_npy_768/<fm>/<key>.npy (features_768). The notebook never
# encodes a slide/fm whose both outputs are already there, enforced at three layers:
#   1. STARTUP: full paginated listing of all five slide_npy/<fm>/ folders → done-set
#      (embeddings uploaded by any account are seen immediately),
#   2. EVERY N SLIDES (settings: resume_check_every_n, default 8): the done-set is
#      re-listed from Drive before the next slide is touched, and the remaining plan is
#      recomputed, so another account's progress is picked up at most N-1 slides late,
#   3. PER (SLIDE, FM) FRESH PROBE (settings toggle, default ON): immediately before a
#      pending fm's GPU pass, one targeted Drive query checks that exact
#      slide_npy/<fm>/<key>.npy; if it appeared seconds ago from another account, the
#      encoding is skipped — this is the hard limit. Additionally: a locally stored npy
#      without its Drive copy is re-uploaded only (never re-encoded), and a local
#      transient patch h5 is reused (no GPU re-encode) when the npy is still missing.
#
# Licensing of the embedded bitstrings (zlib + base64, inflated at runtime):
#   - inference/model.py from lilab-stanford/ELF (GPL-3.0) — embedded VERBATIM; this
#     notebook therefore effectively inherits GPL-3.0 for the ELF-pooling portion.
#   - conchv1_5.py from mahmoodlab/TRIDENT (CC-BY-NC-ND-4.0) — embedded VERBATIM except
#     ONE mechanical import shim: the intra-package relative import
#     `from ...utils.constants import IMAGENET_MEAN, IMAGENET_STD` is replaced by the
#     same constants inline (identical numbers) so the file runs outside the TRIDENT
#     package. No other line is touched. Non-commercial academic use only.
#   - splits/track_d.csv from DEVOLOPER-1/mmf-tmb (MIT) — embedded VERBATIM so every
#     account uses the identical frozen Track D scope and role ordering.
# The five tile-FM weights are gated (UNI / conchv1_5 / Virchow2 CC-BY-NC-ND) and are
# downloaded from Hugging Face into the session-local HF cache; they are never copied to
# Drive or redistributed.

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])

with app.setup:
    # ── (a) stdlib ────────────────────────────────────────────────────────────────────────
    import base64
    import hashlib
    import io
    import json
    import os
    import random
    import re
    import shutil
    import subprocess
    import sys
    import tarfile
    import threading
    import time
    import uuid
    import zlib
    from concurrent.futures import ThreadPoolExecutor
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _pkg_version
    from pathlib import Path

    # ── (b) Molab host shaping (4 vCPUs / 160 GB RAM) — after stdlib, BEFORE numpy/torch ──
    os.environ.setdefault("POLARS_MAX_THREADS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    # ── (c) third-party ───────────────────────────────────────────────────────────────────
    import fsspec
    import h5py
    import marimo as mo
    import numpy as np
    import polars as pl
    import torch
    from gdrive_fsspec import GoogleDriveFileSystem
    from google_auth_oauthlib.flow import InstalledAppFlow as GDriveAuthFlow
    from googleapiclient.discovery import build as gapi_build
    from googleapiclient.http import MediaFileUpload
    from googleapiclient.http import MediaIoBaseDownload
    from googleapiclient.http import MediaIoBaseUpload
    from pydata_google_auth import cache as pydata_cache
    from upath import UPath

    # ── (d) inference-side dependency guard — never touch Molab's CUDA-matched torch ─────
    _torch_before = torch.__version__

    def _pip_install(*args):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *args])

    def _pkg_ok(name):
        try:
            _pkg_version(name)
        except PackageNotFoundError:
            return False
        return True

    _missing = [p for p in ("timm", "einops", "huggingface_hub", "safetensors", "pillow") if not _pkg_ok(p)]
    if _missing:
        _pip_install(*_missing)

    try:
        import timm  # noqa: F401  (timm hard-requires torchvision, which Molab ships with torch)
    except Exception as _e:
        raise RuntimeError(
            "timm/torchvision import failed — install a torchvision build matching the "
            f"container's torch ({_torch_before}) and re-run: {_e}"
        ) from _e

    import timm
    from huggingface_hub import hf_hub_download
    from huggingface_hub import login as hf_login
    from huggingface_hub import whoami as hf_whoami
    from PIL import Image
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform
    from torchvision import transforms as tv_transforms

    assert torch.__version__ == _torch_before, (
        f"the dependency guard must never touch Molab's torch: {_torch_before} → {torch.__version__}"
    )

    # ── (e) pinned replication constants (DEVOLOPER-1/mmf-tmb · docs/ELF_*.md) ─────────────
    TILE256_FOLDER = "1o6ilJCn20U0XSjMCr50MU5vVvxTF3H4Y"   # tile256_mpp0.50_jpg95_tum50 (mmf_tmb/elf_features/drive.py)
    PHASE2_FOLDER_ID = "1m9-taasmWh64ZKb8kmONzLTG1QzIQ99Y"  # nature_inspired_project/phase_2 (scripts/upload_elf_embeddings.py)
    BACKBONES = {"uni": 1024, "conch": 768, "gigapath": 1536, "virchow2": 1280, "h0": 1536}
    FM_ORDER = ["uni", "conch", "gigapath", "virchow2", "h0"]          # = mmf_tmb.proposed.data.BACKBONES order
    SLIDE_DIM_768 = 768    # ELFSlideEncoder.embed_dim — width of the second output (features_768), every FM
    ELF_FLAG = {"uni": "uni", "conch": "conch_v1_5", "gigapath": "gigapath",
                "virchow2": "virchow2", "h0": "h0"}                    # our key → ELF --fm flag / h5 folder
    ROLE_PRIORITY = {"development": 0, "validation": 1, "external_test": 2}
    # Pretrained ELF slide encoder (luoxd96/ELF). Every run must load this exact file; a mismatch aborts.
    ELF_SLIDE_ENCODER_SHA256 = "84464b4c83834f4b82df8e12b569c51af77e52a3d5010b8b4e2310431d5da23d"
    ELF_SLIDE_ENCODER_BYTES = 621629
    NATIVE_MPP = 0.5

    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)
    _H0_MEAN = (0.707223, 0.578729, 0.703617)
    _H0_STD = (0.211883, 0.230117, 0.177517)

    # Foundation-model registry — verbatim recipes from mmf_tmb/elf_features/specs.py +
    # encoders.py (HF model cards; verified against ELF's preprocess_patch_features).
    FM_SPECS = {
        "uni": dict(hf_repo="MahmoodLab/UNI", loader="timm", input_px=224, resize_px=224,
                    patch_dim=1024, slide_dim=1024, norm=("imagenet",),
                    recipe="timm hf-hub + init_values=1e-5, dynamic_img_size=True; card transform"),
        "conch": dict(hf_repo="MahmoodLab/conchv1_5", loader="trident", input_px=448, resize_px=448,
                      patch_dim=768, slide_dim=768, norm=("imagenet",),
                      recipe="TRIDENT conch_v15 recipe: CONCHVisionTower ViT-L/16 @448 + attentional pooler, fp16 autocast"),
        "gigapath": dict(hf_repo="prov-gigapath/prov-gigapath", loader="timm", input_px=224, resize_px=256,
                         patch_dim=1536, slide_dim=1536, norm=("imagenet",),
                         recipe="Resize256 BICUBIC + CenterCrop224 + ImageNet norm"),
        "virchow2": dict(hf_repo="paige-ai/Virchow2", loader="timm", input_px=224, resize_px=224,
                         patch_dim=2560, slide_dim=1280, norm=("imagenet",),
                         recipe="SwiGLUPacked + SiLU; out[:,0] + out[:,5:].mean(1) -> [B,2560]; ELF reduces to 1280"),
        "h0": dict(hf_repo="bioptimus/H-optimus-0", loader="timm", input_px=224, resize_px=224,
                   patch_dim=1536, slide_dim=1536, norm=("h0",),
                   recipe="init_values=1e-5, dynamic_img_size=False; H0 mean/std"),
    }

    ELF_REFS = {
        "elf": "lilab-stanford/ELF inference/model.py (GPL-3.0) — embedded verbatim as a bitstring",
        "slide_encoder": "luoxd96/ELF elf_slide_encoder.pth (open/ungated, HF)",
        "trident_conch": "mahmoodlab/TRIDENT conchv1_5.py (CC-BY-NC-ND-4.0) — embedded verbatim "
                         "except one documented import shim (relative constants import inlined)",
        "pipeline": "DEVOLOPER-1/mmf-tmb docs/ELF_EMBEDDING_PIPELINE.md + mmf_tmb/elf_features + "
                    "scripts/{extract_elf_tile_features,elf_h5_to_npy,embed_elf,upload_elf_embeddings}.py",
        "transport": "tested molab architecture of TCGA_UCEC_HoverNet_Molab.py (Drive OAuth, thread-local "
                     "Drive v3, shard prefetch, atomic upload, listing-based resume)",
    }

    # ── (f) embedded bitstrings (zlib + base64) — inflated to runtime modules in (m) ──────
    def _inflate_b64(b64: str) -> str:
        return zlib.decompress(base64.b64decode("".join(b64.split()))).decode("utf-8")

    ELF_MODEL_PY_B64 = (
    ""
    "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"
    "N9SNhCm/hrt6vPgvn6KOjA=="
    )

    TRIDENT_CONCH_PY_B64 = (
    ""
    "eNrNPP1z27ixv+uvQJ15IypH05Ycu4mm6jTny93ljZPL3Lnv3ozrx1IiZPFMkQpJ+ePa/u9vd0F8EqSTS9v3MhObBhYLYLHYXewucHBwwN6V"
    "abbOeMqWSQ0/y4JtmmZXz4+ObrJms19Gq3J7tHxseJoUK36ULcvmaJmXy6M0OZmepS9nZydnye+T35+cnr08OeXr2ezFcnqSnq5PkhU/fvHy"
    "1dG2THleH91ldVYWcVMlRb0uqy2vot0jS4qUNdl2ywJPt5v9zU1W3KwB09HusSmr1eYw2yY3/FDgnLC74+hVNBsdHByMsu2urBq2TZrNaF2V"
    "W7Yq85yvGui0Zm3lD1XKK55+k60aAbPeF6umLHMFsUuqJktyUds87qB7WXWe5HmyzHnILrK6CdkPO8Sd5CH7iX/cc6BOyC73OwT4cwE1Izkk"
    "nF+LEL6iPHnklerwXb4L2TdVufsAAw9ZU8GI4gLok+RxyKBwtcHacg897mser+FHGidNU3RQRhue7wzUTRnPGhyQASkIF8XbpMh2+zxpuIQu"
    "ki0i3u3yx5CtNnx1uyuzoolr/pF1EXRXU+LJiqyJ73l2s2nq+A6+sVnIbngTu1Uhi/MySWURG4l+eLHfSmxv4Nu3GILCngp3beSq6dVANmpb"
    "4qeafxEynhU19GdCRkUREZcQPpbU7Fu7ft9kQA9NMAN19EvWSPTfZtBcTjAryp1apoonFZDxBvim4jueNKPRaJUnNfSEbNAEdVOFRIjJfMTg"
    "3/vz739mCzbG32NR8v3P51QCv9uS8wsBctH+fSEALqB+NBKIL6GE6HhFPYjC69Eo5WtarnqX4F6I02wbrLfNvIW4bIcBRYCgHSP8MaHSbE0V"
    "mRx9BF0KePwHqKBNMA0FMM+74OcXHfDZADjM2IOezWSLmnvQsRNRXfFmXxVYPtLTXm2SouBfPG3PwE56Z9Gl0ax3/FP/0IvV5j5uyuBh3jLf"
    "JS/qEtbVmEM7hbb/xcI/2Afo5CECSbLdNzw4BmICwUI2dRbBaH7Rab0G0dLwIphNIpIRu7Lm1rp0kZgL7yIxp/wgJ7y5X/3mCcPWGZgwznZw"
    "rP0T/q1zpHZeWulpC6lAOuHNdsnTAGQT6O99ztt5gh5ks2/YW9SRQBQBygg2BRkpYeg3aJTdvokNYo2oHEkbC1EdB2qw+K/m+Tq0SrLtTVxn"
    "v/I5SH3cFaD8bYAdDsACmZ45KAracLWsP7GrOY4dt6Ks//3ZSxsCdWVMCnCuxP6VlPrX0OJ9WXC7SUvzOVuC6geIy2rvQJjEUUhBSvrxLbOk"
    "HkC2TepbmES2jUl5wkIo4G8T2OAEPNGMUe+BFYNJpFZhMnIJDk2Vdg9koQbTZLcAdbEGxUWNDLTy0wawEOo/bKCbKksljBrU1fE1Ozoy2kBB"
    "qHq5mrq102tnbKD3YqrnNeC1O0Lkz92y6bUm19pYSZS3RdnQ+s07jC03orUoFoCBScl/XaZHbcts/PdMchxrVSpJcjJ95X7H3doqnprBNgcb"
    "5pbvGga2FVvep2DMbqHp0Kjbr08aN8m/kbPEVfkLAIBIOS+Lu1kayJ0Z6k2Ig6pQNyKhF3rVQgZ7I0vtItwVC/zhLigMATtS+zZQ+Ce4YrqC"
    "SIkjepvyosmaR9gJCtezZ8/YO9hZrbR7124tu6/u1oOeu4Umw/S083BMC0SjF5T7kFRgRTcwJaGRfuVVWaMo1zOcaCkLa3ufVGlAcpU9hDSw"
    "BbKnIQy+BhM2ZN+H7GdSF/Um2XFLhajFCx4M6sBEEFs/z6umCCZmGbRDsNGYbNZFMaTpkfHJVj38I9qfxgaRaA3W/F2PbpYdKfMmdJtOuuRA"
    "FkJyyAqtQiXtjVlb5Dco7zWBrhAoZPNrk3ySCSIcX5TCgYT7+hbq+zVSCzVKR3vro91cHBeuUEtcf75axp1q60iQoRuepPXCUZ4fb+9i2qck"
    "89w6Oof6qnCMcQrH0sVx5Ch8YER/jd7WC5j4BX68h6LwM7QfkI/DgQmF53/oOaF9BSs0xuJ6U+7zlC05AOERFUwAtnzUsOOubmlxaBgbBIti"
    "YXjjT1BWPYD1Ksm55ArV6vlzdngcndqgeqEB3j7UB46wXIMqkJBu22cs5zfJ6hFJhidJR6DD2gqpdJEVcMQMSH7TmJCVadXl8judfoy7Mtqa"
    "Fsnplj98QtrCdvtPxaZYT8yt9Y0EqnjSp9UcKnjgPGhV8ZDYFjs8TuTGFjvGluHvQYx7BLhYI7lcILKiihNEINqchA6jhjZ/TZSMAgGlDi4v"
    "9OQ+gsoOGXYC+KN9scyKNDi269UIaAWCj5PQXLjAqw80F6IZE7gkoDOPQwUpob8VWwXGXzYxEDjdrxrd0pZtxhTCTkUqFineLWzOiHY27JBp"
    "9hEpI21IGldH0BHEn9itod4OgdqH04kPFH9FdblutskDMtuiB84eMvHvpEMqgv0Tuxs5h0ZH0TpMcz7pNxC8FWIIjvngLqlNN6nVQhpjr7Ij"
    "Mf8TkrWj7SyFJvYS7U0quUvyPa8XU354iiW7PFnxzrYa0BTiVCPa4aFGfDnHlWS7TVy7zegduEJYcWA71cGw7WaMSpIg2u5zMTHR00RtHjku"
    "EnUP6gCDQJJuX+fl6naYZL/ZBnAOp/kuruBQUi5eRP8U28CyAEBHkQQGC1BL2IqTr/kTLQqTH7pHb2yCx8NNp10CUkWZG9+9ufjzZ5gjJnEE"
    "DLrpP8NSUVbo1NZ7XcXTioPXfvk3YMn1rKdaNfnhX7j2d59Zp7761lZ99VNVfWoQZ+55jeQxZERHABjftH/M7fmUpaBYAzuREZZAlRI+9Rf7"
    "IzuOBs+baklnTy0pcA2eMiXvBOKoCoWwC1Sp6wRb8wTkBky5s+SbLIXhaICsaAJhxqm9O+ljffXV3TW+Jeysz+zfsT6zL16fYYlMOpN95XJF"
    "IHkwUBsx0PsW1CH8ewLHTOJoP2BBNIqZg6J7CG2HHN9nzcawgDwzAAkDp10cg1EGBkCDow47NoU1D9F24rFT0VU5cRCKPSk7HCCa7n/i4hAb"
    "wEsR2cek2++M+pVjGCC16sRDXImrtUukPv0vClde6mil13UuoJgBRlWv2YfHSxkqzFm5ZnP219dF63jKavYzHL42bHr2MD3D77SemzhqcuIJ"
    "4B/5qryBPYLdJA2jXfVXNYlDFXtPqofsLiqrm6NkWR/NjqfH0XT6avZKjCdNdg1PGa5ixfNHhkHFOfsNAXQRyd8mWXGEUdrBUL0KHnxBlEBE"
    "G0GAtZFy8Qk/rq+fih4MN/3MqALqTmIMriCObYgbIEySAzeV+Rydmxg8bcpbXow/Nz6R8l2zUdGPWY867wNQIn7O1nmZIEifnTYQgWi1vR12"
    "6DWzjJAH9ekPehD9YqLJQM9FKVxjgtxDA9hV/MlBrlctiBogeci84yPJAaTjmnIdZ1VZx34wctoX/N7Djj0NPOBSv/rQPxu2gv1Namjgt34/"
    "EV4kWtC2VVztZeg2nibDaACno45fHH5TRsknt1jicSheF9aI6IwUUr3faLegKc8GHdLOKkmlmOeCl+VxR8Rtsq9/uHwilifgHXBDd8t4K0nu"
    "6qae98jGt6RwSTozLIl6RaGI6nZhtNB7v4eFqlBTCXxCmcv4UtQvC9+phm0R6S76ztbZKiHFhQIr6peWl487jhhEIcNCjLsgojV6tUFDiHQp"
    "FoAWSfY58GIrWydRn3A19Kkoxng2Ho9gxWBMkU/kfoO/cCSmIusTv5pk2olFVVGfPP4Rf2EDNHeEkU7u1aa0Rxj1SOs3BbEm/kHEQV8gygyV"
    "s7YmeRr1i2myzA+F4xkrWGt5B7lRwambVETWRCTIIbMlyf8MvCxsJiqI/PL3Q8WJOrT9WbJugHS40CzIirrBCqDLksO0OBie0DXtaTWW+w3Q"
    "ymAadBeOk7ubcdQnwr9HnK3Dj2FRNCTJP5S1sLGMheht6wpddRQfaOMK3p+aEnZX3WQrwXyeJpbs/Zn+oEXLkjz7VWyserXhWx71y2Ox8/Wk"
    "qDjqlcfvKY1QYvcAG5L43cUH/DO76wXWQtjcjFTqgpsy7+l4jskIWcECUEmCG0IlF9wmBssy2Domht8pS001ohDLSoYhfHxHGUItBBj0yK3i"
    "sNkWjrrktbwAOIg2dTSw3EmM78iNeWZMQRIdHbzqGxC0fir7lNzRT9CqW9ZmGWByIWbo/qYguIOiGymTKmFh6gzHp2rS1qR0F5v0Z8iTohL2"
    "UKC/0a4ygUkdgXTMQMoUq0eGR2dWNhugoDi8eJJHKr7OHjT1prjYJgPRQh+7jh7TbqW1NgvcxJcEylUGqCCwyCLxpdHIhAFjawdeo2AhP/qO"
    "RWa+hdcUWKgkDr9iXejUjk5G0wLVhbTKyXZKs1qrLCAiVB7KLYMBIRbw6CZi5xdvP0yespq6RT43lCf5x6ChmRvkUHqVy9UdTsywczO8nIHC"
    "YOSIY4HXGBxpV4tlhK/KAPmqhyUdFgFNNpBRApI3LXRGCQzEnAB7zqLj2aSL0RPZXFg60479OCcddL558l80lDwfSOSdUJ2DsBvL61Bl4SfW"
    "p0f2ukMc8EWSJIeOhvKS5FYY9BKnOxTrVw9R1vBtMCF59YBaTSwf8Hm9S1aUUmLbEKEwHCbXdHBzzYmUr5JHVu1zJ4ZF2rcWcxO3EEgFPb/y"
    "au7uugyIgE+KNtgRJPXVBXoiLPFkaMKNBBnfXUBPmKKlsf/Y3RP76GFVHXKCxb7Krj1kG46CfLKb3g5Bqa/Q55ywBS6yXYZsRxcLgpa1PjsR"
    "r7FMp8FsPHbeHhJBE6Ox7qSxrOKnenuiJ09STkemaWnmEEg1slJBbLMjNK0aMX/D5gEJODh/ADcMfDJC69tsN/bIJPMWTGA0MmIZFogIB6CW"
    "XIzHhmOhNYWxQpjNvyQPaDLDr7jIN0v83parEn8bFjTRjjT4gh3ibakoL28C18gjAowJDSKnToSdpK18665SYGsvzAhNF5YykuFvrZp7kxOB"
    "yEiCyMKt2gnctlFt3F4KfFeNApxBqCff5rgYNI99RDfI/Yw1GxjwGs5GfN0AJtAWwhrFzFxhiKblPRx/K55skZ0rrdq9l6KCbdv9n9RtoSi7"
    "gTnzlt9xWHRBClRPUyXAtTK8ZdzP2tG9MaEkbQaxLlcNN+wbiBoGGDctq5IqImzdpIe/jRUDINepFRtTel7dtH/946nebqpyv4u3ZDhVcuRl"
    "UtXdJBB1D2blmB1wQNguqvH/qEH8XY3t74YNORaeUgCmTCYq6yrPenEVAC7x/Zco+Ev61QRakjMlZFiFrAolwSv8F04m14Y1+8Rsa+DX7hGi"
    "nbZwmYhQ3fwTjh0C/kkC4z0nJbB7VlNJTb1J4AjWbRl24imhefRzM5o/8TyZrW3HQJ+s+A1OhM89rv7LNAfJHcWWOqPwHiSVQTEpOZ1ginPH"
    "IOVZc3gSsv0uTTA8+J+v/5sFy+yGiXDexAHfeXxkJRdULu94lSc7IdQMb2DIkjQFOQiyGw7hK+dCghUjBy7g1a7EG6ZihsWqxE4COT37vPrp"
    "ukH2JHgbxhA46iHiDzvYykGba0n3TQ6nlLCHUXVKM1tMh+9rlFV2Q75qcXkVSBmSeEAaAz3pVmfeJWh7cgPTHYOz1aP2nkv6CbIJEgIt/98Q"
    "4QvWz5QW8kypkglbzQq4QD9niEzcVX4qZuxe6rPNAyscLG9fUxy4k6Ql7gnUYo+q49IVkAPOzoFxiNITapJbDmMGldJ6HZpAmNEGikNWmChF"
    "8kuNzm+8Jh8UFJqetBvfspPbpA84EhtupAePd8ObrmlIC282pzrveqvlMdespKNCCGruFuUm3r3maEJbpOkm8QK4iaRlXzpymOTrcm27HhGY"
    "arxIraTTlpFaiJGlrP7tLKQHRRtoKCrdumN9AXEPdF+Me4LpYSK1QYzMvtQqasyy6+tryzoFstPNMVa0NgtpIpQhSSGUMiVoUYGKwZEZzFcN"
    "3pIge4uu0ovFc/eQ4kHfYoBYKCxbn+bpuVRJ20/f0oFC4SXBQEumVl+bTwZZqSkAXM1Ddjz3O4iuB5EZQ2jx+LHM/Wjs/GjBGHYg1LgC2fFW"
    "qso+qvg2i8rtNiW5eQHS/GtKUn7iu8ocgeZpspt9ua+DSaej7mQtkGtfZrjJ777ccHHn9NdsFygZbK5lN3lLNGiBu5l9KgjgSZD7GrhvJRTT"
    "4DU5W7oOi1dXz32JkJWq3WOyo1mBSt6w1eu4XlXZjk4BHtlrP85hCmokyoBdo4YooHtHP3x1Ti4HWsXaZEXvaF7eZI2T5OMxY81sga4BMrQp"
    "oy1PikCYLj50Op4ncutJUFx3J9n6mbwEUL4lqHXcSJIW0hss5iv6Um0t0wdVVyexM2wdsjBBOi3hFZEvZeV/OSebq6iGz/7gBgZ01aJjYIFp"
    "qapH//ytUSUZRWuat2Cb8y3QnKdvqqqsgoPvAHcGBczG35rXmYYnQSj8PIaZdjC0qT7fflLG0h8MRuhADFha/oGoRiofGJpGPTnGHowGh4vc"
    "2ScvvOmcKeeIrzeaK7q79p4d2u6JeQO5/jKctmWH7TvVvptNqtJ/tWnUPx25z/uFZO/xqe+MX9Be1DseX0Y4bN96oQd81J6V+9oPh5ZXi2oB"
    "jXAL3ePnxjtJG6Njc5mhSBvQkatCjAyDT+fXzjs2cqKHxoMN98dQcY+3bDvWk/WChPZmY4PNZzR4xu45eTHABt4CC+AhDhO/mpIld2WWihxK"
    "lA4kJhhHCULHmg03VhVfn9Ioa44XjuvVvq7bzG5PMjZmYYNmvEUfWgIC7Qj4oTzK6nrP66OXBglCMSugxVfsOJrSn/Q1QHDrlSrz8B54Ugc0"
    "C0njckrn1YDCAfXHqgneTybeIuvOqWFe2mccyjyLYcIguRcBTOSImXhoRnaRg0BEO5bZag//x77MgNbth0O8P54gh7tza7lrdk2bAAE3g4DT"
    "IYZ223ieBojuMn4fTIWfxboVJO1b7axxNli0L2o4j/FfASFQx+lMe2vo3SMMH+RJdWO+57KYnoXs+fNbkE43Ut1QXgUMvXv3YTScSWKkh0yP"
    "Zy/ayPQCv3RAGDs07g6GOsJLSeB6MOYbRjQkMQvgPOjLsFKoLtRetBgE5B2vlmVteb9Fu9R6pgXNMd1MrCeG4AilKzDnzr717NTqHiMd26QY"
    "uDRxNnsxOzubvniZvlwnp2m6nM2Ss/UpP52dJKcnSbI+5i+TV3z59MWKZxenx6+MSJEhYjA/e5nl5HTW6WwJBflFBM9+q6apHh3jpOfVQaBi"
    "glZPnCwNNtRWzsMKH595S8BkQ82d1HbcTuvx3+J4nQGW+B9zZjx2yPBNvKx5ZFIkgTmVZJT4iQ5lWFUSk3+jgcVx+zdg+d3YSf1xUreOKSrA"
    "8dZRJRlmbHvFx2F77hCGQAfYxTpWD5vJPNKWjSjPzkelQGTv0ykfCg3/OaW1ptl6zSs0NgmCVkDH79ooce21vkze9wLAYUTs1pazfc6Fnpad"
    "/JonUmu8/Liw/vI3UNy5UF9+QLm5299dIMtUlLseRcFIuZgaVYMyvsWkeVXw6dheJaNVNLbEk0H/Uee5liT/ACdM5+bY51/LFuluIkpmZ2GX"
    "QNuHRt0lcryGJHblLSH3CbQYlEeV6ctMs9Oz/lsaxqUIM1X1c283Y5ePQ0lqalShnLXh8oFZxm1Yra2kp1WozP+uimrhfVJFveJiY8iKglf6"
    "+ZYWgbefvIhv7fwUY0UmHdiPzi3gdoY2XFMKOP36SNwKIjWw9iUWIbM6rZ0nXIwRGShgQrNhNCXdHdV4jN7ViNz2fcc/26tuu3ceooJovWAn"
    "Xc+OeucUHRLjJQNRiS7vJZvipyH5PxIwvoQaaE5D2S0bbKkBDHlhOkW3C3108jgzcH3NM9tHo+Jj8FFXLAGVcL48lwjns2vj4ZW6iwMX2sQB"
    "tlD3xm77EIte20CCTaLVZl/c4iMu7pMh+gGXQBOwIQKipz/YsHQiqLKhAqTLZrERPnVy6AYtiok9955XT57p+y+ajURSNj2OG4yjKGIZS0OG"
    "H7/AmmD3ovAX6Bx7mzhN8ech/owS/SwKPibHd/hN5l2UgqpebczrAe2tZmjW96CKYGx7ZL/okamBIVXEVek7t7GmKr2xPFaEFFRVRG7p6g17"
    "ii1GsYxIGvLSZG/1yPkP78+/b03x8v5JNeJkZDwljDEVC6WXPhtYz6hEx75XlNBjGqNIqTBqtPCoulY4LPBSq6mg2nOBEKOLl6HWQGZMWe4u"
    "owtT4QSA9ZPv7+tZen1KHdDuBAGszx1sjNHv1aETywo4peGCIjGadWZalnad2AlWdM1S6+IVcDgHClZPPSvqvqz64sVLqaCF9WM8QS1OFZE6"
    "VdT4SrW4h/iMXWFEOk1ydI3Vm2x7zeilxqKR1iM6pkAZtO96t69ZlxTIbuC8UORktgbUJgNR0V4yE2R6++71d2/ev7mM3715jR6q4Dh68fIU"
    "qBy9ABMEfx2fOZA/XX4jAGezVwiBt77p1+nEOrZ2NsyknREm2WFmm0FqYWUbt92Fh768y8jig3MdunyAV2ombUdnnSKYb9XUeD4JDjbrGJrM"
    "DyZzfbPU7QEh5CoI+FgOTCfgoW/KrrPtQ2cQV+gxN3oHpWODS+5ZqC/nfjQcsjATcnEA5lgSPSbb/MDnPHH6/b8bZnu+bjdVy8jLrLBG3a47"
    "LB8Ac3PZRyLRD7clJgCqhBiaQifVcZvs4rwUl1gXB6vd/iCUx7G4LPJH4z0MjfNqLKSOTmy8FidDj/dCCKhwuLX2ahjGlmhO+Zq6caA/xQOr"
    "q6YdonhfGjaidiXg0Sg6L7f0KpgdSb6MfqThqjd5Q+dUdxm9Nf/Gp1Sjr99evH3/5vWPjmMO+sBASXWOMSP18LALc1kK6zDo1MgriTywREdo"
    "yQdBk2tUnq7zKHSmDSAZqk1kpzim+F8c44MWcdzmXj9jDTAOClAQ+PiTfDkjO4NKXas5CRGGfhgrE3aJPagNDqIjTPTaxHfT+DQu1+tsBSfh"
    "o15uN5kAe2plnTBQ2rdZRZE40WJeAFmmk/8FVGHN5A=="
    )

    TRACK_D_CSV_B64 = (
    ""
    "eNrNfVlzG0mS5vv+kl0zgRb38QgC4AkQBEGCxwuNXaXulo1KqimpZnb//WZGEKR7lpUNmJHpHjLrbqnNSP8ywu8rfn/5+eXzt5/PX3799Mv3"
    "f3//4+enn7/9o/3P87+//Ovf6S+ff/z88tvLz+9/fPrx5z9+/r/fP3/69vzj65dfP//49POPl1/+49Mf379+/vTj969ffn765/evv/6v29np"
    "dKLuJ9Pw+Pgp/WO22M4+aR+PVPMjf37+9POXf708//7y7ZeXb88vP7++/HhWQob/fbs6fr5aX20fm/96XK3vtv/nU/uTz9v//PPlt+9//pi9"
    "/PHLl2/ff3v5JD/Nn3/9/F/PL1+/Pv/jz5/Pv/z+8+WXT83/8/nr999/az4I/V1lSOZiMp3KCwDJHNlP/3z5+oMckc6Ijs8nU7G7gYd05PTr"
    "Hx5kCiLb1oRMvCNTYgqQSW5kMiOb2ebMbq8AMnHk2RHJ4wVApI5UFfyVkZ0gZJIXmYbIzhHnG5f/+ArODOsvZs43ENklQGaPJO+ZIWQrdGay"
    "Cj2WkV0hCRC8Zwa1xsoiDRvrkc2VQ7epK0Lma9IaCFnAfMYvk6uI+KvwrKa/fv72fRC2XwxpkopgQT2xwpYy1KPBVmfwHu2be8Hi6CMGO0cM"
    "Zis4qgt0iZ6R5dFBQbsdj2xFvLXEnmsFiK6Q7TH8/uDqGrN5NZGQXG2whu+NrL/dU8stPh1GkUOwbhEsxe4gqOUOu3vVOO9q+YDCinocUbV8"
    "ROopVnBWTyj5IMYWNaAa1UohDgp1iJo+m7MdiT5b0NJWkPYJug5Rh3/tZ6cIFr9+8bOzIfl2UGSXOG1RAaIlTgizuz9+tkIiZhnjNaB1/N2s"
    "hngbCt4dZHN3FPiZ6UHjUJtX8AREZtFZ8Wfj/MMg+Zuh2Ds8QGYK3FcnITIc9ftqUnDh4QKF2aaiM7tE7M7vWYfHDfL5VTXll/B4U4MFFBDR"
    "LbKA9ajR8PRUU9IScHwUslsShZj+9esvz7+9/PiPz782//PPZy1W/yjwxKOAgZFvBN8PTAx9me0Y1VGJeaxsq6hFzk+bYPTybKA0fj/2zxhw"
    "utexqtWMCGd66xDIjGyJFL6oANEKIeJ1IOY3k6l4wtlw3nAwI4JnpMObAmCp/exFb9s2Ll0iKx1ZbWFGVMXlIUQr5MO7KnysjAwXWUQVDUst"
    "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"
    "EhAbCMLT88C0AXEj30Fo2pP4/9GsgWo="
    )

    # ── (g) thread-local Google Drive v3 helpers (verbatim transport of the tested notebook) ─
    DRIVE_TLS = threading.local()
    DRIVE_ID_CACHE: dict = {}
    DRIVE_PREWARMED_PARENTS: set = set()

    _GDRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
    _GDRIVE_WEB_CLIENT = {
        "installed": {
            "client_id": "262006177488-ka1m0ue4fptfmt9siejdd5lom7p39upa.apps.googleusercontent.com",
            "client_secret": os.environ.get("GDRIVE_CLIENT_SECRET", ""),  # supplied at runtime; not committed,
            "redirect_uris": ["https://pydata-google-auth.readthedocs.io/en/latest/oauth.html"],
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
    }

    def drive_srv(fs):
        """Thread-safe Drive v3 client (one httplib2 connection per thread, same creds)."""
        cache = DRIVE_TLS.__dict__.setdefault("srv", {})
        key = id(fs)
        srv = cache.get(key)
        if srv is None:
            creds = fs.srv._http.credentials
            srv = gapi_build("drive", "v3", credentials=creds, cache_discovery=False)
            cache[key] = srv
        return srv

    def gdrive_norm(fs, remote_path) -> str:
        return fs._strip_protocol(str(remote_path)).strip("/")

    def extract_drive_folder_id_from_url(url_or_path: str):
        s = str(url_or_path).strip()
        m = re.search(r"/folders/([a-zA-Z0-9_-]+)", s)
        if m:
            return m.group(1)
        m = re.search(r"[?&]id=([A-Za-z0-9_-]{10,})", s)
        if m:
            return m.group(1)
        if re.fullmatch(r"[A-Za-z0-9_-]{20,}", s):
            return s
        return None

    def register_drive_folder_shortcut(fs, alias_norm: str, folder_id: str):
        DRIVE_ID_CACHE[alias_norm.strip("/")] = folder_id

    def gdrive_prewarm_children(fs, parent_norm: str, parent_id: str):
        if parent_norm in DRIVE_PREWARMED_PARENTS:
            return
        page_token = None
        while True:
            res = (
                drive_srv(fs).files().list(
                    q=f"'{parent_id}' in parents and trashed = false",
                    fields="nextPageToken, files(id, name)",
                    pageSize=1000, pageToken=page_token, spaces="drive",
                    supportsAllDrives=True, includeItemsFromAllDrives=True,
                ).execute(num_retries=3)
            )
            for f in res.get("files", []):
                DRIVE_ID_CACHE[f"{parent_norm}/{f['name']}"] = f["id"]
            page_token = res.get("nextPageToken")
            if not page_token:
                break
        DRIVE_PREWARMED_PARENTS.add(parent_norm)

    def gdrive_resolve_id(fs, remote_path, *, is_dir: bool = False, create_dir: bool = False):
        """Resolve a Drive path to a file/folder ID (shortcut + shared-drive aware)."""
        norm = gdrive_norm(fs, remote_path)
        if not norm:
            return getattr(fs, "root_file_id", None) or "root"
        if norm in DRIVE_ID_CACHE and (not create_dir or is_dir):
            return DRIVE_ID_CACHE[norm]

        parts = norm.split("/")
        parent_id = getattr(fs, "root_file_id", None) or "root"

        for i, part in enumerate(parts):
            cur_path = "/".join(parts[: i + 1])
            is_last = i == len(parts) - 1
            want_dir = (not is_last) or is_dir

            if i > 0 and parts[i - 1] in ("slides", "slide_npy", "slide_npy_768") and not is_last:
                gdrive_prewarm_children(fs, "/".join(parts[:i]), parent_id)

            if cur_path in DRIVE_ID_CACHE:
                parent_id = DRIVE_ID_CACHE[cur_path]
                continue

            escaped = part.replace("\\", "\\\\").replace("'", "\\'")
            q = f"'{parent_id}' in parents and name = '{escaped}' and trashed = false"
            res = (
                drive_srv(fs).files().list(
                    q=q,
                    fields="files(id, name, mimeType, shortcutDetails(targetId, targetMimeType))",
                    pageSize=10, spaces="drive",
                    supportsAllDrives=True, includeItemsFromAllDrives=True,
                ).execute(num_retries=3)
            )
            files = res.get("files", [])
            if files:
                item = files[0]
                if item.get("mimeType") == "application/vnd.google-apps.shortcut":
                    tgt = item.get("shortcutDetails", {}).get("targetId")
                    item_id = tgt if tgt else item["id"]
                else:
                    item_id = item["id"]
                DRIVE_ID_CACHE[cur_path] = item_id
                parent_id = item_id
            elif (not is_last) or (is_dir and create_dir):
                meta = {"name": part, "mimeType": "application/vnd.google-apps.folder",
                        "parents": [parent_id]}
                created = (drive_srv(fs).files().create(
                    body=meta, fields="id", supportsAllDrives=True).execute(num_retries=3))
                item_id = created["id"]
                DRIVE_ID_CACHE[cur_path] = item_id
                parent_id = item_id
            else:
                return None

        return parent_id

    def is_local_fs(fs) -> bool:
        proto = getattr(fs, "protocol", "")
        if isinstance(proto, (tuple, list)):
            return "file" in proto
        return proto == "file"

    def retry_fs_op(fn, retries=5, base_delay=2.0):
        for attempt in range(1, retries + 1):
            try:
                return fn()
            except Exception as e:
                if attempt == retries:
                    raise
                wait_s = base_delay * (2 ** (attempt - 1)) + random.uniform(0.2, 1.0)
                print(f"  [storage retry {attempt}/{retries - 1}] {type(e).__name__}: {e} "
                      f"(waiting {wait_s:.1f}s)", flush=True)
                time.sleep(wait_s)

    def list_drive_children(fs, parent_id, folders_only: bool = False) -> dict:
        query = f"'{parent_id}' in parents and trashed = false"
        if folders_only:
            query += " and mimeType = 'application/vnd.google-apps.folder'"
        items, page_token = {}, None
        while True:
            res = (
                drive_srv(fs).files().list(
                    q=query, fields="nextPageToken, files(id, name)",
                    pageSize=1000, pageToken=page_token, spaces="drive",
                    supportsAllDrives=True, includeItemsFromAllDrives=True,
                ).execute(num_retries=3)
            )
            for _f in res.get("files", []):
                items[_f["name"]] = _f["id"]
            page_token = res.get("nextPageToken")
            if not page_token:
                break
        return items

    def discover_ready_slides_on_storage(fs, slides_path) -> set:
        """Slide folders present under the tile256 .../slides/ parent (folder = ready shard)."""
        if is_local_fs(fs):
            root = Path(fs._strip_protocol(str(slides_path)))
            if not root.is_dir():
                return set()
            return {d.name for d in root.iterdir() if d.is_dir()}
        slides_id = gdrive_resolve_id(fs, slides_path, is_dir=True, create_dir=False)
        if not slides_id:
            return set()
        slides_norm = gdrive_norm(fs, slides_path)
        slide_dirs = retry_fs_op(lambda: list_drive_children(fs, slides_id, folders_only=True))
        for sname, did in slide_dirs.items():
            DRIVE_ID_CACHE[f"{slides_norm}/{sname}"] = did
        DRIVE_PREWARMED_PARENTS.add(slides_norm)
        return set(slide_dirs.keys())

    def ensure_dir(fs, remote_dir):
        if is_local_fs(fs):
            Path(fs._strip_protocol(str(remote_dir))).mkdir(parents=True, exist_ok=True)
            return

        def _op():
            folder_id = gdrive_resolve_id(fs, remote_dir, is_dir=True, create_dir=True)
            if not folder_id:
                raise RuntimeError(f"Failed to resolve/create Drive folder: {remote_dir}")
            norm = gdrive_norm(fs, remote_dir)
            if (norm.endswith("/slides") or "/slide_npy/" in norm or norm.endswith("/slide_npy")
                    or "/slide_npy_768/" in norm or norm.endswith("/slide_npy_768")):
                gdrive_prewarm_children(fs, norm, folder_id)

        retry_fs_op(_op)

    def remote_exists(fs, remote_path) -> bool:
        if is_local_fs(fs):
            return Path(fs._strip_protocol(str(remote_path))).exists()

        def _op():
            norm = gdrive_norm(fs, remote_path)
            parent_norm = "/".join(norm.split("/")[:-1])
            if parent_norm in DRIVE_PREWARMED_PARENTS and norm not in DRIVE_ID_CACHE:
                return False
            return gdrive_resolve_id(fs, remote_path, is_dir=False, create_dir=False) is not None

        return retry_fs_op(_op)

    def upload_file(fs, local_path, remote_path):
        """Upload with a resumable MediaFileUpload (16 MB chunks); overwrite in place."""
        local_path = Path(local_path)
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file to upload does not exist: {local_path}")

        if is_local_fs(fs):
            dst_path = Path(fs._strip_protocol(str(remote_path)))
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            if local_path.resolve() == dst_path.resolve():
                return
            tmp_dst = dst_path.parent / f".{dst_path.name}.tmp.{uuid.uuid4().hex[:8]}"
            shutil.copy2(local_path, tmp_dst)
            tmp_dst.replace(dst_path)
            return

        def _op():
            norm = gdrive_norm(fs, remote_path)
            parent_norm, file_name = norm.rsplit("/", 1)
            parent_id = gdrive_resolve_id(fs, parent_norm, is_dir=True, create_dir=True)
            existing_id = gdrive_resolve_id(fs, norm, is_dir=False, create_dir=False)
            media = MediaFileUpload(str(local_path), chunksize=16 * 1024 * 1024, resumable=True)
            if existing_id:
                req = drive_srv(fs).files().update(
                    fileId=existing_id, media_body=media, fields="id", supportsAllDrives=True
                )
            else:
                req = drive_srv(fs).files().create(
                    body={"name": file_name, "parents": [parent_id]},
                    media_body=media, fields="id", supportsAllDrives=True,
                )
            if local_path.stat().st_size == 0:
                res = req.execute(num_retries=3)
            else:
                res = None
                while res is None:
                    _, res = req.next_chunk(num_retries=3)
            DRIVE_ID_CACHE[norm] = res["id"]

        retry_fs_op(_op)

    def upload_bytes(fs, data: bytes, remote_path):
        if is_local_fs(fs):
            dst_path = Path(fs._strip_protocol(str(remote_path)))
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst_path.parent / f".{dst_path.name}.tmp.{uuid.uuid4().hex[:8]}"
            tmp_dst.write_bytes(data)
            tmp_dst.replace(dst_path)
            return

        def _op():
            norm = gdrive_norm(fs, remote_path)
            parent_norm, file_name = norm.rsplit("/", 1)
            parent_id = gdrive_resolve_id(fs, parent_norm, is_dir=True, create_dir=True)
            existing_id = gdrive_resolve_id(fs, norm, is_dir=False, create_dir=False)
            media = MediaIoBaseUpload(
                io.BytesIO(data), mimetype="application/octet-stream",
                chunksize=8 * 1024 * 1024, resumable=len(data) > 0,
            )
            if existing_id:
                req = drive_srv(fs).files().update(
                    fileId=existing_id, media_body=media, fields="id", supportsAllDrives=True
                )
            else:
                req = drive_srv(fs).files().create(
                    body={"name": file_name, "parents": [parent_id]},
                    media_body=media, fields="id", supportsAllDrives=True,
                )
            res = req.execute(num_retries=3)
            DRIVE_ID_CACHE[norm] = res["id"]

        retry_fs_op(_op)

    def download_from_storage(fs, remote_path, local_path, progress=None):
        """Download with MediaIoBaseDownload (16 MB chunks) into an atomic temp file."""
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if is_local_fs(fs):
            src_path = Path(fs._strip_protocol(str(remote_path)))
            if src_path.resolve() != local_path.resolve():
                shutil.copy2(src_path, local_path)
            return

        def _op():
            file_id = gdrive_resolve_id(fs, remote_path, is_dir=False, create_dir=False)
            if not file_id:
                raise FileNotFoundError(str(remote_path))
            req = drive_srv(fs).files().get_media(fileId=file_id, supportsAllDrives=True)
            tmp_local = local_path.parent / f".{local_path.name}.tmp.{uuid.uuid4().hex[:6]}"
            try:
                with open(tmp_local, "wb") as fh:
                    downloader = MediaIoBaseDownload(fh, req, chunksize=16 * 1024 * 1024)
                    done = False
                    while not done:
                        _, done = downloader.next_chunk(num_retries=3)
                        if progress is not None:
                            progress(fh.tell(), getattr(downloader, "_total_size", None))
                tmp_local.replace(local_path)
            finally:
                tmp_local.unlink(missing_ok=True)

        retry_fs_op(_op)

    def read_remote_bytes(fs, remote_path) -> bytes:
        if is_local_fs(fs):
            return Path(fs._strip_protocol(str(remote_path))).read_bytes()

        def _op():
            file_id = gdrive_resolve_id(fs, remote_path, is_dir=False, create_dir=False)
            if not file_id:
                raise FileNotFoundError(str(remote_path))
            req = drive_srv(fs).files().get_media(fileId=file_id, supportsAllDrives=True)
            buf = io.BytesIO()
            downloader = MediaIoBaseDownload(buf, req, chunksize=16 * 1024 * 1024)
            done = False
            while not done:
                _, done = downloader.next_chunk(num_retries=3)
            return buf.getvalue()

        return retry_fs_op(_op)

    # ── (h) DriveShardStager — ThreadPoolExecutor(max_workers=2), prefetch 2 ahead ────────
    class DriveShardStager:
        """Prefetches upcoming slides' tiles.tar onto local disk a few slides ahead through a
        small worker pool (4 at the call site), validates each tar (size + full member-table read) and deletes the
        local tar right after its tiles are materialized. tile_index.parquet is not needed:
        the ELF path reads the kept tiles straight out of tiles.tar (mmf-tmb iter_slide_tiles)."""

        def __init__(self, fs, slides_path, scratch, max_workers=2):
            self.fs, self.slides_path = fs, slides_path
            self.scratch = Path(scratch)
            self.pool = ThreadPoolExecutor(max_workers=max_workers)
            self.futures = {}

        def _local(self, slide):
            key = slide["SLIDE_FOLDER"]
            d = self.scratch / key
            return d, d / "tiles.tar"

        def request(self, slide):
            key = slide["SLIDE_FOLDER"]
            if key not in self.futures:
                self.futures[key] = self.pool.submit(self._download, slide)

        def _download(self, slide):
            d, tar_l = self._local(slide)
            d.mkdir(parents=True, exist_ok=True)
            if not tar_l.is_file():
                download_from_storage(self.fs, self.slides_path / slide["SLIDE_FOLDER"]
                                      / "tiles.tar", tar_l)
            if not tiles_tar_ok(tar_l):
                tar_l.unlink(missing_ok=True)
                download_from_storage(self.fs, self.slides_path / slide["SLIDE_FOLDER"]
                                      / "tiles.tar", tar_l)
                if not tiles_tar_ok(tar_l):
                    raise OSError(f"tiles.tar for {slide['SLIDE_FOLDER']} corrupt after re-download")
            return tar_l

        def await_slide(self, slide):
            self.request(slide)
            return self.futures.pop(slide["SLIDE_FOLDER"]).result()

        def release(self, slide):
            shutil.rmtree(self._local(slide)[0], ignore_errors=True)

        def shutdown(self):
            self.pool.shutdown(wait=True)

    # ── (i) tile loading from the Track A store (mmf_tmb/elf_features/tiles.py, MIT) ──────
    def parse_xy(name: str):
        stem = Path(name).stem
        x, y = stem.split("_")[:2]
        return int(x), int(y)

    def tiles_tar_ok(path) -> bool:
        """True if tiles.tar opens and its member table reads fully (catches truncated downloads)."""
        try:
            with tarfile.open(path) as tf:
                tf.getmembers()
            return True
        except (tarfile.ReadError, tarfile.ExtractError, EOFError, OSError, ValueError):
            return False

    def iter_slide_tiles(slide_dir):
        """Yield (x, y, uint8 HxWx3 RGB) for each kept tile in slide_dir/tiles.tar."""
        slide_dir = Path(slide_dir)
        tar_path = slide_dir / "tiles.tar"
        if not tar_path.is_file():
            raise FileNotFoundError(f"no tiles.tar in {slide_dir}")
        with tarfile.open(tar_path) as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                img = Image.open(io.BytesIO(f.read())).convert("RGB")
                x, y = parse_xy(m.name)
                yield x, y, np.asarray(img, dtype=np.uint8)

    def resample_to_mpp(tile, src_mpp: float = NATIVE_MPP, dst_mpp: float = NATIVE_MPP):
        """Resample a tile from src to dst microns/px. No-op at native 0.5."""
        if abs(src_mpp - dst_mpp) < 1e-9:
            return tile
        scale = src_mpp / dst_mpp
        h, w = tile.shape[:2]
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        return np.asarray(Image.fromarray(tile).resize((nw, nh), Image.BICUBIC), dtype=np.uint8)

    def _infer_grid_step(coords, fallback: int) -> int:
        diffs = []
        for axis in (0, 1):
            vals = sorted({c[axis] for c in coords})
            for a, b in zip(vals, vals[1:]):
                if b > a:
                    diffs.append(int(b - a))
        if not diffs:
            return fallback
        import math

        step = math.gcd(*diffs)
        return step if step >= max(1, fallback // 2) else fallback

    def stitch_2x2_to_256um(tiles_by_xy, tile_px: int = 256, step=None):
        """Stitch adjacent 2x2 20X (0.5 µm/px) tiles into 10X (1.0 µm/px, 256 µm FoV) patches.

        Missing quadrants stay white slide background (255) so every output patch preserves
        exact 1.0 µm/px physical scale after bicubic downsampling to (tile_px, tile_px)."""
        if not tiles_by_xy:
            return [], []
        grid_step = int(step) if (step is not None and step > 0) else _infer_grid_step(
            list(tiles_by_xy.keys()), fallback=tile_px
        )
        cell_px = 2 * tile_px
        groups = {}
        for (x, y), arr in tiles_by_xy.items():
            col = int(round(x / grid_step))
            row = int(round(y / grid_step))
            gx, gy = col // 2, row // 2
            groups.setdefault((gx, gy), []).append((col, row, arr))

        out_tiles, out_coords = [], []
        for gx, gy in sorted(groups):
            canvas = np.full((cell_px, cell_px, 3), 255, dtype=np.uint8)
            for col, row, arr in groups[(gx, gy)]:
                dx = (col % 2) * tile_px
                dy = (row % 2) * tile_px
                tile = arr
                if tile.shape[0] != tile_px or tile.shape[1] != tile_px:
                    tile = np.asarray(
                        Image.fromarray(tile).resize((tile_px, tile_px), Image.BICUBIC),
                        dtype=np.uint8,
                    )
                canvas[dy: dy + tile_px, dx: dx + tile_px] = tile
            stitched = np.asarray(
                Image.fromarray(canvas).resize((tile_px, tile_px), Image.BICUBIC),
                dtype=np.uint8,
            )
            out_tiles.append(stitched)
            out_coords.append((gx * 2 * grid_step, gy * 2 * grid_step))
        return out_tiles, out_coords

    def collect_slide_patches(slide_dir, effective_mpp: float, fov: str):
        """tiles.tar → (tiles [uint8 RGB], coords [(x, y)]) — the exact mmf-tmb selection
        (_collect_from_dir): 10x = 2×2 stitched 256 µm FoV, 20x = native kept tiles.

        Tile decode + resample run on a ThreadPoolExecutor (8 workers) so JPEG decode
        and PIL resize overlap across the 20 available CPUs instead of serial iteration."""
        _raw = list(iter_slide_tiles(slide_dir))
        if fov == "10x":
            with ThreadPoolExecutor(max_workers=8) as _p:
                _resampled = list(_p.map(
                    lambda _t: (_t[0], _t[1], resample_to_mpp(_t[2], effective_mpp, 0.5)),
                    _raw,
                ))
            tiles_by_xy = {(x, y): arr for x, y, arr in _resampled}
            return stitch_2x2_to_256um(tiles_by_xy)
        with ThreadPoolExecutor(max_workers=8) as _p:
            _resampled = list(_p.map(
                lambda _t: (resample_to_mpp(_t[2], effective_mpp, 0.5), (_t[0], _t[1])),
                _raw,
            ))
        tiles = [r[0] for r in _resampled]
        coords = [r[1] for r in _resampled]
        return tiles, coords

    # ── (j) patch h5 + npy IO (mmf_tmb/elf_features/io.py, MIT) ───────────────────────────
    def write_patch_h5(path, features, coords=None):
        """Write per-slide patch features [N, C] (dataset 'features') for ELF slide pooling."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        feats = np.asarray(features, dtype=np.float32)
        if feats.ndim != 2:
            raise ValueError(f"features must be [N, C], got {feats.shape}")
        with h5py.File(path, "w") as f:
            f.create_dataset("features", data=feats)
            if coords is not None:
                f.create_dataset("coords", data=np.asarray(coords, dtype=np.int64))
        return path

    def npy_local_path(store_root, fm: str, key: str) -> Path:
        return Path(store_root) / fm / f"{key}.npy"

    def save_npy_atomic(path: Path, vec: np.ndarray) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex[:8]}"
        with open(tmp, "wb") as fh:
            np.save(fh, np.asarray(vec, dtype=np.float32).reshape(-1))
        tmp.replace(path)
        return path

    def load_npy_bytes(data: bytes) -> np.ndarray:
        return np.load(io.BytesIO(data), allow_pickle=False).astype(np.float32).reshape(-1)

    def sha256_file(path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def verified_elf_checkpoint() -> Path:
        """Download luoxd96/ELF elf_slide_encoder.pth and fail unless it is the pinned file.

        A random or wrong checkpoint still loads and returns plausible vectors, so the check runs
        before any pooling, in every cell that reads the weights."""
        ckpt = Path(hf_hub_download("luoxd96/ELF", "elf_slide_encoder.pth"))
        size = ckpt.stat().st_size
        digest = sha256_file(ckpt)
        if size != ELF_SLIDE_ENCODER_BYTES or digest != ELF_SLIDE_ENCODER_SHA256:
            raise RuntimeError(
                f"ELF slide-encoder checkpoint mismatch: {size} B sha256 {digest}; "
                f"expected {ELF_SLIDE_ENCODER_BYTES} B sha256 {ELF_SLIDE_ENCODER_SHA256}"
            )
        return ckpt

    # ── (k) tile-encoder adapters (mmf_tmb/elf_features/encoders.py recipes) ──────────────
    class TimmEncoder:
        """UNI, Prov-GigaPath, Virchow2, H-optimus-0 via timm hf-hub loaders (fp16 on GPU)."""

        def __init__(self, fm: str, device: str = "cuda"):
            self.fm = fm
            self.spec = FM_SPECS[fm]
            self.device = device
            self._model = None
            self._transform = None

        def load(self):
            key = self.fm
            if key == "uni":
                self._model = timm.create_model(
                    "hf-hub:MahmoodLab/UNI", pretrained=True, init_values=1e-5, dynamic_img_size=True
                )
                self._transform = create_transform(
                    **resolve_data_config(self._model.pretrained_cfg, model=self._model)
                )
            elif key == "gigapath":
                self._model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
                self._transform = tv_transforms.Compose([
                    tv_transforms.Resize(self.spec["resize_px"],
                                         interpolation=tv_transforms.InterpolationMode.BICUBIC),
                    tv_transforms.CenterCrop(self.spec["input_px"]),
                    tv_transforms.ToTensor(),
                    tv_transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
                ])
            elif key == "virchow2":
                from timm.layers import SwiGLUPacked

                self._model = timm.create_model(
                    "hf-hub:paige-ai/Virchow2", pretrained=True,
                    mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU,
                )
                self._transform = create_transform(
                    **resolve_data_config(self._model.pretrained_cfg, model=self._model)
                )
            elif key == "h0":
                self._model = timm.create_model(
                    "hf-hub:bioptimus/H-optimus-0", pretrained=True,
                    init_values=1e-5, dynamic_img_size=False,
                )
                self._transform = tv_transforms.Compose([
                    tv_transforms.Resize(self.spec["input_px"],
                                         interpolation=tv_transforms.InterpolationMode.BICUBIC),
                    tv_transforms.CenterCrop(self.spec["input_px"]),
                    tv_transforms.ToTensor(),
                    tv_transforms.Normalize(_H0_MEAN, _H0_STD),
                ])
            else:
                raise ValueError(f"no timm recipe for {key!r}")
            self._model.to(self.device).eval()
            if str(self.device).startswith("cuda"):
                self._model = self._model.half()  # fp16 weights so all five fit one GPU
            for p in self._model.parameters():
                p.requires_grad_(False)
            return self

        def _stack(self, tiles_uint8):
            with ThreadPoolExecutor(max_workers=8) as _p:
                _tensors = list(_p.map(
                    lambda t: self._transform(Image.fromarray(t)), tiles_uint8))
            return torch.stack(_tensors).to(self.device)

        def _autocast(self):
            if str(self.device).startswith("cuda"):
                return torch.autocast(device_type="cuda", dtype=torch.float16)
            from contextlib import nullcontext

            return nullcontext()

        def encode_batch(self, tiles_uint8):
            x = self._stack(tiles_uint8)
            with torch.inference_mode(), self._autocast():
                out = self._forward(x)
            return out.float().cpu().numpy().astype(np.float32)

        def _forward(self, x):
            if self.fm == "virchow2":
                out = self._model(x)  # [B, 1+4+256, 1280]; tokens 1-4 are registers
                return torch.cat([out[:, 0], out[:, 5:].mean(1)], dim=-1)  # [B, 2560]
            return self._model(x)  # uni / gigapath / h0 -> [B, C]

    class TridentConchEncoder:
        """CONCH v1.5 via the embedded TRIDENT conchv1_5 module (author-recommended recipe).

        ViT-L/16 @ 448 px + attentional pooler → [B, 768]; runs under fp16 autocast with the
        encoder's own eval_transforms (Resize448 BILINEAR + CenterCrop448 + ImageNet norm)."""

        def __init__(self, fm: str, device: str = "cuda", trident_mod=None):
            self.fm = fm
            self.spec = FM_SPECS[fm]
            self.device = device
            self._trident_mod = trident_mod
            self._model = None
            self._transform = None
            self._precision = torch.float16

        def load(self):
            weights_path = hf_hub_download(
                self.spec["hf_repo"], "pytorch_model_vision.bin"
            )
            self._model, self._transform = self._trident_mod.create_model_from_pretrained(
                checkpoint_path=str(weights_path), img_size=self.spec["input_px"]
            )
            self._model.to(self.device).eval()
            for p in self._model.parameters():
                p.requires_grad_(False)
            print(f"[conch] TRIDENT conch_v15 recipe on {self.device}, precision={self._precision}",
                  flush=True)
            return self

        def _stack(self, tiles_uint8):
            with ThreadPoolExecutor(max_workers=8) as _p:
                _tensors = list(_p.map(
                    lambda t: self._transform(Image.fromarray(t)), tiles_uint8))
            return torch.stack(_tensors).to(self.device)

        def encode_batch(self, tiles_uint8):
            x = self._stack(tiles_uint8)
            with torch.inference_mode():
                if str(self.device).startswith("cuda"):
                    with torch.autocast(device_type="cuda", dtype=self._precision):
                        out = self._model(x)
                else:
                    out = self._model(x)
            if isinstance(out, (tuple, list)):
                out = out[0]
            return out.float().cpu().numpy().astype(np.float32)

    def make_encoder(fm: str, device: str, trident_mod=None):
        if FM_SPECS[fm]["loader"] == "trident":
            return TridentConchEncoder(fm, device, trident_mod=trident_mod).load()
        return TimmEncoder(fm, device).load()

    def encode_slide(encoder, tiles_uint8, batch_size: int = 128):
        """Encode a slide's tiles → [N, patch_dim] float32 (pipelined CPU↔GPU).

        The next batch's CPU transforms (_stack) run on a background thread while
        the GPU encodes the current batch, hiding the CPU preprocessing latency
        behind GPU compute time."""
        if not tiles_uint8:
            raise ValueError("no tiles to encode")
        outs = []
        _prep = ThreadPoolExecutor(max_workers=1, thread_name_prefix="elf-prep")

        def _stack_batch(i):
            batch = np.stack(tiles_uint8[i: i + batch_size])
            return encoder._stack(batch)

        _fut = None
        for i in range(0, len(tiles_uint8), batch_size):
            x = _fut.result() if _fut is not None else _stack_batch(i)
            nxt = i + batch_size
            _fut = _prep.submit(_stack_batch, nxt) if nxt < len(tiles_uint8) else None
            with torch.inference_mode():
                if hasattr(encoder, "_autocast"):
                    with encoder._autocast():
                        out = encoder._forward(x)
                else:
                    if str(encoder.device).startswith("cuda"):
                        with torch.autocast(device_type="cuda", dtype=encoder._precision):
                            out = encoder._model(x)
                    else:
                        out = encoder._model(x)
                if isinstance(out, (tuple, list)):
                    out = out[0]
            outs.append(out.float().cpu().numpy().astype(np.float32))
        _prep.shutdown(wait=False)
        return np.concatenate(outs, axis=0)

    def encode_slide_concurrent(encoders, tiles_uint8, fms, batch_size):
        """Encode all FMs for a slide concurrently — each batch goes through all models
        on separate CUDA streams, then syncs once per batch.

        VRAM: all 5 models' weights (~7 GB) + 5 × per-FM activations.  At batch=128:
        ~60 GB peak (63 % of 95 GB).  The GPU scheduler interleaves kernels from
        different streams, keeping all 188 SMs busy with a richer mix of compute and
        memory operations than a single model can offer.

        CPU transforms (_stack) for the next batch run on a background thread while
        the GPU encodes the current batch, hiding CPU latency behind GPU compute.
        """
        if not tiles_uint8:
            raise ValueError("no tiles to encode")
        n = len(tiles_uint8)
        feats_by_fm = {fm: [] for fm in fms}
        streams = {fm: torch.cuda.Stream() for fm in fms}
        _prep = ThreadPoolExecutor(max_workers=1, thread_name_prefix="elf-prep")

        def _prep_batch(fm_list, start):
            chunk = tiles_uint8[start: start + batch_size]
            batch = np.stack(chunk)
            return {fm: encoders[fm]._stack(batch) for fm in fm_list}

        _next_fut = None
        for i in range(0, n, batch_size):
            _inputs = _next_fut.result() if _next_fut is not None else _prep_batch(fms, i)
            nxt = i + batch_size
            _next_fut = _prep.submit(_prep_batch, fms, nxt) if nxt < n else None

            # Inputs were materialized on the default stream (the prep thread's .to(device)).
            # Each side stream must wait for that H2D copy before reading, and record_stream stops
            # the caching allocator reusing an input buffer while a side stream still reads it.
            _default = torch.cuda.current_stream()
            for fm in fms:
                streams[fm].wait_stream(_default)
                _inputs[fm].record_stream(streams[fm])
            _outputs = {}
            for fm in fms:
                with torch.cuda.stream(streams[fm]):
                    with torch.inference_mode():
                        enc = encoders[fm]
                        if hasattr(enc, "_autocast"):
                            with enc._autocast():
                                out = enc._forward(_inputs[fm])
                        else:
                            if str(enc.device).startswith("cuda"):
                                with torch.autocast("cuda", dtype=enc._precision):
                                    out = enc._model(_inputs[fm])
                            else:
                                out = enc._model(_inputs[fm])
                        if isinstance(out, (tuple, list)):
                            out = out[0]
                    _outputs[fm] = out

            torch.cuda.synchronize()
            for fm in fms:
                feats_by_fm[fm].append(
                    _outputs[fm].float().cpu().numpy().astype(np.float32))
                del _inputs[fm], _outputs[fm]

        _prep.shutdown(wait=False)
        return {fm: np.concatenate(feats_by_fm[fm], axis=0) for fm in fms}

    # ── (l) runtime modules from the embedded bitstrings + ELF slide pooling ──────────────
    _RUNTIME_MODULES = {}

    def write_runtime_modules(work: Path):
        """Inflate the bitstrings next to the scratch dir:
        repos/elf_slide_encoder_model.py (lilab-stanford/ELF inference/model.py, verbatim)
        repos/trident_conchv1_5.py       (mahmoodlab/TRIDENT conchv1_5.py, verbatim + shim)."""
        work = Path(work)
        repos = work / "repos"
        repos.mkdir(parents=True, exist_ok=True)
        elf_path = repos / "elf_slide_encoder_model.py"
        conch_path = repos / "trident_conchv1_5.py"
        elf_path.write_text(_inflate_b64(ELF_MODEL_PY_B64), encoding="utf-8")
        conch_path.write_text(_inflate_b64(TRIDENT_CONCH_PY_B64), encoding="utf-8")
        compile(elf_path.read_text(), str(elf_path), "exec")     # fail fast on bad assets
        compile(conch_path.read_text(), str(conch_path), "exec")
        _RUNTIME_MODULES["elf"] = elf_path
        _RUNTIME_MODULES["conch"] = conch_path
        return elf_path, conch_path

    def load_runtime_modules():
        import importlib.util

        if "modules" in _RUNTIME_MODULES:
            return _RUNTIME_MODULES["modules"]
        elf_path, conch_path = _RUNTIME_MODULES["elf"], _RUNTIME_MODULES["conch"]

        def _load(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod

        modules = {
            "elf": _load("elf_slide_encoder_model", elf_path),
            "conch": _load("trident_conchv1_5", conch_path),
        }
        _RUNTIME_MODULES["modules"] = modules
        return modules

    def load_elf_slide_encoder(device):
        """luoxd96/ELF elf_slide_encoder.pth → interpolate → LayerNorm → 8-head gated ABMIL."""
        ckpt = verified_elf_checkpoint()
        elf_mod = load_runtime_modules()["elf"]
        return elf_mod.load_encoder(ckpt, device=device), elf_mod

    def elf_pool_features(elf_mod, elf_model, fm: str, feats: np.ndarray, device):
        """Patch features [N, C] → BOTH pooled slide vectors of the ELF slide encoder.

        Mirrors ELF's extract_multiple_model_slide_embedding: preprocess_patch_features
        (virchow2 2560 → 1280 by averaging the two halves) → [1, N, C] → ABMIL, whose
        forward returns (features_dim [1, C], features_768 [1, 768], attention [1, 1, N]).
        Both are the same attention weights applied to (a) the native FM features and
        (b) the interpolate→LayerNorm 768-d space where the attention was computed.
        Returns (vec_dim [slide_dim], vec_768 [768]) — float32, flattened."""
        x = torch.from_numpy(np.asarray(feats, dtype=np.float32))
        x = elf_mod.preprocess_patch_features(x, ELF_FLAG[fm])
        with torch.inference_mode():
            xb = x.unsqueeze(0).to(device)
            lens = torch.tensor([xb.shape[-1]], device=device)
            features_dim, features_768, _attention = elf_model(xb, lens=lens)
        return (
            features_dim.detach().float().cpu().numpy().reshape(-1),
            features_768.detach().float().cpu().numpy().reshape(-1),
        )

    # ── (m) done-set machinery — the no-re-extraction guarantee ───────────────────────────
    def fm_store_dirs(fs, remote_store_dir):
        """remote_store_dir/<fm> for all five backbones (creates the folders on first run)."""
        return {fm: remote_store_dir / fm for fm in FM_ORDER}

    def refresh_done_remote(fs, remote_store_dir, fm_ids):
        """Full re-listing of slide_npy/<fm>/ → {fm: set(slide_key)} — the resume done-set.

        One paginated listing per fm folder (~3 pages for ~2k files); the listing refreshes
        DRIVE_ID_CACHE entries so subsequent npy uploads update-in-place instead of creating
        duplicates. Embeddings uploaded by ANY account appear here."""
        done = {}
        base_norm = gdrive_norm(fs, remote_store_dir)
        for fm in FM_ORDER:
            fid = fm_ids[fm]
            children = retry_fs_op(lambda _fid=fid: list_drive_children(fs, _fid, folders_only=False))
            keys = {n[:-4] for n in children if n.endswith(".npy")}
            for n, cid in children.items():
                DRIVE_ID_CACHE[f"{base_norm}/{fm}/{n}"] = cid
            DRIVE_PREWARMED_PARENTS.add(f"{base_norm}/{fm}")
            done[fm] = keys
        return done

    def fresh_fm_done(fs, remote_store_dir, fm_ids, fm: str, key: str) -> bool:
        """Targeted pre-encode probe: does slide_npy/<fm>/<key>.npy exist on Drive RIGHT NOW?

        This bypasses the prewarm/id caches with one direct files().list query — the hard
        layer of the no-re-extraction guarantee: an embedding another account uploaded
        seconds ago is never encoded again."""
        fid = fm_ids[fm]
        escaped = f"{key}.npy".replace("\\", "\\\\").replace("'", "\\'")
        q = f"'{fid}' in parents and name = '{escaped}' and trashed = false"
        res = (
            drive_srv(fs).files().list(
                q=q, fields="files(id, size)", pageSize=5, spaces="drive",
                supportsAllDrives=True, includeItemsFromAllDrives=True,
            ).execute(num_retries=3)
        )
        files = res.get("files", [])
        if files:
            norm = f"{gdrive_norm(fs, remote_store_dir)}/{fm}/{key}.npy"
            DRIVE_ID_CACHE[norm] = files[0]["id"]
            return True
        return False

    def refresh_done_both(fs, remote_store_dir, fm_ids, remote_store_dir_768, fm_ids_768):
        """Dual-output done-set: done[fm] = slide keys whose BOTH outputs exist on Drive.

        features_dim: slide_npy/<fm>/<key>.npy · features_768: slide_npy_768/<fm>/<key>.npy.
        Returns (done_both, done_dim, done_768) — the per-output sets are kept for reporting."""
        d_dim = refresh_done_remote(fs, remote_store_dir, fm_ids)
        d_768 = refresh_done_remote(fs, remote_store_dir_768, fm_ids_768)
        return {fm: d_dim[fm] & d_768[fm] for fm in FM_ORDER}, d_dim, d_768

    def fresh_fm_done_both(fs, remote_store_dir, fm_ids, remote_store_dir_768, fm_ids_768,
                           fm: str, key: str) -> bool:
        """Targeted pre-encode probe: do BOTH outputs of (fm, key) exist on Drive RIGHT NOW?"""
        return (
            fresh_fm_done(fs, remote_store_dir, fm_ids, fm, key)
            and fresh_fm_done(fs, remote_store_dir_768, fm_ids_768, fm, key)
        )

    # ── (n) Track D split decode (mmf-tmb splits/track_d.csv, MIT — embedded bitstring) ───
    def load_track_d_split():
        csv_text = zlib.decompress(base64.b64decode(TRACK_D_CSV_B64)).decode("utf-8")
        return pl.read_csv(io.StringIO(csv_text))

    def order_by_role(df):
        """Order slides development → validation → external_test, keeping index order within
        a role (mmf_tmb/elf_features/io.py order_by_role): TCGA development and validation
        slides embed first, CPTAC external-test slides last."""
        df = df.with_columns(
            pl.col("ROLE").replace_strict(ROLE_PRIORITY, default=99).alias("_role_pri")
        )
        return df.sort("_role_pri", maintain_order=True).drop("_role_pri")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # TCGA-UCEC · ELF 5-foundation-model slide embeddings (marimo · Molab · Blackwell)

    Standalone molab port of the **ELF slide-embedding stage** of `DEVOLOPER-1/mmf-tmb`
    (Track D · 10x). For each slide of the frozen Track D split, on the same pre-tiled Drive
    shards (`uterus_tmb_data/processed/wsi_tiles/tile256_mpp0.50_jpg95_tum50/slides/<SLIDE_FOLDER>/tiles.tar`,
    kept tiles, 0.5 µm/px), this notebook extracts and stores the **five pathology
    foundation-model embeddings pooled by the pretrained ELF slide encoder**:

    `tiles.tar → kept tiles → 2×2 stitching (10x, 256 µm FoV) → 5 tile encoders (fp16,
    resident on GPU) → patch features h5 (transient) → ELF slide encoder (interpolate →
    LayerNorm → 8-head ABMIL, Virchow2 2560 → 1280) → BOTH slide outputs:
    slide_npy/<fm>/<SLIDE_FOLDER>.npy (features_dim) and slide_npy_768/<fm>/<SLIDE_FOLDER>.npy
    (features_768) → Drive`.

    | component | pinned source | input → output |
    |---|---|---|
    | tile encoders | `MahmoodLab/UNI` · `MahmoodLab/conchv1_5` (TRIDENT conch_v15 recipe) · `prov-gigapath/prov-gigapath` · `paige-ai/Virchow2` · `bioptimus/H-optimus-0` — exact `mmf_tmb/elf_features/{specs,encoders}.py` recipes | `256² patch → [1024 / 768 / 1536 / 2560 / 1536]` |
    | slide pooling | `luoxd96/ELF elf_slide_encoder.pth` — code embedded verbatim from `lilab-stanford/ELF inference/model.py` (bitstring, GPL-3.0) | one forward → **two** outputs: `features_dim [1, C]` (uni 1024 · conch 768 · gigapath 1536 · virchow2 1280 · h0 1536 = 6,144) and `features_768 [1, 768]` (5 × 768 = 3,840) |
    | assembly | `scripts/embed_elf.py` convention | patient mean-pool → TWO parquets: 6,144-d (features_dim) + 3,840-d (features_768), fail-closed |

    **Two outputs, one forward** — the ELF slide encoder's forward returns
    `(features_dim, features_768, attention)`: the same attention weights applied to the
    native FM feature space (`features_dim`, width C) and to the interpolate→LayerNorm
    768-d space where the attention was computed (`features_768`). Both are stored per
    slide/FM and per patient; the paper's ensemble ("concatenate features_dim") is the
    6,144-d parquet, and the 768-d output is the shared-space alternative.

    **Molab tuning** — all five tile encoders stay resident in fp16 (~7 GB VRAM) and each
    slide's tiles are read **once** from `tiles.tar` and encoded by every pending model;
    the ELF slide encoder pools each model's patches in-process (no ELF clone, no
    TRIDENT install — both files are embedded as compressed bitstrings). Shards are
    prefetched **2 slides ahead** onto the scratch dir, each local `tiles.tar` is deleted
    immediately after materialization, transient patch h5 are pruned after pooling, and
    every finished npy of each output is uploaded to Drive **immediately**.

    **Multiple accounts** — every account re-lists the Drive done-set **before the run**,
    then again **before every N slides** (settings, default 16) and, per default, probes the
    exact `slide_npy/<fm>/<SLIDE_FOLDER>.npy` + `slide_npy_768/<fm>/<SLIDE_FOLDER>.npy`
    **immediately before each GPU pass**. A (slide, fm) whose **both** outputs exist on
    Drive is **never re-extracted** (hard limit); an optional shard (index modulo) can
    additionally partition the cohort between accounts.

    The 6,144-d patient parquet this notebook writes is `embed_elf.py`-compatible
    (`patient_id` + `uni_0…h0_1535`), so `mmf_tmb/proposed/` consumes it unchanged; the
    3,840-d companion parquet uses the same `<fm>_<i>` naming (i = 0…767 per fm).
    """)


@app.cell
def _():
    settings = mo.ui.form(
        mo.ui.dictionary(
            {
                "storage": mo.ui.radio(
                    options=["Google Drive (Molab)", "local folder (HPC)"],
                    value="Google Drive (Molab)",
                    label="Storage backend",
                ),
                "source_data_root": mo.ui.text(
                    value="uterus_tmb_data",
                    label="Source data root (Drive folder name, URL, or ID; containing processed/wsi_tiles/…)",
                ),
                "output_drive_dest": mo.ui.text(
                    value="uterus_tmb_data/nature_inspired_project/phase_2",
                    label="Destination folder (Drive path, URL, or ID) — the HPC uploader's phase_2 id "
                          "1m9-taasmWh64ZKb8kmONzLTG1QzIQ99Y works too",
                ),
                "experiment_folder_name": mo.ui.text(
                    value="Proposed_ELF_NIC_TrackD/embeddings",
                    label="Experiment subfolder inside destination — npy land at "
                          "<dest>/<subfolder>/slide_npy/<fm>/<SLIDE_FOLDER>.npy and "
                          "<dest>/<subfolder>/slide_npy_768/<fm>/<SLIDE_FOLDER>.npy",
                ),
                "hf_token": mo.ui.text(
                    value="",
                    label="Hugging Face token with the 5 gated repos granted (seeker20th). Leave empty to reuse the cached token",
                ),
                "gdrive_client_secret": mo.ui.text(
                    value="",
                    label="Google Drive OAuth client secret (the installed-app client's secret string). Needed once for first-run Drive consent; leave empty if Drive creds are already cached or GDRIVE_CLIENT_SECRET is set",
                ),
                "cohort_scope": mo.ui.radio(
                    options=[
                        "Track D split (embedded splits/track_d.csv — 1,664 patients, role-ordered)",
                        "All patients in dataset_index.parquet",
                    ],
                    value="Track D split (embedded splits/track_d.csv — 1,664 patients, role-ordered)",
                    label="Cohort scope",
                ),
                "fov": mo.ui.radio(
                    options=["10x", "20x"],
                    value="10x",
                    label="Field of view — 10x = 2×2 stitched 256 µm FoV (matches ELF pretraining, ~4× faster); 20x = native tiles",
                ),
                "fms": mo.ui.text(
                    value="uni, conch, gigapath, virchow2, h0",
                    label="Foundation models to extract (comma-separated subset of uni, conch, gigapath, virchow2, h0)",
                ),
                "slide_limit": mo.ui.number(
                    start=0, stop=100000, step=1, value=0,
                    label="Slide limit (0 = full cohort; e.g. 4 for a quick smoke test)",
                ),
                "shard_count": mo.ui.number(
                    start=1, stop=64, step=1, value=1,
                    label="Shard count (split the cohort across N accounts; 1 = this account takes everything)",
                ),
                "shard_index": mo.ui.number(
                    start=0, stop=63, step=1, value=0,
                    label="Shard index of THIS account (0-based; the done-set checks make overlapping shards safe anyway)",
                ),
                "resume_check_every_n": mo.ui.number(
                    start=1, stop=1000, step=1, value=16,
                    label="Re-check the Drive done-set before every N slide extractions (concurrent-account sync)",
                ),
                "per_item_probe": mo.ui.checkbox(
                    True,
                    label="Probe the exact slide_npy/<fm>/<key>.npy right before each GPU pass (hard no-re-extraction guarantee)",
                ),
                "batch_size": mo.ui.number(
                    start=1, stop=1024, step=1, value=128,
                    label="Patches per GPU batch per foundation model (concurrent 5-FM: 128→~60 GB; serial: 512→~49 GB)",
                ),
                "work_dir": mo.ui.text(
                    value=str(Path.home() / "elf_scratch"),
                    label="Local scratch dir (shard prefetch + transient patch h5 + local npy cache + HF-visible repos)",
                ),
                "do_extract": mo.ui.checkbox(
                    True,
                    label="Extraction: tiles.tar → 10x stitching → 5 encoders → ELF pooling → BOTH slide outputs "
                          "(slide_npy/<fm>/<SLIDE>.npy features_dim + slide_npy_768/<fm>/<SLIDE>.npy features_768)",
                ),
                "concurrent_fms": mo.ui.checkbox(
                    True,
                    label="Concurrent multi-FM: all 5 models encode each batch on separate CUDA streams (~60 GB VRAM at batch=128; untick for serial 1-FM-at-a-time)",
                ),
                "do_assemble": mo.ui.checkbox(
                    False,
                    label="Assembly: patient-level parquets — 6,144-d (features_dim) + 3,840-d (features_768), "
                          "embed_elf.py format, fail-closed + completeness CSV",
                ),
                "role_order": mo.ui.radio(
                    options=["development-first", "external-first"],
                    value="development-first",
                    label="Processing order — development-first (HPC default) or external-first (Molab tail-first; keeps the two pipelines' frontiers apart)",
                ),
            }
        ),
        submit_button_label="Start ELF extraction",
    )
    settings
    return (settings,)


@app.cell
def _(settings):
    # Headless / agent-driven launch (marimo pair / MCP on a Molab GPU session): when
    # ELF_MOLAB_CONFIG points to a JSON file, use it (merged over the form defaults) so the
    # notebook runs without the interactive form. Otherwise gate on the form as usual.
    _cfg_path = os.environ.get("ELF_MOLAB_CONFIG", "")
    if _cfg_path and Path(_cfg_path).is_file():
        _d = {
            "storage": "Google Drive (Molab)",
            "source_data_root": "uterus_tmb_data",
            "output_drive_dest": "uterus_tmb_data/nature_inspired_project/phase_2",
            "experiment_folder_name": "Proposed_ELF_NIC_TrackD/embeddings",
            "hf_token": "",
            "gdrive_client_secret": "",
            "cohort_scope": "Track D split (embedded splits/track_d.csv — 1,664 patients, role-ordered)",
            "fov": "10x",
            "fms": "uni, conch, gigapath, virchow2, h0",
            "slide_limit": 0,
            "shard_count": 1,
            "shard_index": 0,
            "resume_check_every_n": 16,
            "per_item_probe": True,
            "batch_size": 128,
            "work_dir": str(Path.home() / "elf_scratch"),
            "do_extract": True,
            "concurrent_fms": True,
            "do_assemble": False,
            "role_order": "development-first",
        }
        S = {**_d, **json.loads(Path(_cfg_path).read_text())}
    else:
        mo.stop(settings.value is None, mo.md("**Configure the form above, then press Start ELF extraction.**"))
        S = settings.value
    STORAGE = S["storage"]
    SOURCE_ROOT_STR = S["source_data_root"].strip()   # NOT strip("/"): local HPC roots
    OUTPUT_DEST_STR = S["output_drive_dest"].strip()  # are absolute paths — keep them so
    EXP_FOLDER_NAME = S["experiment_folder_name"].strip().strip("/")
    HF_TOKEN_STR = str(S["hf_token"]).strip()
    GDRIVE_SECRET_STR = str(S.get("gdrive_client_secret", "")).strip() or os.environ.get("GDRIVE_CLIENT_SECRET", "")
    COHORT_SCOPE = S["cohort_scope"]
    ELF_FOV = S["fov"]
    _fm_raw = [p.strip().lower() for p in str(S["fms"]).split(",") if p.strip()]
    FMS = [f for f in FM_ORDER if f in _fm_raw] or list(FM_ORDER)
    _bad = [f for f in _fm_raw if f not in FM_ORDER]
    if _bad:
        print(f"⚠ unknown fm keys ignored: {_bad} (valid: {FM_ORDER})", flush=True)
    SLIDE_LIMIT = int(S["slide_limit"]) or None
    SHARD_COUNT = max(1, int(S["shard_count"]))
    SHARD_INDEX = int(S["shard_index"])
    assert SHARD_INDEX < SHARD_COUNT, f"shard_index {SHARD_INDEX} must be < shard_count {SHARD_COUNT}"
    RESUME_EVERY_N = max(1, int(S["resume_check_every_n"]))
    PER_ITEM_PROBE = bool(S["per_item_probe"])
    BATCH_SIZE = max(1, int(S["batch_size"]))
    WORK = Path(S["work_dir"]).expanduser()
    DO = {k[3:]: v for k, v in S.items() if k.startswith("do_")}
    CONCURRENT_FMS = bool(S.get("concurrent_fms", True))
    ROLE_ORDER = str(S.get("role_order", "development-first"))

    # ── Molab tuning (RTX PRO 6000 Blackwell · 4 vCPUs / 160 GB RAM) ──
    PREFETCH_SLIDES = 4     # slides prefetched ahead of the pool (Drive → scratch; 4 for 95 GB GPU)
    PATCH_DATASET = "track_d_10x" if ELF_FOV == "10x" else "track_d"

    for _sub in ("shards", "elf_patch", "elf_store", "repos"):
        (WORK / _sub).mkdir(parents=True, exist_ok=True)
    LOG_PATH = WORK / "extraction_log.jsonl"
    print(
        f"storage={STORAGE} | work={WORK} | fov={ELF_FOV} (dataset {PATCH_DATASET}) | "
        f"fms={FMS} | batch={BATCH_SIZE} | cohort={COHORT_SCOPE.split(' (')[0]} | "
        f"shard={SHARD_INDEX + 1}/{SHARD_COUNT} | resume_check_every={RESUME_EVERY_N} slides | "
        f"per_item_probe={PER_ITEM_PROBE} | concurrent_fms={CONCURRENT_FMS} | slide_limit={SLIDE_LIMIT}",
        flush=True,
    )
    return (
        BATCH_SIZE,
        COHORT_SCOPE,
        CONCURRENT_FMS,
        DO,
        ELF_FOV,
        EXP_FOLDER_NAME,
        FMS,
        GDRIVE_SECRET_STR,
        HF_TOKEN_STR,
        LOG_PATH,
        OUTPUT_DEST_STR,
        PATCH_DATASET,
        PER_ITEM_PROBE,
        PREFETCH_SLIDES,
        RESUME_EVERY_N,
        ROLE_ORDER,
        SHARD_COUNT,
        SHARD_INDEX,
        SLIDE_LIMIT,
        SOURCE_ROOT_STR,
        STORAGE,
        WORK,
    )


@app.cell
def _(GDRIVE_SECRET_STR, STORAGE):
    # ---- One-time Google Drive authorization (marimo UI OAuth flow; same transport as
    # TCGA_UCEC_HoverNet_Molab.py / TCGA_UCEC_GigaPath_Molab.py). gdrive-fsspec
    # authenticates through pydata-google-auth, whose console prompt (stdin) does not work
    # inside marimo cells. This cell completes the identical OAuth flow (same client,
    # scopes, PKCE) via a marimo UI and writes the exact cache pydata-google-auth reads:
    # ~/.config/pydata/pydata_google_credentials.json
    #
    # NOTE: marimo does not propagate underscore-prefixed names from the
    # with app.setup: block into cells, so _GDRIVE_SCOPES / _GDRIVE_WEB_CLIENT
    # (defined in the setup block) are not visible here.  We redefine them locally
    # with slightly different names to avoid any marimo “duplicate definition” lint.
    gdrive_creds_path = os.path.join(
        os.path.expanduser("~"), ".config", "pydata", "pydata_google_credentials.json"
    )
    if not STORAGE.startswith("Google"):
        gdrive_code_form = None
        gdrive_auth_panel = mo.md("✅ **Local-folder mode** — no Google Drive OAuth needed.")
    elif os.path.isfile(gdrive_creds_path):
        gdrive_code_form = None
        gdrive_auth_panel = mo.md(
            "✅ **Drive credentials already cached** — run the storage/connect cell below."
        )
    else:
        _gdrive_scopes = ["https://www.googleapis.com/auth/drive"]
        _gdrive_web_client = {
            "installed": {
                "client_id": "262006177488-ka1m0ue4fptfmt9siejdd5lom7p39upa.apps.googleusercontent.com",
                "client_secret": GDRIVE_SECRET_STR,  # from the settings form (or GDRIVE_CLIENT_SECRET env),
                "redirect_uris": ["https://pydata-google-auth.readthedocs.io/en/latest/oauth.html"],
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        }
        _holder = DRIVE_TLS.__dict__
        gdrive_code_form = mo.ui.form(
            mo.ui.text(label="Authorization code from Google"),
            submit_button_label="Authorize Drive",
        )
        if _holder.get("oauth_flow") is None:
            _flow = GDriveAuthFlow.from_client_config(_gdrive_web_client, scopes=_gdrive_scopes)
            _flow.redirect_uri = _gdrive_web_client["installed"]["redirect_uris"][0]
            _auth_url, _ = _flow.authorization_url(access_type="offline", prompt="consent")
            _holder["oauth_flow"] = _flow
            _holder["oauth_url"] = _auth_url
        gdrive_auth_panel = mo.vstack(
            [
                mo.md(
                    f"""
                    ### 🔑 Authorize Google Drive (one-time per environment)
                    1. Open the [authorization link]({_holder["oauth_url"]}) and sign in with your Google account.
                    2. Google redirects to a page that displays a **verification code** — copy it.
                    3. Paste the code below and press **Authorize Drive**.
                    """
                ),
                gdrive_code_form,
            ]
        )
    gdrive_auth_panel
    return gdrive_code_form, gdrive_creds_path


@app.cell
def _(STORAGE, gdrive_code_form, gdrive_creds_path):
    if not STORAGE.startswith("Google") or os.path.isfile(gdrive_creds_path):
        gdrive_auth_ready = True
        gdrive_auth_result = mo.md(
            "✅ **Drive credentials ready** — run the storage/connect cell below."
        )
    else:
        _code = (gdrive_code_form.value or "").strip() if gdrive_code_form is not None else ""
        if _code:
            try:
                _flow = DRIVE_TLS.__dict__.get("oauth_flow")
                if _flow is None:
                    raise RuntimeError(
                        "no pending authorization session — re-run the cell above for a fresh link"
                    )
                _flow.fetch_token(code=_code)
                pydata_cache._save_user_account_credentials(_flow.credentials, gdrive_creds_path)
                DRIVE_TLS.__dict__.pop("oauth_flow", None)
                DRIVE_TLS.__dict__.pop("oauth_url", None)
                gdrive_auth_ready = True
                gdrive_auth_result = mo.md(
                    "✅ **Authorized!** Credentials cached at `~/.config/pydata/pydata_google_credentials.json`."
                )
            except Exception as _e:
                gdrive_auth_ready = False
                gdrive_auth_result = mo.md(
                    f"⚠️ Authorization failed: `{type(_e).__name__}: {_e}` — check the code and "
                    "press **Authorize Drive** again (or re-run the cell above for a fresh link)."
                )
        else:
            gdrive_auth_ready = False
            gdrive_auth_result = mo.md("⏳ Waiting for the authorization code — paste it in the form above.")
    gdrive_auth_result
    return (gdrive_auth_ready,)


@app.cell
def _(HF_TOKEN_STR):
    # ---- One-time Hugging Face authorization. The five tile encoders live in GATED repos
    # (UNI, conchv1_5, Virchow2 are CC-BY-NC-ND); docs/ELF_MODEL_ACCESS.md verified access
    # under the `seeker20th` account on 2026-12-12. luoxd96/ELF is open/ungated.
    _hf_token_file = Path.home() / ".cache" / "huggingface" / "token"
    _have_env_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if HF_TOKEN_STR:
        try:
            hf_login(HF_TOKEN_STR, add_to_git_credential=False)
            _who = hf_whoami()
            hf_ready = True
            hf_auth_panel = mo.md(
                f"✅ **Logged in to Hugging Face as `{_who.get('name', '?')}`** "
                "(token cached for this session's HF cache)."
            )
        except Exception as _e:
            hf_ready = False
            hf_auth_panel = mo.md(
                f"⚠️ HF login failed: `{type(_e).__name__}: {_e}` — check the token "
                "(needs `read` scope and access to the five gated repos)."
            )
    else:
        try:
            _who = hf_whoami()
            hf_ready = True
            hf_auth_panel = mo.md(
                f"✅ **Hugging Face identity already available: `{_who.get('name', '?')}`** "
                f"(cached token at `{_hf_token_file}`)."
            )
        except Exception:
            hf_ready = False
            hf_auth_panel = mo.md(
                "⚠️ **No Hugging Face token** — paste a token (with the five gated repos granted) "
                "in the settings form's `hf_token` field and re-run this cell. "
                "The preflight below will fail closed without it."
            )
    hf_auth_panel
    return (hf_ready,)


@app.cell
def _(
    EXP_FOLDER_NAME,
    OUTPUT_DEST_STR,
    SOURCE_ROOT_STR,
    STORAGE,
    gdrive_auth_ready,
):
    # ---- Connect to storage + resolve source root (Drive folder URL / ID / shortcut aware) ----
    if STORAGE.startswith("Google"):
        assert gdrive_auth_ready, "Authorize Google Drive in the cells above first."
        fs = GoogleDriveFileSystem(
            use_listings_cache=True, skip_instance_cache=True,
            auth_kwargs={"use_local_webserver": False},
        )
        _src_id = extract_drive_folder_id_from_url(SOURCE_ROOT_STR)
        if _src_id and _src_id != SOURCE_ROOT_STR:
            register_drive_folder_shortcut(fs, "_source_data_root", _src_id)
            src_root = UPath("gdrive://_source_data_root", fs=fs)
        else:
            src_root = UPath(f"gdrive://{SOURCE_ROOT_STR.strip('/')}", fs=fs)
        _dst_id = extract_drive_folder_id_from_url(OUTPUT_DEST_STR)
        if _dst_id and _dst_id != OUTPUT_DEST_STR:
            register_drive_folder_shortcut(fs, "_target_experiment_parent", _dst_id)
            dest_parent = UPath("gdrive://_target_experiment_parent", fs=fs)
        else:
            dest_parent = UPath(f"gdrive://{OUTPUT_DEST_STR.strip('/')}", fs=fs)
    else:
        fs = fsspec.filesystem("file")
        src_root = UPath(str(Path(SOURCE_ROOT_STR).expanduser()))
        dest_parent = UPath(str(Path(OUTPUT_DEST_STR).expanduser()))

    slides_path = src_root / "processed" / "wsi_tiles" / "tile256_mpp0.50_jpg95_tum50" / "slides"
    out_path = dest_parent / EXP_FOLDER_NAME
    remote_store_dir = out_path / "slide_npy"          # features_dim  — HPC layout
    remote_store_dir_768 = out_path / "slide_npy_768"  # features_768  — same <fm>/<key>.npy layout
    ensure_dir(fs, out_path)
    ensure_dir(fs, remote_store_dir)
    ensure_dir(fs, remote_store_dir_768)
    print(f"Source tiles path: {slides_path}", flush=True)
    print(f"Experiment output path: {out_path}", flush=True)
    print(f"Per-fm npy stores: {remote_store_dir}/<fm>/<SLIDE_FOLDER>.npy (features_dim) · "
          f"{remote_store_dir_768}/<fm>/<SLIDE_FOLDER>.npy (features_768)", flush=True)
    return fs, out_path, remote_store_dir, remote_store_dir_768, slides_path, src_root


@app.cell
def _(
    COHORT_SCOPE,
    ROLE_ORDER,
    SHARD_COUNT,
    SHARD_INDEX,
    SLIDE_LIMIT,
    fs,
    slides_path,
    src_root,
):
    # ---- Build the slide cohort (dataset_index.parquet on Drive ⊕ embedded splits/track_d.csv) ----
    # dataset_index.parquet (77 kB, mirrored from mmf-tmb/manifests) carries per-patient
    # `slide_keys` (`;`-separated <COHORT>__<PATIENT>__<SLIDE>), `slide_dirs` and
    # `effective_mpp`. The Track D scope and its development → validation → external_test
    # ordering come from the repo's frozen splits/track_d.csv (embedded bitstring, MIT),
    # so every account uses the identical scope and ordering.
    ds_index = pl.read_parquet(
        io.BytesIO(read_remote_bytes(fs, src_root / "processed" / "dataset_index.parquet"))
    )
    ready = discover_ready_slides_on_storage(fs, slides_path)
    print(
        f"dataset_index: {len(ds_index)} patients · {len(ready)} tile-shard folders on storage",
        flush=True,
    )

    if COHORT_SCOPE.startswith("Track D"):
        splits = load_track_d_split()
        track_patients = set(splits["patient_id"].to_list())
        _role = dict(zip(splits["patient_id"].to_list(), splits["role"].to_list()))
        index = ds_index.filter(pl.col("patient_id").is_in(list(track_patients)))
        print(
            f"Track D scope: {len(index)} patients · "
            f"{sum(int(n or 0) for n in index['n_slides'].to_list())} slides",
            flush=True,
        )
    else:
        _role = {}
        index = ds_index

    _rows = []
    for row in index.iter_rows(named=True):
        _keys = [k for k in str(row["slide_keys"]).split(";") if k]
        _mpp = float(row.get("effective_mpp") or 0.5)
        for _k in _keys:
            _rows.append({
                "PATIENT_ID": row["patient_id"],
                "SLIDE_FOLDER": _k,
                "EFFECTIVE_MPP": _mpp,
                "ROLE": _role.get(row["patient_id"], ""),
            })
    assert _rows, (
        "No slides matched the scope — check dataset_index.parquet's slide_keys column "
        "and the cohort_scope setting."
    )
    _slides = pl.DataFrame(_rows).unique(subset=["SLIDE_FOLDER"], maintain_order=True)
    _dropped = sorted(set(_slides["SLIDE_FOLDER"].to_list()) - set(ready))
    if _dropped:
        print(
            f"⚠ {len(_dropped)} cohort slides have no tiles.tar shard on storage — skipped "
            f"(first: {_dropped[:4]})", flush=True,
        )
    _slides = _slides.filter(pl.col("SLIDE_FOLDER").is_in(list(ready)))
    _slides = order_by_role(_slides)
    if ROLE_ORDER == "external-first":
        # Tail-first partition: this account takes external_test (CPTAC) first while the HPC
        # chain works development-first from the head, so the two frontiers stay far apart and
        # the shared Drive done-set + HPC store-sync keep them from re-encoding each other's work.
        _slides = _slides.with_columns(
            pl.col("ROLE").replace_strict(
                {"external_test": 0, "validation": 1, "development": 2}, default=99
            ).alias("_rp")
        ).sort("_rp", maintain_order=True).drop("_rp")

    _n = len(_slides)
    if SHARD_COUNT > 1:
        _before = _n
        _slides = _slides.with_row_index("_idx").filter(
            (pl.col("_idx") % SHARD_COUNT) == SHARD_INDEX
        ).drop("_idx")
        print(
            f"shard {SHARD_INDEX + 1}/{SHARD_COUNT}: {_n} → {len(_slides)} slides "
            "(other accounts pick the rest; the done-set checks make overlaps safe)",
            flush=True,
        )
        _n = len(_slides)
    if SLIDE_LIMIT is not None:
        _slides = _slides.head(SLIDE_LIMIT)
        print(f"slide_limit={SLIDE_LIMIT}: {_n} → {len(_slides)} slides", flush=True)

    _counts = _slides.group_by("ROLE").len().sort("ROLE") if "ROLE" in _slides.columns else None
    cohort = list(_slides.iter_rows(named=True))
    print(f"extraction cohort: {len(cohort)} slides", flush=True)
    if _counts is not None and len(_counts):
        print(_counts)
    DATASET_INDEX = index     # scope-filtered (NOT sharded) — the assembly cell uses every patient
    return DATASET_INDEX, cohort


@app.cell
def _():
    # ---- Inference device probe ----
    if torch.cuda.is_available():
        DEVICE_STR = "cuda"
        _props = torch.cuda.get_device_properties(0)
        GPU_NAME = _props.name
        VRAM_GB = round(_props.total_memory / 2**30, 1)
    else:
        DEVICE_STR = "cpu"
        GPU_NAME = "cpu-only"
        VRAM_GB = 0.0
    print(f"Inference device: {DEVICE_STR} ({GPU_NAME}, {VRAM_GB} GB VRAM)", flush=True)
    return (DEVICE_STR,)


@app.cell
def _(
    BATCH_SIZE,
    DEVICE_STR,
    ELF_FOV,
    FMS,
    WORK,
    cohort,
    fs,
    hf_ready,
    remote_store_dir,
    remote_store_dir_768,
    slides_path,
):
    # ---- PREFLIGHT (check before the run) — everything that can fail, fails here, before
    # any GPU work. Re-run this cell any time; the extraction cell refuses to start unless
    # it passed.
    _problems = []
    print("=" * 78, flush=True)
    print("PREFLIGHT — checks before the run", flush=True)
    print("=" * 78, flush=True)

    # 1 · runtime modules from the embedded bitstrings
    _elf_path, _conch_path = write_runtime_modules(WORK)
    print(f"[1] runtime modules OK: {_elf_path.name} ({_elf_path.stat().st_size} B), "
          f"{_conch_path.name} ({_conch_path.stat().st_size} B) — compile() passed", flush=True)

    # 2 · scratch disk (five gated FM repos ≈ 17.3 GB into the HF cache + transient tiles/h5)
    _du = shutil.disk_usage(WORK)
    _free_gb = _du.free / 2**30
    if _free_gb < 40:
        _problems.append(f"only {_free_gb:.0f} GB free on {WORK} (need ~40+ GB for weights + tiles)")
    print(f"[2] scratch {WORK}: {_free_gb:.0f} GB free", flush=True)

    # 3 · Hugging Face gated access: one small file per tile-FM repo + the ELF checkpoint
    if not hf_ready:
        _problems.append("no Hugging Face identity (paste a token in the settings form)")
    else:
        for _fm in FMS:
            _repo = FM_SPECS[_fm]["hf_repo"]
            try:
                hf_hub_download(_repo, "config.json")
                _probe_name = "config.json"
            except Exception:
                try:
                    hf_hub_download(_repo, "meta.yaml")
                    _probe_name = "meta.yaml"
                except Exception as _e:
                    _problems.append(f"HF access denied for {_repo} ({_fm}): {type(_e).__name__}")
                    continue
            print(f"[3] HF OK: {_repo} ({_fm}) — {_probe_name} fetched", flush=True)
        try:
            _elf_ckpt = verified_elf_checkpoint()
            print(f"[3] ELF slide encoder verified: luoxd96/ELF elf_slide_encoder.pth "
                  f"({_elf_ckpt.stat().st_size} B, sha256 {ELF_SLIDE_ENCODER_SHA256[:16]}...)", flush=True)
        except Exception as _e:
            _problems.append(f"ELF slide-encoder checkpoint not verified: {type(_e).__name__}: {_e}")

    # 4 · GPU
    if DEVICE_STR != "cuda":
        print("[4] ⚠ no CUDA device — five-ViT extraction on CPU is impractically slow; "
              "on a fresh molab GPU container torch usually ships CUDA-matched already.", flush=True)
    else:
        print(f"[4] GPU OK: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB)", flush=True)

    # 5 · Drive: cohort slides present as tile shards
    _ready = discover_ready_slides_on_storage(fs, slides_path)
    _missing = [s["SLIDE_FOLDER"] for s in cohort if s["SLIDE_FOLDER"] not in _ready]
    print(f"[5] Drive OK: {len(cohort) - len(_missing)}/{len(cohort)} cohort slides have tile shards "
          f"({len(_missing)} missing → skipped at extraction)", flush=True)

    # 6 · remote done-set: FIRST full listing of BOTH npy stores (features_dim + features_768)
    ensure_dir(fs, remote_store_dir)
    ensure_dir(fs, remote_store_dir_768)
    fm_folder_ids = {
        fm: gdrive_resolve_id(fs, remote_store_dir / fm, is_dir=True, create_dir=True)
        for fm in FM_ORDER
    }
    fm_folder_ids_768 = {
        fm: gdrive_resolve_id(fs, remote_store_dir_768 / fm, is_dir=True, create_dir=True)
        for fm in FM_ORDER
    }
    DONE_REMOTE, _DONE_DIM, _DONE_768 = refresh_done_both(
        fs, remote_store_dir, fm_folder_ids, remote_store_dir_768, fm_folder_ids_768
    )
    _tot = sum(len(v) for v in DONE_REMOTE.values())
    print(f"[6] done-set on Drive: {len(DONE_REMOTE['uni'])}/{len(cohort)} slides complete "
          f"(all 5 fm, BOTH outputs) · {_tot} full slide-fm pairs · "
          f"per fm: {{{', '.join(f'{k}: {len(v)}' for k, v in DONE_REMOTE.items())}}}", flush=True)
    _dim_counts = {k: len(v) for k, v in _DONE_DIM.items()}
    _768_counts = {k: len(v) for k, v in _DONE_768.items()}
    print(f"    per-output npy on Drive · features_dim: {_dim_counts} · features_768: {_768_counts}",
          flush=True)

    # 7 · work plan + ETA
    _pend = {
        fm: sum(1 for s in cohort if s["SLIDE_FOLDER"] not in DONE_REMOTE[fm])
        for fm in FMS
    }
    _todo_slides = sum(
        1 for s in cohort if any(s["SLIDE_FOLDER"] not in DONE_REMOTE[fm] for fm in FMS)
    )
    print(f"[7] plan: {_todo_slides}/{len(cohort)} slides have pending fm work · "
          f"per-fm pending: {_pend} · fov={ELF_FOV} · batch={BATCH_SIZE}", flush=True)
    print("    expect roughly 45–120 s per slide end-to-end (tiles.tar download is "
          "prefetched 4 ahead); the first slide additionally downloads the five FM "
          "repositories (~17.3 GB) once into the HF cache.", flush=True)

    PREPASS_OK = not _problems
    if _problems:
        for _p in _problems:
            print(f"  ✗ {_p}", flush=True)
        print("PREFLIGHT FAILED — fix the issues above and re-run this cell.", flush=True)
    else:
        print("PREFLIGHT PASSED — run the extraction cell below.", flush=True)
    print("=" * 78, flush=True)
    return DONE_REMOTE, PREPASS_OK, fm_folder_ids, fm_folder_ids_768


@app.cell
def _(
    BATCH_SIZE,
    CONCURRENT_FMS,
    DEVICE_STR,
    DO,
    DONE_REMOTE,
    ELF_FOV,
    FMS,
    LOG_PATH,
    PATCH_DATASET,
    PER_ITEM_PROBE,
    PREFETCH_SLIDES,
    PREPASS_OK,
    RESUME_EVERY_N,
    WORK,
    cohort,
    fm_folder_ids,
    fm_folder_ids_768,
    fs,
    out_path,
    remote_store_dir,
    remote_store_dir_768,
    slides_path,
):
    mo.stop(
        not DO["extract"],
        mo.md("**Extraction skipped** — tick `do_extract` in the settings form and press Start ELF extraction."),
    )
    mo.stop(
        not PREPASS_OK,
        mo.md("**Extraction blocked — the preflight cell did not pass.** Run it, fix what it reports, re-run."),
    )
    import gc

    _LOG_LOCK = threading.Lock()
    store_root = WORK / "elf_store"            # local features_dim npy cache (checkpoint before upload)
    store_root_768 = WORK / "elf_store_768"    # local features_768 npy cache
    patch_root = WORK / "elf_patch"        # transient patch h5 (<flag>/<dataset>/h5_files/<key>.h5)
    shards_dir = WORK / "shards"
    for _d in (store_root, store_root_768, patch_root, shards_dir):
        _d.mkdir(parents=True, exist_ok=True)

    # ---- encoders: all five resident in fp16 (loaded once, reused across every slide) ----
    _ENCODERS = {}
    _ELF = {"model": None, "mod": None}

    def _load_models_once():
        if not FMS:
            raise RuntimeError("no foundation models selected (settings form is empty)")
        if all(fm in _ENCODERS for fm in FMS):
            return
        t0 = time.time()
        mods = load_runtime_modules()
        if DEVICE_STR.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for _fm in FMS:
            _t = time.time()
            _ENCODERS[_fm] = make_encoder(_fm, DEVICE_STR, trident_mod=mods["conch"])
            print(f"  encoder {_fm:<9s} loaded in {time.time() - _t:5.1f}s "
                  f"({FM_SPECS[_fm]['recipe']})", flush=True)
        _ELF["mod"] = mods["elf"]
        _ELF["model"] = mods["elf"].load_encoder(verified_elf_checkpoint(), device=DEVICE_STR)
        print(f"  ELF slide encoder loaded (interpolate → LayerNorm → 8-head ABMIL)", flush=True)
        # self-test: one synthetic batch per model, assert the exact patch width
        for _fm in FMS:
            _px = FM_SPECS[_fm]["input_px"] if _fm != "gigapath" else 256
            _dummy = [np.zeros((_px, _px, 3), dtype=np.uint8) for _ in range(2)]
            _out = _ENCODERS[_fm].encode_batch(_dummy)
            assert _out.shape[1] == FM_SPECS[_fm]["patch_dim"], (
                f"{_fm}: patch width {_out.shape[1]} != {FM_SPECS[_fm]['patch_dim']}"
            )
            print(f"  self-test {_fm:<9s}: [2, {_out.shape[1]}] ✓", flush=True)
        if DEVICE_STR.startswith("cuda"):
            print(f"  peak VRAM after self-test: "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        print(f"models ready in {time.time() - t0:.0f}s (weights cached in ~/.cache/huggingface)",
              flush=True)

    def _log_line(record):
        record = {**record, "elf_slide_sha256": ELF_SLIDE_ENCODER_SHA256}
        with _LOG_LOCK:
            with open(LOG_PATH, "a") as fh:
                fh.write(json.dumps(record) + "\n")

    stager = DriveShardStager(fs, slides_path, shards_dir, max_workers=4)
    upload_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="elf-io")
    _upload_futures = []
    failed, done_fms = [], {fm: 0 for fm in FMS}
    t0_all = time.time()

    # ---- resume state (startup): fresh Drive listing ∨ local npy cache — BOTH outputs ----
    done, _done_dim_remote, _done_768_remote = refresh_done_both(
        fs, remote_store_dir, fm_folder_ids, remote_store_dir_768, fm_folder_ids_768
    )
    _drift = {k: len(done[k]) - len(DONE_REMOTE[k]) for k in FMS}
    print(f"preflight done-set was {dict((k, len(v)) for k, v in DONE_REMOTE.items())} · "
          f"re-listed now: {dict((k, len(v)) for k, v in done.items())} "
          f"(drift since preflight: {_drift} — embeddings from other accounts are picked up)",
          flush=True)
    have_local, have_local_768 = {}, {}
    for _fm in FMS:
        _sd = store_root / _fm
        have_local[_fm] = ({p.stem for p in _sd.glob("*.npy")} if _sd.is_dir() else set())
        _sd7 = store_root_768 / _fm
        have_local_768[_fm] = ({p.stem for p in _sd7.glob("*.npy")} if _sd7.is_dir() else set())
    have_local_both = {fm: have_local[fm] & have_local_768[fm] for fm in FMS}   # complete locally
    _reupload = [
        (_fm, _k, False)
        for _fm in FMS
        for _k in sorted(have_local[_fm] - _done_dim_remote[_fm])
    ] + [
        (_fm, _k, True)
        for _fm in FMS
        for _k in sorted(have_local_768[_fm] - _done_768_remote[_fm])
    ]
    print(
        f"resume: Drive done-set (both outputs) {dict((k, len(v)) for k, v in done.items())} · "
        f"local caches: features_dim {dict((k, len(v)) for k, v in have_local.items())} · "
        f"features_768 {dict((k, len(v)) for k, v in have_local_768.items())} · "
        f"{len(_reupload)} local-only npy will be re-uploaded (never re-encoded)",
        flush=True,
    )

    def _reupload_one(fm, key, is_768=False):
        if is_768:
            local = npy_local_path(store_root_768, fm, key)
            remote = remote_store_dir_768 / fm / f"{key}.npy"
        else:
            local = npy_local_path(store_root, fm, key)
            remote = remote_store_dir / fm / f"{key}.npy"
        upload_file(fs, local, remote)

    for _fm, _k, _is768 in _reupload:
        _upload_futures.append(upload_pool.submit(_reupload_one, _fm, _k, _is768))

    def _h5_path(fm, key):
        return patch_root / ELF_FLAG[fm] / PATCH_DATASET / "h5_files" / f"{key}.h5"

    def _upload_npy(_fs, _local, _remote, _fm, _key):
        upload_file(_fs, _local, _remote)

    # ---- build the work plan (a slide/fm is pending unless BOTH outputs exist) ----
    todo = []
    for _s in cohort:
        _key = _s["SLIDE_FOLDER"]
        _pend = [fm for fm in FMS
                 if _key not in done[fm] and _key not in have_local_both[fm]]
        if _pend:
            todo.append({"slide": _s, "pending": _pend})
    print(f"work plan: {len(todo)} slides × pending fm (fov={ELF_FOV}, dataset={PATCH_DATASET})",
          flush=True)
    if todo:
        print("loading foundation models (first run downloads ~17.3 GB into the HF cache) ...",
              flush=True)
        _load_models_once()   # a load failure aborts the cell loudly — no slide-level retries

    def _process_item(item):
        """One slide: tiles once off the tar → concurrent 5-FM encode → ELF pool → npy → Drive."""
        slide, pending = item["slide"], item["pending"]
        key = slide["SLIDE_FOLDER"]
        t0 = time.time()
        tar_l = stager.await_slide(slide)
        slide_dir = tar_l.parent
        tiles, coords = collect_slide_patches(slide_dir, slide["EFFECTIVE_MPP"], ELF_FOV)
        stager.release(slide)   # local tiles.tar deleted immediately after materialization
        if not tiles:
            raise ValueError("0 tiles in tiles.tar — empty shard")
        n_patches = len(tiles)
        coords_np = np.asarray(coords, dtype=np.int64)

        # Phase 1: classify FMs — skip (both outputs on Drive) / reuse h5 / encode
        _skip, _reuse, _encode = set(), {}, []
        for fm in pending:
            if PER_ITEM_PROBE and fresh_fm_done_both(
                fs, remote_store_dir, fm_folder_ids,
                remote_store_dir_768, fm_folder_ids_768, fm, key,
            ):
                print(f"    ↷ {fm} {key}: both outputs already on Drive (fresh probe) — skipped, "
                      "NOT re-extracted", flush=True)
                done[fm].add(key)
                _skip.add(fm)
                continue
            h5p = _h5_path(fm, key)
            if h5p.is_file():
                _reuse[fm] = h5p
            else:
                _encode.append(fm)

        # Phase 2: encode all needed FMs (concurrent CUDA streams or serial fallback)
        all_feats = {}
        if _encode:
            t1 = time.time()
            if CONCURRENT_FMS:
                all_feats = encode_slide_concurrent(_ENCODERS, tiles, _encode, BATCH_SIZE)
            else:
                for fm in _encode:
                    all_feats[fm] = encode_slide(_ENCODERS[fm], tiles, BATCH_SIZE)
            for fm in _encode:
                if all_feats[fm].shape[1] != FM_SPECS[fm]["patch_dim"]:
                    raise ValueError(
                        f"{key}: {fm} width {all_feats[fm].shape[1]} != {FM_SPECS[fm]['patch_dim']}"
                    )
                write_patch_h5(_h5_path(fm, key), all_feats[fm], coords_np)
                print(f"    ✓ {fm} {key}: {all_feats[fm].shape} encoded in {time.time() - t1:.1f}s"
                      f"{' (concurrent)' if CONCURRENT_FMS else ''}", flush=True)

        # Phase 3: ELF pool → BOTH slide outputs → save → upload (serial, fast — no GPU contention)
        done_here = []
        for fm in pending:
            if fm in _skip:
                continue
            h5p = _h5_path(fm, key)
            if fm in _reuse:
                with h5py.File(_reuse[fm], "r") as _hf:
                    feats = _hf["features"][:]
                print(f"    ♻ {fm} {key}: reusing local patch h5 ({feats.shape[0]} patches) "
                      "— no GPU re-encode", flush=True)
            else:
                feats = all_feats[fm]
            vec_dim, vec_768 = elf_pool_features(_ELF["mod"], _ELF["model"], fm, feats, DEVICE_STR)
            if vec_dim.size != FM_SPECS[fm]["slide_dim"]:
                raise ValueError(
                    f"{key}: {fm} features_dim width {vec_dim.size} != {FM_SPECS[fm]['slide_dim']}"
                )
            if vec_768.size != SLIDE_DIM_768:
                raise ValueError(f"{key}: {fm} features_768 width {vec_768.size} != {SLIDE_DIM_768}")
            if not np.isfinite(vec_dim).all():
                raise ValueError(f"{key}: {fm} non-finite features_dim")
            if not np.isfinite(vec_768).all():
                raise ValueError(f"{key}: {fm} non-finite features_768")
            # write + upload each output only when it is not already on Drive
            if key not in _done_dim_remote[fm]:
                local_dim = save_npy_atomic(npy_local_path(store_root, fm, key), vec_dim)
                _upload_futures.append(upload_pool.submit(_upload_npy, fs, local_dim,
                                   remote_store_dir / fm / f"{key}.npy", fm, key))
            if key not in _done_768_remote[fm]:
                local_768 = save_npy_atomic(npy_local_path(store_root_768, fm, key), vec_768)
                _upload_futures.append(upload_pool.submit(_upload_npy, fs, local_768,
                                   remote_store_dir_768 / fm / f"{key}.npy", fm, key))
            h5p.unlink(missing_ok=True)   # patch h5 pruned after pooling
            del feats
            _done_dim_remote[fm].add(key)
            _done_768_remote[fm].add(key)
            done[fm].add(key)
            done_fms[fm] += 1
            done_here.append(fm)
        return done_here, time.time() - t0, n_patches

    # ---- main loop: done-set re-check before every N slides + per-item probes ----
    processed_slides = 0
    since_refresh = 0
    idx = 0
    try:
        while idx < len(todo):
            if since_refresh >= RESUME_EVERY_N:
                # the explicit "check before every N slides extractions" — full re-listing (both outputs)
                done, _done_dim_remote, _done_768_remote = refresh_done_both(
                    fs, remote_store_dir, fm_folder_ids, remote_store_dir_768, fm_folder_ids_768
                )
                for _j in range(idx, len(todo)):
                    _it = todo[_j]
                    _it["pending"] = [fm for fm in _it["pending"]
                                      if _it["slide"]["SLIDE_FOLDER"] not in done[fm]]
                _n_before = len(todo)
                todo = todo[:idx] + [it for it in todo[idx:] if it["pending"]]
                since_refresh = 0
                print(f"[sync] done-set re-listed before slide #{idx + 1}: plan "
                      f"{_n_before} → {len(todo)} slides "
                      f"(others' progress picked up, nothing re-extracted)", flush=True)
                continue
            item = todo[idx]
            key = item["slide"]["SLIDE_FOLDER"]
            for _nxt in todo[idx + 1: idx + 1 + PREFETCH_SLIDES]:
                stager.request(_nxt["slide"])
            try:
                done_here, dt, n_patches = _process_item(item)
                processed_slides += 1
                since_refresh += 1
                _log_line({
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "SLIDE_FOLDER": key, "PATIENT_ID": item["slide"]["PATIENT_ID"],
                    "status": "ok", "fms": done_here, "sec": round(dt, 1),
                    "n_patches": n_patches,
                })
                print(f"  ✓ {key}: {len(done_here)} fm pooled+uploaded (both outputs) in {dt:.0f}s "
                      f"({idx + 1}/{len(todo)} planned · "
                      f"{sum(len(v) for v in done.values())} slide-fm pairs complete on Drive)", flush=True)
            except Exception as err:
                failed.append(key)
                stager.release(item["slide"])   # free the failed slide's local tiles.tar
                _log_line({
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "SLIDE_FOLDER": key, "PATIENT_ID": item["slide"]["PATIENT_ID"],
                    "status": "error", "error": f"{type(err).__name__}: {err}"[:300],
                })
                print(f"  ✗ {key}: {type(err).__name__}: {err}", flush=True)
            finally:
                idx += 1
                gc.collect()
    finally:
        upload_pool.shutdown(wait=True)   # barrier: every re-upload is on Drive
        _up_err = [f for f in _upload_futures if f.exception() is not None]
        if _up_err:
            print(f"⚠ {len(_up_err)} Drive uploads FAILED this run (local npy kept — re-run to "
                  f"retry, never re-encoded): {type(_up_err[0].exception()).name}: "
                  f"{str(_up_err[0].exception())[:160]}", flush=True)
        stager.shutdown()
        if LOG_PATH.exists():   # no slides processed this run → no log file → nothing to upload
            try:
                upload_file(fs, LOG_PATH, out_path / "extraction_log.jsonl")
            except Exception as _e:
                print(f"⚠ log upload failed: {_e}")
        _mins = (time.time() - t0_all) / 60
        print(
            f"\nrun summary ({_mins:.0f} min): {processed_slides} slides newly processed · "
            f"{sum(done_fms.values())} fm embeddings extracted+uploaded · {len(failed)} failed "
            "this run · re-run this cell to resume — finished embeddings are never re-extracted",
            flush=True,
        )
        if failed:
            print("failed slides:", sorted(set(failed))[:10], "…" if len(failed) > 10 else "",
                  flush=True)


@app.cell
def _(
    FMS,
    LOG_PATH,
    cohort,
    fm_folder_ids,
    fm_folder_ids_768,
    fs,
    remote_store_dir,
    remote_store_dir_768,
):
    # ---- Live progress (read-only; re-run any time — does NOT disturb the extraction cell) ----
    # Counts the SHARED Drive done-set (BOTH outputs), so it reflects HPC + Molab combined.
    _d, _d_dim, _d_768 = refresh_done_both(
        fs, remote_store_dir, fm_folder_ids, remote_store_dir_768, fm_folder_ids_768
    )
    _total = len(cohort)
    _per_fm = {fm: len(_d[fm]) for fm in FMS}
    _per_dim = {fm: len(_d_dim[fm]) for fm in FMS}
    _per_768 = {fm: len(_d_768[fm]) for fm in FMS}
    _complete = sum(1 for s in cohort if all(s["SLIDE_FOLDER"] in _d[fm] for fm in FMS))
    _pct = 100.0 * _complete / _total if _total else 0.0
    _recent, _eta = [], "n/a"
    if LOG_PATH.is_file():
        _recs = [json.loads(l) for l in LOG_PATH.read_text().splitlines() if l.strip()]
        _ok = [r for r in _recs if r.get("status") == "ok"]
        _recent = _ok[-6:]
        if _ok:
            _mean_sec = sum(r.get("sec", 0) for r in _ok[-20:]) / min(len(_ok), 20)
            _eta = f"~{_mean_sec * (_total - _complete) / 3600:.1f} h at {_mean_sec:.0f} s/slide (recent rate)"
    _rows = "\n".join(
        f"| {r['SLIDE_FOLDER']} | {r.get('sec', '?')} s | {r.get('n_patches', '?')} | {','.join(r.get('fms', []))} |"
        for r in _recent
    ) or "| (no slides logged yet) | | | |"
    _fm_line = " · ".join(f"{fm}: {_per_fm[fm]}/{_total}" for fm in FMS)
    _dim_line = " · ".join(f"{fm}: {_per_dim[fm]}/{_total}" for fm in FMS)
    _768_line = " · ".join(f"{fm}: {_per_768[fm]}/{_total}" for fm in FMS)
    _progress_md = mo.md(f"""
### ELF extraction progress (shared Drive done-set — HPC + Molab combined)

**{_complete} / {_total} slides complete (all {len(FMS)} fm × BOTH outputs) · {_pct:.1f}%**

Per-fm complete pairs (features_dim + features_768) on Drive: {_fm_line}

features_dim npy (`slide_npy/`): {_dim_line}

features_768 npy (`slide_npy_768/`): {_768_line}

Rough remaining: {_eta}

| recent slide | sec | patches | fm |
|---|---|---|---|
{_rows}
""")
    _progress_md


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Assembly — two patient-level parquets: 6,144-d (`features_dim`) + 3,840-d (`features_768`)

    Pulls every finished slide vector (local npy cache, or `slide_npy/<fm>/<SLIDE_FOLDER>.npy` /
    `slide_npy_768/<fm>/<SLIDE_FOLDER>.npy` from Drive — any account's uploads), re-lists the
    Drive done-set fresh, then mean-pools each patient's slides per backbone and concatenates
    the five blocks in `BACKBONES` order. One row per patient: `patient_id` + `<fm>_<i>`
    columns — exactly what `mmf_tmb/proposed/data.py` reads.

    - **output A** — `elf_patient_embeddings_10x.parquet`: `features_dim` ensemble,
      uni 1024 · conch 768 · gigapath 1536 · virchow2 1280 · h0 1536 = **6,144** columns.
    - **output B** — `elf_patient_embeddings_10x_768.parquet`: `features_768` ensemble,
      5 × 768 = **3,840** columns (`<fm>_0 … <fm>_767` per fm in `FM_ORDER`).
    - each parquet gets a `<stem>.sha256` sidecar (same convention as `upload_proposed.py`);
      `elf_slide_completeness.csv` carries `<fm>` and `<fm>_768` status per slide.

    Fail-closed like `embed_elf.py`: a parquet is written only when every patient in scope has
    BOTH outputs for all five backbones; the per-slide completeness CSV is always written.
    """)


@app.cell
def _(
    COHORT_SCOPE,
    DATASET_INDEX,
    DO,
    ELF_FOV,
    WORK,
    fs,
    out_path,
    remote_store_dir,
    remote_store_dir_768,
):
    mo.stop(not DO["assemble"], mo.md("**Assembly disabled in the settings form.**"))
    _store_root = WORK / "elf_store"            # local features_dim npy cache
    _store_root_768 = WORK / "elf_store_768"    # local features_768 npy cache
    ensure_dir(fs, remote_store_dir)
    ensure_dir(fs, remote_store_dir_768)
    fm_ids_local = {
        fm: gdrive_resolve_id(fs, remote_store_dir / fm, is_dir=True, create_dir=True)
        for fm in FM_ORDER
    }
    fm_ids_local_768 = {
        fm: gdrive_resolve_id(fs, remote_store_dir_768 / fm, is_dir=True, create_dir=True)
        for fm in FM_ORDER
    }
    _done, _done_dim, _done_768 = refresh_done_both(
        fs, remote_store_dir, fm_ids_local, remote_store_dir_768, fm_ids_local_768
    )
    _vec_cache = {}

    def _has(fm, key, out="dim"):
        """done-status only (no download): local npy cache ∨ Drive done-set membership."""
        root = _store_root if out == "dim" else _store_root_768
        ds = _done_dim if out == "dim" else _done_768
        if npy_local_path(root, fm, key).is_file():
            return True
        return key in ds[fm]

    def _get_vec(fm, key, out="dim"):
        """Slide vector [slide_dim] / [768] float32 — local npy cache first, else one Drive download."""
        if (fm, key, out) in _vec_cache:
            return _vec_cache[(fm, key, out)]
        root = _store_root if out == "dim" else _store_root_768
        rdir = remote_store_dir if out == "dim" else remote_store_dir_768
        local = npy_local_path(root, fm, key)
        if local.is_file():
            v = np.load(local, allow_pickle=False).astype(np.float32).reshape(-1)
        else:
            v = load_npy_bytes(read_remote_bytes(fs, rdir / fm / f"{key}.npy"))
        _vec_cache[(fm, key, out)] = v
        return v

    # per-slide completeness (always written; status only — no npy downloads)
    _comp_rows = []
    _seen = set()
    for _crow in DATASET_INDEX.iter_rows(named=True):
        for _k in (k for k in str(_crow["slide_keys"]).split(";") if k):
            if _k in _seen:
                continue
            _seen.add(_k)
            _st = {fm: ("done" if _has(fm, _k, "dim") else "missing") for fm in FM_ORDER}
            _st7 = {f"{fm}_768": ("done" if _has(fm, _k, "768") else "missing") for fm in FM_ORDER}
            _comp_rows.append({
                "SLIDE_FOLDER": _k, "PATIENT_ID": _crow["patient_id"],
                **_st, **_st7,
                "N_DONE": sum(1 for fm in FM_ORDER
                              if _st[fm] == "done" and _st7[f"{fm}_768"] == "done"),
            })
    completeness = pl.DataFrame(_comp_rows).sort(["PATIENT_ID", "SLIDE_FOLDER"])
    COMPLETENESS_CSV = WORK / "elf_slide_completeness.csv"
    completeness.write_csv(COMPLETENESS_CSV)

    # patient-level assembly for BOTH outputs (fail-closed; downloads each slide vector at most once)
    _stacked, _stacked_768, _missing, _n_patients = [], [], [], 0
    for _prow in DATASET_INDEX.iter_rows(named=True):
        pid = _prow["patient_id"]
        keys = [k for k in str(_prow["slide_keys"]).split(";") if k]
        if not keys:
            _missing.append((pid, FM_ORDER[0]))
            continue
        if not all(_has(fm, k, "dim") and _has(fm, k, "768")
                   for fm in BACKBONES for k in keys):
            for fm in BACKBONES:
                if not any(_has(fm, k, "dim") and _has(fm, k, "768") for k in keys):
                    _missing.append((pid, fm))
            continue
        parts, parts_768 = [], []
        for fm, width in BACKBONES.items():
            vecs = [v for v in (_get_vec(fm, k, "dim") for k in keys) if v is not None]
            if not vecs:
                _missing.append((pid, fm))
                break
            _v = np.mean(np.stack(vecs), axis=0)
            if _v.size != width:
                raise ValueError(f"{pid}/{fm}: features_dim expected {width}, got {_v.size}")
            parts.append(_v.astype(np.float32))
            vecs7 = [v for v in (_get_vec(fm, k, "768") for k in keys) if v is not None]
            if not vecs7:
                _missing.append((pid, fm))
                break
            _v7 = np.mean(np.stack(vecs7), axis=0)
            if _v7.size != SLIDE_DIM_768:
                raise ValueError(f"{pid}/{fm}: features_768 expected {SLIDE_DIM_768}, got {_v7.size}")
            parts_768.append(_v7.astype(np.float32))
        if len(parts) == len(BACKBONES) and len(parts_768) == len(BACKBONES):
            _stacked.append(np.concatenate(parts))
            _stacked_768.append(np.concatenate(parts_768))
            _n_patients += 1

    _per_fm_missing = {}
    for _pid, _fm in _missing:
        _per_fm_missing[_fm] = _per_fm_missing.get(_fm, 0) + 1
    print(f"scope: {COHORT_SCOPE.split(' (')[0]} · {_n_patients}/{len(DATASET_INDEX)} patients "
          f"assembled · per-fm complete pairs on storage: "
          f"{{{', '.join(f'{k}: {len(v)}' for k, v in _done.items())}}}", flush=True)
    PARQUET_PATH, PARQUET_PATH_768 = None, None
    if _missing:
        print(
            f"⚠ fail-closed (embed_elf.py convention): {len(_missing)} (patient, backbone) pairs "
            f"still missing {dict(sorted(_per_fm_missing.items()))} — run the extraction cell "
            f"(it resumes) on this or other accounts, then re-run this assembly. First missing: "
            f"{_missing[:4]}", flush=True,
        )
    else:
        _pids = list(DATASET_INDEX["patient_id"].to_list())
        # ---- output A: features_dim ensemble (6,144-d = 1024 + 768 + 1536 + 1280 + 1536) ----
        mat = np.stack(_stacked).astype(np.float32)
        assert not np.isnan(mat).any(), "NaNs in assembled embeddings (features_dim)"
        data = {"patient_id": _pids}
        _j = 0
        for _fm, _w in BACKBONES.items():
            for _i in range(_w):
                data[f"{_fm}_{_i}"] = mat[:, _j]
                _j += 1
        PARQUET_PATH = WORK / f"elf_patient_embeddings_{ELF_FOV}.parquet"
        pl.DataFrame(data).write_parquet(PARQUET_PATH)
        print(f"{PARQUET_PATH.name}: {mat.shape[0]} patients × {mat.shape[1]} features (6,144-d "
              f"features_dim, BACKBONES order: {FM_ORDER})", flush=True)
        # ---- output B: features_768 ensemble (3,840-d = 5 × 768) ----
        mat7 = np.stack(_stacked_768).astype(np.float32)
        assert not np.isnan(mat7).any(), "NaNs in assembled embeddings (features_768)"
        data7 = {"patient_id": _pids}
        _j = 0
        for _fm in FM_ORDER:
            for _i in range(SLIDE_DIM_768):
                data7[f"{_fm}_{_i}"] = mat7[:, _j]
                _j += 1
        PARQUET_PATH_768 = WORK / f"elf_patient_embeddings_{ELF_FOV}_768.parquet"
        pl.DataFrame(data7).write_parquet(PARQUET_PATH_768)
        print(f"{PARQUET_PATH_768.name}: {mat7.shape[0]} patients × {mat7.shape[1]} features "
              f"(3,840-d features_768, FM_ORDER: {FM_ORDER})", flush=True)
        # ---- sha256 sidecars (same convention as upload_proposed.py: <stem>.sha256) ----
        for _p in (PARQUET_PATH, PARQUET_PATH_768):
            _pf = Path(_p)
            _pf.with_suffix(".sha256").write_text(f"{sha256_file(_pf)}  {_pf.name}\n")

    upload_file(fs, COMPLETENESS_CSV, out_path / "elf_slide_completeness.csv")
    if PARQUET_PATH is not None:
        upload_file(fs, PARQUET_PATH, out_path / PARQUET_PATH.name)
        upload_file(fs, Path(PARQUET_PATH).with_suffix(".sha256"),
                    out_path / Path(PARQUET_PATH).with_suffix(".sha256").name)
    if PARQUET_PATH_768 is not None:
        upload_file(fs, PARQUET_PATH_768, out_path / PARQUET_PATH_768.name)
        upload_file(fs, Path(PARQUET_PATH_768).with_suffix(".sha256"),
                    out_path / Path(PARQUET_PATH_768).with_suffix(".sha256").name)
    print(f"uploaded: elf_slide_completeness.csv"
          + (" + " + PARQUET_PATH.name + " + " + PARQUET_PATH_768.name
             if PARQUET_PATH is not None else ""), flush=True)
    return COMPLETENESS_CSV, PARQUET_PATH, PARQUET_PATH_768


@app.cell
def _(COMPLETENESS_CSV, PARQUET_PATH, PARQUET_PATH_768):
    # ---- Reopen what was written (never end on a file that was not opened again) ----
    comp = pl.read_csv(COMPLETENESS_CSV)
    _n_done = comp.filter(pl.col("N_DONE") == len(FM_ORDER))
    _fm_done = {fm: int(comp[fm].eq("done").sum()) for fm in FM_ORDER}
    _fm_done_768 = {fm: int(comp[f"{fm}_768"].eq("done").sum()) for fm in FM_ORDER}
    print(f"elf_slide_completeness.csv: {comp.height} slides · "
          f"{_n_done.height} complete (all {len(FM_ORDER)} fm, BOTH outputs) · "
          f"features_dim done: {_fm_done} · features_768 done: {_fm_done_768}",
          flush=True)
    print(comp.head(3))
    if PARQUET_PATH is not None:
        tab = pl.read_parquet(PARQUET_PATH)
        _feat_cols = [c for c in tab.columns if c != "patient_id"]
        print(f"\n{PARQUET_PATH.name}: {tab.shape} · {len(_feat_cols)} feature columns "
              f"(expect {sum(BACKBONES.values())} + patient_id)", flush=True)
        print(tab.select(["patient_id"] + _feat_cols[:4]).head(3))
        _check = tab.select(_feat_cols).to_numpy()
        assert not np.isnan(_check).any(), "NaNs in the assembled parquet"
        print(f"finite check ✓ · first block widths: "
              f"uni {sum(1 for c in _feat_cols if c.startswith('uni_'))}, "
              f"conch {sum(1 for c in _feat_cols if c.startswith('conch_'))}, "
              f"gigapath {sum(1 for c in _feat_cols if c.startswith('gigapath_'))}, "
              f"virchow2 {sum(1 for c in _feat_cols if c.startswith('virchow2_'))}, "
              f"h0 {sum(1 for c in _feat_cols if c.startswith('h0_'))}", flush=True)
    if PARQUET_PATH_768 is not None:
        tab7 = pl.read_parquet(PARQUET_PATH_768)
        _feat_cols7 = [c for c in tab7.columns if c != "patient_id"]
        print(f"\n{PARQUET_PATH_768.name}: {tab7.shape} · {len(_feat_cols7)} feature columns "
              f"(expect {len(FM_ORDER) * SLIDE_DIM_768} + patient_id)", flush=True)
        print(tab7.select(["patient_id"] + _feat_cols7[:4]).head(3))
        _check7 = tab7.select(_feat_cols7).to_numpy()
        assert not np.isnan(_check7).any(), "NaNs in the assembled parquet (features_768)"
        print(f"finite check ✓ · per-fm 768 widths: "
              f"uni {sum(1 for c in _feat_cols7 if c.startswith('uni_'))}, "
              f"conch {sum(1 for c in _feat_cols7 if c.startswith('conch_'))}, "
              f"gigapath {sum(1 for c in _feat_cols7 if c.startswith('gigapath_'))}, "
              f"virchow2 {sum(1 for c in _feat_cols7 if c.startswith('virchow2_'))}, "
              f"h0 {sum(1 for c in _feat_cols7 if c.startswith('h0_'))}", flush=True)
    if PARQUET_PATH is None:
        print("\nparquet not written (fail-closed) — finish extraction on all accounts, "
              "then re-run the assembly cell.", flush=True)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Notes

    - **Structure of this file** — every import, the thread-local Drive v3 helpers, the shard
      stager, the tile loading/stitching, the patch-h5/npy IO, the encoder adapters, the ELF
      pooling helpers, the runtime-module inflater and the done-set machinery live in the
      single `with app.setup:` block at the top; no cell imports anything (same strict marimo
      DAG hygiene as `TCGA_UCEC_HoverNet_Molab.py`).
    - **Why standalone (decision)** — the HPC pipeline's orchestration
      (`scripts/run_embed_elf.sbatch`, node-local `/tmp/elf_{tiles,patch,slide,store}` and the
      cluster-side `~/ELF` checkout) is untracked/cluster-bound, TRIDENT pins `python<3.13`
      with heavy WSI dependencies that molab's Python 3.13 container does not satisfy, and
      the tested molab notebooks' transport layer (marimo-UI Drive OAuth → pydata cache,
      thread-local Drive v3 services, prefetch-2 staging, atomic write → immediate upload,
      listing-based resume) has already proven itself on this exact hardware. So this notebook
      re-implements the mmf-tmb ELF stage **semantics-identically** on the tested transport:
      same FM recipes, same 10x 2×2 stitching, same patch-h5 layout
      (`<elf_flag>/track_d_10x/h5_files/<key>.h5`), same slide_npy layout, same BACKBONES
      order/widths, same role ordering, same fail-closed assembly.
    - **Bitstring-embedded model code** — `lilab-stanford/ELF inference/model.py` (GPL-3.0)
      and `mahmoodlab/TRIDENT conchv1_5.py` (CC-BY-NC-ND-4.0) are embedded verbatim as
      zlib+base64 bitstrings and inflated to `repos/` at preflight, then imported by path.
      The TRIDENT file differs from upstream in exactly one mechanical line: the intra-package
      relative import of the ImageNet constants is inlined (identical numbers) so the file
      runs outside the TRIDENT package — no TRIDENT install, no py3.13 conflicts. CONCH v1.5
      is therefore loaded with its author-recommended recipe (ViT-L/16 @ 448 + attentional
      pooler, fp16 autocast, its own eval transform) exactly as `encoder_factory("conch_v15")`
      does. The frozen `splits/track_d.csv` (MIT) is embedded too, so every account runs the
      identical cohort scope and role ordering without cloning the repo.
    - **Two slide outputs, one forward pass** — ELF's `ELFSlideEncoder.forward` returns
      `(features_dim [B, C], features_768 [B, 768], attention [B, 1, N])`; the same attention
      weights are applied in the native FM space (`features_dim`) and in the interpolate →
      LayerNorm 768-d space (`features_768`). Both are stored per (slide, fm):
      `slide_npy/<fm>/<key>.npy` (features_dim, width C) and `slide_npy_768/<fm>/<key>.npy`
      (features_768, 768) — and per patient: `elf_patient_embeddings_10x.parquet` (6,144-d)
      and `elf_patient_embeddings_10x_768.parquet` (3,840-d). The ELF paper's ensemble
      ("concatenate features_dim") is the 6,144-d file.
    - **The no-re-extraction guarantee (hard limit)** — a slide/fm counts as done once BOTH
      `slide_npy/<fm>/<SLIDE_FOLDER>.npy` (features_dim) and
      `slide_npy_768/<fm>/<SLIDE_FOLDER>.npy` (features_768) exist on Drive. Three
      enforcement layers: (1) a full paginated listing of all five `slide_npy/<fm>/` and
      `slide_npy_768/<fm>/` folders before the run and at every cell re-run; (2) a full re-listing **before every N slide
      extractions** (`resume_check_every_n`, default 16) that recomputes the remaining plan;
      (3) per default, a targeted fresh Drive probe of the exact `npy` **immediately before
      each fm's GPU pass** (`per_item_probe`) — an embedding uploaded seconds ago by another
      account is skipped, not re-encoded. Local npy without its Drive copy is re-uploaded
      only; a local transient patch h5 is reused instead of re-encoding. The only window the
      hard limit cannot cover is two accounts probing the same not-yet-uploaded slide in the
      same instant (no lock service exists on Drive) — the upload is update-in-place, so the
      final state is still exactly one correct npy; enable the shard setting to make overlap
      impossible in the first place.
    - **Multiplying accounts** — set `shard_count`/`shard_index` per account (e.g. 3 accounts:
      0/1/2 of 3). Every account still sees the global done-set, so an over-provisioned or
      restarted account simply finds fewer pending slides; overlapping shards are safe.
    - **Weights & licenses** — the five tile-FM repos are gated (UNI, conchv1_5, Virchow2 are
      CC-BY-NC-ND-4.0); a token with granted access (account `seeker20th` per
      `docs/ELF_MODEL_ACCESS.md`) must be pasted in the form. ~17.3 GB of weights download
      once per session into the session-local HF cache; they are **never** copied to Drive
      (license). ELF's pooling code is GPL-3.0 and embedded verbatim; TRIDENT's conch file is
      CC-BY-NC-ND-4.0 embedded verbatim + the one documented import shim — keep this notebook
      out of any MIT-only redistribution of `mmf-tmb`.
    - **Numerical fidelity to the HPC run** — same transforms and normalization per HF model
      card (`specs.py`), Virchow2 = CLS ⊕ mean(patch tokens, registers 1–4 ignored) → 2560
      with ELF's own 2560 → 1280 reduction, gigapath Resize256→CenterCrop224, h0's own
      mean/std, fp16 encoders + fp32 patch h5, ELF pooling in fp32. Patch h5 keep the exact
      HPC dataset layout (`track_d_10x` / `track_d`), so node-local artifacts from either
      pipeline are interchangeable.
    - **Throughput** — after the one-time weight download, expect roughly 45–120 s per slide
      end-to-end on the RTX PRO 6000 (four ViT forwards over ~700–1,500 stitched 10x patches
      + pooling + upload; tiles.tar downloads hide behind the 2-ahead prefetch). The full
      Track D cohort (~2,003 slides) is a multi-day single-account job — split it across
      accounts with the shard setting.
    - Per-slide timings and errors: `extraction_log.jsonl` (uploaded next to the outputs).
    """)


if __name__ == "__main__":
    app.run()
