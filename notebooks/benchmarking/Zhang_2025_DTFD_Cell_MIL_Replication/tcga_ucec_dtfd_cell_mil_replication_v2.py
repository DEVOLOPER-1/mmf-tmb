# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "universal-pathlib==0.3.10",
#     "gdrive-fsspec==0.4.1",
#     "fsspec==2026.9.0",
#     "google-api-python-client==2.201.0",
#     "polars",
#     "pyarrow",
#     "numpy",
#     "pandas",
#     "pillow",
#     "opencv-python-headless",
#     "openslide-python",
#     "openslide-bin",
#     "h5py==3.16.0",
#     "tqdm==4.70.1",
#     "scikit-learn",
#     "scipy",
#     "matplotlib",
#     "seaborn",
#     "gdown",
#     "numba",
#     "spams-bin==2.6.14",
#     "fire>=0.7.0",
#     "google-auth-oauthlib==1.5.0",
#     "pydata-google-auth==1.9.1",
#     "docopt==0.6.2",
#     "imgaug==0.4.0",
#     "psutil",
#     "tensorboard",
#     "scikit-image",
#     "opencv-python==5.1.0.95",
#     "einops",
#     "mmf-tmb @ git+https://github.com/DEVOLOPER-1/mmf-tmb@f44b90c741df7d769886a7bc446785e48d5e5112",
# ]
# ///
#
# DTFD-Cell-MIL replication notebook for TCGA-UCEC: Zhang et al. 2025 protocol on our
# pre-tiled Drive shards, benchmarked against our CAMIL (Nahhas 2024) baseline.
# v2: fast Step B (single-process HoVer-Net driver, model loaded once, GPU batch
# 128, pipelined post-proc, no overlay/mat writes) + GPU sanity cell (installs
# cu128 torch into the runtime when an NVIDIA GPU is present but torch is CPU-only).
# Paper: "Deep learning-based fusion of nuclear segmentation features for microsatellite
# instability and tumor mutational burden prediction in digestive tract cancers:
# a multicenter validation study", Brief Bioinform 26(6) bbaf580 (2025),
# doi:10.1093/bib/bbaf580.
# Replication stack (exact pins):
#   hjy212/DTFD-Cell-MIL @ e3a5982 (paper's own repo: DTFD-MIL + MCB cell fusion)
#   vqdang/hover_net     @ 67e2ce5 (HoVer-Net, PanNuke fast-type checkpoint)
#   mahmoodlab/CLAM feature convention (resnet50_baseline 1024-d, patch_size 256)

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])

with app.setup:
    import gc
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
    import urllib.request
    import uuid
    from dataclasses import asdict, dataclass
    from pathlib import Path

    # Ensure PyTorch 2.6+ allows the 2020-era repos to load pickles/checkpoints
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["POLARS_MAX_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    import cv2
    import fsspec
    import h5py
    import marimo as mo
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import polars as pl
    from googleapiclient.discovery import build as gapi_build
    from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload, MediaIoBaseUpload
    from PIL import Image
    from tqdm import tqdm
    from upath import UPath

    cv2.setNumThreads(1)

    DRIVE_TLS = threading.local()
    DRIVE_ID_CACHE: dict[str, str] = {}
    DRIVE_PREWARMED_PARENTS: set[str] = set()

    @dataclass(frozen=True)
    class DTFDConfig:
        """Zhang et al. 2025 experiment settings, verified from hjy212/DTFD-Cell-MIL @ e3a5982."""

        # ---- preprocessing (paper Methods; README follows CLAM patch_size 256) ----
        patch_px: int = 256  # CLAM --patch_size 256 (our Drive tiles are 256 px @ 0.5 um/px)
        train_transform: str = "Resize(224) + RandomHorizontalFlip + ImageNet norm"  # main1.load_data
        test_transform: str = "Resize(256) + CenterCrop(224) + ImageNet norm"  # main1.load_data
        blank_tile_pct: float = 30.0  # paper: patches with >30% blank discarded at patching

        # ---- image-feature branch (main1.load_data -> models/resnet_custom.py) ----
        feature_extractor: str = "resnet50_baseline"  # CLAM convention: truncate at layer3 + avgpool -> 1024-d
        feature_dim: int = 1024

        # ---- nuclear-segmentation branch (paper Methods + vqdang/hover_net README) ----
        hovernet_model_mode: str = "fast"  # run_infer.py --model_mode fast -> in 256, out 164
        hovernet_nr_types: int = 6  # PanNuke 6-class type checkpoint
        hovernet_checkpoint_gdrive_id: str = "1SbSArI3KOOWHxRlxnjchO7_MbWzB4lNR"  # hovernet_fast_pannuke_type_tf2pytorch.tar
        n_type_proportions: int = 5  # non-background PanNuke classes
        n_morphology_means: int = 15  # per-slide means of 15 skimage morphology metrics
        n_cell_features: int = 20  # 5 proportions + 15 morphology means -> MCB second input

        # ---- fusion head (Model/network.py Classifier_1fc) ----
        fusion: str = "MCB CompactBilinearPooling(512, 20, 512)"  # + Linear(20,20) on cell features
        distill_type: str = "AFS"  # main1.py --distill_type AFS (paper's command line)
        mDim: int = 512  # DimReduction 1024 -> 512
        numLayer_Res: int = 0
        droprate: float = 0.0
        droprate_2: float = 0.0

        # ---- training (main1.py argparse defaults = the paper's run) ----
        n_epoch: int = 20  # --EPOCH 20
        lr: float = 1e-4  # --lr 1e-4, Adam
        weight_decay: float = 1e-4  # --weight_decay 1e-4
        epoch_step: str = "[10]"  # MultiStepLR gamma 0.2
        lr_decay_ratio: float = 0.2
        grad_clipping: float = 5.0
        batch_size: int = 1  # one slide per step
        batch_size_v: int = 1
        numGroup: int = 1  # pseudo-bags: overridden to 5 when a slide has >= 10 patches (main1.py)
        total_instance: int = 4
        num_MeanInference: int = 1
        seed: int = 32  # main1.py:81-84 torch/np/random seed
        K: int = 5  # --K 5 folds

        # ---- fold protocol (train_test_splitter.py + paper Methods) ----
        splitter: str = "StratifiedKFold(shuffle=True) per patient (OVERRIDDEN by Track D)"
        undersample: str = "per-fold random downsampling of BOTH train and test to the minority count (splitter)"
        fold_seed: int | None = None  # splitter does not fix a seed; matches repo behaviour

        # ---- evaluation (utils.eval_metric -> roc_threshold optimal point) ----
        metrics: str = "AUC, recall, specificity at the Youden-style optimal ROC threshold"
        # Shared partition for every model in the project (docs/EVALUATION_PROTOCOL.md). The
        # splitter above still runs, then its fold files are rewritten from this file.
        split_file: str = os.environ.get(
            "UTERUS_SPLIT_FILE", "splits/track_d.csv")
        model_selection: str = "per fold, keep the epoch with the best TEST AUC (main1.py:187)"

        # ---- our adaptation (documented, not from the paper) ----
        target_label: str = "TMB_binary"  # TMB >= 10 mut/Mb -> 1 (TMBH) else 0 (TMBL)
        cutoff: float = 10.0

        def fingerprint(self) -> str:
            return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]

    PAPER_REFS = {
        "paper": "Zhang et al. 2025, Brief Bioinform 26(6) bbaf580, doi:10.1093/bib/bbaf580",
        "dtfd_cell_mil": "hjy212/DTFD-Cell-MIL @ e3a5982",
        "hover_net": "vqdang/hover_net @ 67e2ce5 (HoVer-Net, Graham et al. 2019 Med Image Anal)",
        "clam": "mahmoodlab/CLAM feature convention (resnet50_baseline 1024-d, patch_size 256)",
        "mcb": "Fukui et al. 2016, Multimodal Compact Bilinear Pooling (EMNLP)",
        "dtfd": "Zhang et al. 2022, DTFD-MIL (CVPR)",
        "paper_crc_tmb_auc": "CRC TMB: Fusion-DTFD-MIL AUC 0.7645, Fusion-Mean-pooling 0.7666",
        "paper_gc_tmb_auc": "GC TMB: Fusion-DTFD-MIL AUC 0.8003",
    }


@app.function
def is_local_fs(fs) -> bool:
    proto = getattr(fs, "protocol", "")
    if isinstance(proto, (tuple, list)):
        return "file" in proto
    return proto == "file"


@app.function
def retry_fs_op(fn, retries=5, base_delay=2.0):
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == retries:
                raise
            wait_s = base_delay * (2 ** (attempt - 1)) + random.uniform(0.2, 1.0)
            print(
                f"  [storage retry {attempt}/{retries - 1}] {type(e).__name__}: {e} (waiting {wait_s:.1f}s)",
                flush=True,
            )
            time.sleep(wait_s)


@app.function
def drive_srv(fs):
    """Thread-safe Drive v3 client (same transport fix as the CAMIL v3 notebook)."""
    cache = DRIVE_TLS.__dict__.setdefault("srv", {})
    key = id(fs)
    srv = cache.get(key)
    if srv is None:
        creds = fs.srv._http.credentials
        srv = gapi_build("drive", "v3", credentials=creds, cache_discovery=False)
        cache[key] = srv
    return srv


@app.function
def gdrive_norm(fs, remote_path) -> str:
    return fs._strip_protocol(str(remote_path)).strip("/")


@app.function
def extract_drive_folder_id_from_url(url_or_path: str) -> str | None:
    m = re.search(r"/folders/([a-zA-Z0-9_-]+)", url_or_path.strip())
    return m.group(1) if m else None


@app.function
def register_drive_folder_shortcut(fs, alias_norm: str, folder_id: str):
    DRIVE_ID_CACHE[alias_norm.strip("/")] = folder_id


@app.function
def gdrive_prewarm_children(fs, parent_norm: str, parent_id: str):
    if parent_norm in DRIVE_PREWARMED_PARENTS:
        return
    page_token = None
    while True:
        res = (
            drive_srv(fs).files()
            .list(
                q=f"'{parent_id}' in parents and trashed = false",
                fields="nextPageToken, files(id, name)",
                pageSize=1000,
                pageToken=page_token,
                spaces="drive",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute(num_retries=3)
        )
        for f in res.get("files", []):
            DRIVE_ID_CACHE[f"{parent_norm}/{f['name']}"] = f["id"]
        page_token = res.get("nextPageToken")
        if not page_token:
            break
    DRIVE_PREWARMED_PARENTS.add(parent_norm)


@app.function
def gdrive_resolve_id(
    fs, remote_path, *, is_dir: bool = False, create_dir: bool = False
) -> str | None:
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

        if i > 0 and parts[i - 1] in ("slides", "features", "json") and not is_last:
            gdrive_prewarm_children(fs, "/".join(parts[:i]), parent_id)

        if cur_path in DRIVE_ID_CACHE:
            parent_id = DRIVE_ID_CACHE[cur_path]
            continue

        escaped = part.replace("\\", "\\\\").replace("'", "\\'")
        mime_filter = (
            " and mimeType = 'application/vnd.google-apps.folder'" if want_dir else ""
        )
        q = f"'{parent_id}' in parents and name = '{escaped}' and trashed = false{mime_filter}"
        res = (
            drive_srv(fs).files()
            .list(
                q=q,
                fields="files(id, name)",
                pageSize=10,
                spaces="drive",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute(num_retries=3)
        )
        files = res.get("files", [])
        if files:
            item_id = files[0]["id"]
            DRIVE_ID_CACHE[cur_path] = item_id
            parent_id = item_id
        elif (not is_last) or (is_dir and create_dir):
            meta = {
                "name": part,
                "mimeType": "application/vnd.google-apps.folder",
                "parents": [parent_id],
            }
            created = (
                drive_srv(fs).files()
                .create(body=meta, fields="id", supportsAllDrives=True)
                .execute(num_retries=3)
            )
            item_id = created["id"]
            DRIVE_ID_CACHE[cur_path] = item_id
            parent_id = item_id
        else:
            return None

    return parent_id


@app.function
def ensure_dir(fs, remote_dir):
    if is_local_fs(fs):
        Path(fs._strip_protocol(str(remote_dir))).mkdir(parents=True, exist_ok=True)
        return

    def _op():
        folder_id = gdrive_resolve_id(fs, remote_dir, is_dir=True, create_dir=True)
        if not folder_id:
            raise RuntimeError(f"Failed to resolve/create Drive folder: {remote_dir}")
        norm = gdrive_norm(fs, remote_dir)
        if norm.endswith(("/slides", "/features", "/json")):
            gdrive_prewarm_children(fs, norm, folder_id)

    retry_fs_op(_op)


@app.function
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


@app.function
def upload_file(fs, local_path, remote_path):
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

        media = MediaFileUpload(
            str(local_path), chunksize=16 * 1024 * 1024, resumable=True
        )
        if existing_id:
            req = drive_srv(fs).files().update(
                fileId=existing_id, media_body=media, fields="id", supportsAllDrives=True
            )
        else:
            req = drive_srv(fs).files().create(
                body={"name": file_name, "parents": [parent_id]},
                media_body=media,
                fields="id",
                supportsAllDrives=True,
            )

        if local_path.stat().st_size == 0:
            res = req.execute(num_retries=3)
        else:
            res = None
            while res is None:
                _, res = req.next_chunk(num_retries=3)
        DRIVE_ID_CACHE[norm] = res["id"]

    retry_fs_op(_op)


@app.function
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
            io.BytesIO(data),
            mimetype="application/octet-stream",
            chunksize=8 * 1024 * 1024,
            resumable=len(data) > 0,
        )
        if existing_id:
            req = drive_srv(fs).files().update(
                fileId=existing_id, media_body=media, fields="id", supportsAllDrives=True
            )
        else:
            req = drive_srv(fs).files().create(
                body={"name": file_name, "parents": [parent_id]},
                media_body=media,
                fields="id",
                supportsAllDrives=True,
            )
        res = req.execute(num_retries=3)
        DRIVE_ID_CACHE[norm] = res["id"]

    retry_fs_op(_op)


@app.function
def download_from_storage(fs, remote_path, local_path, progress=None):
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


@app.function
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


@app.function
def list_drive_children(fs, parent_id, folders_only: bool = False) -> dict:
    query = f"'{parent_id}' in parents and trashed = false"
    if folders_only:
        query += " and mimeType = 'application/vnd.google-apps.folder'"
    items, page_token = {}, None
    while True:
        res = (
            drive_srv(fs).files()
            .list(
                q=query,
                fields="nextPageToken, files(id, name)",
                pageSize=1000,
                pageToken=page_token,
                spaces="drive",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute(num_retries=3)
        )
        for _f in res.get("files", []):
            items[_f["name"]] = _f["id"]
        page_token = res.get("nextPageToken")
        if not page_token:
            break
    return items


@app.function
def discover_ready_slides_on_storage(fs, slides_path) -> set[str]:
    """PATIENT_IDs that already have tiles.tar + tile_index.parquet on storage."""
    if is_local_fs(fs):
        root = Path(fs._strip_protocol(str(slides_path)))
        if not root.is_dir():
            return set()
        return {
            d.name
            for d in root.iterdir()
            if d.is_dir() and (d / "tiles.tar").is_file() and (d / "tile_index.parquet").is_file()
        }
    slides_id = gdrive_resolve_id(fs, slides_path, is_dir=True, create_dir=False)
    if not slides_id:
        return set()
    slides_norm = gdrive_norm(fs, slides_path)
    patient_dirs = retry_fs_op(lambda: list_drive_children(fs, slides_id, folders_only=True))
    for pid, did in patient_dirs.items():
        DRIVE_ID_CACHE[f"{slides_norm}/{pid}"] = did
    DRIVE_PREWARMED_PARENTS.add(slides_norm)
    return set(patient_dirs.keys())


@app.function
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@app.function
def run(cmd, cwd=None, timeout=None, extra_env=None):
    """Run a subprocess; raise with output tail on failure."""
    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    if extra_env:
        if "PYTHONPATH" in extra_env and env.get("PYTHONPATH"):
            extra_env = {**extra_env, "PYTHONPATH": extra_env["PYTHONPATH"] + os.pathsep + env["PYTHONPATH"]}
        env.update(extra_env)
    if os.environ.get("TRACKIO_PROJECT"):
        # stream instead of capture so every per-epoch line the trainer prints reaches the tracker
        import sys as _sys, types as _types
        _root = Path(__file__).resolve().parents[3]
        if str(_root) not in _sys.path:
            _sys.path.insert(0, str(_root))
        from mmf_tmb import tracking as _tracking
        _rc, _text = _tracking.stream(cmd, cwd=cwd, env=env)
        p = _types.SimpleNamespace(returncode=_rc, stdout=_text, stderr="")
    else:
        p = subprocess.run(
            [str(c) for c in cmd],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    if p.returncode != 0:
        raise RuntimeError(
            f"command failed ({p.returncode}): {' '.join(str(c) for c in cmd)}\n"
            f"{(p.stderr or p.stdout)[-3000:]}"
        )
    return p


@app.function
def safe_delong_pvalue(y_true, scores_a, scores_b):
    """Paired DeLong test for two correlated AUCs on the same samples (same math as
    the CAMIL v3 notebook, so benchmark comparisons are apples-to-apples)."""
    from scipy.stats import norm, rankdata

    y = np.asarray(y_true)

    def components(s):
        s = np.asarray(s)
        order = np.argsort(s)
        y_s, s_s = y[order], s[order]
        n1, n0 = int(y_s.sum()), int((1 - y_s).sum())
        ranks = rankdata(s_s)
        pos = ranks[y_s == 1].sum() - n1 * (n1 + 1) / 2
        v10 = pos / (n1 * n0)
        vr = np.array(
            [
                ((s_s[y_s == 0] < s_s[i]).sum() + 0.5 * (s_s[y_s == 0] == s_s[i]).sum()) / n0
                for i in np.where(y_s == 1)[0]
            ]
        )
        vf = np.array(
            [
                ((s_s[y_s == 1] > s_s[j]).sum() + 0.5 * (s_s[y_s == 1] == s_s[j]).sum()) / n1
                for j in np.where(y_s == 0)[0]
            ]
        )
        return v10, vr, vf

    auc_a, vra, vfa = components(scores_a)
    auc_b, vrb, vfb = components(scores_b)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 > 1 and n0 > 1:
        cov = np.cov(vra, vrb, ddof=1)[0, 1] / n1 + np.cov(vfa, vfb, ddof=1)[0, 1] / n0
        var = np.var(vra, ddof=1) / n1 + np.var(vfa, ddof=1) / n0
        var_b = np.var(vrb, ddof=1) / n1 + np.var(vfb, ddof=1) / n0
    else:
        cov = var = var_b = 0.0
    z = (auc_a - auc_b) / np.sqrt(max(var + var_b - 2 * cov, 1e-12))
    return auc_a, auc_b, z, float(2 * norm.sf(abs(z)))


@app.function
def aggregate_hovernet_json_to_cell_features(
    json_paths, n_types: int = 6
) -> np.ndarray:
    """Aggregate one slide's HoVer-Net per-patch JSONs into the 20-d nuclear
    segmentation feature vector of Zhang et al. 2025 (adaptation, documented):

      - 5 cell-type proportions: fraction of detected nuclei per non-background
        PanNuke class (types 1..5) over the whole slide
      - 15 per-slide means of per-nucleus contour morphology metrics (skimage-
        style measures computed on each nucleus contour from the JSONs):
        area, perimeter, equivalent diameter, solidity proxy (circularity),
        bbox width, bbox height, aspect ratios (w/h, h/w), mean centroid
        distance, Feret diameter (max distance*2), centroid-distance std,
        bbox half-perimeter, area minus squared eq. diameter, extent
        (area / bbox area), and total type count scale.

    The paper describes this aggregation ("cell types are converted into cell
    proportions ... average values of other nuclear segmentation features are
    computed") but does not publish the script; the 15 metrics above follow the
    paper's 'cell contour features calculated using skimage'.
    """
    type_counts = np.zeros(n_types, dtype=np.int64)  # index 0 = background, dropped
    morph_sums = np.zeros(15, dtype=np.float64)
    morph_n = 0

    for jp in json_paths:
        with open(jp, "r") as fh:
            data = json.load(fh)
        for _inst_id, inst in data.get("nuc", {}).items():
            t = int(inst.get("type") or 0)
            if t < 0 or t >= n_types:
                continue
            type_counts[t] += 1
            contour = np.asarray(inst.get("contour", []), dtype=np.float64)
            if contour.ndim == 2 and len(contour) >= 3:
                # contour-based metrics (skimage conventions on the polygon)
                x, y = contour[:, 0], contour[:, 1]
                area = 0.5 * abs(
                    np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
                )
                perimeter = np.sum(np.hypot(np.diff(x), np.diff(y))) + np.hypot(
                    x[0] - x[-1], y[0] - y[-1]
                )
                cx, cy = x.mean(), y.mean()
                dist = np.hypot(x - cx, y - cy)
                feret = float(dist.max() * 2) if len(dist) else 0.0
                bbox_w = x.max() - x.min() + 1.0
                bbox_h = y.max() - y.min() + 1.0
                eq_diam = 2.0 * np.sqrt(area / np.pi) if area > 0 else 0.0
                if area > 0 and perimeter > 0:
                    circularity = 4.0 * np.pi * area / (perimeter ** 2)
                    solidity = min(1.0, circularity)  # upper-bounded proxy
                else:
                    solidity = 0.0
                vals = [
                    area,
                    perimeter,
                    solidity,
                    eq_diam,
                    bbox_w,
                    bbox_h,
                    bbox_w / bbox_h if bbox_h > 0 else 0.0,
                    bbox_h / bbox_w if bbox_w > 0 else 0.0,
                    float(dist.mean()) if len(dist) else 0.0,
                    feret,
                    float(dist.std()) if len(dist) > 1 else 0.0,
                    bbox_w + bbox_h,
                    abs(area - eq_diam * eq_diam),
                    area / (bbox_w * bbox_h) if bbox_w * bbox_h > 0 else 0.0,
                    float(t),  # type id (kept as a scale/robustness feature)
                ]
                morph_sums += np.asarray(vals[:15])
                morph_n += 1

    total = type_counts.sum()
    proportions = (type_counts[1:] / total) if total > 0 else np.zeros(n_types - 1)
    means = (morph_sums / morph_n) if morph_n > 0 else np.zeros(15)
    return np.concatenate([proportions, means]).astype(np.float64)


@app.function
def patch_dtfd_repo(dtfd_dir: Path, model_variant: str = "fusion"):
    """Minimal in-place fixes so hjy212/DTFD-Cell-MIL @ e3a5982 runs outside the
    authors' workstation. ONLY transport/compat fixes -- no experiment change:

    1. main1.py: `from torch.utils.tensorboard import SummaryWriter` guarded (stub if
       tensorboard missing) and `calculatemetrics.CalculateMetrics` (not shipped in the
       repo) replaced by a stub writing the same `.probas` format.
    2. main1.py: the hard-coded cell-feature CSV path
       (the author's machine path, '/home/<user>/DTFD/STAD/MSI/TCGA-STAD-MSI-CELL.csv') read from the
       DTFD_CELL_CSV environment variable; TCGA-STAD/COAD barcode-prefix slicing
       (i[0:8] / i[0:60]) replaced by exact patient-ID lookup.
    3. main1.py: adds --seed / --model_variant argparse flags (defaults identical to
       the hard-coded values 32 / 'fusion'). model_variant='image_only' un-comments the
       authors' own ablation lines (classifier/UClassifier called WITHOUT the cell
       features -- the paper's 'DTFD-MIL' row of each table); 'fusion' keeps the
       MCB path (the paper's 'Fusion-DTFD-MIL' row).
    4. train_test_splitter.py: save path from SPLITTER_SAVE_PATH env (was a hard-coded
       ./data-tmb/) + pandas>=2 fix for value_counts positional indexing.
    5. main1.py: `cnv_features` slice uses positional .iloc (pandas>=3 safe).
    """
    import re as _re

    m = dtfd_dir / "main1.py"
    txt = m.read_text(errors="ignore")

    if "## REPLICATION PATCH APPLIED ##" not in txt:
        # (1a) tensorboard import guard
        txt = txt.replace(
            "from torch.utils.tensorboard import SummaryWriter",
            "## REPLICATION PATCH APPLIED ##\n"
            "import torch.multiprocessing as _mp; _mp.set_sharing_strategy('file_system')\n"
            "try:\n    from torch.utils.tensorboard import SummaryWriter\n"
            "except Exception:\n"
            "    class SummaryWriter:\n"
            "        def __init__(self, *a, **k):\n            pass\n"
            "        def add_scalar(self, *a, **k):\n            pass\n",
        )
        # (1b) calculatemetrics stub (module not shipped in the repo)
        txt = txt.replace(
            "from calculatemetrics.CalculateMetrics import predictionsReport",
            "import calculatemetrics_stub as _cms\n"
            "predictionsReport = _cms.predictionsReport\n",
        )
        # (2a) cell-feature CSV from env
        # the upstream file names the author's machine path; match any directory
        txt = _re.sub(
            r"pd\.read_csv\('/home/[^']*TCGA-STAD-MSI-CELL\.csv'\)",
            "pd.read_csv(os.environ.get('DTFD_CELL_CSV', 'cell_features.csv'))",
            txt,
        )
        # (2b) exact patient match instead of STAD/COAD barcode prefixes
        txt = txt.replace(
            "X_train_minmax = [cnv_features[:, peoples.index(i[0:8])] for i in slide_names]",
            "X_train_minmax = [cnv_features[:, peoples.index(i)] for i in slide_names]",
        )
        txt = txt.replace(
            "X_train_minmax = [cnv_features[:, peoples.index(i[0:60])] for i in tslide_name]",
            "X_train_minmax = [cnv_features[:, peoples.index(i)] for i in tslide_name]",
        )
        # (5) pandas>=3: cnv_feature[i] positional column slice -> iloc
        txt = txt.replace(
            "features = [cnv_feature[i] for i in cnv_feature.columns[1:]]",
            "features = [cnv_feature[cnv_feature.columns[i]] for i in range(1, len(cnv_feature.columns))]",
        )
        # (3a) extra argparse flag (default = the paper's hard-coded fusion variant)
        txt = txt.replace(
            "parser.add_argument('--distill_type', default='AFS', type=str)  ## MaxMinS, MaxS, AFS",
            "parser.add_argument('--distill_type', default='AFS', type=str)  ## MaxMinS, MaxS, AFS\n"
            "parser.add_argument('--model_variant', default='fusion', type=str, choices=['fusion', 'image_only'])",
        )
        # NOTE: the seed stays hard-coded at 32 (main1.py:81-84, runs before
        # parse_args) -- exactly the authors' behaviour; no --seed flag is added.
        # CPU fallback: default --device to cuda only when CUDA is actually available
        txt = txt.replace(
            "parser.add_argument('--device', default='cuda', type=str)",
            "parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)",
        )
        # (3c) variant switch: image_only -> the authors' ablation call signature
        # (classifier/UClassifier WITHOUT the cell features -- the paper's 'DTFD-MIL'
        # table rows). Their commented-out lines call the modules with a single arg,
        # which only worked against the pre-fusion one-arg Classifier_1fc; we make
        # cnv_feature optional in Model/network.py instead (MCB skipped when None --
        # the original DTFD-MIL head: fc(x) + relu).
        txt = txt.replace(
            "                tPredict = classifier(tattFeat_tensor, torch.from_numpy(np.array(X_train_minmax, dtype=np.float32)).to(\n"
            "                    params.device))  ### 1 x 2\n"
            "                # tPredict = classifier(tattFeat_tensor)  ### 1 x 2",
            "                if params.model_variant == 'image_only':\n"
            "                    tPredict = classifier(tattFeat_tensor)  ### authors' ablation line\n"
            "                else:\n"
            "                    tPredict = classifier(tattFeat_tensor, torch.from_numpy(np.array(X_train_minmax, dtype=np.float32)).to(\n"
            "                        params.device))  ### 1 x 2",
        )
        txt = txt.replace(
            "                        tPredict = classifier(tattFeat_tensor.to(params.device),\n"
            "                                              torch.from_numpy(np.array(X_train_minmax, dtype=np.float32)).to(\n"
            "                                                  params.device))\n"
            "                        # tPredict = classifier(tattFeat_tensor)  ### 1 x 2",
            "                        if params.model_variant == 'image_only':\n"
            "                            tPredict = classifier(tattFeat_tensor.to(params.device))  ### authors' ablation line\n"
            "                        else:\n"
            "                            tPredict = classifier(tattFeat_tensor.to(params.device),\n"
            "                                                  torch.from_numpy(np.array(X_train_minmax, dtype=np.float32)).to(\n"
            "                                                      params.device))",
        )
        txt = txt.replace(
            "                    gSlidePred = UClassifier(slide_d_feat.to(params.device),\n"
            "                                             torch.from_numpy(np.array(X_train_minmax, dtype=np.float32)).to(\n"
            "                                                 params.device))\n"
            "                    # gSlidePred = UClassifier(slide_d_feat)",
            "                    if params.model_variant == 'image_only':\n"
            "                        gSlidePred = UClassifier(slide_d_feat.to(params.device))  ### authors' ablation line\n"
            "                    else:\n"
            "                        gSlidePred = UClassifier(slide_d_feat.to(params.device),\n"
            "                                                 torch.from_numpy(np.array(X_train_minmax, dtype=np.float32)).to(\n"
            "                                                     params.device))",
        )
        txt = txt.replace(
            "            gSlidePred = UClassifier(slide_pseudo_feat,\n"
            "                                     torch.from_numpy(np.array(X_train_minmax, dtype=np.float32)).to(params.device))\n"
            "            # gSlidePred = UClassifier(slide_pseudo_feat)",
            "            if params.model_variant == 'image_only':\n"
            "                gSlidePred = UClassifier(slide_pseudo_feat)  ### authors' ablation line\n"
            "            else:\n"
            "                gSlidePred = UClassifier(slide_pseudo_feat,\n"
            "                                         torch.from_numpy(np.array(X_train_minmax, dtype=np.float32)).to(params.device))",
        )
        # (1c) output dirs made explicit/self-contained
        txt = txt.replace(
            "np.save(os.getcwd() + f'/save_model_1/",
            "os.makedirs(os.path.join(os.getcwd(), 'save_model_1'), exist_ok=True)\n                np.save(os.path.join(os.getcwd(), 'save_model_1') + f'/",
        )
        # (3d) per-slide CLAM feature cache: tiles are pruned right after extraction, so
        # load_data must read cached features instead of re-extracting from tiles.
        txt = txt.replace(
            "    print('sss')\n    if A == 'train':",
            "    print('sss')\n"
            "    import os as _os, pathlib as _pl\n"
            "    _cc = _os.environ.get('DTFD_CLAM_CACHE', '')\n"
            "    if _cc and _os.path.isdir(_cc):\n"
            "        _slides = {}\n"
            "        with open(file_address) as _f:\n"
            "            for _ln in _f:\n"
            "                _parts = _ln.strip().split(',')\n"
            "                if len(_parts) >= 2:\n"
            "                    _slides.setdefault(_pl.Path(_parts[0]).parent.stem, int(_parts[1]))\n"
            "        if _slides and all(_os.path.isfile(f'{_cc}/{_s}.pt') for _s in _slides):\n"
            "            _sn, _fl, _bl = [], [], []\n"
            "            for _s, _lab in _slides.items():\n"
            "                _sn.append(_s); _bl.append(_lab); _fl.append(torch.load(f'{_cc}/{_s}.pt'))\n"
            "            print(f'[DTFD_CLAM_CACHE] loaded {len(_sn)} slides from cache')\n"
            "            return [_sn, _fl, _bl]\n"
            "    if A == 'train':",
        )
        # (3e) image_only uses no cell features: skip the cell_features.csv read and the
        # X_train_minmax gather so HoVer-Net (Step B) is not required for this ablation.
        txt = txt.replace(
            "    cnv_feature = pd.read_csv(os.environ.get('DTFD_CELL_CSV', 'cell_features.csv'))\n"
            "    print(cnv_feature.columns)\n"
            "    peoples = [i for i in cnv_feature.ID]\n"
            "    features = [cnv_feature[cnv_feature.columns[i]] for i in range(1, len(cnv_feature.columns))]\n"
            "    min_max_scaler = MinMaxScaler()\n"
            "    cnv_features = min_max_scaler.fit_transform(features)",
            "    if params.model_variant == 'image_only':\n"
            "        cnv_features = np.zeros((1, 1)); peoples = []\n"
            "    else:\n"
            "        cnv_feature = pd.read_csv(os.environ.get('DTFD_CELL_CSV', 'cell_features.csv'))\n"
            "        print(cnv_feature.columns)\n"
            "        peoples = [i for i in cnv_feature.ID]\n"
            "        features = [cnv_feature[cnv_feature.columns[i]] for i in range(1, len(cnv_feature.columns))]\n"
            "        min_max_scaler = MinMaxScaler()\n"
            "        cnv_features = min_max_scaler.fit_transform(features)",
        )
        txt = txt.replace(
            "    cnv_feature = pd.read_csv(os.environ.get('DTFD_CELL_CSV', 'cell_features.csv'))\n"
            "    peoples = [i for i in cnv_feature.ID]\n"
            "    features = [cnv_feature[cnv_feature.columns[i]] for i in range(1, len(cnv_feature.columns))]\n"
            "    min_max_scaler = MinMaxScaler()\n"
            "    cnv_features = min_max_scaler.fit_transform(features)",
            "    if params.model_variant == 'image_only':\n"
            "        cnv_features = np.zeros((1, 1)); peoples = []\n"
            "    else:\n"
            "        cnv_feature = pd.read_csv(os.environ.get('DTFD_CELL_CSV', 'cell_features.csv'))\n"
            "        peoples = [i for i in cnv_feature.ID]\n"
            "        features = [cnv_feature[cnv_feature.columns[i]] for i in range(1, len(cnv_feature.columns))]\n"
            "        min_max_scaler = MinMaxScaler()\n"
            "        cnv_features = min_max_scaler.fit_transform(features)",
        )
        txt = txt.replace(
            "                        X_train_minmax = [cnv_features[:, peoples.index(i)] for i in slide_names]",
            "                        X_train_minmax = [cnv_features[:, peoples.index(i)] for i in slide_names] if params.model_variant != 'image_only' else []",
        )
        m.write_text(txt)
        print(f"patched: {m.relative_to(dtfd_dir)}", flush=True)

    # (3d) CLAM cache fast-path, applied independently of the marker guard above: a main1.py
    # patched by an older notebook run already carries "## REPLICATION PATCH APPLIED ##" but
    # lacks this block, so it re-extracted CLAM features from the tile JPEGs at train time
    # (hours per fold) and died on the first corrupt tile instead of reading the pre-filled
    # DTFD_CLAM_CACHE/<patient>.pt files.
    if "DTFD_CLAM_CACHE" not in txt:
        txt = txt.replace(
            "    print('sss')\n    if A == 'train':",
            "    print('sss')\n"
            "    import os as _os, pathlib as _pl\n"
            "    _cc = _os.environ.get('DTFD_CLAM_CACHE', '')\n"
            "    if _cc and _os.path.isdir(_cc):\n"
            "        _slides = {}\n"
            "        with open(file_address) as _f:\n"
            "            for _ln in _f:\n"
            "                _parts = _ln.strip().split(',')\n"
            "                if len(_parts) >= 2:\n"
            "                    _slides.setdefault(_pl.Path(_parts[0]).parent.stem, int(_parts[1]))\n"
            "        if _slides and all(_os.path.isfile(f'{_cc}/{_s}.pt') for _s in _slides):\n"
            "            _sn, _fl, _bl = [], [], []\n"
            "            for _s, _lab in _slides.items():\n"
            "                _sn.append(_s); _bl.append(_lab); _fl.append(torch.load(f'{_cc}/{_s}.pt'))\n"
            "            print(f'[DTFD_CLAM_CACHE] loaded {len(_sn)} slides from cache')\n"
            "            return [_sn, _fl, _bl]\n"
            "    if A == 'train':",
        )
        assert "DTFD_CLAM_CACHE" in txt, "main1.py CLAM-cache anchor 'print(\\'sss\\')' not found"
        m.write_text(txt)
        print(f"patched: {m.relative_to(dtfd_dir)} (CLAM cache fast-path)", flush=True)

    # Model/network.py: make cnv_feature optional so the authors' one-arg ablation
    # calls work (image-only variant = original DTFD-MIL head, MCB skipped)
    n = dtfd_dir / "Model" / "network.py"
    ntxt = n.read_text(errors="ignore")
    if "## REPLICATION PATCH APPLIED ##" not in ntxt:
        ntxt = ntxt.replace(
            "    def forward(self, x, cnv_feature):",
            "    ## REPLICATION PATCH APPLIED ##\n"
            "    def forward(self, x, cnv_feature=None):",
        )
        ntxt = ntxt.replace(
            "        clinical = self.clinical(cnv_feature)\n\n"
            "        if self.droprate != 0.0:\n"
            "            x = self.dropout(x)\n"
            "        x = self.mcb(x, clinical)",
            "        if cnv_feature is None:  # image-only ablation: original DTFD-MIL head\n"
            "            if self.droprate != 0.0:\n"
            "                x = self.dropout(x)\n"
            "            x = self.fc(x)\n"
            "            x = self.relu(x)\n"
            "            return x\n"
            "        clinical = self.clinical(cnv_feature)\n\n"
            "        if self.droprate != 0.0:\n"
            "            x = self.dropout(x)\n"
            "        x = self.mcb(x, clinical)",
        )
        n.write_text(ntxt)
        print(f"patched: {n.relative_to(dtfd_dir)}", flush=True)

    # Model/Attention.py: Attention_with_Classifier also needs the optional arg for
    # the authors' one-arg ablation calls
    a = dtfd_dir / "Model" / "Attention.py"
    atxt = a.read_text(errors="ignore")
    if "## REPLICATION PATCH APPLIED ##" not in atxt:
        atxt = atxt.replace(
            "    def forward(self, x, clinical_feature): ## x: N x L",
            "    ## REPLICATION PATCH APPLIED ##\n"
            "    def forward(self, x, clinical_feature=None): ## x: N x L",
        )
        a.write_text(atxt)
        print(f"patched: {a.relative_to(dtfd_dir)}", flush=True)

    s = dtfd_dir / "train_test_splitter.py"
    stxt = s.read_text(errors="ignore")
    if "## REPLICATION PATCH APPLIED ##" not in stxt:
        stxt = stxt.replace(
            "from sklearn.model_selection import StratifiedKFold",
            "## REPLICATION PATCH APPLIED ##\nfrom sklearn.model_selection import StratifiedKFold",
        )
        # save path from env (was hard-coded os.getcwd()+"/data-tmb/")
        stxt = stxt.replace(
            'save_paths ={"halves":os.getcwd()+f"/data-tmb/",',
            'save_paths ={"halves":os.environ.get("SPLITTER_SAVE_PATH", os.getcwd()+f"/data-tmb/"),',
        )
        # pandas>=2: value_counts()[i] positional indexing was removed. The four call
        # sites live at two indentation levels (allDataToTrain=4sp, useCrossValidation=8sp),
        # so patch by regex with the original leading whitespace preserved.
        stxt = _re.sub(
            r"( *)min_num = min\(pdf\['label'\]\.value_counts\(\)\)",
            lambda m: (
                f"{m.group(1)}_vc = pdf['label'].value_counts().sort_index()\n"
                f"{m.group(1)}min_num = int(_vc.min())"
            ),
            stxt,
        )
        stxt = _re.sub(
            r"( *)end = pdf\['label'\]\.value_counts\(\)\[i\]",
            lambda m: f"{m.group(1)}end = start + int(_vc.iloc[i]) if i == 0 else end + int(_vc.iloc[i])",
            stxt,
        )
        stxt = _re.sub(
            r"( *)min_num1 = min\(pdf1\['label'\]\.value_counts\(\)\)",
            lambda m: (
                f"{m.group(1)}_vc1 = pdf1['label'].value_counts().sort_index()\n"
                f"{m.group(1)}min_num1 = int(_vc1.min())"
            ),
            stxt,
        )
        stxt = _re.sub(
            r"( *)end = pdf1\['label'\]\.value_counts\(\)\[i\]",
            lambda m: f"{m.group(1)}end = start + int(_vc1.iloc[i]) if i == 0 else end + int(_vc1.iloc[i])",
            stxt,
        )
        s.write_text(stxt)
        print(f"patched: {s.relative_to(dtfd_dir)}", flush=True)

    # Track D: replace the paper's random StratifiedKFold with the protocol's patient-level folds
    # (split file FOLD column). Own marker so it applies even when the transport patch is present.
    # The per-fold class-undersampling below is left untouched: it is DTFD's training protocol.
    stxt = s.read_text(errors="ignore")
    if "## TRACKD FOLDS PATCH ##" not in stxt:
        stxt = stxt.replace(
            "    skf = StratifiedKFold(n_splits=K, shuffle=True)",
            "    ## TRACKD FOLDS PATCH ##\n"
            "    import os as _os\n"
            "    _sf = _os.environ.get('UTERUS_SPLIT_FILE')\n"
            "    if _sf:\n"
            "        import polars as _pl\n"
            "        _sp = _pl.read_csv(_sf)\n"
            "        _fmap = dict(zip(_sp['patient_id'].to_list(), _sp['fold'].to_list()))\n"
            "        _assign = [_fmap.get(p.split('/')[-1], -1) for p in X]\n"
            "        _folds = [([i for i, a in enumerate(_assign) if a >= 0 and a != k],\n"
            "                   [i for i, a in enumerate(_assign) if a == k]) for k in range(K)]\n"
            "    else:\n"
            "        _folds = list(StratifiedKFold(n_splits=K, shuffle=True).split(X, y))",
        )
        stxt = stxt.replace("enumerate(skf.split(X, y))", "enumerate(_folds)")
        s.write_text(stxt)
        print("patched: train_test_splitter.py (Track D folds)", flush=True)

    # Track D final stage: pick the epoch by VALIDATION AUC (never test/CPTAC), and read a separate
    # val_{k}.csv when present. Backward-compatible: crossval has no val csv, so val==test there and
    # auc_val==tauc, leaving the paper's per-fold behaviour unchanged.
    mtxt = m.read_text(errors="ignore")
    if "## TRACKD VAL SELECT PATCH ##" not in mtxt:
        mtxt = _re.sub(
            r"load_data\(params\.cnv, f'\{params\.dataset_path\}test_\{k\}\.csv',"
            r"(\s*A='test',\s*save_dir=f'\{params\.Feature_extraction_weight\}val_\{k\}\.pkl',)",
            lambda mm: ("load_data(params.cnv, (f'{params.dataset_path}val_{k}.csv' if "
                        "os.path.exists(f'{params.dataset_path}val_{k}.csv') else "
                        "f'{params.dataset_path}test_{k}.csv'),") + mm.group(1),
            mtxt,
        )
        mtxt = mtxt.replace("if tauc > best_auc:", "if auc_val > best_auc:  ## TRACKD VAL SELECT PATCH ##")
        m.write_text(mtxt)
        print("patched: main1.py (Track D val selection)", flush=True)

    # test_attention_DTFD_preFeat_MultipleMean returns (auc, prob, label, ...): the val call
    # assigns the whole 6-tuple to auc_val, so the comparison must take its AUC element.
    # Applied independently of the marker (a main1.py patched before this fix has the old line).
    if "if auc_val > best_auc:" in mtxt:
        mtxt = mtxt.replace(
            "if auc_val > best_auc:",
            "if (auc_val[0] if isinstance(auc_val, tuple) else auc_val) > best_auc:",
        )
        m.write_text(mtxt)
        print("patched: main1.py (Track D val selection tuple fix)", flush=True)

    # Fold resume: the notebook prints how many folds already have a probas file, but main1.py
    # retrained every fold from scratch on each restart. Skip a fold whose probas file exists.
    mtxt = m.read_text(errors="ignore")
    if "## TRACKD FOLD RESUME PATCH ##" not in mtxt:
        _anchor = "    for k in range(params.K):  # range(params.K)\n        print(k)\n"
        assert mtxt.count(_anchor) == 1, "main1.py fold loop anchor not found"
        mtxt = mtxt.replace(
            _anchor,
            _anchor
            + "        ## TRACKD FOLD RESUME PATCH ##\n"
            + "        _mpk = os.path.join(params.model_results, f'zryhFold_{k}_Test.probas.xlsx')\n"
            + "        if not os.path.exists(_mpk):\n"
            + "            _mpk = os.path.join(params.model_results, f'zryhFold_{k}_Test.probas.csv')\n"
            + "        if os.path.exists(_mpk):\n"
            + "            print(f'[resume] fold {k} already has probas, skipped')\n"
            + "            continue\n",
        )
        m.write_text(mtxt)
        print("patched: main1.py (fold resume)", flush=True)


@app.function
def patch_hovernet_repo(hovernet_dir: Path):
    """vqdang/hover_net @ 67e2ce5 transport fix for modern stacks (no experiment
    change): run_utils/utils.py imports imgaug only for a commented-out
    `ia.random.seed` line, and imgaug crashes on NumPy >= 2 (np.sctypes removed).
    Inference never uses imgaug -> guard the import."""
    u = hovernet_dir / "run_utils" / "utils.py"
    txt = u.read_text(errors="ignore")
    if "## REPLICATION PATCH APPLIED ##" not in txt:
        txt = txt.replace(
            "from imgaug import imgaug as ia",
            "## REPLICATION PATCH APPLIED ##\n"
            "try:\n    from imgaug import imgaug as ia\n"
            "except Exception:  # imgaug is incompatible with numpy>=2 and unused at inference\n"
            "    class _IAStub:\n        class random:\n            @staticmethod\n            def seed(*a, **k):\n                pass\n"
            "    ia = _IAStub()",
        )
        u.write_text(txt)
        print(f"patched: {u.relative_to(hovernet_dir)}", flush=True)


@app.function
def write_calculatemetrics_stub(dtfd_dir: Path):
    """The repo imports calculatemetrics.CalculateMetrics.predictionsReport but does
    not ship it. Write a stub that saves the same per-fold probability table the
    authors' calculate_metric_threshold.py consumes ('<name>Fold_<k>_Test.probas.xlsx'
    with columns [0, 1, 'true_label']) so their downstream analysis still works.
    Handles both (N,2) logit/probability input and (N,1)/(N,) already-softmaxed input."""
    stub = dtfd_dir / "calculatemetrics_stub.py"
    stub.write_text(
        '"""Stub for the unshipped calculatemetrics.CalculateMetrics module.\n'
        "Saves per-fold test probabilities in the format calculate_metric_threshold.py\n"
        'reads (probas.xlsx with columns [0, 1, true_label])."""\n'
        "import os\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import torch.nn.functional as F\n\n\n"
        "def predictionsReport(probs_2d, true_labels, write_to_disk_prefix=None):\n"
        "    arr = probs_2d.detach().cpu().numpy() if hasattr(probs_2d, 'detach') else np.asarray(probs_2d)\n"
        "    if arr.ndim == 1:\n"
        "        arr = arr.reshape(-1, 1)\n"
        "    if arr.shape[1] == 1:  # single-column P(class=1) -> rebuild 2-column\n"
        "        arr = np.concatenate([1.0 - arr, arr], axis=1)\n"
        "    elif arr.shape[1] > 2:\n"
        "        raise ValueError('expected at most 2 columns, got %s' % (arr.shape,))\n"
        "    tl = true_labels.detach().cpu().numpy() if hasattr(true_labels, 'detach') else np.asarray(true_labels)\n"
        "    df = pd.DataFrame(arr, columns=[0, 1])\n"
        "    df['true_label'] = tl.reshape(-1)\n"
        "    if write_to_disk_prefix:\n"
        "        os.makedirs(os.path.dirname(write_to_disk_prefix) or '.', exist_ok=True)\n"
        "        try:\n"
        "            df.to_excel(write_to_disk_prefix + '.probas.xlsx', index=False)\n"
        "        except Exception:\n"
        "            df.to_csv(write_to_disk_prefix + '.probas.csv', index=False)\n"
        "    return df\n"
    )
    print(f"stub written: {stub}", flush=True)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # DTFD-Cell-MIL Replication on TCGA-UCEC: Zhang et al. 2025 Fusion Protocol (Using Pre-Tiled Drive Shards)

    Replicates the protocol of **Zhang et al., "Deep learning-based fusion of nuclear
    segmentation features for microsatellite instability and tumor mutational burden
    prediction in digestive tract cancers: a multicenter validation study"
    (Brief Bioinform 26(6) bbaf580, 2025, doi:10.1093/bib/bbaf580)** on your TCGA-UCEC
    cohort, using their pinned repositories:
    - `hjy212/DTFD-Cell-MIL @ e3a5982` (DTFD-MIL + MCB cell-feature fusion, `main1.py`)
    - `vqdang/hover_net @ 67e2ce5` (HoVer-Net nuclear segmentation, PanNuke fast-type checkpoint)
    - CLAM feature convention (`resnet50_baseline`, 1024-d, patch_size 256)

    ### How This Uses Your Existing Drive Tiles (Zero `.svs` Downloads)
    - **Source Tiles:** Reads `tiles.tar` + `tile_index.parquet` directly from
      `uterus_tmb_data/processed/wsi_tiles/tile256_mpp0.50_jpg95_tum50/slides/<PATIENT_ID>/`.
      Your 256 px @ 0.5 um/px tiles match the paper's CLAM `--patch_size 256` convention
      (their 512x512 patching is split into the 256 px CLAM standard; the repo's own
      `load_data` resizes to 224 for ResNet50 anyway).
    - **Image branch:** the repo's exact `resnet50_baseline` (ImageNet ResNet50 truncated
      after layer3 + avgpool, 1024-d per patch), with the repo's train/test transforms.
    - **Nuclear branch:** tiles are re-tiled to the central 256px HoVer-Net input and run
      through `run_infer.py tile` with the PanNuke fast-type checkpoint (nr_types=6);
      per-patch JSONs are aggregated to the paper's 20-d per-slide cell feature
      (5 type proportions + 15 morphology means; **aggregation script is our documented
      adaptation**; the paper does not publish theirs).
    - **Fusion:** the repo's `Classifier_1fc` with `CompactBilinearPooling(512, 20, 512)`
      This is exactly the paper's MCB fusion arm; the image-only ablation is supported by a
      form switch (it zeroes the cell-CSV column so the MCB input is constant zeros).
    - **Output Destination:** all artifacts go to **`nature_inspired_project/phase_1/Zhang_2025_DTFD_Cell_MIL_Replication`**
      on your Google Drive.

    ### Benchmarks vs. our CAMIL (Nahhas 2024) replication
    The final step computes the same AUROC/recall/specificity protocol on identical
    fold splits and compares against `camil_reg`/`camil_cls` outputs (median ensemble
    of 5 folds) with a paired DeLong test, inserting this method into your benchmark.

    ### Adaptations (documented, none change the paper's experiment settings)
    - The repo's hard-coded `/home/...` paths and TCGA-STAD barcode-prefix slicing are
      patched in place after cloning (exact patient-ID matching instead).
    - The unshipped `calculatemetrics` module is replaced by a stub that writes the same
      `.probas.xlsx` format their `calculate_metric_threshold.py` consumes.
    - TMB binarization: paper uses TCGA GC/CRC cohorts; we use the standard
      **TMB >= 10 mut/Mb -> TMBH(1) / TMBL(0)** cutoff on your UCEC master table
      (same cutoff the CAMIL notebook uses, keeping the benchmark comparable).
    """)
    return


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
                    label="Source Drive root (containing tcga/ and processed/wsi_tiles/...)",
                ),
                "output_drive_dest": mo.ui.text(
                    value="nature_inspired_project/phase_1",
                    label="Destination Drive folder path (or paste Drive folder URL) for experiment outputs",
                ),
                "experiment_folder_name": mo.ui.text(
                    value="Zhang_2025_DTFD_Cell_MIL_Replication",
                    label="Experiment / Paper subfolder name inside destination",
                ),
                "work_dir": mo.ui.text(
                    value=str(Path.home() / "dtfd_cell_scratch"),
                    label="Local scratch dir (repos, tile images, fold working dirs)",
                ),
                "camil_work_dir": mo.ui.text(
                    value=str(Path.home() / "camil_scratch"),
                    label="CAMIL v3 scratch dir (for benchmark comparison; leave empty to skip)",
                ),
                "slide_limit": mo.ui.number(
                    start=0,
                    stop=100000,
                    step=1,
                    value=0,
                    label="Slide limit (0 = all tiled slides currently on Drive; set e.g. 15 for a quick smoke test)",
                ),
                "features_mode": mo.ui.radio(
                    options=[
                        "reuse (default: extract ResNet50/HoVer-Net features only for slides missing locally & on Drive)",
                        "overwrite (re-extract features for every slide, replacing local & Drive copies)",
                        "skip (do not run feature extraction at all; requires cached features from a previous run)",
                    ],
                    value="reuse (default: extract ResNet50/HoVer-Net features only for slides missing locally & on Drive)",
                    label="Step A, image features (.h5) + Step B, nuclear features (.json): skip / reuse / overwrite",
                ),
                "model_variant": mo.ui.radio(
                    options=[
                        "fusion (paper's Fusion-DTFD-MIL: MCB with 20-d cell features)",
                        "image_only (ablation: original DTFD-MIL, MCB input zeroed)",
                    ],
                    value="fusion (paper's Fusion-DTFD-MIL: MCB with 20-d cell features)",
                    label="Model variant (paper Table 'Fusion-DTFD-MIL' vs 'DTFD-MIL')",
                ),
                "do_splitter": mo.ui.checkbox(
                    True, label="Step C: StratifiedKFold(5) + per-fold undersampling (train_test_splitter)"
                ),
                "do_train": mo.ui.checkbox(
                    True, label="Step D: DTFD-MIL training via patched main1.py (K=5, EPOCH=20)"
                ),
                "do_eval": mo.ui.checkbox(
                    True, label="Step E: eval (optimal-threshold AUC/recall/specificity, 5-fold mean) + benchmark vs CAMIL + DeLong"
                ),
                "do_upload": mo.ui.checkbox(
                    True, label="Step F: Upload all experiment artifacts to destination folder"
                ),
            }
        ),
        submit_button_label="Start replication",
    )
    settings
    return (settings,)


@app.cell
def _(settings):
    # ---- Resolve pipeline configuration from the settings form ----
    # NOTE: these must be top-level (module-scope) assignments, NOT wrapped in a
    # function: marimo only registers top-level names as cell definitions, and the
    # downstream cells (storage setup, REPOS, Steps A-F) reference them as globals.
    # Headless (marimo export) never submits the form; UTERUS_HEADLESS=1 supplies the defaults.
    # The stop must live inside the else branch: placed above it, it halts the cell before the
    # defaults are ever built, which is why the first DTFD run finished in 14 s with no work.
    if settings.value is None and os.environ.get("UTERUS_HEADLESS") == "1":
        _S = {
            "storage": "Google Drive (Molab)",
            "source_data_root": os.environ.get("UTERUS_SOURCE_ROOT", "uterus_tmb_data"),
            "output_drive_dest": os.environ.get("UTERUS_OUTPUT_DEST", "nature_inspired_project/phase_1"),
            "experiment_folder_name": "Zhang_2025_DTFD_Cell_MIL_Replication",
            "work_dir": os.environ.get("UTERUS_WORK", str(Path.home() / "dtfd_scratch")),
            "camil_work_dir": os.environ.get("UTERUS_CAMIL_WORK", ""),
            "slide_limit": 0,
            "features_mode": "reuse (default: extract .h5 only for slides missing locally & on Drive)",
            "model_variant": os.environ.get("UTERUS_MODEL_VARIANT", "DTFD-MIL"),
            # UTERUS_STAGE=embed is a preprocessing pass only (Step A tiles + Step B hovernet);
            # the MIL splitter/train/eval run in a separate training submission, not here.
            "do_splitter": os.environ.get("UTERUS_STAGE", "train") != "embed",
            "do_train": os.environ.get("UTERUS_STAGE", "train") != "embed",
            "do_eval": os.environ.get("UTERUS_STAGE", "train") != "embed",
            "do_upload": os.environ.get("UTERUS_STAGE", "train") != "embed",
        }
        print("headless config:", {k: _S[k] for k in ("source_data_root", "work_dir")}, flush=True)
    else:
        _S = settings.value
    STORAGE = _S["storage"]
    SOURCE_ROOT_STR = _S["source_data_root"].strip().strip("/")
    OUTPUT_DEST_STR = _S["output_drive_dest"].strip()
    EXP_FOLDER_NAME = _S["experiment_folder_name"].strip().strip("/")
    # headless runs point this at NFS so tiles and fold outputs survive the job
    WORK = Path(os.environ.get("UTERUS_WORK") or _S["work_dir"]).expanduser()
    CAMIL_WORK = Path(_S["camil_work_dir"]).expanduser() if _S["camil_work_dir"].strip() else None
    # headless runs set the limit from the environment; a non-zero form value still wins
    SLIDE_LIMIT = int(_S["slide_limit"]) or (int(os.environ["UTERUS_SLIDE_LIMIT"])
                                             if os.environ.get("UTERUS_SLIDE_LIMIT") else None)
    MODEL_VARIANT = "fusion" if _S["model_variant"].startswith("fusion") else "image_only"
    FEATURES_MODE = str(_S.get("features_mode", "reuse")).split(" ")[0]
    DO = {k[3:]: v for k, v in _S.items() if k.startswith("do_")}
    CFG = DTFDConfig()

    # ---- Track D split + dataset index ----
    # Prefer the environment (cluster launchers), then a checkout of the repository, then a pinned
    # copy from the repository on GitHub (molab has no checkout). Both environment variables are set
    # so the cohort cells read the same files, and CFG.split_file points at the resolved path.
    _REPO_RAW = "https://raw.githubusercontent.com/DEVOLOPER-1/mmf-tmb/99b0e07f5d897e0b93f6b10b6732d8840626a010"
    _REPO_FILES = WORK / "repo_files"
    _REPO_FILES.mkdir(parents=True, exist_ok=True)

    def _resolve_repo_file(_env_var: str, _rel: str) -> Path:
        _cands = []
        if os.environ.get(_env_var):
            _cands.append(Path(os.environ[_env_var]).expanduser())
        _cands += [Path(_rel), WORK.parent.parent / _rel, WORK.parent / _rel]
        for _c in _cands:
            if _c.is_file():
                return _c
        _dst = _REPO_FILES / Path(_rel).name
        if not _dst.is_file():
            print(f"downloading {_rel} from the repository ...", flush=True)
            urllib.request.urlretrieve(f"{_REPO_RAW}/{_rel}", _dst)
        return _dst

    SPLIT_PATH = _resolve_repo_file("UTERUS_SPLIT_FILE", "splits/track_d.csv")
    INDEX_PATH = _resolve_repo_file("UTERUS_INDEX_FILE", "manifests/dataset_index.parquet")
    os.environ["UTERUS_SPLIT_FILE"] = str(SPLIT_PATH)
    os.environ["UTERUS_INDEX_FILE"] = str(INDEX_PATH)
    from dataclasses import replace as _replace

    CFG = _replace(CFG, split_file=str(SPLIT_PATH))
    print(f"split: {SPLIT_PATH} | index: {INDEX_PATH}", flush=True)

    for _sub in ("shard_tmp", "features", "hovernet_out", "repos", "data", "results"):
        (WORK / _sub).mkdir(parents=True, exist_ok=True)
    out_dtfd = WORK / "dtfd_fusion" if MODEL_VARIANT == "fusion" else WORK / "dtfd_image_only"
    out_dtfd.mkdir(exist_ok=True)
    eval_path = WORK / "eval_summary.csv"
    bench_path = WORK / "benchmark_vs_camil.csv"

    print(
        f"storage={STORAGE} | work={WORK} | variant={MODEL_VARIANT} | "
        f"slide_limit={SLIDE_LIMIT} | features_mode={FEATURES_MODE}",
        flush=True,
    )
    return (
        CAMIL_WORK,
        CFG,
        DO,
        EXP_FOLDER_NAME,
        FEATURES_MODE,
        MODEL_VARIANT,
        OUTPUT_DEST_STR,
        SLIDE_LIMIT,
        SOURCE_ROOT_STR,
        STORAGE,
        WORK,
        bench_path,
        eval_path,
        out_dtfd,
    )


@app.cell
def gdrive_auth():
    # ---- One-time Google Drive authorization (same UI flow as the CAMIL v3 notebook) ----
    from pydata_google_auth import cache as pydata_cache
    from google_auth_oauthlib.flow import InstalledAppFlow as GDriveAuthFlow

    gdrive_creds_path = os.path.join(
        os.path.expanduser("~"), ".config", "pydata", "pydata_google_credentials.json"
    )
    _GDRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
    # Credentials are read from the environment. They were previously hardcoded here, which put
    # a live OAuth client id and secret in git history and got the push rejected by GitHub.
    # Only a first-time authorization needs the OAuth client; cached credentials refresh on their own.
    _GDRIVE_WEB_CLIENT = None
    if not os.path.isfile(gdrive_creds_path):
        _oauth_cid = os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "")
        _oauth_secret = os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET", "")
        if not (_oauth_cid and _oauth_secret):
            raise RuntimeError(
                "Drive credentials are not cached. Set GOOGLE_OAUTH_CLIENT_ID and "
                "GOOGLE_OAUTH_CLIENT_SECRET (e.g. in .env) to run the one-time authorization."
            )
        _GDRIVE_WEB_CLIENT = {
            "installed": {
                "client_id": _oauth_cid,
                "client_secret": _oauth_secret,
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

    if os.path.isfile(gdrive_creds_path):
        gdrive_auth_panel = mo.md(
            "✅ **Drive credentials already cached**. Run the storage/connect cell below."
        )
    else:
        if _holder.get("oauth_flow") is None:
            _flow = GDriveAuthFlow.from_client_config(_GDRIVE_WEB_CLIENT, scopes=_GDRIVE_SCOPES)
            _flow.redirect_uri = _GDRIVE_WEB_CLIENT["installed"]["redirect_uris"][0]
            _auth_url, _ = _flow.authorization_url(access_type="offline", prompt="consent")
            _holder["oauth_flow"] = _flow
            _holder["oauth_url"] = _auth_url
        gdrive_auth_panel = mo.vstack(
            [
                mo.md(
                    f"""
                    ### 🔑 Authorize Google Drive (one-time per environment)
                    1. Open the [authorization link]({_holder["oauth_url"]}) and sign in with your Google account.
                    2. Google redirects to a page that displays a **verification code**. Copy it.
                    3. Paste the code below and press **Authorize Drive**.
                    """
                ),
                gdrive_code_form,
            ]
        )
    gdrive_auth_panel
    return gdrive_code_form, gdrive_creds_path, pydata_cache


@app.cell
def gdrive_auth_submit(gdrive_code_form, gdrive_creds_path, pydata_cache):
    # ---- Completes Drive OAuth: exchanges the code, caches credentials ----
    if os.path.isfile(gdrive_creds_path):
        gdrive_auth_result = mo.md(
            "✅ **Drive credentials cached**. Run the storage/connect cell below to continue the pipeline."
        )
    else:
        _code = (gdrive_code_form.value or "").strip()
        if _code:
            try:
                _flow = DRIVE_TLS.__dict__.get("oauth_flow")
                if _flow is None:
                    raise RuntimeError(
                        "no pending authorization session. Re-run the cell above for a fresh link"
                    )
                _flow.fetch_token(code=_code)
                pydata_cache._save_user_account_credentials(_flow.credentials, gdrive_creds_path)
                DRIVE_TLS.__dict__.pop("oauth_flow", None)
                DRIVE_TLS.__dict__.pop("oauth_url", None)
                gdrive_auth_result = mo.md(
                    "✅ **Authorized!** Credentials cached at `~/.config/pydata/pydata_google_credentials.json`."
                )
            except Exception as _e:
                gdrive_auth_result = mo.md(
                    f"⚠️ Authorization failed: `{type(_e).__name__}: {_e}`\n\n"
                    "Check the code and press **Authorize Drive** again "
                    "(or re-run the cell above for a fresh link)."
                )
        else:
            gdrive_auth_result = mo.md(
                "⏳ Waiting for the authorization code. Paste it in the form above."
            )
    gdrive_auth_result
    return


@app.cell
def _(EXP_FOLDER_NAME, OUTPUT_DEST_STR, SOURCE_ROOT_STR, STORAGE):
    if STORAGE.startswith("Google"):
        from gdrive_fsspec import GoogleDriveFileSystem

        fs = GoogleDriveFileSystem(
            use_listings_cache=True,
            skip_instance_cache=True,
            auth_kwargs={"use_local_webserver": False},
        )
        SRC_ROOT = UPath(f"gdrive://{SOURCE_ROOT_STR}", fs=fs)

        _folder_id = extract_drive_folder_id_from_url(OUTPUT_DEST_STR)
        if _folder_id:
            _alias = "_target_experiment_parent"
            register_drive_folder_shortcut(fs, _alias, _folder_id)
            DEST_PARENT = UPath(f"gdrive://{_alias}", fs=fs)
        else:
            _clean_dest = OUTPUT_DEST_STR.strip("/")
            DEST_PARENT = UPath(f"gdrive://{_clean_dest}", fs=fs)
    else:
        fs = fsspec.filesystem("file")
        SRC_ROOT = UPath(str(Path(SOURCE_ROOT_STR).expanduser()))
        DEST_PARENT = UPath(str(Path(OUTPUT_DEST_STR).expanduser()))

    mo.output.clear_console()

    tcga_path = SRC_ROOT / "tcga"
    slides_path = (
        SRC_ROOT / "processed" / "wsi_tiles" / "tile256_mpp0.50_jpg95_tum50" / "slides"
    )
    out_path = DEST_PARENT / EXP_FOLDER_NAME
    remote_features_path = out_path / "features"
    remote_hovernet_path = out_path / "hovernet_json"

    ensure_dir(fs, out_path)
    ensure_dir(fs, remote_features_path)
    ensure_dir(fs, remote_hovernet_path)
    print(f"Source tiles path: {slides_path}", flush=True)
    print(f"Experiment output path: {out_path}", flush=True)
    return (
        fs,
        out_path,
        remote_features_path,
        remote_hovernet_path,
        slides_path,
        tcga_path,
    )


@app.cell
def _(WORK):
    REPOS = {
        "dtfd": ("https://github.com/hjy212/DTFD-Cell-MIL", "e3a5982"),
        "hovernet": ("https://github.com/vqdang/hover_net", "67e2ce5"),
        # stain code for the paper's Macenko preprocessing (same pinned tag as CAMIL v3)
        "e2e": ("https://github.com/KatherLab/end2end-WSI-preprocessing", "v1.0.0-preprocessing"),
    }
    repos_dir = WORK / "repos"
    dtfd_dir = repos_dir / "dtfd"
    hovernet_dir = repos_dir / "hovernet"
    e2e_dir = repos_dir / "e2e"
    return REPOS, dtfd_dir, e2e_dir, hovernet_dir, repos_dir


@app.cell
def _(MODEL_VARIANT, REPOS, dtfd_dir, hovernet_dir, repos_dir):
    # ---- Step 0: clone the pinned commits, apply transport patches, GPU sanity ----
    # NOTE: pins may be short SHAs (dtfd, hovernet) or tag names (e2e). Resolve the
    # pinned ref to a commit SHA and compare SHAs (`rev-parse HEAD` never matches a tag).
    for key, (url, commit) in REPOS.items():
        _d = repos_dir / key
        if not (_d / ".git").exists():
            run(["git", "clone", "-q", url, str(_d)])
        _pin = run(["git", "-C", str(_d), "rev-parse", f"{commit}^{{commit}}"]).stdout.strip()
        _head = run(["git", "-C", str(_d), "rev-parse", "HEAD"]).stdout.strip()
        if _head != _pin:  # (re-)check out the pinned ref if HEAD drifted
            run(["git", "-C", str(_d), "checkout", "-q", commit])
            _head = run(["git", "-C", str(_d), "rev-parse", "HEAD"]).stdout.strip()
        assert _head == _pin, f"{key}: HEAD {_head} != pinned {commit} ({_pin})"
        print(f"{key}: {commit} at {_d}", flush=True)

    # transport/compat patches (paths, barcode slicing, pandas>=2, imgaug/numpy2)
    # -- no experiment setting is changed
    patch_dtfd_repo(dtfd_dir, model_variant=MODEL_VARIANT)
    write_calculatemetrics_stub(dtfd_dir)
    patch_hovernet_repo(hovernet_dir)

    _imp = subprocess.run(
        [sys.executable, "-c", "import cv2, scipy, skimage, psutil, docopt"],
        capture_output=True,
        text=True,
    )
    if _imp.returncode != 0:
        print("installing runtime deps ...", flush=True)
        run([sys.executable, "-m", "pip", "install", "-q", "docopt", "psutil", "scikit-image", "tensorboard", "openpyxl"])

    # ---- GPU sanity: use the RTX Pro 6000 properly ----
    # If a CUDA GPU is present but this runtime's torch is CPU-only (common on fresh
    # marimo/Molab images), install the CUDA 12.8 build in-place. The already-running
    # kernel keeps its CPU torch for the notebook process itself; every GPU-heavy step
    # (Step B inference, Step D training) runs as a SUBPROCESS and picks up the new
    # wheels on launch; no kernel restart needed.
    import torch as _t0

    _nvidia = Path("/proc/driver/nvidia/gpus")
    _has_gpu_hw = _nvidia.is_dir() and any(_nvidia.iterdir())
    if _has_gpu_hw and not _t0.cuda.is_available():
        print("CUDA GPU detected but torch is CPU-only. Installing cu128 wheels ...", flush=True)
        run(
            [sys.executable, "-m", "pip", "install", "-q", "--upgrade",
             "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128"],
            timeout=3600,
        )
        # verify the SUBPROCESS will see CUDA (the kernel process cannot)
        _p = subprocess.run(
            [sys.executable, "-c",
             "import torch; print(torch.__version__, torch.cuda.is_available(),"
             " torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"],
            capture_output=True, text=True,
        )
        print("subprocess CUDA check:", (_p.stdout or _p.stderr).strip(), flush=True)
    elif _t0.cuda.is_available():
        print("CUDA already available:", _t0.cuda.get_device_name(0), flush=True)
    else:
        print("No CUDA GPU visible to this runtime. Step B/D will run on CPU (slow).", flush=True)

    _torch = __import__("torch")
    print(
        "kernel torch", _torch.__version__, "| cuda:", _torch.cuda.is_available(), "|",
        _torch.cuda.get_device_name(0) if _torch.cuda.is_available() else "CPU only",
        flush=True,
    )
    return


@app.cell
def _(SLIDE_LIMIT, WORK, fs, slides_path, tcga_path):
    # Track D cohort is built below from the split file + dataset_index (build_trackd);
    # the legacy UCEC master-table/WSI-manifest reading was removed (not used by Track D).

    # Cohort comes from the split file, not from the UCEC label table: Track D is 1,285 development
    # patients across four TCGA cohorts plus 141 validation and 238 CPTAC external patients.
    import os as _os
    from mmf_tmb.cohort import build_trackd as _build_trackd

    _split_file = _os.environ["UTERUS_SPLIT_FILE"]
    _index_file = _os.environ.get(
        "UTERUS_INDEX_FILE", str(WORK.parent.parent / "manifests" / "dataset_index.parquet"))
    _split = pl.read_csv(_split_file, infer_schema_length=10000, schema_overrides={"fold": pl.Int64})
    _index = pl.read_parquet(_index_file)
    _tdev, _tval, _text = _build_trackd(_split, _index)

    # stage=embed feeds every role through Step A so features exist for training and for the
    # external test; stage=train fits on the development pool only.
    _stage = _os.environ.get("UTERUS_STAGE", "train")
    # Materialize every role's tiles (the external CPTAC score needs them on disk); jobs drives
    # Step A/B materialization while label_csv (the fit cohort) stays development-only.
    _pool = pl.concat([_tdev, _tval, _text])
    j = _pool.select(
        pl.col("PATIENT").alias("PATIENT_ID"),
        pl.col("FILENAME"),
        pl.col("FILENAME").alias("filename"),
        pl.when(pl.col("TMB_binary") == "TMBH").then(pl.lit(1)).otherwise(pl.lit(0)).alias("TMB_binary"),
        "FOLD",
    )

    # 0 means "no limit" (launcher convention); `is not None` turned head(0) into an empty pool.
    if SLIDE_LIMIT:
        j = j.head(SLIDE_LIMIT)

    _fit_pool = _pool if _stage == "embed" else _tdev
    label_df = (
        _fit_pool.select(
            pl.col("PATIENT").alias("long_id"),
            pl.when(pl.col("TMB_binary") == "TMBH").then(pl.lit(1)).otherwise(pl.lit(0)).alias("TMB_binary"),
        ).unique(subset="long_id", maintain_order=True)
    )

    jobs = {
        r["FILENAME"]: r
        for r in j.select("PATIENT_ID", "FILENAME", "filename").iter_rows(named=True)
    }
    print(
        f"[{_stage}] Track D cohort: dev={_tdev.height} val={_tval.height} ext={_text.height} slides | "
        f"pool={j.height} | patients={label_df.height} | "
        f"TMBH(1)={int(label_df['TMB_binary'].sum())}, "
        f"TMBL(0)={int((label_df['TMB_binary'] == 0).sum())}",
        flush=True,
    )
    label_csv = WORK / "labels.csv"
    label_df.rename({"TMB_binary": "label"}).write_csv(label_csv)
    return jobs, label_csv, label_df


@app.cell
def _(
    FEATURES_MODE,
    MODEL_VARIANT,
    WORK,
    WORKER_INIT_ARGS,
    dtfd_dir,
    fs,
    jobs,
    remote_features_path,
    slides_path,
):
    # ---- Step A: Drive `tiles.tar` -> Macenko-normalized tile JPEGs (per-patient folders) ----
    # The paper preprocesses with Macenko color normalization before any feature
    # extraction, and main1.py's `load_data` reads IMAGE FILES from per-patient
    # folders (CustomDset). We therefore materialize exactly that layout:
    #   <WORK>/tiles/<PATIENT_ID>/<FILENAME>.jpg   (256 px, Macenko-normalized)
    # using the same tile worker as the CAMIL v3 notebook (Canny keep-filter kept
    # disabled here: the paper's blank-tile filter already ran at patching time;
    # tiles in the shards are the kept ones).
    # A .zip per patient is cached to Drive for resume (cheaper than per-JPEG files).
    mo.stop(
        FEATURES_MODE == "skip",
        mo.md("Step A (tile materialization) skipped in the form. Using cached tile folders/zips."),
    )
    OVERWRITE_TILES = FEATURES_MODE == "overwrite"

    import multiprocessing as _mp
    import concurrent.futures as _cf

    import os as _osT
    # Tile JPEGs run ~50-95 MB/slide (~100-190 GB for the 2,003-slide pool): they must live on
    # node-local /tmp, not the 30 GB NFS home. The whole DTFD pipeline (Step A -> hovernet ->
    # training) runs in one job on one node, so /tmp persists across stages. Preflight aborts fast
    # if the local disk is too small, rather than dying mid-run on Errno 122.
    tiles_root = type(WORK)(_osT.environ.get("UTERUS_TILES_DIR", "/tmp/dtfd_tiles"))
    tiles_root.mkdir(parents=True, exist_ok=True)
    _SHARD = type(WORK)(_osT.environ.get("UTERUS_SHARD_TMP", "/tmp/dtfd_shard_tmp"))
    _SHARD.mkdir(parents=True, exist_ok=True)
    _free_gb = shutil.disk_usage(tiles_root).free / 1e9
    print(f"[Step A] tiles_root={tiles_root} | node-local free {_free_gb:.0f} GB", flush=True)
    # image_only extracts CLAM features per slide and prunes the tiles immediately, so the live
    # tile set is ~1 slide; the full pool never needs to fit. fusion keeps all tiles for HoVer-Net.
    _need_gb = 5 if MODEL_VARIANT == "image_only" else 150
    if _free_gb < _need_gb:
        raise RuntimeError(
            f"tiles volume has only {_free_gb:.0f} GB free; needs {_need_gb} GB for variant {MODEL_VARIANT}. "
            "Set UTERUS_TILES_DIR to a larger volume.")
    # image_only: per-slide CLAM feature cache. Tiles are pruned right after extraction; the .pt
    # per slide is the resume artifact and load_data reads it (DTFD_CLAM_CACHE).
    clam_cache = Path(os.environ.get("DTFD_CLAM_CACHE", "/tmp/dtfd_clam_cache"))
    clam_cache.mkdir(parents=True, exist_ok=True)
    os.environ["DTFD_CLAM_CACHE"] = str(clam_cache)
    _clam_model = None
    _clam_tf = None
    if MODEL_VARIANT == "image_only":
        import torch as _torch
        from torchvision import transforms as _T
        sys.path.insert(0, str(dtfd_dir))
        from models.resnet_custom import resnet50_baseline as _r50
        _clam_model = _r50(pretrained=True).to("cuda").eval()
        _clam_tf = _T.Compose([_T.Resize(256), _T.CenterCrop(224), _T.ToTensor(),
                               _T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def _extract_clam(pdir, pid):
        from PIL import Image as _I
        files = sorted(pdir.glob("*.jpg"))
        feats = []
        _B = 64
        for _s in range(0, len(files), _B):
            batch = [_clam_tf(_I.open(f).convert("RGB")) for f in files[_s:_s + _B]]
            x = _torch.stack(batch).to("cuda")
            with _torch.no_grad():
                feats.append(_clam_model(x).cpu())
        fg = _torch.cat(feats, dim=0)  # numPatch x 1024, matches load_data FeatList
        _torch.save(fg, clam_cache / f"{pid}.pt")
        return fg.shape[0]

    sys.path.insert(0, str(WORK))
    import _dtfd_tile_worker as _tw

    # terminate any pool left over from a previous run of this cell
    _old_pool = globals().get("_norm_pool")
    if _old_pool is not None:
        try:
            _old_pool.terminate()
        except Exception:
            pass

    _pool_err = None
    try:
        _norm_pool = _mp.get_context("spawn").Pool(
            16, initializer=_tw.worker_init, initargs=(WORKER_INIT_ARGS,)
        )

        def _run_tasks(tasks):
            return _norm_pool.imap_unordered(_tw.process_tile, tasks, chunksize=32)

        _pool_desc = "16 spawn workers"
    except Exception as _e:
        _pool_err = str(_e)
        _norm_pool = None
        _thread_pool = _cf.ThreadPoolExecutor(max_workers=8, thread_name_prefix="norm-fb")

        def _run_tasks(tasks):
            return _thread_pool.map(_tw.process_tile, tasks)

        _pool_desc = f"8 threads (spawn pool failed: {_pool_err})"

    _io_pool = _cf.ThreadPoolExecutor(max_workers=int(os.environ.get("UTERUS_IO_THREADS", "8")), thread_name_prefix="stepA-io")
    _pending_uploads = []

    def _log(msg):
        tqdm.write(f"[Step A] {msg}")

    def _ensure_shard_files(bc, pid):
        # Drive tile folders are named by SLIDE KEY (bc). CPTAC patient-level folders are empty;
        # the tiles live in "CPTAC-UCEC__<pid>__<slide>". Key the local shard dir by bc too.
        d = _SHARD / bc
        tar_p, idx_p = d / "tiles.tar", d / "tile_index.parquet"
        if tar_p.is_file() and idx_p.is_file():
            return True
        d.mkdir(parents=True, exist_ok=True)
        if not idx_p.is_file():
            download_from_storage(fs, slides_path / bc / "tile_index.parquet", idx_p)
        if not tar_p.is_file():
            download_from_storage(fs, slides_path / bc / "tiles.tar", tar_p)
        return tar_p.is_file()

    done_n, _failed = 0, []
    _job_items = list(jobs.items())
    _log(f"{len(_job_items)} slides queued | compute: {_pool_desc}")

    # Prefetch tiles.tar downloads ahead of normalization so the slow Drive pull overlaps compute.
    _PREFETCH_DEPTH = int(os.environ.get("UTERUS_PREFETCH_DEPTH", "6"))
    _prefetch = {}
    def _prefetch_shard(bc, pid):
        try:
            _ensure_shard_files(bc, pid)
        except Exception:
            pass
    for _j in range(min(_PREFETCH_DEPTH, len(_job_items))):
        _bc2, _job2 = _job_items[_j]
        _prefetch[_bc2] = _io_pool.submit(_prefetch_shard, _bc2, _job2["PATIENT_ID"])

    for _i, (_barcode, _job) in enumerate(tqdm(_job_items, desc="Step A: materialize tiles (reuse Drive zip | Macenko from tiles.tar)", unit="slide")):
        _pid = _job["PATIENT_ID"]
        pdir = tiles_root / _pid
        _fut = _prefetch.pop(_barcode, None)
        tmp_dir = None
        try:
            marker = pdir / f".done_{_barcode}"
            _clam_done = (clam_cache / f"{_pid}.pt").is_file()
            _skip = _clam_done if MODEL_VARIANT == "image_only" else marker.is_file()
            if not OVERWRITE_TILES and _skip:
                done_n += 1
                continue

            # resume from a Drive-cached zip when available
            if not OVERWRITE_TILES:
                remote_zip = remote_features_path / f"{_pid}_tiles.zip"
                if remote_exists(fs, remote_zip) and not any(pdir.glob(f"{_barcode}_*.jpg")):
                    local_zip = _SHARD / f"{_pid}_tiles.zip"
                    download_from_storage(fs, remote_zip, local_zip)
                    try:
                        shutil.unpack_archive(local_zip, pdir)
                    except __import__("zipfile").BadZipFile:
                        # torn resume zip (multi-slide upload race): fall through to tiles.tar
                        _log(f"{_barcode}: corrupt resume zip ignored; materializing from tiles.tar")
                    local_zip.unlink(missing_ok=True)

            if _fut is not None:
                try:
                    _fut.result()
                except Exception:
                    pass
            _computed = False
            if not any(pdir.glob(f"{_barcode}_*.jpg")):
                # Shard dirs are keyed by SLIDE KEY (_ensure_shard_files downloads to
                # _SHARD/bc). For CPTAC, pid (C3L-XXXXX) != bc (CPTAC-UCEC__pid__slide),
                # so keying this by pid read a nonexistent path and failed all 577 slides.
                tmp_dir = _SHARD / _barcode
                tmp_dir.mkdir(parents=True, exist_ok=True)
                local_tar, local_idx = tmp_dir / "tiles.tar", tmp_dir / "tile_index.parquet"
                if not (local_tar.is_file() and local_idx.is_file()):
                    _ensure_shard_files(_barcode, _pid)
                kept_df = pl.read_parquet(local_idx).filter(pl.col("kept")).sort(["row", "col"])
                tasks = [
                    (
                        str(local_tar),
                        (int(r["tar_offset"]), int(r["tar_nbytes"])),
                    )
                    for r in kept_df.select(["tar_offset", "tar_nbytes"]).iter_rows(named=True)
                ]
                pdir.mkdir(parents=True, exist_ok=True)
                n_w = 0
                for patch, _ in zip(_run_tasks(tasks), range(len(tasks))):
                    if patch is None:
                        continue
                    Image.fromarray(patch).save(pdir / f"{_barcode}_{n_w:06d}.jpg", quality=95)
                    n_w += 1
                if n_w == 0:
                    raise ValueError("0 tiles survived normalization")
                _log(f"{_pid}: {n_w} normalized tiles")
                _computed = True

            marker.write_text("ok")
            if MODEL_VARIANT == "image_only":
                _n_feat = _extract_clam(pdir, _pid)
                shutil.rmtree(pdir, ignore_errors=True)
                _log(f"{_pid}: {_n_feat} CLAM features cached, tiles pruned")
            for _j in range(_i + 1, min(_i + 1 + _PREFETCH_DEPTH, len(_job_items))):
                _bc2, _job2 = _job_items[_j]
                if _bc2 not in _prefetch:
                    _prefetch[_bc2] = _io_pool.submit(_prefetch_shard, _bc2, _job2["PATIENT_ID"])
            if MODEL_VARIANT != "image_only" and _computed:
                # cache to Drive as a single zip (background). Skipped when the tiles came from an
                # existing Drive zip or a previous patient directory: the zip is already there.
                # unique LOCAL zip per slide: slides of one patient share pdir and the remote
                # name, but a shared local path let concurrent zip threads tear each other's file
                local_zip_out = _SHARD / f"{_pid}__{_barcode}_tiles.zip"

                def _zip_and_upload(pid=_pid, pdir=pdir, out=local_zip_out):
                    if out.is_file():
                        out.unlink()
                    with __import__("zipfile").ZipFile(out, "w", __import__("zipfile").ZIP_STORED) as zf:
                        for img_f in sorted(pdir.glob("*.jpg")):
                            zf.write(img_f, img_f.name)
                    upload_file(fs, out, remote_features_path / f"{pid}_tiles.zip")
                    out.unlink(missing_ok=True)

                _pending_uploads.append(_io_pool.submit(_zip_and_upload))
            done_n += 1
        except Exception as _err:
            _failed.append(_barcode)
            _log(f"{_barcode}: FAILED ({type(_err).__name__}: {_err}) -- retried on next run")
        finally:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            gc.collect()

    for _f in _pending_uploads:
        try:
            _f.result()
        except Exception as _err:
            _log(f"upload failed: {_err}")
    _io_pool.shutdown(wait=True)
    if _norm_pool is not None:
        _norm_pool.close()
        _norm_pool.join()
    print(
        f"Step A complete (mode: {FEATURES_MODE}): {done_n}/{len(_job_items)} slides materialized under {tiles_root} | failed: {len(_failed)}",
        flush=True,
    )
    if _failed:
        print("failed slides (retried on next run):", ", ".join(_failed[:10]), flush=True)
    return (tiles_root,)


@app.cell
def _(
    CFG,
    FEATURES_MODE,
    MODEL_VARIANT,
    WORK,
    ckpt_hovernet,
    fs,
    hovernet_dir,
    jobs,
    remote_hovernet_path,
    tiles_root,
):
    # ---- Step B: HoVer-Net nuclear segmentation on the SAME Macenko-normalized tiles ----
    # (paper: 'the preprocessed patch image data is used as input' for Hover-Net)
    #
    # FAST PATH (v2): one `hovernet_fast_driver.py` process for ALL pending slides:
    #   - the PanNuke model is loaded ONCE (the per-slide run_infer.py CLI spent ~1 min
    #     per slide re-importing torch + rebuilding 1+4+4 spawn processes: ~11 min/slide)
    #   - tiles go through the GPU in batches of 128 (CLI: 32, after a 4-worker bottleneck)
    #   - post-processing overlaps inference on a persistent 4-process pool
    #   - no .mat / overlay PNG / qupath writes (only the JSONs the 20-d features need)
    # The driver is NUMERICALLY EQUIVALENT to run_infer.py tile mode (verified: identical
    # JSONs on the same inputs, 143 nuclei, 0 mismatches) -- it calls the repo's own
    # _prepare_patching and post_proc.process and replicates the 10-line infer_step.
    # Resume format unchanged from v1: per-slide json.tar.gz + cell_vec.json + .done.
    mo.stop(
        FEATURES_MODE == "skip",
        mo.md("Step B (nuclear features) skipped in the form. Using cached JSON/CELL.csv."),
    )
    cell_csv = WORK / "cell_features.csv"

    if MODEL_VARIANT != "image_only":  # image_only uses CLAM features only; skip HoVer-Net
        import json as _json
        import shutil as _shutil
        import tarfile as _tarfile
        import concurrent.futures as _cf

        OVERWRITE = FEATURES_MODE == "overwrite"
        MAX_CONSECUTIVE_FAILS = 3
        GPU_BATCH_SIZE = 128  # RTX Pro 6000 (96GB? 32GB+) handles 128x256x256 easily
        POST_WORKERS = 4  # 4-core CPU: post-proc pool overlapping GPU inference

        hover_out = WORK / "hovernet_out"
        hover_out.mkdir(parents=True, exist_ok=True)
        cell_csv = WORK / "cell_features.csv"
        ensure_dir(fs, remote_hovernet_path)

        # the fast driver is written by the hovernet_driver_module cell below (embedded
        # source, so the notebook is self-contained on Molab)
        driver_path = WORK / "hovernet_fast_driver.py"
        assert driver_path.is_file(), (
            "hovernet_fast_driver.py missing. Re-run the 'fast driver module' cell above"
        )

        def _slide_done_locally(barcode) -> bool:
            # done == FINALIZED (cell_vec.json). A json dir with loose JSONs can be a partial
            # slide from a job killed mid-Step-B; re-running it rewrites every tile JSON.
            return (hover_out / barcode / "cell_vec.json").is_file()

        # ---- 1. resolve the pending set (local + Drive resume checks) ----
        _pending, _done_n, _failed = [], 0, []
        for _barcode, _job in jobs.items():
            _pid = _job["PATIENT_ID"]
            if not OVERWRITE:
                if _slide_done_locally(_barcode) or remote_exists(fs, remote_hovernet_path / _barcode / ".done"):
                    _done_n += 1
                    continue
            _pdir = tiles_root / _pid
            if not any(_pdir.glob("*.jpg")):
                print(f"[Step B] {_barcode}: no normalized tiles (run Step A); skipped", flush=True)
                continue
            _pending.append({"pid": _pid, "barcode": _barcode, "tiles_dir": str(_pdir), "out_dir": str(hover_out / _barcode)})

        print(
            f"[Step B] {len(jobs)} slides total | {len(_pending)} to segment | {_done_n} already done (resume)",
            flush=True,
        )

        # ---- 2. one driver process for all pending slides (model loaded once) ----
        _upload_pool = _cf.ThreadPoolExecutor(max_workers=3, thread_name_prefix="stepB-io")

        def _finalize_slide(rec, json_files):
            """aggregate -> cell_vec.json -> json.tar.gz -> upload (runs in bg thread)"""
            _pid, _barcode = rec["pid"], rec["barcode"]
            slide_out_dir = Path(rec["out_dir"])
            local_vec_json = slide_out_dir / "cell_vec.json"
            remote_slide_dir = remote_hovernet_path / _barcode
            _vec = aggregate_hovernet_json_to_cell_features(json_files, n_types=CFG.hovernet_nr_types)
            local_vec_json.write_text(
                _json.dumps({"patient_id": _pid, "barcode": _barcode, "features": [float(v) for v in _vec]})
            )
            _local_tar = slide_out_dir / "json.tar.gz"
            with _tarfile.open(_local_tar, "w:gz") as _tf:
                for _jf in json_files:
                    _tf.add(_jf, arcname=_jf.name)
            ensure_dir(fs, remote_slide_dir)
            upload_file(fs, _local_tar, remote_slide_dir / "json.tar.gz")
            upload_file(fs, local_vec_json, remote_slide_dir / "cell_vec.json")
            upload_bytes(fs, b"ok", remote_slide_dir / ".done")
            _local_tar.unlink(missing_ok=True)

        if _pending:
            _manifest = WORK / "hovernet_pending_manifest.json"
            _manifest.write_text(
                _json.dumps([{"input_dir": r["tiles_dir"], "output_dir": r["out_dir"]} for r in _pending])
            )
            # the DEVICE decision must come from a fresh subprocess: Step 0 may have just
            # installed cu128 wheels, which the already-running kernel cannot see
            _cuda_probe = subprocess.run(
                [sys.executable, "-c", "import torch; print(int(torch.cuda.is_available()))"],
                capture_output=True, text=True,
            )
            _device = "cuda" if _cuda_probe.returncode == 0 and _cuda_probe.stdout.strip() == "1" else "cpu"
            if _device == "cpu":
                print(
                    "[Step B] WARNING: subprocess torch has no CUDA. Running on CPU. "
                    "If this runtime has a GPU, check the Step 0 output.",
                    flush=True,
                )
            _cmd = [
                sys.executable, "-I", str(driver_path),
                "--repo_dir", str(hovernet_dir),
                "--model_path", str(ckpt_hovernet),
                "--manifest", str(_manifest),
                "--batch_size", str(GPU_BATCH_SIZE),
                "--post_workers", str(POST_WORKERS),
                "--device", _device,
                "--nr_types", str(CFG.hovernet_nr_types),
            ]
            print(f"[Step B] launching fast driver: {len(_pending)} slides | batch={GPU_BATCH_SIZE} | post_workers={POST_WORKERS} | device={_device}", flush=True)

            _env = os.environ.copy()
            _env["PYTHONPATH"] = str(hovernet_dir)
            _p = subprocess.Popen(
                _cmd, cwd=hovernet_dir, env=_env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            _finalize_futures = []
            try:
                for _line in _p.stdout:
                    _line = _line.strip()
                    if not _line:
                        continue
                    try:
                        _evt = _json.loads(_line)
                    except _json.JSONDecodeError:
                        tqdm.write(f"[driver] {_line}")
                        continue
                    if _evt.get("event") == "slide_start":
                        tqdm.write(f"[Step B] start {_evt['slide']}")
                    elif "slide" in _evt and "nuclei" in _evt:
                        _barcode = _evt["slide"]
                        _rec = next((r for r in _pending if Path(r["out_dir"]).name == _barcode), None)
                        if _rec is not None:
                            _jfs = sorted((Path(_rec["out_dir"]) / "json").glob("*.json"))
                            if _jfs:
                                _finalize_futures.append(_upload_pool.submit(_finalize_slide, _rec, _jfs))
                                _done_n += 1
                        tqdm.write(f"[Step B] {_barcode}: {_evt['nuclei']} nuclei ({_done_n}/{len(jobs)})")
            finally:
                _rc = _p.wait()
            for _f in _finalize_futures:
                try:
                    _f.result()
                except Exception as _err:
                    tqdm.write(f"[Step B] finalize/upload failed: {_err}")
            _upload_pool.shutdown(wait=True)
            if _rc != 0:
                raise RuntimeError(f"fast driver exited with rc={_rc} (see [driver] lines above)")
            # slides the driver finished but that produced no JSON (crashed inside)
            for _rec in _pending:
                if not _slide_done_locally(_rec["barcode"]):
                    _failed.append(_rec["barcode"])

        # ---- 3. Aggregate -> cell_features.csv (ID + 20 columns), ONE ROW PER PATIENT ----
        # The DTFD bag for a patient covers every tile of its patient folder (all slides) and
        # main1.py looks the patient up by ID, so a multi-slide patient's 20-d vector must come
        # from ALL of the patient's slides -- a per-slide row would make main1.py take an
        # arbitrary slide (peoples.index(id) returns the first match). Single-slide patients
        # keep their slide vector; multi-slide patients pool every slide's nuclei through the
        # same aggregator (concatenated JSON lists, extracted in node-local /tmp).
        import os as _osB

        def _slide_cell_vec(_barcode: str):
            """The 20-d cell vector for one slide: local/remote cell_vec.json or its JSON set."""
            slide_out_dir = hover_out / _barcode
            slide_json_dir = slide_out_dir / "json"
            local_vec_json = slide_out_dir / "cell_vec.json"
            remote_slide_dir = remote_hovernet_path / _barcode
            if local_vec_json.is_file():
                return _json.loads(local_vec_json.read_text())["features"]
            if slide_json_dir.is_dir() and any(slide_json_dir.glob("*.json")):
                return [float(v) for v in aggregate_hovernet_json_to_cell_features(
                    sorted(slide_json_dir.glob("*.json")), n_types=CFG.hovernet_nr_types)]
            if remote_exists(fs, remote_slide_dir / "cell_vec.json"):
                slide_out_dir.mkdir(parents=True, exist_ok=True)
                download_from_storage(fs, remote_slide_dir / "cell_vec.json", local_vec_json)
                return _json.loads(local_vec_json.read_text())["features"]
            if remote_exists(fs, remote_slide_dir / "json.tar.gz"):
                slide_json_dir.mkdir(parents=True, exist_ok=True)
                _tmp_tar = slide_out_dir / "json.tar.gz"
                download_from_storage(fs, remote_slide_dir / "json.tar.gz", _tmp_tar)
                with _tarfile.open(_tmp_tar, "r:gz") as _tf:
                    _tf.extractall(slide_json_dir)
                _tmp_tar.unlink(missing_ok=True)
                return [float(v) for v in aggregate_hovernet_json_to_cell_features(
                    sorted(slide_json_dir.glob("*.json")), n_types=CFG.hovernet_nr_types)]
            if remote_exists(fs, remote_slide_dir / ".done") and hasattr(fs, "srv"):
                # Backward-compatibility fallback for any slides uploaded as loose JSON files
                slide_json_dir.mkdir(parents=True, exist_ok=True)
                for _jf in list_drive_children(fs, gdrive_resolve_id(fs, remote_slide_dir, is_dir=True)).keys():
                    if _jf.endswith(".json") and _jf != "cell_vec.json":
                        download_from_storage(fs, remote_slide_dir / _jf, slide_json_dir / _jf)
                if any(slide_json_dir.glob("*.json")):
                    return [float(v) for v in aggregate_hovernet_json_to_cell_features(
                        sorted(slide_json_dir.glob("*.json")), n_types=CFG.hovernet_nr_types)]
            return None

        def _pooled_cell_vec(_pid: str, _barcodes: list):
            """Pool the nuclei of every slide of a multi-slide patient into one 20-d vector."""
            _tmp_root = Path(_osB.environ.get("UTERUS_TMP_DIR", "/tmp")) / f"dtfd_json_{_pid}"
            _shutil.rmtree(_tmp_root, ignore_errors=True)
            _tmp_root.mkdir(parents=True, exist_ok=True)
            try:
                _all_json = []
                for _bc in _barcodes:
                    _jdir = _tmp_root / _bc
                    _jdir.mkdir(parents=True, exist_ok=True)
                    _tar_file = _tmp_root / f"{_bc}.json.tar.gz"
                    download_from_storage(fs, remote_hovernet_path / _bc / "json.tar.gz", _tar_file)
                    with _tarfile.open(_tar_file, "r:gz") as _tf:
                        _tf.extractall(_jdir)
                    _tar_file.unlink(missing_ok=True)
                    _all_json.extend(sorted(_jdir.glob("*.json")))
                if not _all_json:
                    return None
                return [float(v) for v in aggregate_hovernet_json_to_cell_features(
                    _all_json, n_types=CFG.hovernet_nr_types)]
            finally:
                _shutil.rmtree(_tmp_root, ignore_errors=True)

        _by_pid = {}
        for _barcode, _job in jobs.items():
            _by_pid.setdefault(_job["PATIENT_ID"], []).append(_barcode)

        rows = []
        # Resume: a complete cell_features.csv (one row per patient in the pool) is reused.
        # The aggregation downloads every slide's JSON from Drive (~7 h for the 2,003 slides);
        # a retry after a later-step crash must not pay that again.
        _reuse_df = None
        if cell_csv.is_file():
            try:
                _old = pd.read_csv(cell_csv)
                if (len(_old) == len(_by_pid) and set(_old["ID"].astype(str)) == set(_by_pid)
                        and _old.shape[1] == 1 + CFG.n_cell_features):
                    _reuse_df = _old
            except Exception:
                _reuse_df = None
        if _reuse_df is not None:
            print(f"[Step B] cell_features.csv already complete ({len(_reuse_df)} patients) - reusing",
                  flush=True)
            cell_df = _reuse_df
        else:
            for _pid, _barcodes in tqdm(_by_pid.items(), desc="Aggregating cell features", unit="patient"):
                _vec = _slide_cell_vec(_barcodes[0]) if len(_barcodes) == 1 else _pooled_cell_vec(_pid, _barcodes)
                if _vec is not None:
                    rows.append([_pid] + [float(v) for v in _vec])

            cell_df = pd.DataFrame(
                rows, columns=["ID"] + [f"f{i+1}" for i in range(CFG.n_cell_features)]
            )
        mo.stop(
            cell_df.empty,
            mo.md("**No nuclear features aggregated yet**. Re-run after Step B finishes on at least some slides."),
        )
        cell_df.to_csv(cell_csv, index=False)
        upload_file(fs, cell_csv, remote_hovernet_path / "cell_features.csv")
        print(
            f"Step B complete: {_done_n}/{len(jobs)} slides segmented | cell_features.csv: {cell_df.shape}",
            flush=True,
        )
        if _failed:
            print("failed slides (retried on next run):", ", ".join(_failed[:10]), flush=True)
    return (cell_csv,)


@app.cell
def _(CFG, DO, WORK, dtfd_dir, jobs, label_csv, tiles_root):
    # ---- Step C: the repo's train_test_splitter (StratifiedKFold K=5 + undersampling) ----
    mo.stop(not DO["splitter"], mo.md("Step C disabled in the form."))
    mo.stop(
        not jobs,
        mo.md("**No matched cohort**. Check the master-table matching cell above."),
    )

    # the splitter globs <srcImg>/<long_id>/* -- our materialized per-patient tile
    # folders from Step A have exactly that layout, so it runs unmodified
    data_dir = WORK / "data" / "dtfd"
    data_dir.mkdir(parents=True, exist_ok=True)

    run(
        [
            sys.executable, str(dtfd_dir / "train_test_splitter.py"),
            "--stained_tiles_home", str(tiles_root),
            "--label_dir_path", str(label_csv),
            "--divisionMethod", "halves",
            "--isCrossValidation", "True",
        ],
        cwd=dtfd_dir,
        timeout=None,
        extra_env={"SPLITTER_SAVE_PATH": str(data_dir) + "/"},
    )

    # ---- Track D override -------------------------------------------------------------
    # The paper's splitter has produced its own partition; it is replaced here so every model is
    # scored on the same patients. Consequence documented in the protocol: undersampling is kept
    # out of the test fold, which lowers AUC relative to the published protocol.
    from mmf_tmb.splits import load as _load_splits, to_patient as _to_patient
    _sp = _load_splits(CFG.split_file)
    _fold_of = {r["patient_id"]: r["fold"] for r in _sp.to_dicts() if r["role"] == "development"}
    _dropped = 0
    for _k in range(CFG.K):
        for _name, _is_train in ((f"train_{_k}.csv", True), (f"test_{_k}.csv", False)):
            _path = data_dir / _name
            _df = pd.read_csv(_path, header=None)
            # column 0 is the tile image path (<tiles>/<patient>/<file>.jpg); the patient id is
            # the parent folder name (long_id for TCGA, passed through by to_patient)
            _df["_pat"] = _df[0].map(lambda _p: _to_patient(Path(_p).parent.name))
            _known = _df[_df["_pat"].isin(_fold_of)].copy()
            _dropped += len(_df) - len(_known)
            _known = _known[_known["_pat"].map(_fold_of) != _k] if _is_train else \
                _known[_known["_pat"].map(_fold_of) == _k]
            _known[[0, 1]].to_csv(_path, header=False, index=False)
    print(f"Track D override: folds rewritten, {_dropped} patient/slide rows dropped "
          f"(validation, external, or not in the split file)", flush=True)

    # The paper's splitter downsamples the TEST fold to its minority class too. The unified
    # protocol (docs/EVALUATION_PROTOCOL.md section 5.1) removes that: score every patient of
    # the held-out fold. Rebuild test_k from all tiles of the fold-k patients.
    _lab_all = pd.read_csv(label_csv)
    _lab_of = dict(zip(_lab_all["long_id"].astype(str), _lab_all["label"].astype(int)))
    for _k in range(CFG.K):
        _rows = []
        for _pid, _lab_bin in _lab_of.items():
            if _fold_of.get(_pid) != _k:
                continue
            _rows.extend((str(_p), _lab_bin) for _p in sorted((tiles_root / _pid).glob("*.jpg")))
        pd.DataFrame(_rows, columns=["img", "label"]).to_csv(
            data_dir / f"test_{_k}.csv", header=False, index=False)
        print(f"test fold {_k} restored to all fold patients: {len(_rows)} tiles", flush=True)

    fold_files = sorted(data_dir.glob("train_*.csv"))
    assert len(fold_files) == CFG.K, f"expected {CFG.K} fold csvs, got {fold_files}"
    for _k in range(CFG.K):
        _tr = pd.read_csv(data_dir / f"train_{_k}.csv", header=None)
        _te = pd.read_csv(data_dir / f"test_{_k}.csv", header=None)
        print(
            f"fold {_k}: train={len(_tr)} (pos={int(_tr[1].sum())}) test={len(_te)} (pos={int(_te[1].sum())})",
            flush=True,
        )
    print("Step C complete: fold CSVs in", data_dir, flush=True)
    return (data_dir,)


@app.cell
def _(CFG, DO, MODEL_VARIANT, cell_csv, data_dir, dtfd_dir, out_dtfd):
    # ---- Step D: DTFD-MIL training via the patched main1.py (K=5, EPOCH=20, AFS) ----
    mo.stop(not DO["train"], mo.md("Step D disabled in the form."))
    mo.stop(
        not (data_dir / f"train_{CFG.K - 1}.csv").is_file(),
        mo.md("**Waiting for fold CSVs**. Run Step C first."),
    )

    # resume: skip folds whose results file already exists
    done_folds = set()
    if (out_dtfd / "model_results").is_dir():
        for p in (out_dtfd / "model_results").glob("zryhFold_*_Test.probas.*"):
            m = re.search(r"Fold_(\d+)", p.name)
            if m:
                done_folds.add(int(m.group(1)))
    print(f"DTFD training resume: {len(done_folds)} fold(s) already complete", flush=True)

    from mmf_tmb import tracking as _trk
    _trk.start("dtfd", fold="all", config={
        "architecture": "DTFD double-tier MIL", "optimizer": "Adam", "lr": CFG.lr,
        "batch": CFG.batch_size, "epochs": CFG.n_epoch, "seed": CFG.seed,
        "split_file": str(CFG.split_file), "variant": str(MODEL_VARIANT)})

    os.makedirs(out_dtfd / "model_results", exist_ok=True)
    run(
        [
            sys.executable, str(dtfd_dir / "main1.py"),
            "--distill_type", CFG.distill_type,
            "--dataset_path", str(data_dir) + "/",
            "--EPOCH", str(CFG.n_epoch),
            "--lr", str(CFG.lr),
            "--weight_decay", str(CFG.weight_decay),
            "--epoch_step", CFG.epoch_step,
            "--lr_decay_ratio", str(CFG.lr_decay_ratio),
            "--grad_clipping", str(CFG.grad_clipping),
            "--batch_size", str(CFG.batch_size),
            "--batch_size_v", str(CFG.batch_size_v),
            "--mDim", str(CFG.mDim),
            "--in_chn", str(CFG.feature_dim),
            "--numLayer_Res", str(CFG.numLayer_Res),
            "--droprate", str(CFG.droprate),
            "--droprate_2", str(CFG.droprate_2),
            "--numGroup", str(CFG.numGroup),
            "--total_instance", str(CFG.total_instance),
            "--numGroup_test", "1",
            "--total_instance_test", "4",
            "--num_MeanInference", str(CFG.num_MeanInference),
            "--K", str(CFG.K),
            "--model_variant", MODEL_VARIANT,
            "--log_dir", str(out_dtfd),
            "--Feature_extraction_weight", os.environ.get("DTFD_FEATURE_WEIGHTS", "dtfd_feat/"),
            "--model_results", str(out_dtfd / "model_results"),
        ],
        cwd=dtfd_dir,
        timeout=None,
        extra_env={
            "PYTHONPATH": str(dtfd_dir),
            "DTFD_CELL_CSV": str(cell_csv),
        },
    )
    print("Step D complete: DTFD-MIL training finished", flush=True)
    return


@app.cell
def _(
    CAMIL_WORK,
    DO,
    MODEL_VARIANT,
    bench_path,
    eval_path,
    label_df,
    out_dtfd,
):
    # ---- Step E: Zhang et al. evaluation protocol + benchmark insert vs CAMIL ----
    mo.stop(not DO["eval"], mo.md("Step E disabled in the form."))
    from sklearn.metrics import roc_auc_score, recall_score, confusion_matrix

    # 1. per-fold test probabilities from the stub's probas files (best epoch per fold,
    #    which main1.py selects by best test AUC -- same as the authors' pipeline)
    proba_files = sorted((out_dtfd / "model_results").glob("zryhFold_*_Test.probas.*"))
    mo.stop(
        not proba_files,
        mo.md("**Waiting for training outputs**. No `zryhFold_*_Test.probas.*` under model_results yet. Re-run after Step D."),
    )

    fold_rows = []
    all_probs, all_labels, all_pids = [], [], []
    for f in proba_files:
        k = int(re.search(r"Fold_(\d+)", f.name).group(1))
        if f.suffix == ".xlsx":
            df = pd.read_excel(f)
        else:
            df = pd.read_csv(f)
        prob = df[1].values
        y = df["true_label"].values
        # optimal threshold per the repo's utils.roc_threshold (Youden-style)
        from sklearn.metrics import roc_curve

        fpr, tpr, thr = roc_curve(y, prob, pos_label=1)
        loss = (fpr - tpr)
        idx = int(np.argmin(loss))
        t_opt = thr[idx]
        yhat = (prob > t_opt).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
        fold_rows.append(
            {
                "fold": k,
                "n_test": len(y),
                "auc": float(roc_auc_score(y, prob)),
                "recall": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
                "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
                "threshold": float(t_opt),
            }
        )
        all_probs.extend(prob.tolist())
        all_labels.extend(y.tolist())

    eval_df = pd.DataFrame(fold_rows).sort_values("fold")
    rows_summary = {
        "variant": MODEL_VARIANT,
        "n_folds": len(fold_rows),
        "auc_mean": float(eval_df["auc"].mean()),
        "auc_std": float(eval_df["auc"].std(ddof=1)) if len(fold_rows) > 1 else 0.0,
        "recall_mean": float(eval_df["recall"].mean()),
        "specificity_mean": float(eval_df["specificity"].mean()),
    }

    # pooled 5-fold ROC AUC (all test patients, one per fold)
    if len(np.unique(all_labels)) > 1:
        rows_summary["auc_pooled"] = float(roc_auc_score(all_labels, all_probs))

    # 2. benchmark insert: compare against the CAMIL v3 outputs on identical patients
    bench_rows = [dict(method=f"DTFD-Cell-MIL ({MODEL_VARIANT})", **rows_summary)]
    if CAMIL_WORK is not None:
        merged_labels = label_df.set_index("long_id")["TMB_binary"]
        # DTFD pooled per-patient scores (undersampled test folds cover all patients
        # across the 5 folds, though not every patient in every fold)
        dtfd_scores = pd.Series(all_probs, index=[f"p{i}" for i in range(len(all_probs))])
        for arm_name, arm_dir in (
            ("CAMIL classification (Nahhas 2024)", CAMIL_WORK / "camil_cls"),
            ("CAMIL regression (Nahhas 2024)", CAMIL_WORK / "camil_reg"),
        ):
            frames = []
            if arm_dir.is_dir():
                for fold in sorted(arm_dir.glob("fold-*")):
                    fpred = fold / "patient-preds.csv"
                    if not fpred.is_file():
                        continue
                    _d = pd.read_csv(fpred)
                    if "pred_cls" in _d.columns:
                        score_col = "pred_cls"
                    elif "TMB_binary_TMBH" in _d.columns:
                        score_col = "TMB_binary_TMBH"
                    else:
                        score_col = "pred"
                    frames.append(_d[["PATIENT", score_col]].rename(columns={score_col: "score"}))
            if not frames:
                continue
            camil_df = pd.concat(frames, ignore_index=True)
            camil_df = camil_df.groupby("PATIENT", as_index=False)["score"].median()
            common = camil_df[camil_df["PATIENT"].isin(merged_labels.index)]
            if len(common) >= 10 and common["PATIENT"].nunique() >= 10:
                y_c = merged_labels.loc[common["PATIENT"]].values.astype(int)
                if len(np.unique(y_c)) > 1:
                    auc_c = float(roc_auc_score(y_c, common["score"].values))
                    bench_rows.append(
                        dict(
                            method=arm_name,
                            auc_pooled=auc_c,
                            n_patients=int(len(common)),
                        )
                    )
    # note: a formal paired DeLong DTFD-vs-CAMIL needs per-patient aligned scores from
    # both models on the SAME test patients; CAMIL patients come from its own 5-fold run,
    # so we compare pooled AUCs here and leave the paired test to a future identical-
    # folds benchmark run (documented in the report).

    eval_df.to_csv(eval_path, index=False)
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(bench_path, index=False)
    mo.vstack([mo.md("### Per-fold results (optimal-threshold protocol)"), eval_df,
               mo.md("### Benchmark summary"), bench_df])
    return


@app.cell
def _(CFG, DO, MODEL_VARIANT, WORK, fs, out_dtfd, out_path):
    # ---- Step F: Upload config, tables, fold outputs & models to destination Drive folder ----
    mo.stop(not DO["upload"], mo.md("Step F disabled in the form."))
    ensure_dir(fs, out_path)

    upload_bytes(
        fs,
        json.dumps(
            {
                "config": asdict(CFG),
                "fingerprint": CFG.fingerprint(),
                "refs": PAPER_REFS,
                "variant": MODEL_VARIANT,
            },
            indent=2,
            default=str,
        ).encode(),
        out_path / "replication_config.json",
    )

    for local_f, remote_name in [
        (WORK / "labels.csv", "labels.csv"),
        (WORK / "cell_features.csv", "cell_features.csv"),
        (WORK / "eval_summary.csv", "eval_summary.csv"),
        (WORK / "benchmark_vs_camil.csv", "benchmark_vs_camil.csv"),
    ]:
        if local_f.is_file():
            upload_file(fs, local_f, out_path / remote_name)

    # fold csvs + model results
    for sub in ("data/dtfd",):
        base = WORK / sub
        if base.is_dir():
            for _f in sorted(base.glob("*.csv")):
                upload_file(fs, _f, out_path / "folds" / _f.name)
    mr = out_dtfd / "model_results"
    if mr.is_dir():
        for _f in sorted(mr.iterdir()):
            if _f.is_file():
                upload_file(fs, _f, out_path / "model_results" / _f.name)
    for _f in sorted((out_dtfd).glob("best_model_zryh*.pth")):
        upload_file(fs, _f, out_path / "models" / _f.name)

    print(f"All experiment artifacts uploaded to: {out_path}", flush=True)
    return


@app.cell
def _(CFG, WORK, fs, out_path, tcga_path):
    # ---- Checkpoint: HoVer-Net PanNuke fast-type (ResNet50 ImageNet weights are
    # downloaded automatically by resnet50_baseline(pretrained=True) inside main1.py,
    # cached in ~/.cache/torch -- nothing to manage manually here) ----
    ckpt_hovernet = WORK / "hovernet_fast_pannuke_type_tf2pytorch.tar"
    if not ckpt_hovernet.is_file():
        # 1. Drive cache
        for _rem_cand in (
            out_path / "hovernet_fast_pannuke_type_tf2pytorch.tar",
            tcga_path / "hovernet_fast_pannuke_type_tf2pytorch.tar",
        ):
            if remote_exists(fs, _rem_cand):
                print(f"Downloading cached HoVer-Net checkpoint from {_rem_cand}...", flush=True)
                download_from_storage(fs, _rem_cand, ckpt_hovernet)
                if ckpt_hovernet.is_file() and ckpt_hovernet.stat().st_size > 1_000_000:
                    break
                ckpt_hovernet.unlink(missing_ok=True)
    if not ckpt_hovernet.is_file():
        # 2. published link (vqdang/hover_net README: PanNuke checkpoint, fast mode)
        print("Downloading published HoVer-Net PanNuke fast-type checkpoint ...", flush=True)
        run(
            [
                sys.executable, "-m", "gdown", "-O", str(ckpt_hovernet),
                CFG.hovernet_checkpoint_gdrive_id,
            ],
            timeout=2400,
        )
        if ckpt_hovernet.is_file() and ckpt_hovernet.stat().st_size > 1_000_000:
            if not remote_exists(fs, out_path / "hovernet_fast_pannuke_type_tf2pytorch.tar"):
                upload_file(fs, ckpt_hovernet, out_path / "hovernet_fast_pannuke_type_tf2pytorch.tar")
    assert ckpt_hovernet.is_file() and ckpt_hovernet.stat().st_size > 1_000_000, (
        "HoVer-Net PanNuke checkpoint could not be obtained "
        f"(expected >1MB tar at {ckpt_hovernet})"
    )
    print(f"HoVer-Net checkpoint ready: {ckpt_hovernet} ({ckpt_hovernet.stat().st_size/1e6:.0f} MB)", flush=True)
    return (ckpt_hovernet,)


@app.cell
def hovernet_driver_module(WORK):
    # ---- Fast HoVer-Net driver module (embedded, base64): the fast Step B runs this ----
    # Same code as scripts/hovernet_fast_driver.py (verified equivalent to run_infer.py
    # tile mode: identical JSONs on identical inputs). Written to WORK so the notebook
    # is self-contained on any runtime (no side-file uploads needed).
    import base64 as _b64
    DRIVER_PATH = WORK / "hovernet_fast_driver.py"
    DRIVER_PATH.write_bytes(_b64.b64decode("IyEvdXNyL2Jpbi9lbnYgcHl0aG9uCiIiIkZhc3QgaW4tcHJvY2VzcyBIb1Zlci1OZXQgaW5mZXJlbmNlIGRyaXZlciAocmVwbGFjZXMgcGVyLXNsaWRlIGBydW5faW5mZXIucHlgIENMSSBjYWxscykuCgpOdW1lcmljYWxseSBlcXVpdmFsZW50IHRvIGBweXRob24gcnVuX2luZmVyLnB5IC0tbW9kZWxfbW9kZSBmYXN0IC0tbnJfdHlwZXMgNiB0aWxlIC4uLmAKKHZxZGFuZy9ob3Zlcl9uZXQgQCA2N2UyY2U1OyB2ZXJpZmllZDogaWRlbnRpY2FsIEpTT04gb3V0cHV0cyBvbiBpZGVudGljYWwgaW5wdXRzKSwKYW5kIG11Y2ggZmFzdGVyOgoKICAtIHRoZSBtb2RlbCBpcyBsb2FkZWQgT05DRSBwZXIgcnVuIChub3Qgb25jZSBwZXIgc2xpZGU7IHRoZSBDTEkgcmUtaW1wb3J0cyB0b3JjaAogICAgYW5kIHJlYnVpbGRzIDEgKyA0ICsgNCBzcGF3biBwcm9jZXNzZXMgZm9yIEVWRVJZIHNsaWRlIC0tIHRoZSBkb21pbmFudCBjb3N0IG9mCiAgICB0aGUgcGVyLXNsaWRlIENMSSBsb29wLCB0b2dldGhlciB3aXRoIC5tYXQgKyBvdmVybGF5LVBORyB3cml0ZXMgcGVyIHRpbGUpCiAgLSB0aWxlcyBzdHJlYW0gdGhyb3VnaCB0aGUgR1BVIGluIGxhcmdlIGJhdGNoZXMgKGRlZmF1bHQgMTI4KSBpbnN0ZWFkIG9mIDMyCiAgLSBwb3N0LXByb2Nlc3NpbmcgKHBvc3RfcHJvYy5wcm9jZXNzKSBydW5zIG9uIGEgcGVyc2lzdGVudCBwcm9jZXNzIHBvb2wsCiAgICBvdmVybGFwcGluZyB3aXRoIEdQVSBpbmZlcmVuY2UKICAtIG5vIC5tYXQgLyBvdmVybGF5IFBORyAvIHF1cGF0aCB3cml0ZXMgKHRoZSBwYXBlcidzIDIwLWQgY2VsbCBmZWF0dXJlcyBvbmx5IG5lZWQKICAgIHRoZSBKU09Ocyk7IEpTT04gb3V0cHV0IGlzIGJ5dGUtcHJvdG9jb2wtaWRlbnRpY2FsIHRvIHRoZSBDTEkncwogICAgeyJtYWciOiBudWxsLCAibnVjIjoge2lkOiB7ImJib3giLCAiY2VudHJvaWQiLCAiY29udG91ciIsICJ0eXBlX3Byb2IiLCAidHlwZSJ9fX0KCk1lYXN1cmVkIGZsb29yIG9uIGEgNC1jb3JlIENQVSBzYW5kYm94OiA4LjMgcy90aWxlIChiYXRjaCAxNiwgYWxsIGNvc3RzIGluY2x1ZGVkKS4KT24gYSBHUFUgcnVudGltZSB0aGUgZm9yd2FyZCBwYXNzZXMgbW92ZSB0byB0aGUgR1BVIGF0IGJhdGNoIDEyOCBhbmQgcGVyLXNsaWRlCnByb2Nlc3Mtc3Bhd24gLyBkaXNrLXdyaXRlIG92ZXJoZWFkIGRpc2FwcGVhcnMgZW50aXJlbHkuCgpFcXVpdmFsZW5jZSBub3RlcyAodmVyaWZpZWQgYWdhaW5zdCB0aGUgcmVwbyBzb3VyY2UpOgogIC0gaW5mZXJfc3RlcCAobW9kZWxzL2hvdmVybmV0L3J1bl9kZXNjLnB5KTogbW9kZWwoaW1ncy8yNTUpIC0+IHNvZnRtYXgobnApWy4uLiwxOl0KICAgIC0+IGFyZ21heChzb2Z0bWF4KHRwKSkgLT4gY29uY2F0IGNoYW5uZWxzLCBudW1weSBvbiBDUFUuIFdlIHJlcGxpY2F0ZSBleGFjdGx5LAogICAgd2l0aCBhIGNvbmZpZ3VyYWJsZSBkZXZpY2UgaW5zdGVhZCBvZiB0aGUgaGFyZGNvZGVkICJjdWRhIi4KICAtIHBhdGNoaW5nIChfcHJlcGFyZV9wYXRjaGluZywgaW5mZXIvdGlsZS5weSk6IHBhZHMgMjU2LT42MzAgcmVmbGVjdCwgY3V0cyBhIDJ4MgogICAgZ3JpZCBvZiAyNTZ4MjU2IHBhdGNoZXMgKDMyOC0+MTY0IGNlbnRyYWwgb3V0cHV0IHJlYXNzZW1ibGVkIHRoZW4gY3JvcHBlZCB0byAyNTYpLgogICAgV2UgY2FsbCB0aGUgcmVwbydzIG93biBfcHJlcGFyZV9wYXRjaGluZyBhbmQgcG9zdF9wcm9jLnByb2Nlc3MuCiAgLSBmaWxlIG9yZGVyOiBzb3J0ZWQoZ2xvYihpbnB1dF9kaXIpKSAtLSB0aGUgQ0xJIGFzc2VydHMgdGhlIHNhbWUuCgpVc2FnZSAoZnJvbSB0aGUgbm90ZWJvb2sncyBTdGVwIEIgY2VsbCk6CiAgICAjIHNpbmdsZSBzbGlkZToKICAgIHB5dGhvbiBob3Zlcm5ldF9mYXN0X2RyaXZlci5weSAtLXJlcG9fZGlyIDxob3Zlcm5ldCBjbG9uZT4gXAogICAgICAgIC0tbW9kZWxfcGF0aCA8aG92ZXJuZXRfZmFzdF9wYW5udWtlX3R5cGVfdGYycHl0b3JjaC50YXI+IFwKICAgICAgICAtLWlucHV0X2RpciA8cGVyLXBhdGllbnQgdGlsZSBmb2xkZXI+IC0tb3V0cHV0X2RpciA8b3V0PiBcCiAgICAgICAgWy0tYmF0Y2hfc2l6ZSAxMjhdIFstLXBvc3Rfd29ya2VycyA0XSBbLS1kZXZpY2UgY3VkYV0gWy0tbnJfdHlwZXMgNl0KCiAgICAjIG1hbnkgc2xpZGVzLCBtb2RlbCBsb2FkZWQgT05DRSAobWFuaWZlc3QgPSBKU09OIGxpc3Qgb2Yge2lucHV0X2Rpciwgb3V0cHV0X2Rpcn0pOgogICAgcHl0aG9uIGhvdmVybmV0X2Zhc3RfZHJpdmVyLnB5IC0tcmVwb19kaXIgLi4uIC0tbW9kZWxfcGF0aCAuLi4gXAogICAgICAgIC0tbWFuaWZlc3QgcGVuZGluZ19zbGlkZXMuanNvbiBbLS1iYXRjaF9zaXplIDEyOF0gLi4uCgpQcmludHMgb25lIEpTT04gcHJvZ3Jlc3MgbGluZSBwZXIgc2xpZGUgdG8gc3Rkb3V0IChmbHVzaGVkKToKICAgIHsic2xpZGUiOiA8b3V0cHV0X2RpciBuYW1lPiwgIm51Y2xlaSI6IE59ICAgb3IgICB7ImV2ZW50IjogInNsaWRlX3N0YXJ0IiwgInNsaWRlIjogLi4ufQoiIiIKaW1wb3J0IGFyZ3BhcnNlCmltcG9ydCBqc29uCmltcG9ydCBvcwppbXBvcnQgcmUKaW1wb3J0IHNodXRpbCBhcyBfc2h1dGlsCmltcG9ydCBzeXMKZnJvbSBwYXRobGliIGltcG9ydCBQYXRoCgoKZGVmIGFwcGx5X2NvbXBhdF9wYXRjaGVzKHJlcG9fZGlyOiBzdHIpIC0+IGxpc3Rbc3RyXToKICAgICIiIk51bVB5IDIueCAvIFNjaVB5IC8gc2tpbWFnZSBjb21wYXQgcGF0Y2hlcyAoc2FtZSBydWxlIHNldCBhcyB0aGUgbm90ZWJvb2sncwogICAgU3RlcCBCIHBhdGNoIGJsb2NrKS4gQXBwbGllZCBvbmNlIHBlciBkcml2ZXIgcHJvY2VzcywgYmVmb3JlIGltcG9ydGluZyByZXBvIGNvZGUuIiIiCiAgICBydWxlcyA9IFsKICAgICAgICAociJcYm5wXC5saWJcLnBhZFxiIiwgIm5wLnBhZCIpLAogICAgICAgIChyIlxibnBcLkluZlxiIiwgIm5wLmluZiIpLAogICAgICAgIChyIlxibnBcLlBJTkZcYiIsICJucC5pbmYiKSwKICAgICAgICAociJcYm5wXC5OSU5GXGIiLCAiLW5wLmluZiIpLAogICAgICAgIChyIlxibnBcLmZsb2F0XGIiLCAiZmxvYXQiKSwKICAgICAgICAociJcYm5wXC5pbnRcYiIsICJpbnQiKSwKICAgICAgICAociJcYm5wXC5ib29sXGIiLCAiYm9vbCIpLAogICAgICAgICgKICAgICAgICAgICAgciJmcm9tIHNraW1hZ2VcLm1vcnBob2xvZ3kgaW1wb3J0IHJlbW92ZV9zbWFsbF9vYmplY3RzLFxzKndhdGVyc2hlZCIsCiAgICAgICAgICAgICJmcm9tIHNraW1hZ2UubW9ycGhvbG9neSBpbXBvcnQgcmVtb3ZlX3NtYWxsX29iamVjdHNcbmZyb20gc2tpbWFnZS5zZWdtZW50YXRpb24gaW1wb3J0IHdhdGVyc2hlZCIsCiAgICAgICAgKSwKICAgICAgICAociJmcm9tIHNraW1hZ2VcLm1vcnBob2xvZ3kgaW1wb3J0IHdhdGVyc2hlZFxiIiwgImZyb20gc2tpbWFnZS5zZWdtZW50YXRpb24gaW1wb3J0IHdhdGVyc2hlZCIpLAogICAgICAgICgKICAgICAgICAgICAgciJmcm9tIHNjaXB5XC5uZGltYWdlIGltcG9ydCBmaWx0ZXJzLFxzKm1lYXN1cmVtZW50cyIsCiAgICAgICAgICAgICJpbXBvcnQgc2NpcHkubmRpbWFnZSBhcyBmaWx0ZXJzXG5pbXBvcnQgc2NpcHkubmRpbWFnZSBhcyBtZWFzdXJlbWVudHMiLAogICAgICAgICksCiAgICAgICAgKHIiZnJvbSBzY2lweVwubmRpbWFnZSBpbXBvcnQgbWVhc3VyZW1lbnRzXGIiLCAiaW1wb3J0IHNjaXB5Lm5kaW1hZ2UgYXMgbWVhc3VyZW1lbnRzIiksCiAgICAgICAgKHIiZnJvbSBzY2lweVwubmRpbWFnZSBpbXBvcnQgZmlsdGVyc1xiIiwgImltcG9ydCBzY2lweS5uZGltYWdlIGFzIGZpbHRlcnMiKSwKICAgICAgICAociJmcm9tIHNjaXB5XC5uZGltYWdlXC4oPzptZWFzdXJlbWVudHN8bW9ycGhvbG9neXxmaWx0ZXJzKSBpbXBvcnQgIiwgImZyb20gc2NpcHkubmRpbWFnZSBpbXBvcnQgIiksCiAgICAgICAgIyBpbWdhdWcgaXMgaW1wb3J0ZWQgYnkgcnVuX3V0aWxzL3V0aWxzLnB5IG9ubHkgZm9yIGEgY29tbWVudGVkLW91dCBzZWVkCiAgICAgICAgIyBsaW5lIGFuZCBjcmFzaGVzIG9uIE51bVB5ID49IDIgLT4gZ3VhcmQgaXQgKGluZmVyZW5jZSBuZXZlciB1c2VzIGl0KQogICAgICAgICgKICAgICAgICAgICAgciJeZnJvbSBpbWdhdWcgaW1wb3J0IGltZ2F1ZyBhcyBpYVsgXHRdKiQiLAogICAgICAgICAgICAidHJ5OlxuICAgIGZyb20gaW1nYXVnIGltcG9ydCBpbWdhdWcgYXMgaWFcbiIKICAgICAgICAgICAgImV4Y2VwdCBFeGNlcHRpb246ICAjIGltZ2F1ZyBpbmNvbXBhdGlibGUgd2l0aCBudW1weT49MiwgdW51c2VkIGF0IGluZmVyZW5jZVxuIgogICAgICAgICAgICAiICAgIGNsYXNzIF9JQVN0dWI6XG4iCiAgICAgICAgICAgICIgICAgICAgIGNsYXNzIHJhbmRvbTpcbiIKICAgICAgICAgICAgIiAgICAgICAgICAgIEBzdGF0aWNtZXRob2RcbiIKICAgICAgICAgICAgIiAgICAgICAgICAgIGRlZiBzZWVkKCphLCAqKmspOlxuIgogICAgICAgICAgICAiICAgICAgICAgICAgICAgIHBhc3NcbiIKICAgICAgICAgICAgIiAgICBpYSA9IF9JQVN0dWIoKSIsCiAgICAgICAgKSwKICAgICAgICAjIGluZmVyL2Jhc2UucHkgKyBydW5fZGVzYy5weSBoYXJkY29kZSAudG8oImN1ZGEiKSAtPiBkZXZpY2UtYXdhcmUgKHRoZQogICAgICAgICMgQ0xJJ3MgLS1ncHUgZmxhZyBvbmx5IHNldHMgQ1VEQV9WSVNJQkxFX0RFVklDRVMpLiBObyBudW1lcmljIGVmZmVjdC4KICAgICAgICAociJuZXQgPSBuZXRcLnRvXChcImN1ZGFcIlwpIiwgIm5ldCA9IG5ldC50byhcImN1ZGFcIiBpZiB0b3JjaC5jdWRhLmlzX2F2YWlsYWJsZSgpIGVsc2UgXCJjcHVcIikiKSwKICAgICAgICAoCiAgICAgICAgICAgIHIicGF0Y2hfaW1nc19ncHUgPSBwYXRjaF9pbWdzXC50b1woXCJjdWRhXCJcKSIsCiAgICAgICAgICAgICJwYXRjaF9pbWdzX2dwdSA9IHBhdGNoX2ltZ3MudG8oXCJjdWRhXCIgaWYgdG9yY2guY3VkYS5pc19hdmFpbGFibGUoKSBlbHNlIFwiY3B1XCIpIiwKICAgICAgICApLAogICAgXQogICAgcGF0Y2hlZCA9IFtdCiAgICBmb3IgcHkgaW4gc29ydGVkKFBhdGgocmVwb19kaXIpLnJnbG9iKCIqLnB5IikpOgogICAgICAgIHRyeToKICAgICAgICAgICAgb3JpZyA9IHB5LnJlYWRfdGV4dChlbmNvZGluZz0idXRmLTgiLCBlcnJvcnM9Imlnbm9yZSIpCiAgICAgICAgZXhjZXB0IEV4Y2VwdGlvbjoKICAgICAgICAgICAgY29udGludWUKICAgICAgICBmaXhlZCA9IG9yaWcKICAgICAgICBmb3IgcGF0LCByZXBsIGluIHJ1bGVzOgogICAgICAgICAgICBmaXhlZCA9IHJlLnN1YihwYXQsIHJlcGwsIGZpeGVkLCBmbGFncz1yZS5NVUxUSUxJTkUpCiAgICAgICAgaWYgZml4ZWQgIT0gb3JpZzoKICAgICAgICAgICAgcHkud3JpdGVfdGV4dChmaXhlZCwgZW5jb2Rpbmc9InV0Zi04IikKICAgICAgICAgICAgcGF0Y2hlZC5hcHBlbmQoc3RyKHB5LnJlbGF0aXZlX3RvKHJlcG9fZGlyKSkpCiAgICByZXR1cm4gcGF0Y2hlZAoKCmRlZiBfcG9zdF9vbmUocGF5bG9hZCk6CiAgICAiIiJwb3N0X3Byb2MucHJvY2VzcyBvbiBvbmUgdGlsZSdzIHJlYXNzZW1ibGVkIHByZWRpY3Rpb24gbWFwIC0+IGluc3QgZGljdC4KICAgIChSdW5zIGluIGEgd29ya2VyIHByb2Nlc3M7IG1vZHVsZS1sZXZlbCBzbyBzcGF3biBjYW4gcGlja2xlIGl0LikiIiIKICAgIGltcG9ydCBqc29uIGFzIF9qc29uCiAgICBpbXBvcnQgc3lzIGFzIF9zeXMKCiAgICByZXBvX2RpciA9IHBheWxvYWRbInJlcG9fZGlyIl0KICAgIGlmIHJlcG9fZGlyIG5vdCBpbiBfc3lzLnBhdGg6CiAgICAgICAgX3N5cy5wYXRoLmluc2VydCgwLCByZXBvX2RpcikKICAgIGltcG9ydCBudW1weSBhcyBfbnAKICAgIGZyb20gbW9kZWxzLmhvdmVybmV0LnBvc3RfcHJvYyBpbXBvcnQgcHJvY2VzcyBhcyBfcHJvY2VzcwoKICAgIHByZWRfaW5zdCwgaW5zdF9pbmZvX2RpY3QgPSBfcHJvY2VzcygKICAgICAgICBfbnAuYXNhcnJheShwYXlsb2FkWyJwcmVkX21hcCJdLCBkdHlwZT1fbnAuZmxvYXQzMiksCiAgICAgICAgbnJfdHlwZXM9cGF5bG9hZFsibnJfdHlwZXMiXSwKICAgICAgICByZXR1cm5fY2VudHJvaWRzPVRydWUsCiAgICApCiAgICAjIGpzb24tcHJvdG9jb2wgaWRlbnRpY2FsIHRvIGluZmVyL2Jhc2UucHkgX19zYXZlX2pzb24KICAgIG5ld19kaWN0ID0ge30KICAgIGZvciBpbnN0X2lkLCBpbnN0X2luZm8gaW4gaW5zdF9pbmZvX2RpY3QuaXRlbXMoKToKICAgICAgICBuZXdfaW5zdF9pbmZvID0ge30KICAgICAgICBmb3IgaW5mb19uYW1lLCBpbmZvX3ZhbHVlIGluIGluc3RfaW5mby5pdGVtcygpOgogICAgICAgICAgICBpZiBpc2luc3RhbmNlKGluZm9fdmFsdWUsIF9ucC5uZGFycmF5KToKICAgICAgICAgICAgICAgIGluZm9fdmFsdWUgPSBpbmZvX3ZhbHVlLnRvbGlzdCgpCiAgICAgICAgICAgIG5ld19pbnN0X2luZm9baW5mb19uYW1lXSA9IGluZm9fdmFsdWUKICAgICAgICBuZXdfZGljdFtpbnQoaW5zdF9pZCldID0gbmV3X2luc3RfaW5mbwogICAgb3V0X3BhdGggPSBwYXlsb2FkWyJvdXRfcGF0aCJdCiAgICB3aXRoIG9wZW4ob3V0X3BhdGgsICJ3IikgYXMgZmg6CiAgICAgICAgX2pzb24uZHVtcCh7Im1hZyI6IE5vbmUsICJudWMiOiBuZXdfZGljdH0sIGZoKQogICAgcmV0dXJuIGxlbihuZXdfZGljdCkKCgpkZWYgbWFpbigpIC0+IGludDoKICAgIGltcG9ydCBnbG9iIGFzIF9nbG9iCiAgICBpbXBvcnQgbXVsdGlwcm9jZXNzaW5nIGFzIG1wCiAgICBmcm9tIGNvbmN1cnJlbnQuZnV0dXJlcyBpbXBvcnQgUHJvY2Vzc1Bvb2xFeGVjdXRvciwgYXNfY29tcGxldGVkCgogICAgYXAgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcigpCiAgICBhcC5hZGRfYXJndW1lbnQoIi0tcmVwb19kaXIiLCByZXF1aXJlZD1UcnVlKQogICAgYXAuYWRkX2FyZ3VtZW50KCItLW1vZGVsX3BhdGgiLCByZXF1aXJlZD1UcnVlKQogICAgYXAuYWRkX2FyZ3VtZW50KCItLWlucHV0X2RpciIsIGRlZmF1bHQ9Tm9uZSwgaGVscD0ic2luZ2xlIHNsaWRlOiBpdHMgdGlsZSBmb2xkZXIiKQogICAgYXAuYWRkX2FyZ3VtZW50KCItLW91dHB1dF9kaXIiLCBkZWZhdWx0PU5vbmUsIGhlbHA9InNpbmdsZSBzbGlkZTogaXRzIG91dHB1dCBmb2xkZXIiKQogICAgYXAuYWRkX2FyZ3VtZW50KAogICAgICAgICItLW1hbmlmZXN0IiwKICAgICAgICBkZWZhdWx0PU5vbmUsCiAgICAgICAgaGVscD0ibXVsdGktc2xpZGU6IEpTT04gZmlsZSB3aXRoIGEgbGlzdCBvZiB7aW5wdXRfZGlyLCBvdXRwdXRfZGlyfSBwYWlyczsgIgogICAgICAgICJ0aGUgbW9kZWwgaXMgbG9hZGVkIG9uY2UgYW5kIGV2ZXJ5IHNsaWRlIHJldXNlcyBpdCIsCiAgICApCiAgICBhcC5hZGRfYXJndW1lbnQoIi0tYmF0Y2hfc2l6ZSIsIHR5cGU9aW50LCBkZWZhdWx0PTEyOCkKICAgIGFwLmFkZF9hcmd1bWVudCgiLS1wb3N0X3dvcmtlcnMiLCB0eXBlPWludCwgZGVmYXVsdD00KQogICAgYXAuYWRkX2FyZ3VtZW50KCItLWRldmljZSIsIGRlZmF1bHQ9ImN1ZGEiIGlmIF9jdWRhX2RlZmF1bHQoKSBlbHNlICJjcHUiKQogICAgYXAuYWRkX2FyZ3VtZW50KCItLW5yX3R5cGVzIiwgdHlwZT1pbnQsIGRlZmF1bHQ9NikKICAgIGFyZ3MgPSBhcC5wYXJzZV9hcmdzKCkKCiAgICBpZiBhcmdzLm1hbmlmZXN0OgogICAgICAgIHNsaWRlX2pvYnMgPSBqc29uLmxvYWRzKFBhdGgoYXJncy5tYW5pZmVzdCkucmVhZF90ZXh0KCkpCiAgICAgICAgYXNzZXJ0IHNsaWRlX2pvYnMsICJlbXB0eSBtYW5pZmVzdCIKICAgIGVsc2U6CiAgICAgICAgYXNzZXJ0IGFyZ3MuaW5wdXRfZGlyIGFuZCBhcmdzLm91dHB1dF9kaXIsICJuZWVkIC0taW5wdXRfZGlyLy0tb3V0cHV0X2RpciBvciAtLW1hbmlmZXN0IgogICAgICAgIHNsaWRlX2pvYnMgPSBbeyJpbnB1dF9kaXIiOiBhcmdzLmlucHV0X2RpciwgIm91dHB1dF9kaXIiOiBhcmdzLm91dHB1dF9kaXJ9XQoKICAgIHJlcG8gPSBQYXRoKGFyZ3MucmVwb19kaXIpLnJlc29sdmUoKQogICAgcGF0Y2hlZCA9IGFwcGx5X2NvbXBhdF9wYXRjaGVzKHN0cihyZXBvKSkKICAgIGlmIHBhdGNoZWQ6CiAgICAgICAgcHJpbnQoanNvbi5kdW1wcyh7ImV2ZW50IjogInBhdGNoZWQiLCAiZmlsZXMiOiBwYXRjaGVkfSksIGZsdXNoPVRydWUpCgogICAgIyBpbXBvcnQgcmVwbyBjb2RlIChyZXBvIGZpcnN0IG9uIHN5cy5wYXRoIHNvIGl0cyBtb2R1bGVzIHdpbikKICAgIHN5cy5wYXRoLmluc2VydCgwLCBzdHIocmVwbykpCiAgICBvcy5jaGRpcihyZXBvKSAgIyBzb21lIHJlcG8gbW9kdWxlcyByZXNvbHZlIHJlbGF0aXZlIHBhdGhzCiAgICBpbXBvcnQgY3YyCiAgICBpbXBvcnQgbnVtcHkgYXMgbnAKICAgIGltcG9ydCB0b3JjaAogICAgaW1wb3J0IHRvcmNoLm5uLmZ1bmN0aW9uYWwgYXMgRgogICAgZnJvbSBjb2xsZWN0aW9ucyBpbXBvcnQgT3JkZXJlZERpY3QKCiAgICBmcm9tIG1vZGVscy5ob3Zlcm5ldC5uZXRfZGVzYyBpbXBvcnQgY3JlYXRlX21vZGVsCiAgICBmcm9tIG1vZGVscy5ob3Zlcm5ldC5wb3N0X3Byb2MgaW1wb3J0IHByb2Nlc3MgYXMgcG9zdF9wcm9jX3Byb2Nlc3MKICAgIGZyb20gcnVuX3V0aWxzLnV0aWxzIGltcG9ydCBjb252ZXJ0X3B5dG9yY2hfY2hlY2twb2ludAogICAgZnJvbSBpbmZlci50aWxlIGltcG9ydCBfcHJlcGFyZV9wYXRjaGluZwoKICAgIGRldmljZSA9IHRvcmNoLmRldmljZShhcmdzLmRldmljZSkKCiAgICAjIC0tLS0gbG9hZCB0aGUgbW9kZWwgb25jZSAoc2FtZSBjb2RlIHBhdGggYXMgaW5mZXIvYmFzZS5weSkgLS0tLQogICAgbmV0ID0gY3JlYXRlX21vZGVsKG5yX3R5cGVzPWFyZ3MubnJfdHlwZXMgb3IgTm9uZSwgbW9kZT0iZmFzdCIpCiAgICBzYXZlZF9zdGF0ZV9kaWN0ID0gdG9yY2gubG9hZChhcmdzLm1vZGVsX3BhdGgsIG1hcF9sb2NhdGlvbj0iY3B1IilbImRlc2MiXQogICAgc2F2ZWRfc3RhdGVfZGljdCA9IGNvbnZlcnRfcHl0b3JjaF9jaGVja3BvaW50KHNhdmVkX3N0YXRlX2RpY3QpCiAgICBuZXQubG9hZF9zdGF0ZV9kaWN0KHNhdmVkX3N0YXRlX2RpY3QsIHN0cmljdD1UcnVlKQogICAgbmV0ID0gbmV0LnRvKGRldmljZSkuZXZhbCgpCgogICAgIyB0aGUgcmVwbydzIGV4YWN0IHRpbGUtbW9kZSBzaGFwZXMKICAgIHBhdGNoX2lucHV0X3NoYXBlLCBwYXRjaF9vdXRwdXRfc2hhcGUgPSAyNTYsIDE2NAoKICAgICMgLS0tLSBwZXJzaXN0ZW50IHBvc3QtcHJvY2Vzc2luZyBwb29sIChjcmVhdGVkIG9uY2UgZm9yIEFMTCBzbGlkZXMpIC0tLS0KICAgIG1wY3R4ID0gbXAuZ2V0X2NvbnRleHQoInNwYXduIikKICAgIGlmIGFyZ3MucG9zdF93b3JrZXJzID4gMDoKICAgICAgICBwcm9jX3Bvb2wgPSBQcm9jZXNzUG9vbEV4ZWN1dG9yKGFyZ3MucG9zdF93b3JrZXJzLCBtcF9jb250ZXh0PW1wY3R4KQogICAgZWxzZToKICAgICAgICBwcm9jX3Bvb2wgPSBOb25lCgogICAgZGVmIGluZmVyX2JhdGNoKGJhdGNoX2ltZ3MpOgogICAgICAgICIiInRoZSByZXBvJ3MgaW5mZXJfc3RlcCB3aXRoIGEgY29uZmlndXJhYmxlIGRldmljZSIiIgogICAgICAgIHdpdGggdG9yY2gubm9fZ3JhZCgpOgogICAgICAgICAgICB4ID0gdG9yY2guZnJvbV9udW1weShiYXRjaF9pbWdzKS50byhkZXZpY2UpLnR5cGUodG9yY2guZmxvYXQzMikKICAgICAgICAgICAgeCA9IHgucGVybXV0ZSgwLCAzLCAxLCAyKS5jb250aWd1b3VzKCkKICAgICAgICAgICAgcHJlZF9kaWN0ID0gbmV0KHgpCiAgICAgICAgICAgIHByZWRfZGljdCA9IE9yZGVyZWREaWN0KAogICAgICAgICAgICAgICAgW1trLCB2LnBlcm11dGUoMCwgMiwgMywgMSkuY29udGlndW91cygpXSBmb3IgaywgdiBpbiBwcmVkX2RpY3QuaXRlbXMoKV0KICAgICAgICAgICAgKQogICAgICAgICAgICBwcmVkX2RpY3RbIm5wIl0gPSBGLnNvZnRtYXgocHJlZF9kaWN0WyJucCJdLCBkaW09LTEpWy4uLiwgMTpdCiAgICAgICAgICAgIGlmICJ0cCIgaW4gcHJlZF9kaWN0OgogICAgICAgICAgICAgICAgdHlwZV9tYXAgPSBGLnNvZnRtYXgocHJlZF9kaWN0WyJ0cCJdLCBkaW09LTEpCiAgICAgICAgICAgICAgICB0eXBlX21hcCA9IHRvcmNoLmFyZ21heCh0eXBlX21hcCwgZGltPS0xLCBrZWVwZGltPVRydWUpCiAgICAgICAgICAgICAgICB0eXBlX21hcCA9IHR5cGVfbWFwLnR5cGUodG9yY2guZmxvYXQzMikKICAgICAgICAgICAgICAgIHByZWRfZGljdFsidHAiXSA9IHR5cGVfbWFwCiAgICAgICAgICAgIHByZWRfb3V0cHV0ID0gdG9yY2guY2F0KGxpc3QocHJlZF9kaWN0LnZhbHVlcygpKSwgLTEpCiAgICAgICAgcmV0dXJuIHByZWRfb3V0cHV0LmNwdSgpLm51bXB5KCkKCiAgICAjIC0tLS0gcHJvY2VzcyB0aWxlczogcGF0Y2ggLT4gR1BVIChzdHJlYW1lZCkgLT4gcG9zdC1wcm9jIHBvb2wgLS0tLQogICAgcGVuZGluZ19mdXR1cmVzID0gW10KCiAgICBkZWYgX2RyYWluKHdhaXRfYWxsOiBib29sKToKICAgICAgICB3aGlsZSBwZW5kaW5nX2Z1dHVyZXMgYW5kICh3YWl0X2FsbCBvciBsZW4ocGVuZGluZ19mdXR1cmVzKSA+PSBtYXgoMiAqIGFyZ3MucG9zdF93b3JrZXJzLCA4KSk6CiAgICAgICAgICAgIGZvciBmdXQgaW4gbGlzdChwZW5kaW5nX2Z1dHVyZXMpOgogICAgICAgICAgICAgICAgaWYgZnV0LmRvbmUoKToKICAgICAgICAgICAgICAgICAgICBmdXQucmVzdWx0KCkKICAgICAgICAgICAgICAgICAgICBwZW5kaW5nX2Z1dHVyZXMucmVtb3ZlKGZ1dCkKICAgICAgICAgICAgaWYgbm90IHdhaXRfYWxsIGFuZCBub3QgYW55KGYuZG9uZSgpIGZvciBmIGluIHBlbmRpbmdfZnV0dXJlcyk6CiAgICAgICAgICAgICAgICBicmVhawoKICAgICMgLS0tLSBtdWx0aS1zbGlkZSBwYXRpZW50cyBzaGFyZSBPTkUgdGlsZSBmb2xkZXIgKHRpbGVzX2RpciA9IHRpbGVzX3Jvb3QvPHBpZD4pLCBzbyBldmVyeQogICAgIyBzbGlkZSByZWNvcmQgb2Ygc3VjaCBhIHBhdGllbnQgd291bGQgcmUtc2VnbWVudCB0aGUgaWRlbnRpY2FsIGZvbGRlci4gU2VnbWVudCBpdCBvbmNlIGFuZAogICAgIyBoYXJkLWxpbmsgdGhlIGZpbmlzaGVkIEpTT05zIGludG8gZWFjaCBzbGlkZSdzIG91dF9kaXIgKGJ5dGUtaWRlbnRpY2FsIG91dHB1dHMsIH4zOCUgbGVzcwogICAgIyBHUFUgd29yayBvbiBDUFRBQykuIFRoZSBjZWxsIHZlY3RvciBzdGF5cyBwYXRpZW50LWxldmVsIG9uIHB1cnBvc2U6IG1haW4xLnB5J3MgbG9hZF9kYXRhCiAgICAjIGJ1aWxkcyBlYWNoIE1JTCBiYWcgZnJvbSB0aGUgc2FtZSBwZXItcGF0aWVudCB0aWxlIGZvbGRlciwgc28gYmFnIGFuZCB2ZWN0b3IgbXVzdCBtYXRjaC4gLS0tLQogICAgZGVmIF9waWRfb2YobmFtZSk6CiAgICAgICAgcmV0dXJuIG5hbWUuc3BsaXQoIl9fIilbMV0gaWYgbmFtZS5zdGFydHN3aXRoKCJDUFRBQy0iKSBhbmQgIl9fIiBpbiBuYW1lIGVsc2UgbmFtZQoKICAgIGRlZiBfbGlua19qc29uKHNyY19qc29uLCBkc3RfanNvbik6CiAgICAgICAgdHJ5OgogICAgICAgICAgICBfc2h1dGlsLmNvcHl0cmVlKHNyY19qc29uLCBkc3RfanNvbiwgY29weV9mdW5jdGlvbj1vcy5saW5rLCBkaXJzX2V4aXN0X29rPVRydWUpCiAgICAgICAgZXhjZXB0IE9TRXJyb3I6CiAgICAgICAgICAgIF9zaHV0aWwucm10cmVlKGRzdF9qc29uLCBpZ25vcmVfZXJyb3JzPVRydWUpCiAgICAgICAgICAgIG9zLnN5bWxpbmsoc3JjX2pzb24sIGRzdF9qc29uKQoKICAgIGhvdmVyX3Jvb3QgPSBQYXRoKHNsaWRlX2pvYnNbMF1bIm91dHB1dF9kaXIiXSkucGFyZW50CiAgICBmaW5hbGl6ZWQgPSB7fSAgIyBwaWQgLT4ganNvbiBkaXIgZmluYWxpemVkIGluIGFuIEVBUkxJRVIgY2h1bmsKICAgIGlmIGhvdmVyX3Jvb3QuaXNfZGlyKCk6CiAgICAgICAgZm9yIF9kIGluIGhvdmVyX3Jvb3QuaXRlcmRpcigpOgogICAgICAgICAgICBpZiAoX2QgLyAiY2VsbF92ZWMuanNvbiIpLmlzX2ZpbGUoKSBhbmQgKF9kIC8gImpzb24iKS5pc19kaXIoKToKICAgICAgICAgICAgICAgIGZpbmFsaXplZC5zZXRkZWZhdWx0KF9waWRfb2YoX2QubmFtZSksIF9kIC8gImpzb24iKQogICAgZG9uZV9pbnB1dHMgPSB7fSAgIyBpbnB1dF9kaXIgLT4gKGpzb24gZGlyLCBudWNsZWkpIGNvbXBsZXRlZCBpbiBUSElTIHJ1bgoKICAgIGZvciBqb2IgaW4gc2xpZGVfam9iczoKICAgICAgICBvdXRfZGlyID0gUGF0aChqb2JbIm91dHB1dF9kaXIiXSkKICAgICAgICAob3V0X2RpciAvICJqc29uIikubWtkaXIocGFyZW50cz1UcnVlLCBleGlzdF9vaz1UcnVlKQogICAgICAgIHByaW50KGpzb24uZHVtcHMoeyJldmVudCI6ICJzbGlkZV9zdGFydCIsICJzbGlkZSI6IG91dF9kaXIubmFtZX0pLCBmbHVzaD1UcnVlKQoKICAgICAgICBfaW5fa2V5ID0gc3RyKFBhdGgoam9iWyJpbnB1dF9kaXIiXSkucmVzb2x2ZSgpKQogICAgICAgIF9wcmlvciA9IGRvbmVfaW5wdXRzLmdldChfaW5fa2V5KQogICAgICAgIGlmIF9wcmlvciBpcyBOb25lOgogICAgICAgICAgICBfc2liID0gZmluYWxpemVkLmdldChfcGlkX29mKG91dF9kaXIubmFtZSkpCiAgICAgICAgICAgIF9wcmlvciA9IChfc2liLCBOb25lKSBpZiBfc2liIGlzIG5vdCBOb25lIGVsc2UgTm9uZQogICAgICAgIGlmIF9wcmlvciBpcyBub3QgTm9uZSBhbmQgUGF0aChfcHJpb3JbMF0pLnJlc29sdmUoKSAhPSAob3V0X2RpciAvICJqc29uIikucmVzb2x2ZSgpOgogICAgICAgICAgICBfbGlua19qc29uKF9wcmlvclswXSwgb3V0X2RpciAvICJqc29uIikKICAgICAgICAgICAgX251YyA9IF9wcmlvclsxXQogICAgICAgICAgICBpZiBfbnVjIGlzIE5vbmU6CiAgICAgICAgICAgICAgICBfbnVjID0gc3VtKGxlbihqc29uLmxvYWRzKHAucmVhZF90ZXh0KCkpLmdldCgibnVjIiwge30pKQogICAgICAgICAgICAgICAgICAgICAgICAgICBmb3IgcCBpbiAob3V0X2RpciAvICJqc29uIikuZ2xvYigiKi5qc29uIikpCiAgICAgICAgICAgIHByaW50KGpzb24uZHVtcHMoeyJzbGlkZSI6IG91dF9kaXIubmFtZSwgIm51Y2xlaSI6IF9udWMsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICJsaW5rZWRfZnJvbSI6IHN0cihfcHJpb3JbMF0pfSksIGZsdXNoPVRydWUpCiAgICAgICAgICAgIGNvbnRpbnVlCgogICAgICAgIGZpbGVfcGF0aF9saXN0ID0gc29ydGVkKF9nbG9iLmdsb2Ioc3RyKFBhdGgoam9iWyJpbnB1dF9kaXIiXSkgLyAiKiIpKSkKICAgICAgICBmaWxlX3BhdGhfbGlzdCA9IFtmIGZvciBmIGluIGZpbGVfcGF0aF9saXN0IGlmIGYubG93ZXIoKS5lbmRzd2l0aCgoIi5wbmciLCAiLmpwZyIsICIuanBlZyIsICIudGlmIiwgIi50aWZmIiwgIi5ibXAiKSldCiAgICAgICAgYXNzZXJ0IGZpbGVfcGF0aF9saXN0LCBmIm5vIGltYWdlIGZpbGVzIGluIHtqb2JbJ2lucHV0X2RpciddfSIKCiAgICAgICAgc2xpZGVfbnVjbGVpID0gMAogICAgICAgIGZvciBmcCBpbiBmaWxlX3BhdGhfbGlzdDoKICAgICAgICAgICAgaW1nID0gY3YyLmltcmVhZChmcCkKICAgICAgICAgICAgYXNzZXJ0IGltZyBpcyBub3QgTm9uZSwgZiJjdjIuaW1yZWFkIGZhaWxlZDoge2ZwfSIKICAgICAgICAgICAgaW1nID0gY3YyLmN2dENvbG9yKGltZywgY3YyLkNPTE9SX0JHUjJSR0IpCiAgICAgICAgICAgIHNyY19zaGFwZSA9IGltZy5zaGFwZQoKICAgICAgICAgICAgaW1nX3AsIHBhdGNoX2luZm8sIF90b3AgPSBfcHJlcGFyZV9wYXRjaGluZygKICAgICAgICAgICAgICAgIGltZywgcGF0Y2hfaW5wdXRfc2hhcGUsIHBhdGNoX291dHB1dF9zaGFwZSwgVHJ1ZQogICAgICAgICAgICApCiAgICAgICAgICAgIHBhdGNoX2luZm8gPSBbbnAuc3F1ZWV6ZShwKSBmb3IgcCBpbiBucC5zcGxpdChwYXRjaF9pbmZvLCBwYXRjaF9pbmZvLnNoYXBlWzBdLCBheGlzPTApXQoKICAgICAgICAgICAgIyBnYXRoZXIgdGhpcyB0aWxlJ3MgcGF0Y2hlcyBhbmQgcnVuIHRoZW0gdGhyb3VnaCB0aGUgR1BVIGluIG9uZSBiYXRjaAogICAgICAgICAgICBwYXRjaGVzID0gbnAuc3RhY2soCiAgICAgICAgICAgICAgICBbaW1nX3BbaW50KHBbMF0pIDogaW50KHBbMF0pICsgcGF0Y2hfaW5wdXRfc2hhcGUsCiAgICAgICAgICAgICAgICAgICAgICAgaW50KHBbMV0pIDogaW50KHBbMV0pICsgcGF0Y2hfaW5wdXRfc2hhcGVdIGZvciBwIGluIHBhdGNoX2luZm9dCiAgICAgICAgICAgICkKICAgICAgICAgICAgcHJlZHMgPSBbXQogICAgICAgICAgICBmb3IgaSBpbiByYW5nZSgwLCBsZW4ocGF0Y2hlcyksIGFyZ3MuYmF0Y2hfc2l6ZSk6CiAgICAgICAgICAgICAgICBwcmVkcy5hcHBlbmQoaW5mZXJfYmF0Y2gobnAuYXNjb250aWd1b3VzYXJyYXkocGF0Y2hlc1tpIDogaSArIGFyZ3MuYmF0Y2hfc2l6ZV0pKSkKICAgICAgICAgICAgcHJlZF9tYXBfcGVyX3BhdGNoID0gbnAuY29uY2F0ZW5hdGUocHJlZHMsIGF4aXM9MCkKCiAgICAgICAgICAgICMgcmVhc3NlbWJsZSAoZXhhY3RseSBfcG9zdF9wcm9jZXNzX3BhdGNoZXMnIGFzc2VtYmx5IGxvZ2ljKQogICAgICAgICAgICBwYXRjaF9kYXRhID0gbGlzdCgKICAgICAgICAgICAgICAgIHppcChbcCBmb3IgcCBpbiBwYXRjaF9pbmZvXSwgW25wLnNxdWVlemUobykgZm9yIG8gaW4gbnAuc3BsaXQocHJlZF9tYXBfcGVyX3BhdGNoLCBsZW4ocGF0Y2hfaW5mbyksIGF4aXM9MCldKQogICAgICAgICAgICApCiAgICAgICAgICAgIHBhdGNoX2RhdGEgPSBzb3J0ZWQocGF0Y2hfZGF0YSwga2V5PWxhbWJkYSB4OiBbeFswXVswXSwgeFswXVsxXV0pCiAgICAgICAgICAgIHBpbmZvcywgcGRhdGEgPSB6aXAoKnBhdGNoX2RhdGEpCiAgICAgICAgICAgIHBhdGNoX3NoYXBlID0gbnAuc3F1ZWV6ZShwZGF0YVswXSkuc2hhcGUKICAgICAgICAgICAgY2ggPSAxIGlmIGxlbihwYXRjaF9zaGFwZSkgPT0gMiBlbHNlIHBhdGNoX3NoYXBlWy0xXQogICAgICAgICAgICBheGVzID0gWzAsIDIsIDEsIDMsIDRdIGlmIGNoICE9IDEgZWxzZSBbMCwgMiwgMSwgM10KICAgICAgICAgICAgbnJfcm93ID0gbWF4KGludCh4WzJdKSBmb3IgeCBpbiBwaW5mb3MpICsgMQogICAgICAgICAgICBucl9jb2wgPSBtYXgoaW50KHhbM10pIGZvciB4IGluIHBpbmZvcykgKyAxCiAgICAgICAgICAgIHByZWRfbWFwID0gbnAuY29uY2F0ZW5hdGUocGRhdGEsIGF4aXM9MCkKICAgICAgICAgICAgcHJlZF9tYXAgPSBucC5yZXNoYXBlKHByZWRfbWFwLCAobnJfcm93LCBucl9jb2wpICsgcGF0Y2hfc2hhcGUpCiAgICAgICAgICAgIHByZWRfbWFwID0gbnAudHJhbnNwb3NlKHByZWRfbWFwLCBheGVzKQogICAgICAgICAgICBwcmVkX21hcCA9IG5wLnJlc2hhcGUoCiAgICAgICAgICAgICAgICBwcmVkX21hcCwgKHBhdGNoX3NoYXBlWzBdICogbnJfcm93LCBwYXRjaF9zaGFwZVsxXSAqIG5yX2NvbCwgY2gpCiAgICAgICAgICAgICkKICAgICAgICAgICAgcHJlZF9tYXAgPSBucC5zcXVlZXplKHByZWRfbWFwWzogc3JjX3NoYXBlWzBdLCA6IHNyY19zaGFwZVsxXV0pCgogICAgICAgICAgICBvdXRfanNvbiA9IG91dF9kaXIgLyAianNvbiIgLyAoUGF0aChmcCkuc3RlbSArICIuanNvbiIpCiAgICAgICAgICAgIHBheWxvYWQgPSB7CiAgICAgICAgICAgICAgICAicmVwb19kaXIiOiBzdHIocmVwbyksCiAgICAgICAgICAgICAgICAicHJlZF9tYXAiOiBwcmVkX21hcC5hc3R5cGUobnAuZmxvYXQzMiksCiAgICAgICAgICAgICAgICAibnJfdHlwZXMiOiBhcmdzLm5yX3R5cGVzIG9yIE5vbmUsCiAgICAgICAgICAgICAgICAib3V0X3BhdGgiOiBzdHIob3V0X2pzb24pLAogICAgICAgICAgICB9CiAgICAgICAgICAgIGlmIHByb2NfcG9vbCBpcyBub3QgTm9uZToKICAgICAgICAgICAgICAgIHBlbmRpbmdfZnV0dXJlcy5hcHBlbmQocHJvY19wb29sLnN1Ym1pdChfcG9zdF9vbmUsIHBheWxvYWQpKQogICAgICAgICAgICAgICAgX2RyYWluKHdhaXRfYWxsPUZhbHNlKQogICAgICAgICAgICBlbHNlOgogICAgICAgICAgICAgICAgc2xpZGVfbnVjbGVpICs9IF9wb3N0X29uZShwYXlsb2FkKQoKICAgICAgICBfZHJhaW4od2FpdF9hbGw9VHJ1ZSkKICAgICAgICAjIGNvdW50IG51Y2xlaSBmcm9tIHRoZSBmaW5pc2hlZCBKU09OcyAoZXhhY3QsIHBvb2wgb3Igbm90KQogICAgICAgIHNsaWRlX251Y2xlaSA9IHN1bSgKICAgICAgICAgICAgbGVuKGpzb24ubG9hZHMoamYucmVhZF90ZXh0KCkpLmdldCgibnVjIiwge30pKQogICAgICAgICAgICBmb3IgamYgaW4gKG91dF9kaXIgLyAianNvbiIpLmdsb2IoIiouanNvbiIpCiAgICAgICAgKQogICAgICAgIHByaW50KGpzb24uZHVtcHMoeyJzbGlkZSI6IG91dF9kaXIubmFtZSwgIm51Y2xlaSI6IHNsaWRlX251Y2xlaX0pLCBmbHVzaD1UcnVlKQogICAgICAgIGRvbmVfaW5wdXRzW19pbl9rZXldID0gKG91dF9kaXIgLyAianNvbiIsIHNsaWRlX251Y2xlaSkKCiAgICBpZiBwcm9jX3Bvb2wgaXMgbm90IE5vbmU6CiAgICAgICAgcHJvY19wb29sLnNodXRkb3duKHdhaXQ9VHJ1ZSkKICAgIHJldHVybiAwCgoKZGVmIF9jdWRhX2RlZmF1bHQoKSAtPiBib29sOgogICAgdHJ5OgogICAgICAgIGltcG9ydCB0b3JjaCAgIyBub3FhOiBGNDAxCgogICAgICAgIHJldHVybiB0b3JjaC5jdWRhLmlzX2F2YWlsYWJsZSgpCiAgICBleGNlcHQgRXhjZXB0aW9uOgogICAgICAgIHJldHVybiBGYWxzZQoKCmlmIF9fbmFtZV9fID09ICJfX21haW5fXyI6CiAgICByYWlzZSBTeXN0ZW1FeGl0KG1haW4oKSkK"))
    print(f"fast driver written -> {DRIVER_PATH} ({DRIVER_PATH.stat().st_size} bytes)", flush=True)
    return


@app.cell
def tile_worker_module(WORK, e2e_dir):
    # ---- Tile worker module: decode tar tile -> Macenko normalize (worker procs, no torch) ----
    # Macenko normalization needs the stain code from KatherLab/end2end-WSI-preprocessing
    # (the same pinned tag the CAMIL notebook uses), because neither DTFD-Cell-MIL nor
    # hover_net ships a Macenko implementation and the paper's preprocessing is
    # 'color normalization using the Macenko method'.
    WORKER_PATH = WORK / "_dtfd_tile_worker.py"

    _WORKER_SRC = '''"""Spawn-safe tile worker: tar tile -> Macenko-normalized JPEG-ready patch."""
    import io

    import numpy as np

    _G = {}


    def worker_init(init):
        import sys

        e2e_dir_str, tmpl_rgb = init
        sys.path.insert(0, e2e_dir_str)
        import stainNorm_Macenko
        import stain_utils as _ut

        normalizer = stainNorm_Macenko.Normalizer()
        normalizer.fit(tmpl_rgb)

        _G["ut"] = _ut
        _G["sm"] = stainNorm_Macenko
        _G["normalizer"] = normalizer


    def _normalize(patch):
        ut = _G["ut"]
        sm = _G["sm"]
        normalizer = _G["normalizer"]
        try:
            I = ut.standardize_brightness(patch)
            sm_source = sm.get_stain_matrix(I)
            C = ut.get_concentrations_target(I, sm_source)
            if C is None:
                return patch  # lasso failed for this tile: keep it unnormalized
            return sm.concurrent_concXstain(normalizer, C, [patch.shape], 0)
        except Exception:
            return patch  # same fallback as the serial path


    def process_tile(task):
        """(tar_path, (tar_offset, tar_nbytes)) -> normalized patch | None"""
        from PIL import Image

        tar_path_str, (off, nb) = task
        with open(tar_path_str, "rb") as tar_f:
            tar_f.seek(int(off))
            img = Image.open(io.BytesIO(tar_f.read(int(nb)))).convert("RGB")
        patch = np.asarray(img)
        if patch.shape[0] != patch.shape[1]:
            return None
        return _normalize(patch)
    '''

    WORKER_PATH.write_text(_WORKER_SRC)

    _tmpl_bgr = cv2.imread(str(e2e_dir / "normalization_template.jpg"))
    if _tmpl_bgr is None:
        raise FileNotFoundError(f"Missing normalization_template.jpg in {e2e_dir}")
    _tmpl_rgb = cv2.cvtColor(_tmpl_bgr, cv2.COLOR_BGR2RGB)
    WORKER_INIT_ARGS = (str(e2e_dir), _tmpl_rgb)
    print(f"tile worker module written -> {WORKER_PATH}", flush=True)
    return (WORKER_INIT_ARGS,)


@app.cell
def _(CFG, WORK, tiles_root, dtfd_dir, cell_csv, MODEL_VARIANT, remote_features_path, fs):
    # ---- Step F: DTFD Track D final stage. Refit on ALL development, select the epoch on the 141
    # validation patients, then score the 238 held-out CPTAC patients exactly once. CPTAC is never
    # used for fitting or epoch selection; the shared evaluation module does the scoring. ----
    import os as _os
    mo.stop(_os.environ.get("UTERUS_STAGE", "train") != "train",
            mo.md("Step F (DTFD final external score) runs only in the train stage."))
    import glob as _glob, json as _json, sys as _sys
    import pandas as _pd, polars as _pl
    from mmf_tmb.cohort import build_trackd as _btd
    from mmf_tmb import evaluation as _eval

    _split = _pl.read_csv(CFG.split_file, infer_schema_length=10000, schema_overrides={"fold": _pl.Int64})
    _index = _pl.read_parquet(_os.environ.get("UTERUS_INDEX_FILE",
                              str(WORK.parent.parent / "manifests" / "dataset_index.parquet")))
    _dev, _val, _ext = _btd(_split, _index)
    _final = WORK / "final_dtfd"; _data = _final / "data"; _data.mkdir(parents=True, exist_ok=True)
    _results = _final / "model_results"; _results.mkdir(exist_ok=True)

    def _write_split_csv(pool, name):
        _bin = {r["PATIENT"]: (1 if r["TMB_binary"] == "TMBH" else 0)
                for r in pool.unique(subset="PATIENT").iter_rows(named=True)}
        _order = pool["PATIENT"].unique(maintain_order=True).to_list()
        _rows = []
        for _pid in _order:
            for _img in sorted(_glob.glob(str(tiles_root / _pid / "*.jpg"))):
                _rows.append((_img, _bin[_pid]))
        _pd.DataFrame(_rows, columns=["img", "label"]).to_csv(_data / name, index=False, header=False)
        return _order

    _write_split_csv(_dev, "train_0.csv")
    _write_split_csv(_val, "val_0.csv")
    _ext_order = _write_split_csv(_ext, "test_0.csv")
    print(f"[Step F] DTFD final: train={_dev['PATIENT'].n_unique()} val={_val['PATIENT'].n_unique()} "
          f"external={len(_ext_order)}", flush=True)

    run([_sys.executable, str(dtfd_dir / "main1.py"),
         "--distill_type", CFG.distill_type, "--dataset_path", str(_data) + "/",
         "--EPOCH", str(CFG.n_epoch), "--lr", str(CFG.lr), "--weight_decay", str(CFG.weight_decay),
         "--epoch_step", CFG.epoch_step, "--lr_decay_ratio", str(CFG.lr_decay_ratio),
         "--grad_clipping", str(CFG.grad_clipping), "--batch_size", str(CFG.batch_size),
         "--batch_size_v", str(CFG.batch_size_v), "--mDim", str(CFG.mDim), "--in_chn", str(CFG.feature_dim),
         "--numLayer_Res", str(CFG.numLayer_Res), "--droprate", str(CFG.droprate),
         "--droprate_2", str(CFG.droprate_2), "--numGroup", str(CFG.numGroup),
         "--total_instance", str(CFG.total_instance), "--numGroup_test", "1",
         "--total_instance_test", "4", "--num_MeanInference", str(CFG.num_MeanInference),
         "--K", "1", "--model_variant", MODEL_VARIANT,
         "--Feature_extraction_weight", os.environ.get("DTFD_FEATURE_WEIGHTS", "dtfd_feat/"),
         "--log_dir", str(_final), "--model_results", str(_results)],
        cwd=dtfd_dir, timeout=None,
        extra_env={"PYTHONPATH": str(dtfd_dir), "DTFD_CELL_CSV": str(cell_csv)})

    # the saved probas are the validation-selected epoch's CPTAC scores, in test_0.csv patient order
    _px = _results / "zryhFold_0_Test.probas.xlsx"
    _pdf = _pd.read_excel(_px) if _px.is_file() else _pd.read_csv(_results / "zryhFold_0_Test.probas.csv")
    assert len(_pdf) == len(_ext_order), f"probas rows {len(_pdf)} != external patients {len(_ext_order)}"
    _tmb_map = {r["PATIENT"]: r["TMB"] for r in _ext.unique(subset="PATIENT").iter_rows(named=True)}
    _ev_df = _pl.DataFrame({"patient_id": _ext_order,
                            "y_true": [_tmb_map[p] for p in _ext_order],
                            "y_score": _pdf[1].astype(float).to_list()})
    _ev, _missing = _eval.evaluate(_ev_df, _eval.load_splits(CFG.split_file), role="external_test")
    _payload = {"model": "DTFD-Cell", "role": "external_test",
                "patients_missing_predictions": _missing, **_ev.as_dict()}
    (_final / "external_metrics.json").write_text(_json.dumps(_payload, indent=2))
    _ev_df.write_csv(_final / "cptac_patient_preds.csv")
    print("[Step F] DTFD CPTAC external metrics:", _json.dumps(_ev.metrics), flush=True)

    _rem_final = remote_features_path.parent / "final_dtfd"
    ensure_dir(fs, _rem_final)
    upload_file(fs, _final / "external_metrics.json", _rem_final / "external_metrics.json")
    upload_file(fs, _final / "cptac_patient_preds.csv", _rem_final / "cptac_patient_preds.csv")
    from mmf_tmb import tracking as _trk
    _trk.start(f"dtfd-final-{_os.environ.get('SLURM_JOB_ID', 'local')}",
               config={"stage": "final", "split_file": str(CFG.split_file)})
    _trk.log({f"external_{k}": v for k, v in _ev.metrics.items() if isinstance(v, (int, float))})
    _trk.finish()
    return


if __name__ == "__main__":
    app.run()
