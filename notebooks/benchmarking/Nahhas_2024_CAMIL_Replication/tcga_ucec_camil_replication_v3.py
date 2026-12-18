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
#     "resnet==0.1",
#     "spams-bin==2.6.14",
#     "fastai==2.8.12",
#     "fire>=0.7.0",
#     "google-auth-oauthlib==1.5.0",
#     "pydata-google-auth==1.9.1",
#     "mmf-tmb @ git+https://github.com/DEVOLOPER-1/mmf-tmb@f44b90c741df7d769886a7bc446785e48d5e5112",
# ]
# ///
#
# CAMIL replication notebook for TCGA-UCEC: Nahhas et al. 2024 protocol on our pre-tiled Drive shards.
# Paper: "Regression-based Deep-Learning predicts molecular biomarkers from pathology
# slides", Nat Commun 15 (2024), doi:10.1038/s41467-024-45589-1.
# Replication stack (exact tags cited by the paper):
#   KatherLab/end2end-WSI-preprocessing @ v1.0.0-preprocessing
#   KatherLab/marugoto                  @ v1.0.0-regression (+ v1.0.0-classification arm)
#   KatherLab/highres-WSI-heatmaps      @ v1.0.0-heatmaps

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

    # Ensure PyTorch 2.6+ allows marugoto to load numpy-indexed folds.pt and checkpoints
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
    class CamilConfig:
        """Nahhas et al. 2024 experiment settings, verified from the pinned repos."""

        # ---- end2end-WSI-preprocessing @ v1.0.0-preprocessing (wsi-norm.py) ----
        tile_px: int = 224  # wsi-norm.py: tessellation target (224x224 px)
        target_mpp: float = 256 / 224  # wsi-norm.py:64, ~1.14 um/px (256 um edge)
        fov_mode: str = "stitch_2x2_to_256um"  # 'stitch_2x2_to_256um' (512px@0.5mpp -> 224px@1.14mpp) or 'resize_single_tile'
        canny_reject: bool = True  # concurrent_canny_rejection: drop patches with <= 2 edges
        macenko_norm: bool = True  # stainNorm_Macenko vs in-repo normalization_template.jpg
        feature_extractor: str = "retccl"  # RetCCL ResNet50, 2048-d features per patch
        retccl_sha256: str = "931956f31d3f1a3f6047f3172b9e59ee3460d29f7c0c2bb219cbc8e9207795ff"

        # ---- marugoto @ v1.0.0-regression (mil/_mil.py, mil/model.py, mil/helpers.py) ----
        n_epoch: int = 25  # fit_one_cycle(n_epoch=25, lr_max=1e-4)
        lr: float = 1e-4  # Learner(lr=.0001)
        weight_decay: float = 0.01  # wd=0.01
        bag_size: int | None = None  # whole-slide bags (classification tag used 512)
        batch_size_patients: int = 1  # DataLoader(batch_size=1) in the regression tag
        loss: str = "WeightedMSELoss"  # mil/loss.py: balanced-MSE LDS reweighting (gaussian ks=5, sigma=2)
        target_scaling: str = "minmax"  # helpers.py: MinMaxScaler on target, inverse-transform on outputs
        output_head: str = "sigmoid"  # model.py forward returns torch.sigmoid(scores)
        encoder_head: str = "Linear(2048->256)+ReLU, Attention(256), head Linear(256->1); dropout removed"
        n_splits: int = 5
        fold_seed: int = 1337  # helpers.py crossval_ random_state=1337 (model init only, not the split)
        # Track D partition, shared by every model in this project. See docs/EVALUATION_PROTOCOL.md.
        split_file: str = os.environ.get(
            "UTERUS_SPLIT_FILE", "splits/track_d.csv")

        # ---- evaluation protocol (paper Methods) ----
        binarize_rule: str = "clinical cutoff TMB >= 10 mut/Mb; median split where no cutoff exists"
        ensemble_rule: str = "median of the 5 fold predictions per patient"
        alpha_bonferroni: float = 0.0167  # paired two-tailed DeLong, Bonferroni-corrected

        # ---- our adaptation (documented, not from the paper) ----
        target_label: str = "TMB"
        binary_label: str = "TMB_binary"  # >= 10 mut/Mb -> TMBH else TMBL

        def fingerprint(self) -> str:
            return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]

    PAPER_REFS = {
        "paper": "Nahhas et al. 2024, Nat Commun 15, doi:10.1038/s41467-024-45589-1",
        "preprocessing": "KatherLab/end2end-WSI-preprocessing @ v1.0.0-preprocessing",
        "classification": "KatherLab/marugoto @ v1.0.0-classification",
        "regression": "KatherLab/marugoto @ v1.0.0-regression",
        "heatmaps": "KatherLab/highres-WSI-heatmaps @ v1.0.0-heatmaps",
        "paper_ucec_hrd_aucroc": "TCGA-UCEC 0.82 [0.78-0.86]; CPTAC-UCEC 0.96 [0.93-0.98]",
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
    """Thread-safe Drive v3 client.

    googleapiclient services wrap a single httplib2.Http, which is NOT thread-safe. Step A shares
    `fs` between the main thread and the 3 prefetch/upload IO threads, which produced
    "'NoneType' object has no attribute 'read'/'close'" and "SSL record layer failure".
    Each thread therefore gets its own service (own httplib2 connection) built from the SAME
    credentials. Pure transport fix: no effect on data, tiles, features or any experiment setting.
    """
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
    """If the user provides a Google Drive folder URL, extract the folder ID dynamically."""
    m = re.search(r"/folders/([a-zA-Z0-9_-]+)", url_or_path.strip())
    return m.group(1) if m else None


@app.function
def register_drive_folder_shortcut(fs, alias_norm: str, folder_id: str):
    """Map a logical path prefix directly to a specific Google Drive folder ID."""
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

        if i > 0 and parts[i - 1] in ("slides", "features") and not is_last:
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
        if norm.endswith(("/slides", "/features")):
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
    """Return the set of PATIENT_IDs that already have tiles.tar and tile_index.parquet on storage."""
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
    """Run a subprocess with TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1; raise with output tail on failure."""
    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    if extra_env:
        env.update(extra_env)
    if os.environ.get("TRACKIO_PROJECT"):
        # stream, so marugoto's per-epoch prints become a live curve in the tracker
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
def delong_pvalue(y_true, scores_a, scores_b):
    """Paired DeLong test for two correlated AUCs on the same samples."""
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
def load_kather_e2e_components(e2e_dir: Path, ckpt_path: Path):
    """Import stainNorm_Macenko and the RetCCL ResNet directly from the cloned
    `KatherLab/end2end-WSI-preprocessing @ v1.0.0-preprocessing` repo."""
    import torch
    import torch.nn as nn

    if str(e2e_dir) not in sys.path:
        sys.path.insert(0, str(e2e_dir))

    import spams  # explicit: stain_utils.py needs SPAMS for the lasso concentration solve
    import stainNorm_Macenko

    # In this tag `ResNet.py` is NOT at the repo root: wsi-norm.py:108 imports the
    # vendored copy as `from marugoto.marugoto.extract.xiyue_wang.RetCLL import ResNet`.
    # Load that exact file by path instead, so the import cannot be captured by the
    # `marugoto` package of the reg/cls checkouts that share this kernel's sys.path.
    import importlib.util

    resnet_path = (
        e2e_dir / "marugoto" / "marugoto" / "extract" / "xiyue_wang" / "RetCLL" / "ResNet.py"
    )
    if not resnet_path.is_file():
        raise FileNotFoundError(f"RetCCL ResNet.py not found in the e2e repo: {resnet_path}")
    spec = importlib.util.spec_from_file_location("kather_e2e_retcll_resnet", resnet_path)
    kather_resnet = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = kather_resnet
    spec.loader.exec_module(kather_resnet)

    # 1. Fit KatherLab's exact Macenko normalizer on their normalization_template.jpg
    tmpl_bgr = cv2.imread(str(e2e_dir / "normalization_template.jpg"))
    if tmpl_bgr is None:
        raise FileNotFoundError(f"Missing normalization_template.jpg in {e2e_dir}")
    tmpl_rgb = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2RGB)
    normalizer = stainNorm_Macenko.Normalizer()
    normalizer.fit(tmpl_rgb)

    # 2. Build KatherLab's exact RetCCL ResNet50 feature extractor (wsi-norm.py:107-141)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = kather_resnet.resnet50(
        num_classes=128, mlp=False, two_branch=False, normlinear=True
    )
    pretext_model = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.fc = nn.Identity()
    model.load_state_dict(pretext_model, strict=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False

    # 3. Per-patch Macenko normalization using the repo's own math. This fork's
    #    Normalizer.transform() only handles whole-slide mosaics, so expose the exact
    #    per-patch path (standardize_brightness -> get_stain_matrix -> spams
    #    concentrations -> concurrent_concXstain) as normalizer.normalize_patch().
    import stain_utils as _ut

    def _normalize_patch(patch):
        I = _ut.standardize_brightness(patch)
        sm_source = stainNorm_Macenko.get_stain_matrix(I)
        C = _ut.get_concentrations_target(I, sm_source)
        if C is None:
            return patch  # lasso failed for this tile: keep it unnormalized
        return stainNorm_Macenko.concurrent_concXstain(normalizer, C, [patch.shape], 0)

    normalizer.normalize_patch = _normalize_patch

    return normalizer, model, device


@app.function
def shard_to_kather_h5(
    tar_path: Path,
    idx_parquet_path: Path,
    out_h5_path: Path,
    retccl_model,
    device,
    cfg: CamilConfig,
    run_tasks,
    batch_size: int = 256,
    progress=None,
) -> int:
    """Convert one slide's `tiles.tar` + `tile_index.parquet` from Drive into a KatherLab
    `.h5` feature file (`feats` [N, 2048] + `coords` [N, 2]) using KatherLab's Canny filter,
    Macenko stain normalizer, and RetCCL ResNet50 checkpoint.

    Pipelined: `run_tasks(tasks)` executes `process_tile` tasks (decode -> Canny -> Macenko)
    on a pool of worker processes while this process batches the normalized tiles streaming
    back and runs RetCCL on the GPU -- so the GPU never waits on CPU normalization and the
    CPU never waits on the GPU. `progress(stage, done, total)` reports milestones."""
    import torch

    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    kept_df = pl.read_parquet(idx_parquet_path).filter(pl.col("kept")).sort(["row", "col"])
    if kept_df.height == 0:
        raise ValueError(f"0 kept tiles in {idx_parquet_path}")

    tar_str = str(tar_path)
    if cfg.fov_mode == "stitch_2x2_to_256um":
        lookup = {
            (int(r["row"]), int(r["col"])): (
                int(r["tar_offset"]),
                int(r["tar_nbytes"]),
                int(r["x"]),
                int(r["y"]),
            )
            for r in kept_df.select(["row", "col", "tar_offset", "tar_nbytes", "x", "y"]).iter_rows(
                named=True
            )
        }
        tasks = []
        visited = set()
        for r_idx, c_idx in list(lookup.keys()):
            br, bc = (r_idx // 2) * 2, (c_idx // 2) * 2
            if (br, bc) in visited:
                continue
            visited.add((br, bc))
            quad = [(br, bc), (br, bc + 1), (br + 1, bc), (br + 1, bc + 1)]
            present = [q for q in quad if q in lookup]
            if not present:
                continue
            members = []
            for qr, qc in present:
                off, nb, tx, ty = lookup[(qr, qc)]
                members.append((qr, qc, off, nb, tx, ty))
            tasks.append((tar_str, False, tuple(members)))
    else:
        tasks = [
            (
                tar_str,
                False,
                (int(r["x"]), int(r["y"]), int(r["tar_offset"]), int(r["tar_nbytes"])),
            )
            for r in kept_df.select(["x", "y", "tar_offset", "tar_nbytes"]).iter_rows(named=True)
        ]

    total = len(tasks)
    if progress is not None:
        progress("tiles queued", total, total)

    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    feats_batches = []
    coords_all = []
    buf = []
    buf_xy = []
    state = {"done": 0, "embedded": 0}

    def _flush():
        if not buf:
            return
        b_np = np.stack(buf)
        with torch.inference_mode():
            b_t = torch.from_numpy(np.ascontiguousarray(b_np.transpose(0, 3, 1, 2)))
            b_t = b_t.to(device, non_blocking=True).float().div_(255.0)
            b_t = b_t.sub_(mean_t).div_(std_t)
            feats_batches.append(retccl_model(b_t).cpu().numpy().astype(np.float32))
        coords_all.extend(buf_xy)
        state["embedded"] += len(buf)
        buf.clear()
        buf_xy.clear()
        if progress is not None:
            progress("RetCCL-embedded", state["embedded"], total)

    def _consume(results):
        for patch, x, y in results:
            state["done"] += 1
            if progress is not None and state["done"] % 1000 == 0:
                progress("Macenko-normalized", state["done"], total)
            if patch is None:
                continue
            buf.append(patch)
            buf_xy.append((int(x), int(y)))
            if len(buf) >= batch_size:
                _flush()

    _consume(run_tasks(tasks))
    _flush()

    # Original fallback: if every tile was filtered out by Canny/Macenko, redo unfiltered
    if not coords_all:
        if progress is not None:
            progress("all tiles rejected -> rerun unfiltered", total, total)
        tasks_fk = [(t[0], True, t[2]) for t in tasks]
        _consume(run_tasks(tasks_fk))
        _flush()

    if not coords_all:
        raise ValueError(f"no usable tiles in {idx_parquet_path}")

    if progress is not None:
        progress("writing .h5", len(coords_all), len(coords_all))

    feats_arr = np.concatenate(feats_batches, axis=0)
    coords_arr = np.asarray(coords_all, dtype=np.int64)

    out_h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5_path, "w") as hf:
        hf.create_dataset("feats", data=feats_arr, dtype="float32")
        hf.create_dataset("coords", data=coords_arr, dtype="int64")

    return int(feats_arr.shape[0])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # CAMIL Replication on TCGA-UCEC: Continuous TMB with the Nahhas et al. 2024 Stack (Using Pre-Tiled Drive Shards)

    Replicates the protocol of **Nahhas et al., "Regression-based Deep-Learning predicts
    molecular biomarkers from pathology slides" (Nat Commun 15, 2024,
    doi:10.1038/s41467-024-45589-1)** on your TCGA-UCEC cohort, using their pinned repositories:
    - `KatherLab/end2end-WSI-preprocessing @ v1.0.0-preprocessing` (`stainNorm_Macenko.py`, `normalization_template.jpg`, `ResNet.py`)
    - `KatherLab/marugoto @ v1.0.0-regression` (`WeightedMSELoss`, `MinMaxScaler`, `fit_one_cycle(25, 1e-4)`)
    - `KatherLab/marugoto @ v1.0.0-classification` (head-to-head classification arm on `TMBH`/`TMBL`)
    - `KatherLab/highres-WSI-heatmaps @ v1.0.0-heatmaps` (quantile-normalized spatial attention maps)

    ### How This Uses Your Existing Drive Tiles (Zero `.svs` Downloads)
    - **Source Tiles:** Reads `tiles.tar` and `tile_index.parquet` directly from `uterus_tmb_data/processed/wsi_tiles/tile256_mpp0.50_jpg95_tum50/slides/<PATIENT_ID>/`.
    - **Resolution Alignment (`stitch_2x2_to_256um`):** Stitches adjacent $2 \times 2$ kept tiles ($512 \times 512\text{ px}$ at $0.50\ \mu\text{m/px} = 256\ \mu\text{m}$ edge) and downsamples to $224 \times 224\text{ px}$ ($\approx 1.14\ \mu\text{m/px}$), matching `wsi-norm.py`'s exact physical field-of-view, then applies KatherLab's Canny filter, Macenko stain normalizer, and RetCCL ResNet50 checkpoint to write `<FILENAME>.h5`.
    - **Output Destination:** Saves all cached `.h5` features, fold models/predictions, evaluation summaries, and attention heatmaps to **`nature_inspired_project/phase_1/Nahhas_2024_CAMIL_Replication`** on your Google Drive.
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
                    value="Nahhas_2024_CAMIL_Replication",
                    label="Experiment / Paper subfolder name inside destination",
                ),
                "work_dir": mo.ui.text(
                    value=str(Path.home() / "camil_scratch"),
                    label="Local scratch dir (repos, local .h5 features, fold working dirs)",
                ),
                "retccl_checkpoint": mo.ui.text(
                    value="",
                    label="RetCCL best_ckpt.pth: local path, Drive path, or gdown ID (leave empty if placed in tcga/best_ckpt.pth)",
                ),
                "fov_mode": mo.ui.radio(
                    options=[
                        "stitch_2x2_to_256um (exact paper FoV: 2x2 tiles -> 224px @ ~1.14 um/px)",
                        "resize_single_tile (single 256px tile -> 224px @ ~0.57 um/px)",
                    ],
                    value="stitch_2x2_to_256um (exact paper FoV: 2x2 tiles -> 224px @ ~1.14 um/px)",
                    label="Tile adaptation mode from existing Drive shards",
                ),
                "slide_limit": mo.ui.number(
                    start=0,
                    stop=100000,
                    step=1,
                    value=0,
                    label="Slide limit (0 = all tiled slides currently on Drive; set e.g. 15 for a quick smoke test)",
                ),
                "n_splits": mo.ui.number(
                    start=2, stop=10, step=1, value=5, label="CV folds (paper: 5)"
                ),
                "features_mode": mo.ui.radio(
                    options=[
                        "reuse (default: extract .h5 only for slides missing locally & on Drive)",
                        "overwrite (re-extract .h5 for every slide, replacing local & Drive copies)",
                        "skip (do not run Step A at all; requires .h5 from a previous run)",
                    ],
                    value="reuse (default: extract .h5 only for slides missing locally & on Drive)",
                    label="Step A, RetCCL embeddings (.h5): skip / reuse / overwrite",
                ),
                "do_regression": mo.ui.checkbox(
                    True, label="Step B: CAMIL regression crossval (continuous TMB)"
                ),
                "do_classification": mo.ui.checkbox(
                    True, label="Step C: CAMIL classification arm (TMBH/TMBL, head-to-head)"
                ),
                "do_heatmaps": mo.ui.checkbox(
                    True, label="Step D: Attention heatmaps from .h5 coords + Drive thumbnails"
                ),
                "do_upload": mo.ui.checkbox(
                    True, label="Step E: Upload all experiment artifacts & fold outputs to destination folder"
                ),
            }
        ),
        submit_button_label="Start replication",
    )
    settings
    return (settings,)


@app.cell
def _(settings):
    # A headless run (marimo export) never submits the form, so settings.value is None and every
    # downstream cell would stop. UTERUS_HEADLESS=1 supplies the same keys the form defaults to.
    if settings.value is None and os.environ.get("UTERUS_HEADLESS") == "1":
        S = {
            "storage": "Google Drive (Molab)",
            "source_data_root": os.environ.get("UTERUS_SOURCE_ROOT", "uterus_tmb_data"),
            "output_drive_dest": os.environ.get("UTERUS_OUTPUT_DEST", "nature_inspired_project/phase_1"),
            "experiment_folder_name": "Nahhas_2024_CAMIL_Replication",
            "work_dir": os.environ.get("UTERUS_WORK", str(Path.home() / "camil_scratch")),
            "retccl_checkpoint": os.environ.get("UTERUS_RETCCL", ""),
            "fov_mode": "stitch_2x2_to_256um (exact paper FoV: 2x2 tiles -> 224px @ ~1.14 um/px)",
            "slide_limit": 0,
            "n_splits": 5,
            "features_mode": "reuse (default: extract .h5 only for slides missing locally & on Drive)",
            # stage=embed stops after Step A: no fitting, no heatmaps, no upload
            "do_regression": os.environ.get("UTERUS_STAGE", "train") != "embed",
            "do_classification": os.environ.get("UTERUS_STAGE", "train") != "embed",
            "do_heatmaps": os.environ.get("UTERUS_STAGE", "train") != "embed",
            "do_upload": os.environ.get("UTERUS_STAGE", "train") != "embed",
        }
        print("headless config:", {k: S[k] for k in ("source_data_root", "work_dir")}, flush=True)
    else:
        mo.stop(settings.value is None, mo.md("**Configure and press Start replication.**"))
        S = settings.value
    STORAGE = S["storage"]
    SOURCE_ROOT_STR = S["source_data_root"].strip().strip("/")
    OUTPUT_DEST_STR = S["output_drive_dest"].strip()
    EXP_FOLDER_NAME = S["experiment_folder_name"].strip().strip("/")
    # headless runs point this at NFS so features and fold outputs survive the job
    WORK = Path(os.environ.get("UTERUS_WORK") or S["work_dir"]).expanduser()
    CKPT_IN = S["retccl_checkpoint"].strip()
    FOV_MODE = S["fov_mode"].split(" ")[0]
    # headless runs set the limit from the environment; the form value still wins when non-zero
    SLIDE_LIMIT = int(S["slide_limit"]) or (int(os.environ["UTERUS_SLIDE_LIMIT"])
                                            if os.environ.get("UTERUS_SLIDE_LIMIT") else None)
    CFG = CamilConfig(n_splits=int(S["n_splits"]), fov_mode=FOV_MODE)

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
    DO = {k[3:]: v for k, v in S.items() if k.startswith("do_")}
    # Step A embeddings condition from the form: "reuse" (default) | "overwrite" | "skip"
    FEATURES_MODE = str(S.get("features_mode", "reuse")).split(" ")[0]

    for sub in ("features", "repos", "heatmaps"):
        (WORK / sub).mkdir(parents=True, exist_ok=True)
    out_reg = WORK / "camil_reg"
    out_cls = WORK / "camil_cls"
    out_reg.mkdir(exist_ok=True)
    out_cls.mkdir(exist_ok=True)
    eval_path = WORK / "eval_summary.csv"
    print(
        f"storage={STORAGE} | work={WORK} | fov={CFG.fov_mode} | "
        f"slide_limit={SLIDE_LIMIT} | folds={CFG.n_splits} | features_mode={FEATURES_MODE}",
        flush=True,
    )
    return (
        CFG,
        CKPT_IN,
        DO,
        EXP_FOLDER_NAME,
        FEATURES_MODE,
        OUTPUT_DEST_STR,
        SLIDE_LIMIT,
        SOURCE_ROOT_STR,
        STORAGE,
        WORK,
        eval_path,
        out_cls,
        out_reg,
    )


@app.cell
def gdrive_auth():
    # ---- One-time Google Drive authorization (UI flow; auto-skips when credentials are cached) ----
    # gdrive_fsspec authenticates through pydata-google-auth, whose console prompt (stdin) does
    # not work inside marimo cells. The next cell completes the identical OAuth flow (same
    # client, scopes, PKCE handling) via marimo UI and writes the exact cache pydata-google-auth
    # reads: ~/.config/pydata/pydata_google_credentials.json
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
    # Persistent notebook-owned dict: keeps the OAuth flow (PKCE verifier) stable across re-runs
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
    # ---- Completes Drive OAuth: exchanges the code, caches credentials for pydata-google-auth ----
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

        # Support either a Google Drive folder URL or a clean Drive folder path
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

    ensure_dir(fs, out_path)
    ensure_dir(fs, remote_features_path)
    print(f"Source tiles path: {slides_path}", flush=True)
    print(f"Experiment output path: {out_path}", flush=True)
    return fs, out_path, remote_features_path, slides_path, tcga_path


@app.cell
def _(WORK):
    REPOS = {
        "e2e": (
            "https://github.com/KatherLab/end2end-WSI-preprocessing",
            "v1.0.0-preprocessing",
        ),
        "reg": ("https://github.com/KatherLab/marugoto", "v1.0.0-regression"),
        "cls": ("https://github.com/KatherLab/marugoto", "v1.0.0-classification"),
        "hmaps": ("https://github.com/KatherLab/highres-WSI-heatmaps", "v1.0.0-heatmaps"),
    }
    repos_dir = WORK / "repos"
    e2e_dir = repos_dir / "e2e"
    reg_dir = repos_dir / "reg"
    cls_dir = repos_dir / "cls"
    hmaps_dir = repos_dir / "hmaps"
    return REPOS, cls_dir, e2e_dir, reg_dir, repos_dir


@app.cell
def _(CFG, CKPT_IN, REPOS, WORK, fs, out_path, repos_dir, tcga_path):
    # ---- Step 0: clone the pinned tags, install deps, resolve & verify RetCCL checkpoint ----
    DEFAULT_RETCCL_URL = (
        "https://drive.google.com/file/d/1Sn0kYwkXp7eqdIPUTFtK_ilz5ThApOsn/view?usp=drive_link"
    )

    for key, (url, tag) in REPOS.items():
        _d = repos_dir / key
        if not (_d / ".git").exists():
            run(["git", "clone", "-q", "--depth", "1", "-b", tag, url, str(_d)])
        print(f"{key}: {tag} at {_d}", flush=True)

    # ---- Compatibility patch for modern scikit-learn (>=1.4): the pinned marugoto tags
    # predate the OneHotEncoder `sparse` -> `sparse_output` rename (kwarg removed in 1.4).
    # Patch the cloned sources in place after every fresh clone so crossval/train run unchanged.
    def _patch_sklearn_sparse_kwarg(repo_dir):
        for _py in repo_dir.rglob("*.py"):
            _txt = _py.read_text(errors="ignore")
            if "OneHotEncoder(sparse=" in _txt:
                _py.write_text(
                    _txt.replace("OneHotEncoder(sparse=", "OneHotEncoder(sparse_output=")
                )
                print(
                    f"patched (sklearn>=1.4 sparse_output): {_py.relative_to(repo_dir)}",
                    flush=True,
                )


    # ---- Compatibility patch for modern pandas (>=2.0/3.0): the pinned marugoto tags call
    # the top-level `pd.value_counts(x)` function (removed in pandas 2.0; the equivalent is
    # the Series method `pd.Series(x).value_counts()`) and `DataFrame.applymap()` (removed
    # in pandas 3.0; replaced by `DataFrame.map()`, available since pandas 2.1), and `Series.values.reshape(...)` on string
    # columns (pandas>=3 backs strings with Arrow arrays, whose `.values` no longer
    # supports `.reshape`; `Series.to_numpy()` is the dtype-agnostic equivalent).
    def _patch_pandas_compat(repo_dir):
        def _rewrite_value_counts(_txt):
            # rewrite `pd.value_counts(<expr>)` -> `pd.Series(<expr>).value_counts()`,
            # walking nested parens so only the outer call is rewritten
            _out, _i, _needle = [], 0, "pd.value_counts("
            while (_j := _txt.find(_needle, _i)) >= 0:
                _out.append(_txt[_i:_j])
                _o = _j + len(_needle) - 1  # index of the "("
                _depth, _k = 1, _o + 1
                while _depth:
                    if _txt[_k] == "(":
                        _depth += 1
                    elif _txt[_k] == ")":
                        _depth -= 1
                    _k += 1
                _out.append(f"pd.Series({_txt[_o + 1 : _k - 1]}).value_counts()")
                _i = _k
            _out.append(_txt[_i:])
            return "".join(_out)

        for _py in repo_dir.rglob("*.py"):
            _txt = _py.read_text(errors="ignore")
            _new = _rewrite_value_counts(_txt) if "pd.value_counts(" in _txt else _txt
            if ".applymap(" in _new:
                _new = _new.replace(".applymap(", ".map(")
            # pandas>=3 backs str columns with Arrow arrays: `Series.values` is no
            # longer a numpy array, so `.values.reshape(...)` raises NotImplementedError.
            # `Series.to_numpy()` returns a numpy array for every dtype -> drop-in fix.
            if re.search(r"\.values(\)*\s*)\.reshape\(", _new):
                _new = re.sub(
                    r"\.values(\)*\s*)\.reshape\(", r".to_numpy()\1.reshape(", _new
                )
            if _new != _txt:
                _py.write_text(_new)
                print(
                    f"patched (pandas>=2/3 compat): {_py.relative_to(repo_dir)}",
                    flush=True,
                )


    # ---- FD-limit fix: the cls valid/test DataLoaders use num_workers=os.cpu_count() (the whole
    # node's CPU count, not the 8 allocated), which exhausts the 1024 soft fd limit with fd-based
    # tensor sharing ("Too many open files"). Cap the workers and switch to file_system sharing. ----
    def _patch_fd_sharing(repo_dir):
        for _mil in repo_dir.rglob("mil/_mil.py"):
            _t = _mil.read_text()
            if "num_workers=os.cpu_count()" in _t:
                _mil.write_text(_t.replace("num_workers=os.cpu_count()", "num_workers=4"))
                print(f"patched (worker cap): {_mil.relative_to(repo_dir)}", flush=True)
        for _main in repo_dir.rglob("mil/__main__.py"):
            _t = _main.read_text()
            if "## FD_SHARING_PATCH ##" not in _t:
                _main.write_text(
                    "import torch.multiprocessing as _m; _m.set_sharing_strategy('file_system')"
                    "  ## FD_SHARING_PATCH ##\n" + _t)
                print(f"patched (fd sharing): {_main.relative_to(repo_dir)}", flush=True)

    for _key in ("reg", "cls", "e2e", "hmaps"):
        _patch_sklearn_sparse_kwarg(repos_dir / _key)
        _patch_pandas_compat(repos_dir / _key)
        _patch_fd_sharing(repos_dir / _key)


    if (
        subprocess.run([sys.executable, "-c", "import fastai"], capture_output=True).returncode
        != 0
    ):
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "h5py",
                "fire",
                "scikit-learn",
                "scipy",
                "seaborn",
                "matplotlib",
                "fastai<3",
                "gdown",
            ]
        )

    _torch = __import__("torch")
    print(
        "torch",
        _torch.__version__,
        "| cuda:",
        _torch.cuda.is_available(),
        "|",
        _torch.cuda.get_device_name(0) if _torch.cuda.is_available() else "CPU only",
        flush=True,
    )

    ckpt = WORK / "best_ckpt.pth"
    # Guard against partial/0-byte local files left by an interrupted prior run
    if ckpt.is_file() and sha256_file(ckpt) != CFG.retccl_sha256:
        print("Removing incomplete local best_ckpt.pth before re-downloading...", flush=True)
        ckpt.unlink(missing_ok=True)

    if not ckpt.is_file():
        # 1. Check Drive cache locations first (tcga/best_ckpt.pth or experiment folder)
        for _rem_cand in (
            tcga_path / "best_ckpt.pth",
            tcga_path / "retccl_best_ckpt.pth",
            out_path / "best_ckpt.pth",
        ):
            if remote_exists(fs, _rem_cand):
                print(f"Downloading cached RetCCL checkpoint from {_rem_cand}...", flush=True)
                download_from_storage(fs, _rem_cand, ckpt)
                if ckpt.is_file() and sha256_file(ckpt) == CFG.retccl_sha256:
                    break
                ckpt.unlink(missing_ok=True)

    if not ckpt.is_file():
        # 2. Use user-provided CKPT_IN or default to the published RetCCL URL
        ckpt_source = CKPT_IN.strip() if (CKPT_IN and CKPT_IN.strip()) else DEFAULT_RETCCL_URL
        src = (
            Path(ckpt_source).expanduser()
            if not ckpt_source.startswith(("http://", "https://"))
            else None
        )

        # Parse a Drive ID out of a full Drive URL or a bare ID string
        _gid = None
        _m = re.search(r"/d/([A-Za-z0-9_-]{10,})", ckpt_source) or re.search(
            r"[?&]id=([A-Za-z0-9_-]{10,})", ckpt_source
        )
        if _m:
            _gid = _m.group(1)
        elif re.fullmatch(r"[A-Za-z0-9_-]{25,}", ckpt_source):
            _gid = ckpt_source

        def _dl_ckpt(target_id):
            _tmp = ckpt.with_suffix(".pth.part")
            _req = drive_srv(fs).files().get_media(fileId=target_id, supportsAllDrives=True)
            try:
                with open(_tmp, "wb") as _f:
                    _downloader = MediaIoBaseDownload(_f, _req, chunksize=16 * 1024 * 1024)
                    _done = False
                    while not _done:
                        _st, _done = _downloader.next_chunk(num_retries=3)
                        if _st:
                            print(f"  ckpt download {int(_st.progress() * 100)}%", flush=True)
                _tmp.replace(ckpt)
            finally:
                _tmp.unlink(missing_ok=True)

        if src and src.is_file():
            shutil.copy2(src, ckpt)
        elif _gid and not is_local_fs(fs):
            # Authenticated Drive download (bypasses gdown public-link quota limits),
            # with automatic fallback to gdown if needed.
            print("Downloading published RetCCL checkpoint via authenticated Drive API...", flush=True)
            try:
                retry_fs_op(lambda: _dl_ckpt(_gid))
            except Exception as _e:
                ckpt.unlink(missing_ok=True)
                print(
                    f"Authenticated Drive download failed ({type(_e).__name__}: {_e}); "
                    "falling back to gdown...",
                    flush=True,
                )
                run(
                    [sys.executable, "-m", "gdown", "--fuzzy", "-O", str(ckpt), ckpt_source],
                    timeout=2400,
                )
        else:
            run(
                [sys.executable, "-m", "gdown", "--fuzzy", "-O", str(ckpt), ckpt_source],
                timeout=2400,
            )

        # Cache verified checkpoint to the experiment folder on Drive for future sessions
        if ckpt.is_file() and sha256_file(ckpt) == CFG.retccl_sha256:
            if not remote_exists(fs, out_path / "best_ckpt.pth"):
                print(f"Caching verified best_ckpt.pth to {out_path / 'best_ckpt.pth'}...", flush=True)
                upload_file(fs, ckpt, out_path / "best_ckpt.pth")

    actual_sha = sha256_file(ckpt)
    assert actual_sha == CFG.retccl_sha256, (
        f"RetCCL checkpoint SHA-256 mismatch: got {actual_sha}, expected {CFG.retccl_sha256}"
    )
    print(f"RetCCL checkpoint verified (SHA-256: {actual_sha[:16]}...)", flush=True)
    return (ckpt,)


@app.cell
def _(SLIDE_LIMIT, WORK, fs, slides_path, tcga_path):
    # ---- Match master table to patients that already have pre-tiled shards on Drive ----
    # renamed during the image-only cleanup; the old name carried "multimodal" in it
    MASTER_TABLE_NAME = "ucec_pancan_master_table_labels.tsv"
    # the tiling work renamed this manifest: same columns (id, filename, md5, size, state)
    WSI_MANIFEST_NAME = "01_tier0_ucec_wsi_eligible.txt"

    # The label table lives in cohort_manifests/; older runs kept a copy inside tcga/.
    # One source of truth, so the fallback reads the manifest folder rather than duplicating it.
    _master_candidates = [tcga_path / MASTER_TABLE_NAME,
                          tcga_path.parent / "cohort_manifests" / MASTER_TABLE_NAME]
    _master_bytes = None
    for _cand in _master_candidates:
        try:
            _master_bytes = read_remote_bytes(fs, _cand)
            print(f"master table: {_cand}", flush=True)
            break
        except FileNotFoundError:
            continue
    if _master_bytes is None:
        raise FileNotFoundError(f"master table not found in {_master_candidates}")
    master = pl.read_csv(
        io.BytesIO(_master_bytes),
        separator="\t",
        infer_schema_length=10000,
    )
    _wsi_candidates = [tcga_path / WSI_MANIFEST_NAME,
                       tcga_path.parent / "cohort_manifests" / WSI_MANIFEST_NAME]
    _wsi_bytes = None
    for _cand in _wsi_candidates:
        try:
            _wsi_bytes = read_remote_bytes(fs, _cand)
            print(f"wsi manifest: {_cand}", flush=True)
            break
        except FileNotFoundError:
            continue
    if _wsi_bytes is None:
        raise FileNotFoundError(f"wsi manifest not found in {_wsi_candidates}")
    wsi_manifest = pl.read_csv(
        io.BytesIO(_wsi_bytes),
        separator="\t",
        infer_schema_length=10000,
    )

    ready_pids = discover_ready_slides_on_storage(fs, slides_path)
    print(f"Found {len(ready_pids)} pre-tiled patient slide folders in {slides_path}", flush=True)

    # Cohort comes from the split file, not from the UCEC label table: Track D is 1,285 development
    # patients across four TCGA cohorts plus 141 validation and 238 CPTAC external patients.
    import os as _os
    from mmf_tmb.cohort import build_trackd as _build_trackd, to_clini_slide as _to_clini_slide

    _split_file = _os.environ["UTERUS_SPLIT_FILE"]
    _index_file = _os.environ.get("UTERUS_INDEX_FILE", str(WORK.parent.parent / "manifests" / "dataset_index.parquet"))
    _split = pl.read_csv(_split_file, infer_schema_length=10000, schema_overrides={"fold": pl.Int64})
    _index = pl.read_parquet(_index_file)
    _tdev, _tval, _text = _build_trackd(_split, _index)

    # stage=embed feeds every role through Step A so features exist for training and for the
    # external test; stage=train uses only development rows for fitting.
    _stage = _os.environ.get("UTERUS_STAGE", "train")
    _pool = pl.concat([_tdev, _tval, _text]) if _stage == "embed" else _tdev
    matched = _pool.with_columns(
        pl.col("PATIENT").alias("PATIENT_ID"),
        pl.col("FILENAME").alias("filename"),
    )
    clini, slide = _to_clini_slide(matched)

    clini_path = WORK / "clini_table.csv"
    slide_path = WORK / "slide.csv"
    clini.write_csv(clini_path)
    slide.write_csv(slide_path)
    _tval.select("PATIENT", "TMB", "TMB_binary", "SITE", "FILENAME", "FOLD").write_csv(WORK / "val_table.csv")
    _text.select("PATIENT", "TMB", "TMB_binary", "SITE", "FILENAME", "FOLD").write_csv(WORK / "external_table.csv")

    jobs = {r["FILENAME"]: r for r in matched.iter_rows(named=True)}

    _tmb_vals = clini["TMB"].drop_nulls()
    print(
        f"[{_stage}] cohort: dev={_tdev.height} val={_tval.height} ext={_text.height} slides | "
        f"pool={matched.height} | TMBH={int((clini['TMB_binary'] == 'TMBH').sum())}",
        flush=True,
    )
    return clini_path, jobs, slide_path


@app.cell
def _(
    CFG,
    FEATURES_MODE,
    WORK,
    WORKER_INIT_ARGS,
    ckpt,
    e2e_dir,
    fs,
    jobs,
    remote_features_path,
    slides_path,
):
    # ---- Step A: Drive `tiles.tar` -> Canny + Macenko (16 procs) + RetCCL (GPU) -> `.h5` ----
    # Form "features_mode" sets the embedding-cache condition:
    #   "reuse"     -> extract .h5 only for slides missing locally and on Drive (default)
    #   "overwrite" -> delete cached .h5 and re-extract every slide, replacing local & Drive copies
    #   "skip"      -> do not run Step A at all (downstream steps reuse existing .h5)
    # The fit reads every development feature from this directory at once (~13 GB). Keep it on
    # node-local /tmp (UTERUS_FEATURE_DIR), not the 30 GB NFS home, or the download hits Errno 122.
    feature_dir = Path(os.environ.get("UTERUS_FEATURE_DIR", str(WORK / "features")))
    feature_dir.mkdir(parents=True, exist_ok=True)
    OVERWRITE_FEATURES = FEATURES_MODE == "overwrite"
    mo.stop(
        FEATURES_MODE == "skip",
        mo.md("Step A (embeddings) skipped in the form. Downstream steps use existing .h5 files."),
    )

    ensure_dir(fs, remote_features_path)
    retccl_model, device = None, None
    done_n = 0
    _failed = []

    import multiprocessing as _mp
    import concurrent.futures as _cf

    sys.path.insert(0, str(WORK))
    import _retccl_tile_worker as _tw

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

    # per-stream Drive reads measured ~1.9 MB/s, so concurrency -- not the GPU -- sets throughput
    _PREFETCH_DEPTH = int(os.environ.get("UTERUS_PREFETCH_DEPTH", "6"))
    def _upload_and_prune(_fs, _local, _remote):
        """Upload a feature file, then drop the local copy unless UTERUS_KEEP_LOCAL=1.

        The HPC home quota is 30 GB and the full Track D feature set is ~20 GB, so keeping every
        .h5 locally fails the run near slide 1,650. The resume path already re-downloads a missing
        local file from Drive, so pruning is lossless: it converts the work dir into a cache.
        """
        upload_file(_fs, _local, _remote)
        if os.environ.get("UTERUS_KEEP_LOCAL", "0") != "1":
            try:
                Path(_local).unlink()
            except OSError:
                pass
    _io_pool = _cf.ThreadPoolExecutor(max_workers=int(os.environ.get("UTERUS_IO_THREADS", "8")),
                                     thread_name_prefix="stepA-io")
    _pending_uploads = []
    _prefetch = {}


    def _log(msg):
        tqdm.write(f"[Step A] {msg}")


    def _dl_progress_factory():
        last = {"t": 0.0}

        def _cb(done, total):
            now = time.time()
            if done != total and now - last["t"] < 20:
                return
            last["t"] = now
            tot = f"{total / 1e6:.0f} MB" if total and total > 0 else "? MB"
            _log(f"  download {done / 1e6:.0f}/{tot}")

        return _cb


    def _ensure_shard_files(bc, pid):
        # Tile folders are named by SLIDE KEY (bc), not patient id. TCGA folders happen to equal
        # the patient barcode, but CPTAC folders are "CPTAC-UCEC__C3N-03767__0973..." while the
        # patient-level "C3N-03767" folder is empty. Keying by pid made all 577 CPTAC slides fail
        # with FileNotFoundError. Key the local shard dir by bc too: a CPTAC patient has ~2.4 slides.
        d = Path(os.environ.get("UTERUS_SHARD_DIR", "/tmp/mmf_shards")) / bc
        tar_p = d / "tiles.tar"
        idx_p = d / "tile_index.parquet"
        if tar_p.is_file() and idx_p.is_file():
            return True
        d.mkdir(parents=True, exist_ok=True)
        if not idx_p.is_file():
            download_from_storage(fs, slides_path / bc / "tile_index.parquet", idx_p)
        if not tar_p.is_file():
            download_from_storage(
                fs, slides_path / bc / "tiles.tar", tar_p, progress=_dl_progress_factory()
            )
        return tar_p.is_file()


    def _prefetch_task(bc, pid):
        # In overwrite mode every slide must be re-extracted: never short-circuit on a cached .h5.
        if not OVERWRITE_FEATURES and (feature_dir / f"{bc}.h5").is_file():
            return False
        if not OVERWRITE_FEATURES and remote_exists(fs, remote_features_path / f"{bc}.h5"):
            return False
        return _ensure_shard_files(bc, pid)


    def _ensure_uploaded(fs_, local_p, remote_p):
        if not remote_exists(fs_, remote_p):
            upload_file(fs_, local_p, remote_p)


    _job_items = list(jobs.items())

    # Embed-stage telemetry: name the run by job id so retries cannot pile up identical rows.
    _embed_stage = os.environ.get("UTERUS_STAGE", "train") == "embed"
    _trk_embed = None
    if _embed_stage:
        from mmf_tmb import tracking as _trk_embed
        _trk_embed.start(f"camil-embed-{os.environ.get('SLURM_JOB_ID', 'local')}", config={
            "stage": "embed", "encoder": "RetCCL ResNet50 2048-d",
            "split_file": os.environ.get("UTERUS_SPLIT_FILE", ""),
            "prefetch_depth": _PREFETCH_DEPTH})

    _log(
        f"{len(_job_items)} slides queued (features_mode: {FEATURES_MODE}) | compute: {_pool_desc} | "
        "prefetch: {_PREFETCH_DEPTH} ahead on 8 IO threads | the bar ticks once per finished slide; per-phase logs below keep moving."
    )

    # warm the prefetch pipeline for the first two slides immediately
    for _j in range(_PREFETCH_DEPTH):
        if _j < len(_job_items):
            _bc2, _job2 = _job_items[_j]
            _prefetch[_bc2] = _io_pool.submit(_prefetch_task, _bc2, _job2["PATIENT_ID"])

    for _i, (_barcode, _job) in enumerate(
        tqdm(_job_items, desc="Step A: Drive tiles.tar -> RetCCL .h5", unit="slide")
    ):
        if _trk_embed is not None and done_n and done_n % 25 == 0:
            _trk_embed.log({"slides_done": done_n, "slides_total": len(_job_items),
                            "failed": len(_failed)}, step=done_n)
        _pid = _job["PATIENT_ID"]
        local_h5 = feature_dir / f"{_barcode}.h5"
        remote_h5 = remote_features_path / f"{_barcode}.h5"
        tmp_dir = None
        try:
            # 0. one-time model load (overlaps the first prefetch download)
            if retccl_model is None:
                _log("loading RetCCL ResNet50 (one-time) ...")
                _unused_normalizer, retccl_model, device = load_kather_e2e_components(e2e_dir, ckpt)
                _log(f"model ready on {device}")

            # 1. wait for this slide's prefetched download (usually already done)
            _fut = _prefetch.pop(_barcode, None)
            if _fut is not None:
                try:
                    _fut.result()
                except Exception as _err:
                    _log(f"{_barcode}: prefetch failed ({_err}); downloading inline ...")
                    _ensure_shard_files(_barcode, _pid)

            # 2. reuse local or Drive-cached .h5 (bypassed entirely in overwrite mode)
            if OVERWRITE_FEATURES:
                if local_h5.is_file():
                    local_h5.unlink()
                    _log(f"{_barcode}: overwrite mode: removed cached .h5, re-extracting")
            else:
                # Already on Drive: count it and move on. Pulling it back just to skip it
                # refills the 30 GB home quota (1,112 done slides x 11 MB = 12 GB) and re-uploads
                # bytes that are already there.
                if not local_h5.is_file() and remote_exists(fs, remote_h5):
                    if _embed_stage:
                        # embed: already stored, don't pull it back and refill the quota
                        done_n += 1
                        continue
                    # train: the MIL fit reads .h5 from feature_dir, so bring the cached feature
                    # local (dev pool only). Without this the pruned cache leaves training empty.
                    download_from_storage(fs, remote_h5, local_h5)
                    done_n += 1
                    continue
                if local_h5.is_file():
                    done_n += 1
                    _pending_uploads.append(_io_pool.submit(_ensure_uploaded, fs, local_h5, remote_h5))
                    continue

            # 3. tar: prefetched, left over from an interrupted run, or downloaded now
            # Read from the SAME slide-key dir _ensure_shard_files downloads into. Keying this by
            # _pid made every CPTAC slide fail: download went to <slide key>/, read looked in <pid>/.
            tmp_dir = Path(os.environ.get("UTERUS_SHARD_DIR", "/tmp/mmf_shards")) / _barcode
            tmp_dir.mkdir(parents=True, exist_ok=True)
            local_tar = tmp_dir / "tiles.tar"
            local_idx = tmp_dir / "tile_index.parquet"
            if local_tar.is_file() and local_idx.is_file():
                _log(f"{_barcode}: using prefetched/cached tiles.tar")
            else:
                _log(f"{_barcode}: downloading tiles.tar from Drive ...")
                _t0 = time.time()
                _ensure_shard_files(_barcode, _pid)
                _log(f"{_barcode}: tiles.tar on disk in {time.time() - _t0:.0f}s")

            # 4. pipelined extract: worker procs normalize while the GPU embeds
            _t1 = time.time()
            n_feats = shard_to_kather_h5(
                local_tar,
                local_idx,
                local_h5,
                retccl_model,
                device,
                CFG,
                _run_tasks,
                progress=lambda _s, _d, _t: _log(f"  {_barcode}: {_s} {_d}/{_t}"),
            )
            _dt = time.time() - _t1

            # 5. upload in the background (upload_file replaces any existing Drive copy)
            _pending_uploads.append(_io_pool.submit(_upload_and_prune, fs, local_h5, remote_h5))
            done_n += 1
            _log(f"{_pid} ({_barcode}): {n_feats} patches in {_dt:.0f}s -> {remote_h5.name}")
        except Exception as _err:
            _failed.append(_barcode)
            _log(f"{_barcode}: FAILED ({type(_err).__name__}: {_err}) -- retried on next run")
        finally:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            for _j in range(_i + 1, _i + 1 + _PREFETCH_DEPTH):
                if _j >= len(_job_items):
                    break
                _bc2, _job2 = _job_items[_j]
                if _bc2 not in _prefetch:
                    _prefetch[_bc2] = _io_pool.submit(_prefetch_task, _bc2, _job2["PATIENT_ID"])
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

    del retccl_model
    gc.collect()
    print(
        f"Step A complete (mode: {FEATURES_MODE}): {done_n}/{len(_job_items)} slides ready in {feature_dir} "
        f"| failed: {len(_failed)}",
        flush=True,
    )
    if _failed:
        print("failed slides (retried on next run):", ", ".join(_failed[:10]), flush=True)
    return (feature_dir,)


@app.cell
def _(CFG, DO, clini_path, feature_dir, out_reg, reg_dir, slide_path):
    # ---- Step B1: Site-aware 5-fold splits, saved to `folds.pt` ----
    mo.stop(
        not (DO["regression"] or DO["classification"]),
        mo.md("Both training arms disabled; skipping fold construction."),
    )
    _torch = __import__("torch")
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    if str(reg_dir) not in sys.path:
        sys.path.insert(0, str(reg_dir))
    from marugoto.mil.data import get_cohort_df

    df = get_cohort_df(clini_path, slide_path, feature_dir, CFG.target_label)
    patient_df = df.groupby("PATIENT").first().reset_index()

    # Polling the shared partition instead of building folds here: every model in the project sees
    # the same patients in the same roles (docs/EVALUATION_PROTOCOL.md). Signature, loss, optimizer
    # and hyperparameters below remain exactly Nahhas et al.'s.
    from mmf_tmb.splits import load as _load_splits, fold_map as _fold_map
    _splits = _load_splits(CFG.split_file)
    _fmap = _fold_map(_splits)
    _before = len(patient_df)
    patient_df = patient_df[patient_df["PATIENT"].isin(list(_fmap))].reset_index(drop=True)
    print(
        f"Track D: kept {len(patient_df)} development patients, dropped "
        f"{_before - len(patient_df)} (validation, external, or unlabelled)",
        flush=True,
    )
    _assign = patient_df["PATIENT"].map(_fmap).to_numpy()
    folds = tuple(
        (np.flatnonzero(_assign != k), np.flatnonzero(_assign == k)) for k in range(CFG.n_splits)
    )
    eff_splits = len(folds)   # downstream cells use this name; Track D always has all 5

    from mmf_tmb import tracking as _trk
    _trk.start(f"camil-{__import__('os').environ.get('SLURM_JOB_ID', 'local')}", fold="all", config={
        "architecture": "CAMIL (attention-MIL + auxiliary classifier)",
        "features": "RETCCL ResNet50 2048-d", "lr": CFG.lr,
        "batch_patients": CFG.batch_size_patients, "n_splits": CFG.n_splits,
        "seed": CFG.fold_seed, "split_file": str(CFG.split_file)})

    _torch.save(folds, out_reg / "folds.pt")
    for k, (tr, te) in enumerate(folds):
        n_h = int((patient_df.iloc[te][CFG.binary_label] == "TMBH").sum())
        print(f"fold {k}: train={len(tr)} test={len(te)} (TMBH in test: {n_h})", flush=True)
    return (eff_splits,)


@app.cell
def _(
    CFG,
    DO,
    clini_path,
    eff_splits,
    feature_dir,
    out_reg,
    reg_dir,
    slide_path,
):
    # ---- Step B2: KatherLab `marugoto.mil crossval` (v1.0.0-regression tag) ----
    mo.stop(not DO["regression"], mo.md("Step B disabled in the form."))
    done_folds = sorted(p.name for p in out_reg.glob("fold-*") if (p / "patient-preds.csv").is_file())
    print(f"Regression crossval resume: {len(done_folds)} fold dirs already complete", flush=True)

    # marugoto.mil crossval signature (v1.0.0-regression helpers.categorical_crossval_):
    #   crossval(clini_excel, slide_csv, feature_dir, output_path, *, target_label,
    #            binary_label=None, ..., n_splits=5)  -> paths are POSITIONAL, flags use underscores.
    # --categories [] is required because the regression path never infers categories
    # (info['categories'] = list(None) would raise); folds come from folds.pt written by Step B1.
    run(
        [
            sys.executable,
            "-m",
            "marugoto.mil",
            "crossval",
            str(clini_path),
            str(slide_path),
            str(feature_dir),
            str(out_reg),
            "--target_label",
            CFG.target_label,
            "--binary_label",
            CFG.binary_label,
            "--n_splits",
            str(eff_splits),
            "--categories",
            "[]",
        ],
        cwd=reg_dir,
        extra_env={"PYTHONPATH": str(reg_dir)},
        timeout=None,
    )
    print("CAMIL regression crossval done:", out_reg, flush=True)
    _reg_cv_done = True
    return _reg_cv_done


@app.cell
def _(
    CFG,
    DO,
    clini_path,
    cls_dir,
    eff_splits,
    feature_dir,
    out_cls,
    out_reg,
    slide_path,
):
    # ---- Step C: KatherLab `marugoto.mil crossval` (v1.0.0-classification tag on TMBH/TMBL) ----
    mo.stop(not DO["classification"], mo.md("Step C disabled in the form."))
    # always refresh: a folds.pt left by an earlier run indexes a different cohort size, and
    # marugoto happily applies it, producing empty DataLoaders instead of an error about folds
    if (out_reg / "folds.pt").is_file():
        shutil.copy2(out_reg / "folds.pt", out_cls / "folds.pt")

    # classification tag signature (helpers.categorical_crossval_):
    #   crossval(clini_table, slide_csv, feature_dir, output_path, *, target_label,
    #            ..., n_splits=5)  -> paths are POSITIONAL, flags use underscores
    run(
        [
            sys.executable,
            "-m",
            "marugoto.mil",
            "crossval",
            str(clini_path),
            str(slide_path),
            str(feature_dir),
            str(out_cls),
            "--target_label",
            CFG.binary_label,
            "--n_splits",
            str(eff_splits),
        ],
        cwd=cls_dir,
        extra_env={"PYTHONPATH": str(cls_dir)},
        timeout=None,
    )
    print("CAMIL classification crossval done:", out_cls, flush=True)
    _cls_cv_done = True
    return _cls_cv_done


@app.cell
def _(CFG, DO, WORK, eval_path, out_cls, out_reg, _reg_cv_done, _cls_cv_done):
    # ---- Step E1: Nahhas et al. 2024 Statistics Protocol (Median Ensemble + Pearson + AUROC + DeLong) ----
    mo.stop(
        not (DO["regression"] or DO["classification"]),
        mo.md("No training arms selected."),
    )
    from scipy import stats as st
    from sklearn.metrics import roc_auc_score

    def load_reg_arm(out_dir, target_label):
        frames = []
        for fold in sorted(out_dir.glob("fold-*")):
            f = fold / "patient-preds.csv"
            if f.exists():
                frames.append(pd.read_csv(f))
        if not frames:
            mo.stop(
                True,
                mo.md(
                    f"**Waiting for training outputs; nothing to evaluate yet.** No "
                    f"`fold-*/patient-preds.csv` under `{out_dir}`.\n\n"
                    "These files are written by the fold-training step, which runs after Step A "
                    "feature extraction finishes (hours). This panel is a placeholder until then. "
                    "re-run this cell once training has completed."
                ),
            )
        allp = pd.concat(frames, ignore_index=True)
        ens = (
            allp.groupby("PATIENT", as_index=False)
            .agg({target_label: "first", "pred": "median"})
        )
        return allp, ens

    def load_cls_arm(out_dir):
        frames = []
        for fold in sorted(out_dir.glob("fold-*")):
            f = fold / "patient-preds.csv"
            if f.exists():
                df_f = pd.read_csv(f)
                score_col = (
                    f"{CFG.binary_label}_TMBH"
                    if f"{CFG.binary_label}_TMBH" in df_f.columns
                    else ("pred" if "pred" in df_f.columns else df_f.columns[-1])
                )
                df_f = df_f.rename(columns={score_col: "pred_cls"})
                frames.append(df_f[["PATIENT", "pred_cls"]])
        if not frames:
            mo.stop(
                True,
                mo.md(
                    f"**Waiting for classification outputs.** No `fold-*/patient-preds.csv` "
                    f"under `{out_dir}` yet. Re-run after the classification arm finishes."
                ),
            )
        allp = pd.concat(frames, ignore_index=True)
        return allp.groupby("PATIENT", as_index=False).agg({"pred_cls": "median"})

    tgt = CFG.target_label
    _, reg = load_reg_arm(out_reg, tgt)
    rows = {
        "n_patients": int(len(reg)),
        "pearson_r": float(st.pearsonr(reg[tgt], reg["pred"])[0]),
        "pearson_p": float(st.pearsonr(reg[tgt], reg["pred"])[1]),
        "spearman": float(st.spearmanr(reg[tgt], reg["pred"])[0]),
        "r2_ols": float(np.corrcoef(reg[tgt], reg["pred"])[0, 1] ** 2),
        "mae_mut_per_mb": float(np.abs(reg[tgt] - reg["pred"]).mean()),
    }
    y_cut = (reg[tgt] >= 10).astype(int)
    y_med = (reg[tgt] >= reg[tgt].median()).astype(int)
    if y_cut.nunique() > 1:
        rows["auroc_cutoff10"] = float(roc_auc_score(y_cut, reg["pred"]))
    if y_med.nunique() > 1:
        rows["auroc_median"] = float(roc_auc_score(y_med, reg["pred"]))

    fold_aucs = []
    for fold in sorted(out_reg.glob("fold-*")):
        f = fold / "patient-preds.csv"
        if f.exists():
            _d = pd.read_csv(f)
            _yb = (_d[tgt] >= 10).astype(int)
            if _yb.nunique() > 1:
                fold_aucs.append(float(roc_auc_score(_yb, _d["pred"])))
    if fold_aucs:
        rows["auroc_cutoff10_fold_mean"] = float(np.mean(fold_aucs))
        rows["auroc_cutoff10_fold_ci95"] = json.dumps(
            [float(np.percentile(fold_aucs, 2.5)), float(np.percentile(fold_aucs, 97.5))]
        )

    if DO["classification"] and any(out_cls.glob("fold-*/patient-preds.csv")):
        cls_ens = load_cls_arm(out_cls)
        merged = reg.merge(cls_ens, on="PATIENT", how="inner")
        y_m = (merged[tgt] >= 10).astype(int).values
        if len(np.unique(y_m)) > 1:
            auc_r, auc_c, z, p = delong_pvalue(
                y_m, merged["pred"].values, merged["pred_cls"].values
            )
            rows.update(
                {
                    "delong_auc_reg": auc_r,
                    "delong_auc_cls": auc_c,
                    "delong_z": z,
                    "delong_p_raw": p,
                    "delong_p_bonferroni_x3": min(1.0, p * 3),
                    "significant_at_alpha_0.0167": bool(p * 3 < CFG.alpha_bonferroni),
                }
            )
        merged.to_csv(WORK / "patient_ensemble_predictions.csv", index=False)
    else:
        reg.to_csv(WORK / "patient_ensemble_predictions.csv", index=False)

    eval_df = pd.DataFrame([rows])
    eval_df.to_csv(eval_path, index=False)
    eval_df
    return cls_ens, merged, reg


@app.cell
def _(DO, WORK, feature_dir, fs, jobs, out_reg, reg_dir, slides_path):
    # ---- Step D (optional): Attention Heatmaps directly from .h5 coords + Drive thumbnail.jpg ----
    mo.stop(not DO["heatmaps"], mo.md("Step D disabled in the form."))
    import torch
    from fastai.learner import load_learner

    if str(reg_dir) not in sys.path:
        sys.path.insert(0, str(reg_dir))

    heat_out = WORK / "heatmaps"
    heat_out.mkdir(exist_ok=True)
    models_pkl = sorted(out_reg.glob("fold-*/export.pkl"))
    mo.stop(not models_pkl, mo.md("No export.pkl found in camil_reg. Run Step B first."))

    learn = load_learner(models_pkl[0], cpu=not torch.cuda.is_available())
    mil_model = learn.model.eval()
    encoder_mod = mil_model.encoder
    attention_mod = mil_model.attention
    dev = next(mil_model.parameters()).device

    rendered_Previews = []
    for _barcode, _job in list(jobs.items())[:3]:
        _pid = _job["PATIENT_ID"]
        h5_file = feature_dir / f"{_barcode}.h5"
        if not h5_file.is_file():
            continue
        with h5py.File(h5_file, "r") as hf:
            feats = torch.from_numpy(hf["feats"][:]).float().to(dev)
            coords = hf["coords"][:]

        with torch.no_grad():
            emb = encoder_mod(feats.unsqueeze(0))
            att_raw = attention_mod(emb).squeeze().cpu().numpy()

        # 1% - 99% quantile scaling (highres-WSI-heatmaps convention)
        lo, hi = np.quantile(att_raw, 0.01), np.quantile(att_raw, 0.99)
        att_norm = np.clip((att_raw - lo) / max(hi - lo, 1e-9), 0.0, 1.0)

        meta = json.loads(
            read_remote_bytes(fs, slides_path / _pid / "slide_meta.json").decode("utf-8")
        )
        thumb_rgb = np.asarray(
            Image.open(
                io.BytesIO(read_remote_bytes(fs, slides_path / _pid / "thumbnail.jpg"))
            ).convert("RGB")
        )
        th, tw = thumb_rgb.shape[:2]
        sx, sy = meta["width0"] / float(tw), meta["height0"] / float(th)
        step_px = max(3, int(round(meta["step0"] * 2 / sx)))

        grid = np.zeros((th, tw), dtype=np.float32)
        cnt = np.zeros((th, tw), dtype=np.float32)
        for (x0, y0), val in zip(coords, att_norm):
            px, py = int(round(x0 / sx)), int(round(y0 / sy))
            grid[py : py + step_px, px : px + step_px] += float(val)
            cnt[py : py + step_px, px : px + step_px] += 1.0
        mask = cnt > 0
        grid[mask] /= cnt[mask]
        heat_rgb = (plt.get_cmap("magma")(grid)[..., :3] * 255).astype(np.uint8)
        overlay = thumb_rgb.copy()
        overlay[mask] = (0.45 * thumb_rgb[mask] + 0.55 * heat_rgb[mask]).astype(np.uint8)

        out_img_path = heat_out / f"{_pid}_{_barcode}_camil_reg_attention.jpg"
        Image.fromarray(overlay).save(out_img_path, quality=92)
        rendered_Previews.append(mo.vstack([mo.md(f"**{_pid}** (`{_barcode}`)"), mo.image(Image.fromarray(overlay), width=360)]))

    mo.hstack(rendered_Previews) if rendered_Previews else mo.md("No heatmaps rendered.")
    return


@app.cell
def _(CFG, DO, WORK, eval_path, fs, out_path):
    # ---- Step E2: Upload config, tables, fold predictions, models & heatmaps to destination Drive folder ----
    mo.stop(not DO["upload"], mo.md("Step E disabled in the form."))
    ensure_dir(fs, out_path)

    upload_bytes(
        fs,
        json.dumps(
            {
                "config": asdict(CFG),
                "fingerprint": CFG.fingerprint(),
                "refs": PAPER_REFS,
            },
            indent=2,
            default=str,
        ).encode(),
        out_path / "replication_config.json",
    )

    for local_f, remote_name in [
        (WORK / "clini_table.csv", "clini_table.csv"),
        (WORK / "slide.csv", "slide.csv"),
        (WORK / "patient_ensemble_predictions.csv", "patient_ensemble_predictions.csv"),
        (eval_path, "eval_summary.csv"),
    ]:
        if local_f.is_file():
            upload_file(fs, local_f, out_path / remote_name)

    for _arm in ("camil_reg", "camil_cls"):
        base = WORK / _arm
        if not base.is_dir():
            continue
        if (base / "folds.pt").is_file():
            upload_file(fs, base / "folds.pt", out_path / _arm / "folds.pt")
        for fold_dir in sorted(base.glob("fold-*")):
            for item_path in sorted(fold_dir.iterdir()):
                if item_path.is_file():
                    upload_file(
                        fs,
                        item_path,
                        out_path / _arm / fold_dir.name / item_path.name,
                    )

    heat_dir = WORK / "heatmaps"
    if heat_dir.is_dir():
        for h_file in sorted(heat_dir.glob("*.jpg")):
            upload_file(fs, h_file, out_path / "heatmaps" / h_file.name)

    print(f"All experiment artifacts uploaded to: {out_path}", flush=True)
    return


@app.cell
def tile_worker_module(CFG, WORK, e2e_dir):
    # ---- Tile worker module: decode -> Canny -> Macenko in worker processes (spawn-safe, no torch) ----
    WORKER_PATH = WORK / "_retccl_tile_worker.py"

    _WORKER_SRC = '''"""Spawn-safe tile worker for the RetCCL feature pipeline (no torch in workers)."""
    import numpy as np

    _G = {}


    def worker_init(init):
        import sys

        e2e_dir_str, tmpl_rgb, tile_px, fov_mode, canny_reject, macenko_norm = init
        sys.path.insert(0, e2e_dir_str)
        import stainNorm_Macenko
        import stain_utils as _ut

        normalizer = stainNorm_Macenko.Normalizer()
        normalizer.fit(tmpl_rgb)

        _G["ut"] = _ut
        _G["sm"] = stainNorm_Macenko
        _G["normalizer"] = normalizer
        _G["tile_px"] = int(tile_px)
        _G["fov_mode"] = str(fov_mode)
        _G["canny_reject"] = bool(canny_reject)
        _G["macenko_norm"] = bool(macenko_norm)


    def _canny_keep(patch):
        import cv2

        edge = cv2.Canny(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY), 40, 100)
        return int(np.count_nonzero(edge)) > 2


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
        """(tar_path, force_keep, rec) -> (patch | None, x, y).

        rec, direct mode: (x, y, tar_offset, tar_nbytes)
        rec, stitch mode: ((qr, qc, off, nb, tx, ty), ...) present quad members in canonical order
        Returns patch=None when Canny rejects the tile (unless force_keep).
        """
        import io

        from PIL import Image
        import cv2

        tar_path_str, force_keep, rec = task
        tile_px = _G["tile_px"]

        with open(tar_path_str, "rb") as tar_f:
            if _G["fov_mode"] == "stitch_2x2_to_256um":
                canvas = np.full((512, 512, 3), 255, dtype=np.uint8)
                x0 = y0 = None
                for qr, qc, off, nb, tx, ty in rec:
                    tar_f.seek(int(off))
                    tile_rgb = np.asarray(
                        Image.open(io.BytesIO(tar_f.read(int(nb)))).convert("RGB")
                    )
                    br, bc = (qr // 2) * 2, (qc // 2) * 2
                    dy, dx = (qr - br) * 256, (qc - bc) * 256
                    canvas[dy : dy + 256, dx : dx + 256] = tile_rgb
                    if x0 is None:
                        x0 = max(0, tx - dx * 2)
                        y0 = max(0, ty - dy * 2)
                patch = cv2.resize(canvas, (tile_px, tile_px), interpolation=cv2.INTER_AREA)
            else:
                x, y, off, nb = rec
                tar_f.seek(int(off))
                tile_rgb = np.asarray(
                    Image.open(io.BytesIO(tar_f.read(int(nb)))).convert("RGB")
                )
                patch = cv2.resize(tile_rgb, (tile_px, tile_px), interpolation=cv2.INTER_AREA)
                x0, y0 = int(x), int(y)

        if not force_keep and _G["canny_reject"] and not _canny_keep(patch):
            return (None, x0, y0)
        if not force_keep and _G["macenko_norm"]:
            patch = _normalize(patch)
        return (patch, x0, y0)
    '''

    WORKER_PATH.write_text(_WORKER_SRC)

    _tmpl_bgr = cv2.imread(str(e2e_dir / "normalization_template.jpg"))
    if _tmpl_bgr is None:
        raise FileNotFoundError(f"Missing normalization_template.jpg in {e2e_dir}")
    _tmpl_rgb = cv2.cvtColor(_tmpl_bgr, cv2.COLOR_BGR2RGB)
    WORKER_INIT_ARGS = (
        str(e2e_dir),
        _tmpl_rgb,
        CFG.tile_px,
        CFG.fov_mode,
        CFG.canny_reject,
        CFG.macenko_norm,
    )
    print(f"tile worker module written -> {WORKER_PATH}", flush=True)
    return (WORKER_INIT_ARGS,)


@app.cell
def _(cls_ens, merged, out_cls, out_reg, reg):
    def delong_pvalue_fixed(y_true, scores_a, scores_b):
        """Exact paired two-tailed DeLong test preserving patient alignment (no sorting of vr/vf)."""
        from scipy.stats import norm

        y = np.asarray(y_true, dtype=int)
        sa = np.asarray(scores_a, dtype=np.float64)
        sb = np.asarray(scores_b, dtype=np.float64)
        pos = y == 1
        neg = y == 0
        m, n = int(pos.sum()), int(neg.sum())

        def _placements(s):
            x = s[pos][:, None]  # preserves original patient order!
            z = s[neg][None, :]
            mat = (x > z).astype(np.float64) + 0.5 * (x == z).astype(np.float64)
            v10 = mat.mean(axis=1)  # length m, aligned by patient
            v01 = mat.mean(axis=0)  # length n, aligned by patient
            return float(v10.mean()), v10, v01

        auc_a, v10_a, v01_a = _placements(sa)
        auc_b, v10_b, v01_b = _placements(sb)

        s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1) / m
        s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1) / n
        s_cov = s10 + s01
        var_diff = float(s_cov[0, 0] + s_cov[1, 1] - 2.0 * s_cov[0, 1])

        z_stat = (auc_a - auc_b) / np.sqrt(max(var_diff, 1e-12))
        return auc_a, auc_b, float(z_stat), float(2.0 * norm.sf(abs(z_stat)))

    # Quick diagnostic to explain the 0.5705 vs 0.5306 gap:
    print("n_reg:", len(reg), "| n_cls:", len(cls_ens), "| n_merged:", len(merged))
    print("reg folds:", sorted(p.name for p in out_reg.glob("fold-*/patient-preds.csv")))
    print("cls folds:", sorted(p.name for p in out_cls.glob("fold-*/patient-preds.csv")))
    return


@app.cell
def _(CFG, WORK, fs, feature_dir, remote_features_path, reg_dir):
    # ---- Step F: Track D final stage. Refit on ALL development, early-stop on the 141 validation
    # patients, then score the 238 held-out CPTAC patients exactly once. Model selection never
    # touches CPTAC; the shared evaluation module does the scoring so every model reports the same metrics. ----
    import os as _os
    mo.stop(_os.environ.get("UTERUS_STAGE", "train") != "train",
            mo.md("Step F (final external score) runs only in the train stage."))
    import json as _json
    import numpy as _np
    import polars as _pl
    from sklearn.preprocessing import MinMaxScaler as _MMS
    import sys as _sys
    if str(reg_dir) not in _sys.path:
        _sys.path.insert(0, str(reg_dir))
    from mmf_tmb.cohort import build_trackd as _btd, to_clini_slide as _tcs
    from mmf_tmb import evaluation as _eval
    from marugoto.mil.data import get_cohort_df as _gcd
    from marugoto.mil._mil import train as _mtrain, deploy as _mdeploy

    _split = _pl.read_csv(CFG.split_file, infer_schema_length=10000, schema_overrides={"fold": _pl.Int64})
    _index = _pl.read_parquet(_os.environ.get("UTERUS_INDEX_FILE",
                              str(WORK.parent.parent / "manifests" / "dataset_index.parquet")))
    _dev, _val, _ext = _btd(_split, _index)
    _val_ids = set(_val["PATIENT"].to_list())

    # bring every role's features local (dev cached by Step A; pull validation + external)
    _need = _pl.concat([_dev, _val, _ext])
    _pulled = 0
    for _bc in _need["FILENAME"].to_list():
        _lh = feature_dir / f"{_bc}.h5"
        if not _lh.is_file() and remote_exists(fs, remote_features_path / f"{_bc}.h5"):
            download_from_storage(fs, remote_features_path / f"{_bc}.h5", _lh)
            _pulled += 1
    print(f"[Step F] features local for {_need.height} slides (pulled {_pulled})", flush=True)

    _final = WORK / "final"; _final.mkdir(exist_ok=True)
    _clini_fit, _slide_fit = _tcs(_pl.concat([_dev, _val]))
    _clini_ext, _slide_ext = _tcs(_ext)
    _cf, _sf = _final / "clini_fit.csv", _final / "slide_fit.csv"
    _ce, _se = _final / "clini_ext.csv", _final / "slide_ext.csv"
    _clini_fit.write_csv(_cf); _slide_fit.write_csv(_sf)
    _clini_ext.write_csv(_ce); _slide_ext.write_csv(_se)

    _df_fit = _gcd(_cf, _sf, feature_dir, CFG.target_label)
    _df_ext = _gcd(_ce, _se, feature_dir, CFG.target_label)
    # MinMax exactly as the crossval: fit on development only, never on validation/external
    _dev_tmb = _df_fit[~_df_fit.PATIENT.isin(list(_val_ids))][CFG.target_label].to_numpy().reshape(-1, 1)
    _scaler = _MMS().fit(_dev_tmb)
    _df_fit[CFG.target_label] = _scaler.transform(_df_fit[CFG.target_label].to_numpy().reshape(-1, 1))
    _valid_idxs = _df_fit.PATIENT.isin(list(_val_ids))
    print(f"[Step F] refit train={int((~_valid_idxs).sum())} valid={int(_valid_idxs.sum())} "
          f"external={len(_df_ext)}", flush=True)

    _learn = _mtrain(bags=_df_fit.slide_path.values,
                     targets=_df_fit[CFG.target_label].to_numpy().reshape(-1, 1),
                     add_features=[], valid_idxs=_valid_idxs,
                     n_epoch=CFG.n_epoch, path=_final)
    try:
        _learn.load("best_valid")  # restore the validation-selected epoch (early stopping)
    except Exception as _e:
        print(f"[Step F] best_valid load fell back to final epoch: {_e}", flush=True)
    _learn.target_label = CFG.target_label
    _learn.cat_labels, _learn.cont_labels = [], []
    _learn.export()

    # score CPTAC once with the validation-selected model
    _df_ext_sc = _df_ext.copy()
    _df_ext_sc[CFG.target_label] = _scaler.transform(_df_ext[CFG.target_label].to_numpy().reshape(-1, 1))
    _preds = _mdeploy(test_df=_df_ext_sc, learn=_learn, target_label=CFG.target_label)
    _preds["pred"] = _scaler.inverse_transform(_preds["pred"].to_numpy().reshape(-1, 1))
    _preds.to_csv(_final / "cptac_patient_preds.csv", index=False)

    _tmb_map = dict(zip(_ext["PATIENT"].to_list(), _ext["TMB"].to_list()))
    _ev_df = _pl.DataFrame({"patient_id": _preds["PATIENT"].astype(str).to_list(),
                            "y_true": [_tmb_map[pt] for pt in _preds["PATIENT"].to_list()],
                            "y_score": _preds["pred"].astype(float).to_list()})
    _ev, _missing = _eval.evaluate(_ev_df, _eval.load_splits(CFG.split_file), role="external_test")
    _payload = {"model": "CAMIL", "role": "external_test",
                "patients_missing_predictions": _missing, **_ev.as_dict()}
    (_final / "external_metrics.json").write_text(_json.dumps(_payload, indent=2))
    print("[Step F] CPTAC external metrics:", _json.dumps(_ev.metrics), flush=True)

    _rem_final = remote_features_path.parent / "final"
    ensure_dir(fs, _rem_final)
    upload_file(fs, _final / "external_metrics.json", _rem_final / "external_metrics.json")
    upload_file(fs, _final / "cptac_patient_preds.csv", _rem_final / "cptac_patient_preds.csv")
    from mmf_tmb import tracking as _trk
    _trk.start(f"camil-final-{_os.environ.get('SLURM_JOB_ID', 'local')}",
               config={"stage": "final", "split_file": str(CFG.split_file)})
    _trk.log({f"external_{k}": v for k, v in _ev.metrics.items() if isinstance(v, (int, float))})
    _trk.finish()
    return


if __name__ == "__main__":
    app.run()
