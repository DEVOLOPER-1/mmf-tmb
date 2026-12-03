# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "universal-pathlib==0.3.10",
#     "gdrive-fsspec==0.4.1",
#     "polars",
#     "pyarrow",
#     "numpy",
#     "pillow",
#     "opencv-python-headless",
#     "openslide-python",
#     "openslide-bin",
#     "wsidicom",
#     "idc-index",
#     "pydicom",
#     "tqdm==4.70.1",
#     "fsspec==2026.9.0",
#     "google-api-python-client==2.201.0",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])

with app.setup:
    import gc
    import hashlib
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import io
    import json
    import os
    import random
    import shutil
    import socket
    import subprocess
    import tarfile
    import tempfile
    import time
    import urllib.error
    import urllib.request
    import uuid
    import zipfile
    from collections import Counter
    from dataclasses import asdict, dataclass
    from pathlib import Path
    from textwrap import dedent
    # Add these imports inside your existing `with app.setup:` block (or let the functions import them)
    from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload, MediaIoBaseUpload

    # Explicit path -> Google Drive file/folder ID cache (completely bypasses fsspec's broken dircache)
    DRIVE_ID_CACHE: dict[str, str] = {}
    DRIVE_PREWARMED_PARENTS: set[str] = set()
    # googleapiclient/httplib2 is NOT thread-safe: one shared service object used from several
    # slide workers corrupts the TLS stream and hangs. Every Drive call takes this lock.
    DRIVE_LOCK = threading.RLock()

    # httplib2 uses the global default timeout (None = block forever). A stalled TLS read was
    # what left the notebook "running" indefinitely, so make every socket fail fast and let
    # retry_fs_op retry it.
    socket.setdefaulttimeout(120)

    if os.environ.get("SLURM_JOB_ID"):
        # IPv6 egress is blackholed on MOHESR-HPC compute nodes; resolve IPv4 only so tools
        # fail over instead of hanging on an AAAA record.
        _orig_getaddrinfo = socket.getaddrinfo

        def _ipv4_getaddrinfo(host, port, family=0, *a, **kw):
            return _orig_getaddrinfo(host, port, socket.AF_INET, *a, **kw)

        socket.getaddrinfo = _ipv4_getaddrinfo

    # Cap native thread pools so single-process tiling stays lightweight in container RAM
    os.environ["POLARS_MAX_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    import cv2
    import fsspec
    import marimo as mo
    import numpy as np
    import openslide
    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    from tqdm import tqdm
    from upath import UPath

    cv2.setNumThreads(1)

    @dataclass(frozen=True)
    class TilingConfig:
        """Every knob of the tiling / QC pipeline. Geometry, encoding and the tumor filter
        choose the output folder name; the full fingerprint is stored with every slide."""

        # ---- tile geometry (the choice that matters for model compatibility) ----
        tile_px: int = 256  # stored tile edge in pixels
        target_mpp: float = 0.5  # microns / pixel (= 20x); 40x slides are area-downsampled
        jpeg_quality: int = 95
        # ---- slide-level tissue mask (CLAM-style: Otsu on HSV saturation) ----
        thumb_max_px: int = 2048  # 2048 bounds RAM while keeping ~7-10 px per tile cell
        median_blur_ksize: int = 7  # odd
        close_ksize: int = 5
        sat_floor: int = 8  # never let Otsu pick a threshold below this (0-255 scale)
        min_component_tiles: float = 0.25  # drop mask blobs smaller than this many tiles
        candidate_min_coverage: float = 0.10  # grid cells below this are never even read
        # ---- tumor-region filter (manual annotations: Zenodo 5320076, UCEC) ----
        use_tumor_annotation: bool = True
        require_tumor_annotation: bool = False  # True: slides without a usable annotation are skipped
        min_tumor_frac: float = 0.5  # fraction of a tile footprint inside the annotated tumor outline
        tumor_annotation_source: str = "zenodo:5320076 UCEC (Loeffler & Kather 2021, CC BY 4.0)"
        # ---- tile-level QC (on the final 256 px tile, 0-255 pixel scale) ----
        tile_sat_min: int = 15  # pixel counts as tissue if saturation >= this ...
        tile_white_gray_max: int = 235  # ... and gray <= this
        min_tissue_frac: float = 0.50
        max_pen_frac: float = 0.02  # green-ink pixels
        max_dark_frac: float = 0.30  # pixels with gray < 40 (folds / debris / black ink)
        min_laplacian_var: float = 20.0  # focus; measured inside eroded tissue only
        min_edge_frac: float = 0.01  # Canny edge density
        min_gray_std: float = 6.0
        # ---- runtime only (excluded from the fingerprint) ----
        rejected_samples_per_reason: int = 8
        pipeline_version: str = "7"

        _RUNTIME = ("rejected_samples_per_reason",)

        def dir_name(self) -> str:
            base = f"tile{self.tile_px}_mpp{self.target_mpp:.2f}_jpg{self.jpeg_quality}"
            if self.use_tumor_annotation:
                return base + f"_tum{round(self.min_tumor_frac * 100):02d}"
            return base + "_notum"

        def fingerprint(self) -> str:
            d = {k: v for k, v in asdict(self).items() if k not in self._RUNTIME}
            return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]

    REJECT_REASONS = (
        "non_tumor",
        "background",
        "pen_marker",
        "dark_artifact",
        "blur",
        "low_texture",
        "low_contrast",
    )

    # ------------------------------------------------------------------
    # DICOM WSI adapter. CPTAC slides exist only as DICOM (IDC), and
    # OpenSlide cannot open them. This class exposes the *same* attribute
    # surface as openslide.OpenSlide so every geometry/tiling function
    # below stays byte-identical between SVS and DICOM sources.
    # ------------------------------------------------------------------
    class DicomSlide:
        """Minimal OpenSlide-compatible facade over wsidicom.WsiDicom."""

        def __init__(self, path, cache_mb: int = 512):
            from wsidicom import WsiDicom

            _p = Path(path)
            if _p.is_file() and _p.suffix.lower() == ".dcm":
                _p = _p.parent
            self._slide = WsiDicom.open(str(_p))
            _levels = list(self._slide.levels)
            if not _levels:
                raise ValueError(f"no DICOM levels found under {_p}")
            self.level_count = len(_levels)
            self.level_dimensions = [
                (int(l.size.width), int(l.size.height)) for l in _levels
            ]
            sp = _levels[0].pixel_spacing
            mpp_x = float(getattr(sp, "width", 0) or 0) * 1000.0
            mpp_y = float(getattr(sp, "height", 0) or 0) * 1000.0
            self.dimensions = self.level_dimensions[0]
            self.level_downsamples = [
                max(1.0, self.dimensions[0] / max(1, w)) for (w, _h) in self.level_dimensions
            ]
            self.properties = {
                openslide.PROPERTY_NAME_MPP_X: f"{mpp_x:.10g}",
                openslide.PROPERTY_NAME_MPP_Y: f"{mpp_y:.10g}",
                openslide.PROPERTY_NAME_VENDOR: "dicom-wsi",
                openslide.PROPERTY_NAME_OBJECTIVE_POWER: "",
            }

        def get_best_level_for_downsample(self, downsample: float) -> int:
            best = 0
            for i, d in enumerate(self.level_downsamples):
                if d <= downsample + 1e-9:
                    best = i
            return best

        def read_region(self, location, level: int, size):
            return self._slide.read_region(location, level, size).convert("RGBA")

        def get_thumbnail(self, size):
            return self._slide.read_thumbnail(size)

        def close(self):
            try:
                self._slide.close()
            except Exception:
                pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()
            return False

    DICOM_SUFFIXES = {".dcm", ".dicom"}
    SLIDE_SUFFIXES = {".svs", ".ndpi", ".tiff", ".tif", ".mrxs", ".scn", ".bif", ".vms", ".vmu", ".svslide"}



@app.function
def open_slide(path):
    """Return an OpenSlide-compatible handle, choosing the backend from the path."""
    p = Path(path)
    if p.is_dir() or p.suffix.lower() in DICOM_SUFFIXES:
        return DicomSlide(p)
    return openslide.OpenSlide(str(p))


@app.function
def slide_backend(path) -> str:
    """Which reader will handle this path: 'openslide', 'dicom', or 'unknown'."""
    p = Path(path)
    if p.is_dir() or p.suffix.lower() in DICOM_SUFFIXES:
        return "dicom"
    if p.suffix.lower() in SLIDE_SUFFIXES:
        return "openslide"
    return "unknown"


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
            with DRIVE_LOCK:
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
def gdrive_norm(fs, remote_path) -> str:
    return fs._strip_protocol(str(remote_path)).strip("/")


@app.function
def gdrive_prewarm_children(fs, parent_norm: str, parent_id: str):
    """Paginate all children of a large directory (like `slides/`) in one bulk query
    so resume checks and folder lookups do not make hundreds of individual API calls."""
    if parent_norm in DRIVE_PREWARMED_PARENTS:
        return
    page_token = None
    while True:
        res = (
            fs.srv.files()
            .list(
                q=f"'{parent_id}' in parents and trashed = false",
                fields="nextPageToken, files(id, name)",
                pageSize=1000,
                pageToken=page_token,
                spaces="drive",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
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
    """Resolve a Google Drive path to its exact Drive `id`, creating folders if requested."""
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

        # If parent is the `slides` directory, bulk-cache all 290+ patient subfolders at once
        if i > 0 and parts[i - 1] == "slides" and not is_last:
            gdrive_prewarm_children(fs, "/".join(parts[:i]), parent_id)

        if cur_path in DRIVE_ID_CACHE:
            parent_id = DRIVE_ID_CACHE[cur_path]
            continue

        # Parent was listed in full and this child is not in it -> it does not exist.
        if "/".join(parts[:i]) in DRIVE_PREWARMED_PARENTS and not create_dir:
            return None

        escaped = part.replace("\\", "\\\\").replace("'", "\\'")
        mime_filter = (
            " and mimeType = 'application/vnd.google-apps.folder'" if want_dir else ""
        )
        q = f"'{parent_id}' in parents and name = '{escaped}' and trashed = false{mime_filter}"
        res = (
            fs.srv.files()
            .list(
                q=q,
                fields="files(id, name)",
                pageSize=10,
                spaces="drive",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        files = res.get("files", [])
        if files:
            item_id = files[0]["id"]
            DRIVE_ID_CACHE[cur_path] = item_id
            parent_id = item_id
        elif create_dir and ((not is_last) or is_dir):
            # Only create when the caller asked for it. Read-only lookups (resume checks,
            # remote_exists) used to land here and silently mkdir every missing slide folder,
            # which is what littered Drive with empty folders.
            meta = {
                "name": part,
                "mimeType": "application/vnd.google-apps.folder",
                "parents": [parent_id],
            }
            created = (
                fs.srv.files()
                .create(body=meta, fields="id", supportsAllDrives=True)
                .execute()
            )
            item_id = created["id"]
            DRIVE_ID_CACHE[cur_path] = item_id
            parent_id = item_id
        else:
            return None

    return parent_id


@app.function
def ensure_drive_folder(fs, remote_dir):
    """Ensure a folder exists on local disk or Google Drive and cache its real Drive ID."""
    if is_local_fs(fs):
        Path(fs._strip_protocol(str(remote_dir))).mkdir(parents=True, exist_ok=True)
        return

    def _op():
        folder_id = gdrive_resolve_id(fs, remote_dir, is_dir=True, create_dir=True)
        if not folder_id:
            raise RuntimeError(f"Failed to resolve/create Drive folder: {remote_dir}")
        norm = gdrive_norm(fs, remote_dir)
        if norm.endswith("/slides"):
            gdrive_prewarm_children(fs, norm, folder_id)

    retry_fs_op(_op)


@app.function
def remote_exists(fs, remote_path) -> bool:
    if is_local_fs(fs):
        return Path(fs._strip_protocol(str(remote_path))).exists()

    def _op():
        norm = gdrive_norm(fs, remote_path)
        parent_norm = "/".join(norm.split("/")[:-1])
        # Fast negative check: if parent is prewarmed `slides` and patient folder isn't in cache, skip API call
        if parent_norm.endswith("/slides") and parent_norm in DRIVE_PREWARMED_PARENTS:
            if norm not in DRIVE_ID_CACHE:
                return False
        return gdrive_resolve_id(fs, remote_path, is_dir=False, create_dir=False) is not None

    return retry_fs_op(_op)


@app.function
def gdrive_list_all(fs, q: str, fields: str) -> list[dict]:
    """Paginate one Drive query to the end (1000 per page) under the Drive lock."""
    out, token = [], None
    while True:

        def _op(token=token):
            return (
                fs.srv.files()
                .list(
                    q=q,
                    fields=f"nextPageToken, files({fields})",
                    pageSize=1000,
                    pageToken=token,
                    spaces="drive",
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                )
                .execute(num_retries=3)
            )

        res = retry_fs_op(_op)
        out.extend(res.get("files", []))
        token = res.get("nextPageToken")
        if not token:
            return out


@app.function
def completed_slide_keys(fs, slides_path) -> set[str]:
    """Slide folders under `slides_path` that already hold slide_meta.json (the completion
    marker). Drive: two bulk queries instead of one API round-trip per slide."""
    if is_local_fs(fs):
        root = Path(fs._strip_protocol(str(slides_path)))
        if not root.is_dir():
            return set()
        return {d.name for d in root.iterdir() if (d / "slide_meta.json").is_file()}

    norm = gdrive_norm(fs, slides_path)
    folder_id = gdrive_resolve_id(fs, norm, is_dir=True, create_dir=False)
    if not folder_id:
        return set()
    gdrive_prewarm_children(fs, norm, folder_id)
    markers = gdrive_list_all(
        fs, "name = 'slide_meta.json' and trashed = false", "id, parents"
    )
    marked_parents = {par for m in markers for par in (m.get("parents") or [])}
    prefix = norm + "/"
    return {
        path[len(prefix):]
        for path, fid in DRIVE_ID_CACHE.items()
        if path.startswith(prefix) and "/" not in path[len(prefix):] and fid in marked_parents
    }


@app.function
def prune_empty_slide_folders(fs, slides_path) -> int:
    """Move EMPTY slide folders under `slides_path` to the Drive trash (recoverable).
    Cleans up the mess left by the old lookup bug. Never touches folders holding any file."""
    if is_local_fs(fs):
        root = Path(fs._strip_protocol(str(slides_path)))
        n = 0
        if root.is_dir():
            for d in root.iterdir():
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
                    n += 1
        return n

    norm = gdrive_norm(fs, slides_path)
    folder_id = gdrive_resolve_id(fs, norm, is_dir=True, create_dir=False)
    if not folder_id:
        return 0
    DRIVE_PREWARMED_PARENTS.discard(norm)
    gdrive_prewarm_children(fs, norm, folder_id)
    # Scoped to this slides/ folder's children, in batches of 40 ids. An unscoped
    # "every file in Drive" query hung for ~25 min on a large Drive.
    prefix0 = norm + "/"
    ids = [
        fid for path, fid in DRIVE_ID_CACHE.items()
        if path.startswith(prefix0) and "/" not in path[len(prefix0):]
    ]
    if not ids:
        return 0
    non_empty: set[str] = set()
    for i in range(0, len(ids), 40):
        clause = " or ".join(f"'{x}' in parents" for x in ids[i : i + 40])
        for f in gdrive_list_all(fs, f"({clause}) and trashed = false", "parents"):
            non_empty.update(f.get("parents") or [])
    prefix = norm + "/"
    n = 0
    for path, fid in list(DRIVE_ID_CACHE.items()):
        if not path.startswith(prefix) or "/" in path[len(prefix):] or fid in non_empty:
            continue
        retry_fs_op(
            lambda fid=fid: fs.srv.files()
            .update(fileId=fid, body={"trashed": True}, supportsAllDrives=True)
            .execute(num_retries=3)
        )
        DRIVE_ID_CACHE.pop(path, None)
        n += 1
    return n


@app.function
def copy_stream(src, dst, length=2 * 1024 * 1024):
    shutil.copyfileobj(src, dst, length=length)


@app.function
def upload_file(fs, local_path, remote_path):
    """Upload local_path to remote_path using Google Drive's official resumable MediaFileUpload."""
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
        from googleapiclient.http import MediaFileUpload

        norm = gdrive_norm(fs, remote_path)
        parent_norm, file_name = norm.rsplit("/", 1)
        parent_id = gdrive_resolve_id(fs, parent_norm, is_dir=True, create_dir=True)
        existing_id = gdrive_resolve_id(fs, norm, is_dir=False, create_dir=False)

        media = MediaFileUpload(
            str(local_path), chunksize=16 * 1024 * 1024, resumable=True
        )
        if existing_id:
            req = (
                fs.srv.files()
                .update(
                    fileId=existing_id,
                    media_body=media,
                    fields="id",
                    supportsAllDrives=True,
                )
            )
        else:
            req = (
                fs.srv.files()
                .create(
                    body={"name": file_name, "parents": [parent_id]},
                    media_body=media,
                    fields="id",
                    supportsAllDrives=True,
                )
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
    """Write bytes to remote_path using Google Drive's official MediaIoBaseUpload."""
    if is_local_fs(fs):
        dst_path = Path(fs._strip_protocol(str(remote_path)))
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst_path.parent / f".{dst_path.name}.tmp.{uuid.uuid4().hex[:8]}"
        tmp_dst.write_bytes(data)
        tmp_dst.replace(dst_path)
        return

    def _op():
        from googleapiclient.http import MediaIoBaseUpload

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
            req = (
                fs.srv.files()
                .update(
                    fileId=existing_id,
                    media_body=media,
                    fields="id",
                    supportsAllDrives=True,
                )
            )
        else:
            req = (
                fs.srv.files()
                .create(
                    body={"name": file_name, "parents": [parent_id]},
                    media_body=media,
                    fields="id",
                    supportsAllDrives=True,
                )
            )
        res = req.execute(num_retries=3)
        DRIVE_ID_CACHE[norm] = res["id"]

    retry_fs_op(_op)


@app.function
def download_from_drive(fs, remote_path, local_path):
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if is_local_fs(fs):
        src_path = Path(fs._strip_protocol(str(remote_path)))
        if src_path.resolve() != local_path.resolve():
            shutil.copy2(src_path, local_path)
        return

    def _op():
        from googleapiclient.http import MediaIoBaseDownload

        file_id = gdrive_resolve_id(fs, remote_path, is_dir=False, create_dir=False)
        if not file_id:
            raise FileNotFoundError(str(remote_path))
        req = fs.srv.files().get_media(fileId=file_id, supportsAllDrives=True)
        tmp_local = local_path.parent / f".{local_path.name}.tmp.{uuid.uuid4().hex[:6]}"
        try:
            with open(tmp_local, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, req, chunksize=16 * 1024 * 1024)
                done = False
                while not done:
                    _, done = downloader.next_chunk(num_retries=3)
            tmp_local.replace(local_path)
        finally:
            tmp_local.unlink(missing_ok=True)

    retry_fs_op(_op)


@app.function
def read_remote_bytes(fs, remote_path) -> bytes:
    if is_local_fs(fs):
        return Path(fs._strip_protocol(str(remote_path))).read_bytes()

    def _op():
        from googleapiclient.http import MediaIoBaseDownload

        file_id = gdrive_resolve_id(fs, remote_path, is_dir=False, create_dir=False)
        if not file_id:
            raise FileNotFoundError(str(remote_path))
        req = fs.srv.files().get_media(fileId=file_id, supportsAllDrives=True)
        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, req, chunksize=16 * 1024 * 1024)
        done = False
        while not done:
            _, done = downloader.next_chunk(num_retries=3)
        return buf.getvalue()

    return retry_fs_op(_op)


@app.function
def read_json_if_exists(fs, remote_path):
    if is_local_fs(fs):
        p = Path(fs._strip_protocol(str(remote_path)))
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text())
        except Exception:
            return None

    def _op():
        norm = gdrive_norm(fs, remote_path)
        parts = norm.split("/")
        # If checking `.../slides/<PID>/slide_meta.json`, skip immediately if `<PID>` folder isn't in prewarmed `slides/`
        if len(parts) >= 2 and parts[-2] != "slides" and "slides" in parts:
            slides_idx = parts.index("slides")
            slides_norm = "/".join(parts[: slides_idx + 1])
            pid_norm = "/".join(parts[: slides_idx + 2])
            if slides_norm in DRIVE_PREWARMED_PARENTS and pid_norm not in DRIVE_ID_CACHE:
                return None

        file_id = gdrive_resolve_id(fs, remote_path, is_dir=False, create_dir=False)
        if not file_id:
            return None
        raw = fs.srv.files().get_media(fileId=file_id, supportsAllDrives=True).execute(
            num_retries=3
        )
        return json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)

    return retry_fs_op(_op)


@app.cell
def _():
    def list_drive_children(fs, parent_id, folders_only: bool = False) -> dict:
        """List direct children of one Drive folder as {name: id}, freshly paginated from the API."""
        query = f"'{parent_id}' in parents and trashed = false"
        if folders_only:
            query += " and mimeType = 'application/vnd.google-apps.folder'"
        items, page_token = {}, None
        while True:
            res = (
                fs.srv.files()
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


    def list_slide_outputs(fs, slides_path) -> dict:
        """Return {patient_id: set(file names)} for every slide folder under slides_path
        (works for both the Google Drive and local-folder storage backends)."""
        if is_local_fs(fs):
            root = Path(slides_path)
            if not root.is_dir():
                return {}
            return {
                d.name: {p.name for p in d.iterdir() if p.is_file()}
                for d in sorted(root.iterdir())
                if d.is_dir()
            }
        slides_id = gdrive_resolve_id(fs, slides_path, is_dir=True, create_dir=False)
        if not slides_id:
            return {}
        patient_dirs = retry_fs_op(lambda: list_drive_children(fs, slides_id, folders_only=True))
        return {
            name: set(retry_fs_op(lambda did=did: list_drive_children(fs, did)))
            for name, did in tqdm(
                patient_dirs.items(), desc="Slide folder scan", unit="dir", leave=False
            )
        }


    REQUIRED_SLIDE_FILES = (
        "tiles.tar",
        "tile_index.parquet",
        "rejected_samples.tar",
        "thumbnail.jpg",
        "slide_meta.json",
    )
    return REQUIRED_SLIDE_FILES, list_drive_children, list_slide_outputs


@app.function
def md5_file(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@app.function
def download_url(
    url,
    dest,
    expected_md5=None,
    expected_size=None,
    retries=6,
    show_bar=True,
):
    """Stream an HTTP(S) file to dest with HTTP Range resume, Connection: close,
    exponential backoff, and size/MD5 verification."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        size_ok = (expected_size is None) or (dest.stat().st_size == int(expected_size))
        md5_ok = (expected_md5 is None) or (md5_file(dest) == expected_md5)
        if size_ok and md5_ok:
            return dest

    tmp = dest.parent / f".{dest.name}.part"
    for attempt in range(1, retries + 1):
        try:
            existing_bytes = tmp.stat().st_size if tmp.is_file() else 0
            if expected_size is not None and existing_bytes > int(expected_size):
                tmp.unlink(missing_ok=True)
                existing_bytes = 0

            headers = {
                "User-Agent": "tcga-ucec-pipeline/6.0",
                "Connection": "close",
            }
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as src:
                status = getattr(src, "status", 200)
                if existing_bytes > 0 and status == 206:
                    mode = "ab"
                    downloaded = existing_bytes
                else:
                    mode = "wb"
                    downloaded = 0

                content_len = int(src.headers.get("Content-Length", 0))
                total = (
                    int(expected_size)
                    if expected_size is not None
                    else ((downloaded + content_len) if content_len else None)
                )
                bar = (
                    tqdm(
                        total=total,
                        initial=downloaded,
                        unit="B",
                        unit_scale=True,
                        desc=dest.name,
                        leave=False,
                    )
                    if show_bar
                    else None
                )
                try:
                    with open(tmp, mode) as dst:
                        while True:
                            chunk = src.read(2 * 1024 * 1024)
                            if not chunk:
                                break
                            dst.write(chunk)
                            downloaded += len(chunk)
                            if bar is not None:
                                bar.update(len(chunk))
                finally:
                    if bar is not None:
                        bar.close()

            if expected_size is not None and tmp.stat().st_size != int(expected_size):
                raise RuntimeError(
                    f"Incomplete download for {dest.name}: got {tmp.stat().st_size}, expected {expected_size}"
                )
            if expected_md5 and md5_file(tmp) != expected_md5:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"MD5 mismatch for {dest.name}")
            tmp.replace(dest)
            return dest
        except Exception:
            if attempt == retries:
                raise
            sleep_s = min(30.0, (2 ** attempt) + random.uniform(0.5, 2.0))
            time.sleep(sleep_s)


@app.function
def install_gdc_client(zip_path, dest_dir) -> Path | None:
    """Unzip the gdc-client release, handle a nested zip, chmod +x, sanity-check."""
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        return None
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest_dir)
        for nested in list(dest_dir.rglob("*.zip")):
            with zipfile.ZipFile(nested) as zf:
                zf.extractall(nested.parent / nested.stem)
        hits = [p for p in dest_dir.rglob("gdc-client") if p.is_file()]
        if not hits:
            return None
        binary = hits[0]
        binary.chmod(0o755)
        out = subprocess.run(
            [str(binary), "--version"], capture_output=True, text=True, timeout=15
        )
        if out.returncode != 0:
            return None
        return binary
    except Exception:
        return None


@app.function
def gdc_download_single(
    job: dict,
    out_dir: Path,
    *,
    gdc_bin: Path | None = None,
    prefer_gdc_client: bool = True,
    gdc_processes: int = 2,
    show_bar: bool = True,
) -> Path:
    """Download a single GDC file (<out_dir>/<id>/<filename>) using gdc-client (default)
    or resumable single-stream HTTPS."""
    file_id = job["id"]
    filename = job["filename"]
    expected_size = int(job["size"])
    expected_md5 = job.get("md5")
    dest = Path(out_dir) / file_id / filename
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.is_file() and dest.stat().st_size == expected_size:
        return dest

    if prefer_gdc_client and gdc_bin is not None:
        manifest = Path(out_dir) / f"_manifest_{uuid.uuid4().hex[:8]}.txt"
        pl.DataFrame(
            [{k: job[k] for k in ("id", "filename", "md5", "size", "state")}]
        ).write_csv(manifest, separator="\t")
        cmd = [
            str(gdc_bin),
            "download",
            "-m",
            str(manifest),
            "-d",
            str(out_dir),
            "-n",
            str(max(1, min(4, gdc_processes))),
            "--retry-amount",
            "5",
            "--no-annotations",
            "--no-related-files",
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        except Exception:
            pass
        finally:
            manifest.unlink(missing_ok=True)

        if dest.is_file() and dest.stat().st_size == expected_size:
            return dest

    url = f"https://api.gdc.cancer.gov/data/{file_id}"
    return download_url(
        url,
        dest,
        expected_md5=expected_md5,
        expected_size=expected_size,
        retries=6,
        show_bar=show_bar,
    )


@app.function
def gdc_download_batch(
    rows: pl.DataFrame,
    out_dir: Path,
    *,
    gdc_bin: Path | None = None,
    prefer_gdc_client: bool = True,
    gdc_processes: int = 2,
) -> list[Path]:
    """Download a batch of small GDC files using gdc-client first, then sequentially recover
    any missing files via Range-resumable HTTPS (zero threads)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    job_list = rows.to_dicts()

    if prefer_gdc_client and gdc_bin is not None:
        manifest = out_dir / f"_manifest_{uuid.uuid4().hex[:8]}.txt"
        rows.select(["id", "filename", "md5", "size", "state"]).write_csv(
            manifest, separator="\t"
        )
        cmd = [
            str(gdc_bin),
            "download",
            "-m",
            str(manifest),
            "-d",
            str(out_dir),
            "-n",
            str(max(1, min(4, gdc_processes))),
            "--retry-amount",
            "5",
            "--no-annotations",
            "--no-related-files",
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except Exception:
            pass
        finally:
            manifest.unlink(missing_ok=True)

    for j in job_list:
        p = out_dir / j["id"] / j["filename"]
        if not p.is_file() or p.stat().st_size != int(j["size"]):
            gdc_download_single(
                j,
                out_dir,
                gdc_bin=None,
                prefer_gdc_client=False,
                show_bar=False,
            )

    return [out_dir / j["id"] / j["filename"] for j in job_list]


@app.function
def is_axis_rect(arr) -> bool:
    xs, ys = arr[:, 0], arr[:, 1]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    if not (x1 > x0 and y1 > y0):
        return False
    tol = 1e-3 * max(1.0, x1 - x0)
    on_x = (np.abs(xs - x0) <= tol) | (np.abs(xs - x1) <= tol)
    on_y = (np.abs(ys - y0) <= tol) | (np.abs(ys - y1) <= tol)
    return bool(np.all(on_x) and np.all(on_y))


@app.function
def parse_annotation_csv(text: str) -> dict:
    blocks, cur = [], None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.lower().startswith("x_base"):
            cur = []
            blocks.append(cur)
            continue
        if cur is None:
            raise ValueError("coordinate row before the X_base header")
        a, b = line.split(",")[:2]
        cur.append((float(a), float(b)))

    outlines, tile_boxes = [], []
    for blk in blocks:
        if len(blk) < 3:
            continue
        arr = np.asarray(blk, dtype=np.float64)
        if len(blk) == 4 and is_axis_rect(arr):
            tile_boxes.append(
                [arr[:, 0].min(), arr[:, 1].min(), arr[:, 0].max(), arr[:, 1].max()]
            )
        else:
            outlines.append(arr)
    if not outlines and tile_boxes:
        outlines = [
            np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
            for x0, y0, x1, y1 in tile_boxes
        ]
    return {
        "outlines": outlines,
        "tile_boxes": np.asarray(tile_boxes, dtype=np.float64).reshape(-1, 4),
        "n_points": int(sum(len(b) for b in blocks)),
    }


@app.function
def rasterize_rings(rings, shape_hw, scale_xy) -> np.ndarray:
    h, w = shape_hw
    sx, sy = scale_xy
    acc = np.zeros((h, w), dtype=np.uint8)
    for ring in rings:
        pts = np.round(ring / np.array([sx, sy])).astype(np.int32).reshape(-1, 1, 2)
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [pts], 1)
        acc ^= m
    return acc


@app.function
def rasterize_boxes(boxes, shape_hw, scale_xy) -> np.ndarray:
    h, w = shape_hw
    sx, sy = scale_xy
    acc = np.zeros((h, w), dtype=np.uint8)
    for x0, y0, x1, y1 in boxes:
        p1 = (int(x0 / sx), int(y0 / sy))
        p2 = (max(p1[0], int(round(x1 / sx)) - 1), max(p1[1], int(round(y1 / sy)) - 1))
        cv2.rectangle(acc, p1, p2, 1, thickness=-1)
    return acc


@app.function
def outline_oob_frac(rings, width0, height0) -> float:
    if not rings:
        return 0.0
    pts = np.vstack(rings)
    oob = (pts[:, 0] < 0) | (pts[:, 0] > width0) | (pts[:, 1] < 0) | (pts[:, 1] > height0)
    return float(oob.mean())


@app.function
def read_rnaseq_file(source) -> pl.DataFrame:
    df = pl.read_csv(source, separator="\t", comment_prefix="#")
    return df.filter(~pl.col("gene_id").str.starts_with("N_"))


@app.function
def slide_geometry(slide, cfg: TilingConfig) -> dict:
    props = slide.properties
    try:
        mpp0 = (
            float(props[openslide.PROPERTY_NAME_MPP_X])
            + float(props[openslide.PROPERTY_NAME_MPP_Y])
        ) / 2.0
        mpp_source = "slide_mpp"
    except (KeyError, ValueError):
        power = props.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
        if not power:
            raise ValueError("slide has neither MPP nor objective power metadata")
        mpp0 = 10.0 / float(power)
        mpp_source = "objective_power_fallback"

    ds_needed = max(1.0, cfg.target_mpp / mpp0)
    step0 = int(round(cfg.tile_px * ds_needed))
    level = slide.get_best_level_for_downsample(ds_needed * 1.001)
    level_ds = float(slide.level_downsamples[level])
    read_px = max(1, int(round(step0 / level_ds)))
    w0, h0 = slide.dimensions
    return {
        "mpp0": mpp0,
        "mpp_source": mpp_source,
        "effective_mpp": mpp0 * step0 / cfg.tile_px,
        "step0": step0,
        "level": int(level),
        "level_ds": level_ds,
        "read_px": read_px,
        "width0": int(w0),
        "height0": int(h0),
        "n_cols": max(1, w0 // step0),
        "n_rows": max(1, h0 // step0),
        "vendor": props.get(openslide.PROPERTY_NAME_VENDOR, ""),
        "objective_power": props.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, ""),
    }


@app.function
def safe_slide_thumbnail(slide, max_px: int) -> np.ndarray:
    """Read a slide thumbnail without triggering a multi-GB allocation if the slide
    lacks low-resolution pyramid levels."""
    w0, h0 = slide.dimensions
    scale = max(w0 / max_px, h0 / max_px, 1.0)
    out_w = max(1, int(round(w0 / scale)))
    out_h = max(1, int(round(h0 / scale)))

    best_lvl = slide.level_count - 1
    lw, lh = slide.level_dimensions[best_lvl]
    # If the coarsest level is reasonably sized (< 8192 px), use get_thumbnail directly
    if lw <= 8192 and lh <= 8192:
        return np.asarray(slide.get_thumbnail((max_px, max_px)).convert("RGB"))

    # Otherwise, sample a grid of strips from best_lvl to avoid a huge contiguous read_region buffer
    lvl_ds = float(slide.level_downsamples[best_lvl])
    canvas = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    strip_h_out = 256
    for y_out in range(0, out_h, strip_h_out):
        h_cur = min(strip_h_out, out_h - y_out)
        y0 = int(round(y_out * scale))
        read_h = max(1, min(lh - int(round(y0 / lvl_ds)), int(round(h_cur * scale / lvl_ds))))
        rgba = np.asarray(slide.read_region((0, y0), best_lvl, (lw, read_h)))
        rgb = rgba[..., :3]
        canvas[y_out : y_out + h_cur] = cv2.resize(
            rgb, (out_w, h_cur), interpolation=cv2.INTER_AREA
        )
    return canvas


@app.function
def compute_tissue_mask(thumb_rgb: np.ndarray, cell_px: tuple[float, float], cfg: TilingConfig):
    sat = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2HSV)[..., 1]
    sat = cv2.medianBlur(sat, cfg.median_blur_ksize)
    thr, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(thr, cfg.sat_floor)
    mask = (sat > thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.close_ksize, cfg.close_ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = cfg.min_component_tiles * cell_px[0] * cell_px[1]
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels].astype(np.uint8), float(thr)


@app.function
def grid_coverage(mask: np.ndarray, geo: dict, scale: tuple[float, float]) -> np.ndarray:
    sx, sy = scale
    crop_w = min(mask.shape[1], max(1, int(round(geo["n_cols"] * geo["step0"] / sx))))
    crop_h = min(mask.shape[0], max(1, int(round(geo["n_rows"] * geo["step0"] / sy))))
    crop = mask[:crop_h, :crop_w].astype(np.float32)
    return cv2.resize(crop, (geo["n_cols"], geo["n_rows"]), interpolation=cv2.INTER_AREA)


@app.function
def tile_metrics(rgb: np.ndarray, cfg: TilingConfig) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    tissue = (sat >= cfg.tile_sat_min) & (gray <= cfg.tile_white_gray_max)
    tissue_frac = float(tissue.mean())

    inner = cv2.erode(tissue.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(inner.sum()) > 100:
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = float(lap[inner].var())
    else:
        lap_var = 0.0

    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), 50, 150)
    edge_frac = float((edges > 0).mean())

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    pen_frac = float(((g > cv2.add(r, 15)) & (g > cv2.add(b, 15))).mean())
    dark_frac = float((gray < 40).mean())
    gray_std = float(gray[tissue].std()) if tissue.any() else 0.0

    return {
        "tissue_frac": tissue_frac,
        "laplacian_var": lap_var,
        "edge_frac": edge_frac,
        "pen_frac": pen_frac,
        "dark_frac": dark_frac,
        "gray_std": gray_std,
    }


@app.function
def classify_tile(m: dict, cfg: TilingConfig) -> str:
    if m["tissue_frac"] < cfg.min_tissue_frac:
        return "background"
    if m["pen_frac"] > cfg.max_pen_frac:
        return "pen_marker"
    if m["dark_frac"] > cfg.max_dark_frac:
        return "dark_artifact"
    if m["laplacian_var"] < cfg.min_laplacian_var:
        return "blur"
    if m["edge_frac"] < cfg.min_edge_frac:
        return "low_texture"
    if m["gray_std"] < cfg.min_gray_std:
        return "low_contrast"
    return ""


@app.function
def read_rgb(slide, x0: int, y0: int, geo: dict, cfg: TilingConfig) -> np.ndarray:
    rgba = np.asarray(
        slide.read_region((x0, y0), geo["level"], (geo["read_px"], geo["read_px"]))
    )
    alpha = rgba[..., 3:4]
    if alpha.min() == 255:
        rgb = rgba[..., :3].copy()
    elif alpha.max() == 0:
        rgb = np.full((geo["read_px"], geo["read_px"], 3), 255, dtype=np.uint8)
    else:
        a = alpha.astype(np.uint16)
        rgb = ((rgba[..., :3].astype(np.uint16) * a + 255 * (255 - a)) // 255).astype(
            np.uint8
        )

    if rgb.shape[0] != cfg.tile_px or rgb.shape[1] != cfg.tile_px:
        interp = cv2.INTER_AREA if geo["read_px"] > cfg.tile_px else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (cfg.tile_px, cfg.tile_px), interpolation=interp)
    return rgb


@app.function
def encode_jpeg(rgb: np.ndarray, cfg: TilingConfig) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.jpeg_quality)]
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR") and hasattr(
        cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444"
    ):
        params.extend(
            [
                int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR),
                int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444),
            ]
        )
        ok, enc = cv2.imencode(".jpg", bgr, params)
        if ok:
            return enc.tobytes()
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=cfg.jpeg_quality, subsampling=0)
    return buf.getvalue()


@app.function
def tile_slide(
    svs_path, patient_id: str, out_dir, cfg: TilingConfig, annotation=None, show_tile_bar=True
) -> dict:
    """Tile one WSI into out_dir sequentially in-process with bounded RAM."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_keys = (
        "tissue_frac",
        "laplacian_var",
        "edge_frac",
        "pen_frac",
        "dark_frac",
        "gray_std",
    )

    with open_slide(svs_path) as slide:
        geo = slide_geometry(slide, cfg)

        thumb_rgb = safe_slide_thumbnail(slide, cfg.thumb_max_px)
        th, tw = thumb_rgb.shape[:2]
        scale = (geo["width0"] / tw, geo["height0"] / th)
        cell_px = (geo["step0"] / scale[0], geo["step0"] / scale[1])
        mask, otsu_thr = compute_tissue_mask(thumb_rgb, cell_px, cfg)
        cov = grid_coverage(mask, geo, scale)

        use_tumor = bool(cfg.use_tumor_annotation and annotation is not None)
        tumor_cov = None
        annot_qc = {"tumor_annotated": use_tumor}
        if use_tumor:
            t_mask = rasterize_rings(annotation["outlines"], (th, tw), scale)
            tumor_cov = grid_coverage(t_mask, geo, scale)
            b_mask = rasterize_boxes(annotation["tile_boxes"], (th, tw), scale)
            union = int((t_mask | b_mask).sum())
            annot_qc.update(
                {
                    "tumor_area_frac_thumb": float(t_mask.mean()),
                    "tumor_tile_outline_iou": float((t_mask & b_mask).sum() / union)
                    if union
                    else None,
                    "tumor_outline_oob_frac": outline_oob_frac(
                        annotation["outlines"], geo["width0"], geo["height0"]
                    ),
                }
            )
            del t_mask, b_mask

        cand = np.argwhere(cov >= cfg.candidate_min_coverage)
        n_cand = int(len(cand))
        if n_cand == 0:
            raise ValueError("no tissue candidates found on this slide")

        records = []
        n_kept = 0
        tar_path = out_dir / "tiles.tar"
        tile_iter = (
            tqdm(cand, total=n_cand, desc=f"  Tiling {patient_id}", unit="tile", leave=False)
            if show_tile_bar
            else cand
        )
        with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tar:
            for row, col in tile_iter:
                row, col = int(row), int(col)
                x0, y0 = col * geo["step0"], row * geo["step0"]
                t_frac = float(tumor_cov[row, col]) if use_tumor else None
                base = {
                    "patient_id": patient_id,
                    "row": row,
                    "col": col,
                    "x": x0,
                    "y": y0,
                    "grid_coverage": float(cov[row, col]),
                    "tumor_frac": t_frac,
                }
                if use_tumor and t_frac < cfg.min_tumor_frac:
                    records.append(
                        {
                            **base,
                            "kept": False,
                            "reject_reason": "non_tumor",
                            "tar_offset": None,
                            "tar_nbytes": None,
                            **{k: None for k in metric_keys},
                        }
                    )
                else:
                    img = read_rgb(slide, x0, y0, geo, cfg)
                    m = tile_metrics(img, cfg)
                    reason = classify_tile(m, cfg)
                    jpg = encode_jpeg(img, cfg) if reason == "" else None
                    offset = nbytes = None
                    if jpg is not None:
                        info = tarfile.TarInfo(f"{x0}_{y0}.jpg")
                        info.size = len(jpg)
                        start = tar.offset
                        tar.addfile(info, io.BytesIO(jpg))
                        offset, nbytes = start + tarfile.BLOCKSIZE, len(jpg)
                        n_kept += 1
                    records.append(
                        {
                            **base,
                            "kept": jpg is not None,
                            "reject_reason": reason or None,
                            "tar_offset": offset,
                            "tar_nbytes": nbytes,
                            **m,
                        }
                    )

        pa_table = pa.Table.from_pylist(records)
        pq.write_table(pa_table, out_dir / "tile_index.parquet")
        del pa_table

        with tarfile.open(
            out_dir / "rejected_samples.tar", "w", format=tarfile.USTAR_FORMAT
        ) as rt:
            for reason in REJECT_REASONS:
                sub = [r for r in records if not r["kept"] and r["reject_reason"] == reason]
                if not sub:
                    continue
                n_show = min(cfg.rejected_samples_per_reason, len(sub))
                for i in np.linspace(0, len(sub) - 1, n_show).astype(int):
                    r = sub[int(i)]
                    data = encode_jpeg(read_rgb(slide, r["x"], r["y"], geo, cfg), cfg)
                    info = tarfile.TarInfo(f"{reason}__{r['x']}_{r['y']}.jpg")
                    info.size = len(data)
                    rt.addfile(info, io.BytesIO(data))

    overlay = thumb_rgb.copy()
    cw, ch = cell_px
    for r in records:
        if not r["kept"] and r["reject_reason"] == "background":
            continue
        p1 = (int(r["col"] * cw), int(r["row"] * ch))
        p2 = (int((r["col"] + 1) * cw) - 1, int((r["row"] + 1) * ch) - 1)
        if r["kept"]:
            color = (0, 200, 0)
        elif r["reject_reason"] == "non_tumor":
            color = (30, 120, 255)
        else:
            color = (230, 30, 30)
        cv2.rectangle(overlay, p1, p2, color, 1)
    if use_tumor:
        for ring in annotation["outlines"]:
            pts = np.round(ring / np.array(scale)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(overlay, [pts], True, (255, 215, 0), 1)
    Image.fromarray(overlay).save(out_dir / "thumbnail.jpg", quality=85)

    reasons = Counter(r["reject_reason"] for r in records if not r["kept"])
    meta = {
        "patient_id": patient_id,
        "wsi_filename": Path(svs_path).name,
        "config_fingerprint": cfg.fingerprint(),
        "pipeline_version": cfg.pipeline_version,
        "tile_px": cfg.tile_px,
        "target_mpp": cfg.target_mpp,
        **geo,
        "otsu_saturation_threshold": otsu_thr,
        "n_candidates": n_cand,
        "n_kept": int(n_kept),
        "n_rejected": int(n_cand - n_kept),
        "rejected_by_reason": {str(k): int(v) for k, v in reasons.items()},
        **annot_qc,
        "tar_bytes": tar_path.stat().st_size,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "slide_meta.json").write_text(json.dumps(meta, indent=2))
    del thumb_rgb, overlay, mask, cov, records
    gc.collect()
    return meta


@app.function
def run_wsi_pipeline_sequential(
    fs,
    gdc_bin,
    pending,
    slides_path,
    cfg,
    tumor_annotations,
    work_dir,
    *,
    gdc_processes=2,
    prefer_gdc_client=True,
    keep_local_svs=False,
):
    """Purely sequential, single-threaded, lock-free WSI pipeline.
    Processes 1 slide at a time: Download -> Tile -> Delete .svs -> Upload 5 files -> Delete local out_dir."""
    work_dir = Path(work_dir)
    dl_dir = work_dir / "wsi_download"
    out_root = work_dir / "wsi_out"
    results, failures = [], []
    n_total = len(pending)

    for idx, job in enumerate(pending, 1):
        pid = job["PATIENT_ID"]
        size_mb = int(job["size"]) / 1e6
        out = out_root / pid
        svs = None
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)

        try:
            # Step A: Download 1 slide
            print(f"[{idx}/{n_total}] {pid} | 1/4 Downloading WSI ({size_mb:.1f} MB)...", flush=True)
            svs = gdc_download_single(
                job,
                dl_dir,
                gdc_bin=gdc_bin,
                prefer_gdc_client=prefer_gdc_client,
                gdc_processes=gdc_processes,
                show_bar=True,
            )

            # Step B: Tile 1 slide in-process
            print(f"[{idx}/{n_total}] {pid} | 2/4 Tiling WSI...", flush=True)
            meta = tile_slide(
                svs,
                pid,
                out,
                cfg,
                annotation=tumor_annotations.get(job["barcode"]),
                show_tile_bar=True,
            )

            # Step C: Immediately delete the multi-GB .svs file BEFORE Drive upload to free /tmp RAM!
            if not keep_local_svs and svs is not None:
                shutil.rmtree(svs.parent, ignore_errors=True)
                gc.collect()

            # Step D: Upload the 5 outputs sequentially to storage
            tar_mb = meta["tar_bytes"] / 1e6
            print(
                f"[{idx}/{n_total}] {pid} | 3/4 Uploading {meta['n_kept']} tiles ({tar_mb:.1f} MB) to storage...",
                flush=True,
            )
            remote = slides_path / pid
            for name in (
                "tiles.tar",
                "tile_index.parquet",
                "rejected_samples.tar",
                "thumbnail.jpg",
                "slide_meta.json",  # uploaded last as completion marker
            ):
                upload_file(fs, out / name, remote / name)
                # Delete each local output file right after it uploads to keep /tmp near zero
                if name != "slide_meta.json":
                    (out / name).unlink(missing_ok=True)
                gc.collect()

            # Verify marker exists on remote storage
            if not remote_exists(fs, remote / "slide_meta.json"):
                raise RuntimeError(f"Post-upload verification failed for {remote / 'slide_meta.json'}")

            results.append(meta)
            print(
                f"[{idx}/{n_total}] {pid} | 4/4 OK! {meta['n_kept']}/{meta['n_candidates']} tiles kept "
                f"({tar_mb:.1f} MB) in {meta['seconds']}s",
                flush=True,
            )
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            failures.append((pid, err_msg))
            print(f"[{idx}/{n_total}] {pid} | FAILED -> {err_msg}", flush=True)
            if not keep_local_svs and svs is not None and svs.parent.exists():
                shutil.rmtree(svs.parent, ignore_errors=True)
        finally:
            shutil.rmtree(out, ignore_errors=True)
            gc.collect()

    return results, failures


@app.function
def run_rnaseq_sequential(
    fs,
    gdc_bin,
    rnaseq_jobs,
    rnaseq_raw_path,
    rnaseq_path,
    work_dir,
    *,
    overwrite,
    gdc_processes,
    prefer_gdc_client,
    batch_size,
    matrices,
    raw_archive_mode="single_tar",
):
    """Sequential RNA-seq downloader and matrix builder (zero threads)."""
    work_dir = Path(work_dir)
    local_raw = work_dir / "rnaseq_raw"
    local_raw.mkdir(parents=True, exist_ok=True)
    rows = list(rnaseq_jobs.iter_rows(named=True))

    if not overwrite:
        all_built = (
            remote_exists(fs, rnaseq_path / "samples.parquet")
            and remote_exists(fs, rnaseq_path / "genes.parquet")
            and all(
                remote_exists(fs, rnaseq_path / f"expression_{m}.npy") for m in matrices
            )
        )
        if all_built:
            existing_samples = pl.read_parquet(
                io.BytesIO(read_remote_bytes(fs, rnaseq_path / "samples.parquet"))
            )
            if (
                existing_samples["PATIENT_ID"].to_list()
                == rnaseq_jobs["PATIENT_ID"].to_list()
            ):
                print(
                    f"[RNA-seq] Assembled matrices ({existing_samples.height} patients) already exist on storage; skipping.",
                    flush=True,
                )
                return existing_samples

    tar_archive_remote = rnaseq_path / "raw_star_counts.tar"
    local_tar_path = work_dir / "raw_star_counts.tar"
    if not overwrite and remote_exists(fs, tar_archive_remote):
        missing_locally = [
            r
            for r in rows
            if not (local_raw / r["id"] / r["filename"]).is_file()
            or (local_raw / r["id"] / r["filename"]).stat().st_size != int(r["size"])
        ]
        if missing_locally:
            print("[RNA-seq] Restoring raw TSVs from Drive raw_star_counts.tar...", flush=True)
            download_from_drive(fs, tar_archive_remote, local_tar_path)
            with tarfile.open(local_tar_path, "r") as tf:
                tf.extractall(local_raw)
            local_tar_path.unlink(missing_ok=True)

    todo = [
        r
        for r in rows
        if overwrite
        or not (local_raw / r["id"] / r["filename"]).is_file()
        or (local_raw / r["id"] / r["filename"]).stat().st_size != int(r["size"])
    ]
    print(
        f"[RNA-seq] {len(rows) - len(todo)} already in local cache, {len(todo)} to download from GDC",
        flush=True,
    )

    for i in tqdm(
        range(0, len(todo), batch_size),
        desc="RNA-seq GDC download",
        unit="batch",
    ):
        batch = pl.DataFrame(todo[i : i + batch_size])
        gdc_download_batch(
            batch,
            local_raw,
            gdc_bin=gdc_bin,
            prefer_gdc_client=prefer_gdc_client,
            gdc_processes=gdc_processes,
        )

    gene_ids, gene_table = None, None
    stacks = {name: [] for name in matrices}
    for r in tqdm(rows, total=len(rows), desc="RNA-seq parse", unit="file"):
        local = local_raw / r["id"] / r["filename"]
        df = read_rnaseq_file(local)
        if gene_ids is None:
            gene_ids = df["gene_id"].to_list()
            gene_table = df.select(["gene_id", "gene_name", "gene_type"])
        else:
            assert df["gene_id"].to_list() == gene_ids, f"gene order differs in {r['id']}"
        for name, col in matrices.items():
            stacks[name].append(df[col].to_numpy().astype(np.float32))

    rna_samples = rnaseq_jobs.select(
        pl.int_range(pl.len()).alias("row_idx"),
        "PATIENT_ID",
        "RNA_SAMPLE_ID",
        pl.col("id").alias("rnaseq_file_id"),
        pl.col("filename").alias("rnaseq_filename"),
    )

    for name, mats in stacks.items():
        mat = np.stack(mats)
        assert mat.shape == (rna_samples.height, len(gene_ids)) and np.isfinite(mat).all()
        buf = io.BytesIO()
        np.save(buf, mat)
        upload_bytes(fs, buf.getvalue(), rnaseq_path / f"expression_{name}.npy")
        print(f"[RNA-seq OK] expression_{name}.npy  {mat.shape}  {buf.tell() / 1e6:.1f} MB", flush=True)

    for name, table in {"samples": rna_samples, "genes": gene_table}.items():
        b = io.BytesIO()
        table.write_parquet(b)
        upload_bytes(fs, b.getvalue(), rnaseq_path / f"{name}.parquet")

    if raw_archive_mode == "single_tar":
        if overwrite or not remote_exists(fs, tar_archive_remote):
            print("[RNA-seq] Packing raw TSVs into raw_star_counts.tar for Drive backup...", flush=True)
            with tarfile.open(local_tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
                for r in rows:
                    p = local_raw / r["id"] / r["filename"]
                    tf.add(p, arcname=f"{r['id']}/{r['filename']}")
            upload_file(fs, local_tar_path, tar_archive_remote)
            local_tar_path.unlink(missing_ok=True)
            print("[RNA-seq OK] Uploaded raw_star_counts.tar to storage.", flush=True)
    elif raw_archive_mode == "per_file":
        for r in tqdm(rows, desc="RNA-seq raw upload", unit="file"):
            p = local_raw / r["id"] / r["filename"]
            dest_r = rnaseq_raw_path / r["id"] / r["filename"]
            if overwrite or not remote_exists(fs, dest_r):
                upload_file(fs, p, dest_r)

    shutil.rmtree(local_raw, ignore_errors=True)
    gc.collect()
    return rna_samples


@app.function
def read_tile(tar_path_or_file, tar_offset: int, tar_nbytes: int) -> np.ndarray:
    if hasattr(tar_path_or_file, "read"):
        tar_path_or_file.seek(tar_offset)
        data = tar_path_or_file.read(tar_nbytes)
    else:
        with open(tar_path_or_file, "rb") as f:
            f.seek(tar_offset)
            data = f.read(tar_nbytes)
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))

@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # UCEC multi-cohort WSI pipeline (v8)

    Sequential, lock-free, low-RAM tiling across **four data sources**, with a live progress
    dashboard that works on the cluster and in Drive.

    | Source | Archive | Reader | Tumour masks |
    |---|---|---|---|
    | TCGA-UCEC, UCS, CESC, OV, pan-cancer | GDC (`.svs` via gdc-client) | OpenSlide | Zenodo 5320076 (UCEC only) |
    | CPTAC-UCEC | IDC (DICOM WSI via `idc-index`) | `wsidicom` | none - tissue-only filter |

    Every slide follows the same path: **download -> tile -> delete the source image -> upload
    5 artefacts -> verify marker**. Peak disk is one slide, so a 1 TB cohort never needs 1 TB of
    scratch.

    Progress is written three ways: `progress.json` (machine), `progress.jsonl` (event log),
    `dashboard.html` + `status.txt` (human, refreshed on every batch). On the cluster,
    `status.txt` in `$HOME` is the one to `cat`.
    """)
    return

@app.cell
def _():
    settings = mo.ui.form(
        mo.ui.dictionary(
            {
                "cohorts": mo.ui.multiselect(
                    options=[
                        "TCGA-UCEC",
                        "TCGA-UCS",
                        "TCGA-CESC",
                        "TCGA-OV",
                        "CPTAC-UCEC",
                        "PAN-CANCER",
                    ],
                    value=["TCGA-UCEC"],
                    label="Cohorts to process (each is an independent manifest)",
                ),
                "storage": mo.ui.radio(
                    options=["local folder (HPC)", "Google Drive (Molab)"],
                    value="local folder (HPC)",
                    label="Storage backend",
                ),
                "overwrite": mo.ui.radio(
                    options=["skip existing (resume)", "overwrite existing"],
                    value="skip existing (resume)",
                    label="Existing data on storage",
                ),
                "slide_limit": mo.ui.number(
                    start=0,
                    stop=1000000,
                    step=1,
                    value=0,
                    label="Max slides this run (0 = all pending; use 3 for a smoke test)",
                ),
                "max_gb": mo.ui.number(
                    start=0,
                    stop=100000,
                    step=1,
                    value=0,
                    label="Stop after downloading this many GB (0 = no cap; keeps a 72 h job clean)",
                ),
                "gdc_processes": mo.ui.number(
                    start=1,
                    stop=4,
                    step=1,
                    value=2,
                    label="gdc-client connections per file",
                ),
                "local_root": mo.ui.text(
                    value="~/uterus_tmb_data",
                    label="Local root (HPC) - must contain tcga/ with the manifests",
                ),
                "drive_root_id": mo.ui.text(
                    value="",
                    label="Drive root folder ID (Google Drive only; empty = gdrive://uterus_tmb_data)",
                ),
                "work_dir": mo.ui.text(
                    value="~/ucec_scratch",
                    label="Scratch dir (one slide at a time lives here)",
                ),
                "workers": mo.ui.number(
                    start=1, stop=8, step=1, value=4,
                    label="Parallel slides (cap 8 = the cluster per-job CPU limit)",
                ),
                "time_budget_hours": mo.ui.number(
                    start=0, stop=72, step=1, value=0,
                    label="Exit cleanly after N hours (0 = auto from Slurm, else unlimited)",
                ),
                "dashboard_every": mo.ui.number(
                    start=1, stop=100, step=1, value=5,
                    label="Push dashboard/status to storage every N slides",
                ),
                "prune_empty_folders": mo.ui.checkbox(
                    value=True,
                    label="Trash empty slide folders on Drive before the run (recoverable)",
                ),
                "config_json": mo.ui.text(
                    value="",
                    label="Headless config JSON (overrides this form; used by Slurm)",
                ),
            }
        ),
        submit_button_label="Start pipeline",
    )
    settings
    return (settings,)


@app.cell
def _(settings):
    # Batch entry point: config comes from --config, or from $UTERUS_CONFIG when the
    # runner (marimo export, sbatch) cannot forward argv.
    _cli = mo.cli_args()
    _cfg_path = str(
        _cli.get("config") or os.environ.get("UTERUS_CONFIG") or "").strip()

    if _cfg_path and Path(_cfg_path).expanduser().exists():
        S = json.loads(Path(_cfg_path).expanduser().read_text())
        AUTO = True
        _src = f"config file {_cfg_path}"
    else:
        mo.stop(
            settings.value is None,
            mo.md("**Choose the cohorts above and press Start pipeline.** (or pass `--config x.json`)"),
        )
        S = settings.value
        AUTO = str(S.get("config_json") or "").strip() != ""
        _src = "form"

    COHORTS = list(S["cohorts"]) or ["TCGA-UCEC"]
    STORAGE = S["storage"]
    OVERWRITE = str(S["overwrite"]).startswith("overwrite")
    SLIDE_LIMIT = int(S.get("slide_limit") or 0) or None
    MAX_GB = float(S.get("max_gb") or 0)
    GDC_PROCESSES = int(S.get("gdc_processes") or 2)
    LOCAL_ROOT = str(S.get("local_root") or "~/uterus_tmb_data")
    DRIVE_ROOT_ID = str(S.get("drive_root_id") or "").strip()
    WORK_DIR = Path(str(S.get("work_dir") or "~/ucec_scratch")).expanduser()
    DASHBOARD_EVERY = int(S.get("dashboard_every") or 5)
    PRUNE_EMPTY = bool(S.get("prune_empty_folders", True))
    _slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or 0)
    WORKERS = max(1, min(8, int(S.get("workers") or (_slurm_cpus or 1))))
    if _slurm_cpus:  # never run more slides than the job was given cores for
        WORKERS = min(WORKERS, _slurm_cpus)
    _budget_h = float(S.get("time_budget_hours") or 0)
    if not _budget_h and os.environ.get("SLURM_JOB_END_TIME"):
        try:
            _budget_h = max(0.0, (int(os.environ["SLURM_JOB_END_TIME"]) - time.time()) / 3600 - 0.25)
        except Exception:
            _budget_h = 0.0
    if os.environ.get("SLURM_JOB_END_TIME"):
        # a configured budget longer than the allocation would be killed mid-slide by Slurm
        try:
            _left = (int(os.environ["SLURM_JOB_END_TIME"]) - time.time()) / 3600 - 0.25
            _budget_h = min(_budget_h, _left) if _budget_h else _left
        except Exception:
            pass
    TIME_BUDGET_H = round(max(0.0, _budget_h), 2)
    CFG_JSON = str(S.get("config_json") or "").strip()

    KEEP_LOCAL_SVS = False
    GDC_CLIENT_ZIP_NAME = "gdc-client_2.3_Ubuntu_x64-py3.8-ubuntu-20.04.zip"

    # Tumour filtering: use the annotation when one exists, never drop a slide for lacking it
    # (CPTAC/UCS/CESC/OV have no pathology mask - see the annotation registry cell).
    cfg = TilingConfig(
        use_tumor_annotation=True,
        require_tumor_annotation=False,
        min_tumor_frac=0.5,
    )

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"source={_src} | cohorts={COHORTS} | storage={STORAGE} | overwrite={OVERWRITE} | "
        f"slide_limit={SLIDE_LIMIT} | max_gb={MAX_GB or 'none'} | workers={WORKERS} | "
        f"budget={TIME_BUDGET_H or 'none'}h | work_dir={WORK_DIR}",
        flush=True,
    )
    return (
        AUTO,
        COHORTS,
        DASHBOARD_EVERY,
        DRIVE_ROOT_ID,
        GDC_CLIENT_ZIP_NAME,
        GDC_PROCESSES,
        KEEP_LOCAL_SVS,
        LOCAL_ROOT,
        MAX_GB,
        OVERWRITE,
        PRUNE_EMPTY,
        SLIDE_LIMIT,
        STORAGE,
        TIME_BUDGET_H,
        WORK_DIR,
        WORKERS,
        cfg,
    )


@app.cell
def _(COHORTS):
    # Manifest names live in the shared preprocessing folder (uterus_tmb_data/tcga).
    # Every entry was verified against the live APIs on 2026-12-03; see MANIFEST_INDEX.md.
    ALL_SOURCES = {
        "TCGA-UCEC": {
            "backend": "gdc",
            "wsi_manifest": "01_tier0_ucec_wsi_eligible.txt",
            "annotations": ["UCEC"],
            "reader": "openslide",
            "patient_from": "barcode",
        },
        "TCGA-UCS": {
            "backend": "gdc",
            "wsi_manifest": "10_tier1_ucs_wsi.txt",
            "annotations": [],
            "reader": "openslide",
            "patient_from": "barcode",
        },
        "TCGA-CESC": {
            "backend": "gdc",
            "wsi_manifest": "20_tier2_cesc_wsi.txt",
            "annotations": ["CESC"],
            "reader": "openslide",
            "patient_from": "barcode",
        },
        "TCGA-OV": {
            "backend": "gdc",
            "wsi_manifest": "22_tier2_ov_wsi.txt",
            "annotations": ["OV"],
            "reader": "openslide",
            "patient_from": "barcode",
        },
        "CPTAC-UCEC": {
            "backend": "idc",
            "wsi_manifest": "15_cptac_idc_sm_tumor.csv",
            "annotations": [],
            "reader": "dicom",
            "patient_from": "column",
        },
        "PAN-CANCER": {
            "backend": "gdc",
            "wsi_manifest": "30_tier3_pancancer_wsi.txt",
            "annotations": ["UCEC", "BRCA", "CRC", "GBM", "LUAD", "LUSC", "PAAD"],
            "reader": "openslide",
            "patient_from": "barcode",
        },
    }
    SOURCES = {k: ALL_SOURCES[k] for k in COHORTS if k in ALL_SOURCES}
    missing = [k for k in COHORTS if k not in ALL_SOURCES]
    if missing:
        print(f"WARNING: unknown cohorts ignored: {missing}", flush=True)
    print("selected sources:", list(SOURCES), flush=True)
    return (SOURCES,)


@app.cell
def _(DRIVE_ROOT_ID, LOCAL_ROOT, STORAGE):
    if STORAGE.startswith("Google"):
        from gdrive_fsspec import GoogleDriveFileSystem

        _kw = {
            "token": "cache",
            "use_listings_cache": True,
            "skip_instance_cache": True,
            "auth_kwargs": {"use_local_webserver": False},
        }
        if DRIVE_ROOT_ID:
            # Point the filesystem at the shared data folder so every path below is
            # relative to it; My Drive root does not contain it.
            _kw["root_file_id"] = DRIVE_ROOT_ID
        fs = GoogleDriveFileSystem(**_kw)
        PARENT_DIR = (
            UPath("gdrive://", fs=fs)
            if DRIVE_ROOT_ID
            else UPath("gdrive://uterus_tmb_data", fs=fs)
        )
    else:
        fs = fsspec.filesystem("file")
        PARENT_DIR = UPath(str(Path(LOCAL_ROOT).expanduser()))
    return PARENT_DIR, fs


@app.cell
def _(PARENT_DIR, cfg, fs):
    # The manifests folder was renamed to `cohort_manifests`; keep `tcga` as a fallback so an
    # older Drive layout still works.
    _cands = [PARENT_DIR / "cohort_manifests", PARENT_DIR / "tcga"]
    tcga_path = next((c for c in _cands if remote_exists(fs, c) or remote_exists(fs, c / "00_MANIFEST_INDEX.md")), _cands[0])
    print(f"manifest folder: {tcga_path}", flush=True)
    processed_path = PARENT_DIR / "processed"
    tiles_root_path = processed_path / "wsi_tiles" / cfg.dir_name()
    slides_path = tiles_root_path / "slides"
    for _d in (processed_path, tiles_root_path, slides_path):
        ensure_drive_folder(fs, _d)
    return processed_path, slides_path, tcga_path, tiles_root_path


@app.cell
def _(SOURCES, fs, tcga_path):
    def _read_text(name):
        return read_remote_bytes(fs, tcga_path / name).decode("utf-8", errors="replace")

    jobs, _summary = [], []
    for _cohort, _src in SOURCES.items():
        _raw = _read_text(_src["wsi_manifest"])
        _n0 = len(jobs)
        if _src["backend"] == "gdc":
            _df = pl.read_csv(io.StringIO(_raw), separator="\t", infer_schema_length=0)
            # One folder per patient, matching the existing dataset: <slides>/<patient_id>/.
            # Manifests can hold DX1 and DX2 for the same patient, so keep DX1 and skip the rest.
            _rows = sorted(
                _df.iter_rows(named=True),
                key=lambda r: (("-DX1" not in Path(r["filename"]).name),
                               r["filename"]),
            )
            _seen: set[str] = set()
            for _r in _rows:
                _barcode = Path(_r["filename"]).name.split(".")[0]
                _patient = "-".join(_barcode.split("-")[:3])
                if _patient in _seen:
                    continue
                _seen.add(_patient)
                jobs.append(
                    {
                        "cohort": _cohort,
                        "backend": "gdc",
                        "slide_key": _patient,
                        "patient_id": _patient,
                        "barcode": _barcode,
                        "id": _r["id"],
                        "filename": _r["filename"],
                        "md5": _r.get("md5") or "",
                        "size": int(_r["size"]),
                        "state": _r.get("state") or "open",
                    }
                )
        else:
            _df = pl.read_csv(io.StringIO(_raw), infer_schema_length=200)
            for _r in _df.iter_rows(named=True):
                _uid = _r["SeriesInstanceUID"]
                _patient = str(_r["PatientID"])
                jobs.append(
                    {
                        "cohort": _cohort,
                        "backend": "idc",
                        "slide_key": f"{_cohort}__{_patient}__{_uid.replace('.', '')[-12:]}",
                        "patient_id": _patient,
                        "barcode": _patient,
                        "id": _uid,
                        "filename": f"{_uid}.dcm",
                        "md5": "",
                        "size": int(float(_r.get("series_size_MB") or 0) * 1_000_000),
                        "state": "open",
                        "series_description": _r.get("SeriesDescription") or "",
                    }
                )
        _added = len(jobs) - _n0
        _gb = sum(j["size"] for j in jobs[_n0:]) / 1e9
        _summary.append({"cohort": _cohort, "slides": _added, "gb": round(_gb, 1)})
        print(f"{_cohort:12s} {_added:6d} slides  {_gb:9.1f} GB", flush=True)

    mo.stop(
        not jobs,
        mo.md("**No slides found** - check that the manifests exist under `uterus_tmb_data/tcga/`."),
    )
    total_gb = sum(j["size"] for j in jobs) / 1e9
    print(f"TOTAL {len(jobs)} slides | {total_gb:.1f} GB | patients={len({j['patient_id'] for j in jobs})}", flush=True)
    return jobs, total_gb


@app.cell
def _(OVERWRITE, SOURCES, WORK_DIR, fs, tcga_path):
    # "Manual tumor annotations in TCGA" (Zenodo 5320076, CC BY 4.0) ships ONE ZIP PER COHORT
    # (23 cohorts). Verified patient coverage vs our manifests: UCEC 92.1%, CESC 87.6%,
    # pan-cancer 85.7%, OV 18.0%, UCS 0% (no UCS ZIP exists). CPTAC is not a TCGA cohort.
    ZENODO_BASE = "https://zenodo.org/records/5320076/files/{name}.zip?download=1"

    tumor_annotations = {}
    annotation_coverage = {}
    _needed = sorted({z for src in SOURCES.values() for z in (src.get("annotations") or [])})
    if not _needed:
        print("no selected cohort has published tumour annotations -> tissue-only filtering", flush=True)

    for _zip_name in _needed:
        _remote_zip = tcga_path / "zenodo_5320076" / f"{_zip_name}.zip"
        _local_zip = WORK_DIR / f"zenodo_5320076_{_zip_name}.zip"

        _have = (not OVERWRITE) and _local_zip.exists()
        if not _have and not OVERWRITE and remote_exists(fs, _remote_zip):
            download_from_drive(fs, _remote_zip, _local_zip)
            _have = True
        if not _have:
            download_url(ZENODO_BASE.format(name=_zip_name), _local_zip)
            ensure_drive_folder(fs, _remote_zip.parent)
            upload_file(fs, _local_zip, _remote_zip)

        _n_csv = _n_ok = _n_bad = 0
        with zipfile.ZipFile(_local_zip) as _zf:
            _names = [
                n for n in _zf.namelist()
                if n.lower().endswith(".csv")
                and "__MACOSX" not in n          # macOS resource forks ship inside these zips
                and not Path(n).name.startswith("._")
            ]
            for _name in tqdm(_names, desc=f"{_zip_name} outlines", unit="file"):
                _n_csv += 1
                _barcode = Path(_name).name.split(".")[0]
                try:
                    _ann = parse_annotation_csv(
                        _zf.read(_name).decode("utf-8-sig", errors="replace")
                    )
                except Exception:
                    _n_bad += 1
                    continue
                if _ann["outlines"]:
                    tumor_annotations[_barcode] = _ann
                    _n_ok += 1
        annotation_coverage[_zip_name] = {"csv": _n_csv, "usable": _n_ok, "unparseable": _n_bad}
        print(
            f"  {_zip_name}: {_n_csv} CSVs -> {_n_ok} usable, {_n_bad} unparseable",
            flush=True,
        )

    print(f"tumour annotations loaded for {len(tumor_annotations)} barcodes across {len(_needed)} ZIP(s)", flush=True)
    return (tumor_annotations,)


@app.cell
def _(SOURCES, fs, tcga_path):
    """Check every selected cohort for tumour annotations and publish a machine-readable registry.

    Sources checked:
      * TCGA cohorts -> Zenodo 5320076 ring CSVs (the pipeline standard)
      * IDC-hosted cohorts -> live probe of the IDC index for SM / ANN / SEG series and analysis results
      * any cohort with supplied masks -> `<manifests>/annotations/<COHORT>/masks/*.png`
    """
    ANNOT_REGISTRY = {
        "TCGA-UCEC": {
            "status": "available", "standard": "ring_csv",
            "source": "https://zenodo.org/records/5320076", "doi": "10.5281/zenodo.5320076",
            "license": "CC BY 4.0",
            "note": "566 CSVs (13 empty); 501/544 patients annotated (92.1%)",
        },
        "TCGA-UCS": {"status": "absent", "standard": "", "source": "", "doi": "", "license": "",
                     "note": "no UCS ZIP in Zenodo 5320076 -> tissue-only filter"},
        "TCGA-CESC": {"status": "available", "standard": "ring_csv",
                      "source": "https://zenodo.org/records/5320076 (CESC.zip)", "doi": "10.5281/zenodo.5320076",
                      "license": "CC BY 4.0", "note": "269/307 patients annotated (87.6%)"},
        "TCGA-OV": {"status": "sparse", "standard": "ring_csv",
                    "source": "https://zenodo.org/records/5320076 (OV.zip)", "doi": "10.5281/zenodo.5320076",
                    "license": "CC BY 4.0",
                    "note": "only 106/590 patients annotated (18.0%) - most slides fall back to tissue-only"},
        "CPTAC-UCEC": {"status": "radiology_only", "standard": "", "source": "IDC cptac_ucec_tumor_annotations",
                       "doi": "", "license": "",
                       "note": "617 RTSTRUCT CT/MR contours - radiology, not a microscopy tumour mask"},
        "PAN-CANCER": {"status": "partial", "standard": "ring_csv",
                       "source": "Zenodo 5320076 (UCEC barcodes only)", "doi": "10.5281/zenodo.5320076",
                       "license": "CC BY 4.0",
                       "note": "3518/4107 patients annotated (85.7%) via 7 cohort ZIPs"},
    }
    IDC_COLLECTION = {
        "TCGA-UCEC": "tcga_ucec", "TCGA-UCS": "tcga_ucs", "TCGA-CESC": "tcga_cesc",
        "TCGA-OV": "tcga_ov", "CPTAC-UCEC": "cptac_ucec",
    }

    _rows = []
    for _cohort in SOURCES:
        _r = {"cohort": _cohort, **ANNOT_REGISTRY.get(_cohort, {"status": "unknown"})}
        _r.setdefault("standard", "")
        _r.setdefault("source", "")
        _r.setdefault("doi", "")
        _r.setdefault("license", "")
        _r.setdefault("note", "")
        _r.update({"idc_sm": -1, "idc_ann": -1, "idc_seg": -1, "idc_analysis": "", "probe": "not attempted"})
        _coll = IDC_COLLECTION.get(_cohort)
        if _coll:
            try:
                import idc_index as _idc_mod

                _idx = _idc_mod.IDCClient().index
                _d = _idx[_idx.collection_id == _coll]
                _r["idc_sm"] = int((_d.Modality == "SM").sum())
                _r["idc_ann"] = int((_d.Modality == "ANN").sum())
                _r["idc_seg"] = int((_d.Modality == "SEG").sum())
                _ar = _d[_d.analysis_result_id.notna()]
                _r["idc_analysis"] = (
                    "; ".join(f"{k}={v}" for k, v in _ar.analysis_result_id.value_counts().items())
                    if len(_ar) else ""
                )
                _r["probe"] = "ok"
            except Exception as _e:
                _r["probe"] = f"error: {str(_e)[:90]}"
        _rows.append(_r)

    registry = pl.DataFrame(_rows, infer_schema_length=None)
    upload_bytes(
        fs,
        json.dumps(
            {
                "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "standard": "zenodo_5320076 ring CSV (repeated 'X_base,Y_base' blocks, level-0 pixels)",
                "cohorts": _rows,
            },
            indent=1,
        ).encode(),
        tcga_path / "00_annotation_registry.json",
    )
    print(registry.select(["cohort", "status", "idc_sm", "idc_ann", "idc_seg", "probe"]), flush=True)
    return (ANNOT_REGISTRY, registry)


@app.cell
def _(ANNOT_REGISTRY, SOURCES, cfg, fs, tcga_path):
    """Normalise any supplied mask PNG into the ring-CSV standard, with a round-trip self-test."""

    def mask_to_rings(mask, min_area_px=400.0, densify=8):
        _m = (np.asarray(mask) > 0).astype(np.uint8)
        _contours, _ = cv2.findContours(_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rings = []
        for _c in _contours:
            if cv2.contourArea(_c) < min_area_px:
                continue
            _pts = _c.reshape(-1, 2).astype(np.float64)
            if len(_pts) < 3:
                continue
            _densified = []
            for _i in range(len(_pts)):
                _a, _b = _pts[_i], _pts[(_i + 1) % len(_pts)]
                for _t in range(densify):
                    _densified.append(_a + (_b - _a) * (_t / densify))
            rings.append(np.asarray(_densified, dtype=np.float64))
        return rings

    def rings_to_csv(rings) -> str:
        _lines = []
        for _r in rings:
            _lines.append("X_base,Y_base")
            _lines.extend(f"{float(x):.2f},{float(y):.2f}" for x, y in _r)
            _lines.append("")
        return "\n".join(_lines)

    _probe = np.zeros((400, 400), dtype=np.uint8)
    cv2.rectangle(_probe, (20, 30), (180, 220), 1, -1)
    cv2.circle(_probe, (300, 200), 60, 1, -1)
    _rings = mask_to_rings(_probe)
    _parsed = parse_annotation_csv(rings_to_csv(_rings))
    roundtrip_ok = (
        len(_parsed["outlines"]) == len(_rings)
        and all(len(_parsed["outlines"][i]) == len(_rings[i]) for i in range(len(_rings)))
        and int(_parsed["tile_boxes"].shape[0]) == 0
    )
    print(
        f"ring-CSV standard round-trip: {len(_rings)} rings -> CSV -> parser OK={roundtrip_ok} "
        f"(tile_boxes={int(_parsed['tile_boxes'].shape[0])})",
        flush=True,
    )
    if not roundtrip_ok:
        raise RuntimeError("annotation standard round-trip failed")

    ingested = 0
    for _cohort in SOURCES:
        _mask_dir = tcga_path / "annotations" / _cohort / "masks"
        if not remote_exists(fs, _mask_dir):
            continue
        _ring_dir = tcga_path / "annotations" / _cohort / "rings"
        ensure_drive_folder(fs, _ring_dir)
        _pngs = sorted(UPath(str(_mask_dir), fs=fs).glob("*.png"))
        for _p in _pngs:
            _img = cv2.imdecode(
                np.frombuffer(read_remote_bytes(fs, _p), np.uint8), cv2.IMREAD_GRAYSCALE
            )
            if _img is None:
                print(f"  skip unreadable mask {_p}", flush=True)
                continue
            _barcode = _p.stem.split(".")[0]
            upload_bytes(fs, rings_to_csv(mask_to_rings(_img)).encode(), _ring_dir / f"{_barcode}.csv")
            ingested += 1
        print(f"{_cohort}: converted {len(_pngs)} supplied masks -> {_ring_dir}", flush=True)

    print(
        f"annotation ingestion: {ingested} mask(s) converted; "
        f"cohorts with ring CSVs: {[c for c in SOURCES if ANNOT_REGISTRY.get(c, {}).get('standard') == 'ring_csv']}",
        flush=True,
    )
    return (roundtrip_ok,)


@app.cell
def _(WORK_DIR):
    class ProgressTracker:
        """Append-only event log + atomic JSON state + self-refreshing HTML dashboard."""

        def __init__(self, work_dir, total_jobs, total_gb, every=5):
            self.dir = Path(work_dir)
            self.dir.mkdir(parents=True, exist_ok=True)
            self.json_path = self.dir / "progress.json"
            self.jsonl_path = self.dir / "progress.jsonl"
            self.html_path = self.dir / "dashboard.html"
            self.txt_path = self.dir / "status.txt"
            self.every = max(1, int(every))
            self._lk = threading.Lock()
            self.total_jobs = int(total_jobs)
            self.total_gb = float(total_gb)
            self.t0 = time.time()
            self.state = {
                "started": self.t0,
                "updated": self.t0,
                "total_jobs": self.total_jobs,
                "total_gb": round(self.total_gb, 2),
                "done": 0,
                "failed": 0,
                "skipped": 0,
                "tiles_kept": 0,
                "bytes_downloaded": 0,
                "current": None,
                "eta_seconds": None,
                "recent": [],
            }
            self._write()

        # ---------------- events ----------------
        def _log(self, kind, **kw):
            rec = {"ts": round(time.time(), 3), "event": kind, **kw}
            with open(self.jsonl_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")

        def start(self, key, n, size_bytes):
            with self._lk:
                self._start(key, n, size_bytes)

        def _start(self, key, n, size_bytes):
            self.state["current"] = {
                "key": key,
                "index": n,
                "stage": "downloading",
                "size_gb": round(size_bytes / 1e9, 2),
                "since": round(time.time(), 1),
            }
            self.state["updated"] = time.time()
            self._log("start", key=key, index=n, gb=round(size_bytes / 1e9, 3))
            self._write()

        def stage(self, stage):
            if self.state["current"]:
                self.state["current"]["stage"] = stage
                self.state["current"]["since"] = round(time.time(), 1)
            self.state["updated"] = time.time()
            self._log("stage", stage=stage, key=(self.state["current"] or {}).get("key"))
            self._write()

        def finish(self, key, kept, cand, seconds, size_bytes):
            with self._lk:
                self._finish(key, kept, cand, seconds, size_bytes)

        def _finish(self, key, kept, cand, seconds, size_bytes):
            self.state["done"] += 1
            self.state["tiles_kept"] += int(kept)
            self.state["bytes_downloaded"] += int(size_bytes)
            self.state["recent"] = (
                [{"key": key, "status": "ok", "kept": int(kept), "cand": int(cand),
                  "seconds": round(float(seconds), 1), "gb": round(size_bytes / 1e9, 2)},]
                + self.state["recent"]
            )[:40]
            self._recalc()
            self._log("finish", key=key, kept=kept, cand=cand, seconds=round(seconds, 1))
            self._write(bump=True)

        def fail(self, key, err):
            with self._lk:
                self._fail(key, err)

        def _fail(self, key, err):
            self.state["failed"] += 1
            self.state["recent"] = (
                [{"key": key, "status": "failed", "error": str(err)[:180]},]
                + self.state["recent"]
            )[:40]
            self._recalc()
            self._log("fail", key=key, error=str(err)[:300])
            self._write(bump=True)

        def skip(self, key):
            with self._lk:
                self._skip(key)

        def _skip(self, key):
            self.state["skipped"] += 1
            self.state["recent"] = [{"key": key, "status": "skipped"},] + self.state["recent"]
            self.state["recent"] = self.state["recent"][:40]
            self._log("skip", key=key)
            self._write()

        # ---------------- computation ----------------
        def _recalc(self):
            seen = self.state["done"] + self.state["failed"]
            elapsed = max(1e-6, time.time() - self.t0)
            self.state["elapsed_seconds"] = round(elapsed, 1)
            self.state["slides_per_min"] = round(seen / elapsed * 60, 2) if seen else 0.0
            remaining = max(0, self.total_jobs - seen)
            if seen >= 3:
                self.state["eta_seconds"] = round(elapsed / seen * remaining, 0)
            gb_done = self.state["bytes_downloaded"] / 1e9
            self.state["throughput_mb_s"] = round(gb_done * 1000 / elapsed, 1) if gb_done else 0.0

        # ---------------- rendering ----------------
        def _bar(self):
            tot = max(1, self.total_jobs)
            frac = min(1.0, (self.state["done"] + self.state["failed"]) / tot)
            filled = int(round(frac * 40))
            return "#" * filled + "." * (40 - filled), frac

        def _eta_txt(self):
            e = self.state.get("eta_seconds")
            if not e:
                return "-"
            e = int(e)
            return f"{e // 3600}h{(e % 3600) // 60:02d}m"

        def _write(self, bump=False):
            self.state["updated"] = time.time()
            # Unique per process+thread: forked slide workers each hold this object, and a
            # shared "progress.json.tmp" let one worker's os.replace hit a file another had
            # already moved, raising FileNotFoundError and failing an otherwise good slide.
            _sfx = f"{os.getpid()}.{threading.get_ident()}"
            tmp = self.json_path.with_name(f".{self.json_path.name}.{_sfx}.tmp")
            tmp.write_text(json.dumps(self.state, indent=1))
            os.replace(tmp, self.json_path)

            bar, frac = self._bar()
            cur = self.state["current"] or {}
            rows = "".join(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                    r.get("key", "")[:46],
                    r.get("status", ""),
                    r.get("kept", ""),
                    r.get("seconds", r.get("error", "")),
                )
                for r in self.state["recent"][:25]
            )
            html = f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="20">
<title>UCEC tiling progress</title>
<style>
body{{font:14px/1.45 -apple-system,Segoe UI,Roboto,sans-serif;margin:24px;background:#fafafa;color:#111}}
h1{{font-size:18px;margin:0 0 12px}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:14px 0}}
.card{{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:10px 12px}}
.k{{color:#666;font-size:11px;text-transform:uppercase;letter-spacing:.04em}}
.v{{font-size:20px;font-weight:600;margin-top:2px}}
pre{{background:#fff;border:1px solid #e3e3e3;border-radius:6px;padding:8px;overflow:auto}}
table{{border-collapse:collapse;width:100%;background:#fff;border:1px solid #e3e3e3}}
td,th{{border-bottom:1px solid #eee;padding:5px 8px;text-align:left;font-size:12px}}
th{{background:#f4f4f4}}
</style></head><body>
<h1>UCEC WSI tiling - live progress</h1>
<pre>{bar}  {frac * 100:.1f}%</pre>
<div class="grid">
<div class="card"><div class="k">done</div><div class="v">{self.state['done']} / {self.total_jobs}</div></div>
<div class="card"><div class="k">failed</div><div class="v">{self.state['failed']}</div></div>
<div class="card"><div class="k">tiles kept</div><div class="v">{self.state['tiles_kept']:,}</div></div>
<div class="card"><div class="k">ETA</div><div class="v">{self._eta_txt()}</div></div>
<div class="card"><div class="k">slides/min</div><div class="v">{self.state.get('slides_per_min', 0)}</div></div>
<div class="card"><div class="k">throughput</div><div class="v">{self.state.get('throughput_mb_s', 0)} MB/s</div></div>
<div class="card"><div class="k">downloaded</div><div class="v">{self.state['bytes_downloaded'] / 1e9:.2f} GB</div></div>
<div class="card"><div class="k">current</div><div class="v" style="font-size:13px">{cur.get('key', '-')}<br><span style="color:#666">{cur.get('stage', '')}</span></div></div>
</div>
<h1 style="margin-top:20px">Recent slides</h1>
<table><tr><th>slide</th><th>status</th><th>tiles</th><th>s / error</th></tr>{rows}</table>
<p style="color:#888;font-size:11px;margin-top:14px">updated {time.strftime('%Y-%m-%d %H:%M:%S')} - auto-refreshes every 20 s</p>
</body></html>"""
            _h = self.html_path.with_name(f".{self.html_path.name}.{_sfx}.tmp")
            _h.write_text(html)
            os.replace(_h, self.html_path)

            _pp = self.txt_path.with_name(f".{self.txt_path.name}.{_sfx}.tmp")
            _pp.write_text(
                f"{self.state['done']}/{self.total_jobs} done | failed {self.state['failed']} | "
                f"tiles {self.state['tiles_kept']:,} | {self.state.get('slides_per_min', 0)} slides/min | "
                f"{self.state.get('throughput_mb_s', 0)} MB/s | ETA {self._eta_txt()} | "
                f"now: {(self.state['current'] or {}).get('key', '-')} "
                f"[{(self.state['current'] or {}).get('stage', '')}]\n"
            )
            os.replace(_pp, self.txt_path)

    return (ProgressTracker,)


@app.cell
def _():
    run_now = mo.ui.run_button(label="Run pipeline")
    run_now
    return (run_now,)


@app.cell
def _(
    AUTO,
    DASHBOARD_EVERY,
    GDC_CLIENT_ZIP_NAME,
    GDC_PROCESSES,
    KEEP_LOCAL_SVS,
    MAX_GB,
    OVERWRITE,
    PRUNE_EMPTY,
    ProgressTracker,
    SLIDE_LIMIT,
    SOURCES,
    TIME_BUDGET_H,
    WORK_DIR,
    WORKERS,
    cfg,
    fs,
    jobs,
    processed_path,
    run_now,
    slides_path,
    tcga_path,
    total_gb,
    tumor_annotations,
):
    mo.stop(
        not (run_now.value or AUTO),
        mo.md("Press **Run pipeline** to start (currently idle)."),
    )

    # ---------- preflight: storage must be writable, tooling must exist ----------
    print("== preflight", flush=True)
    _probe = processed_path / "_write_probe.txt"
    upload_bytes(fs, b"ok", _probe)
    if not remote_exists(fs, _probe):
        raise RuntimeError(f"storage not writable: {_probe}")

    _local_zip = WORK_DIR / GDC_CLIENT_ZIP_NAME
    if not _local_zip.exists() and remote_exists(fs, tcga_path / GDC_CLIENT_ZIP_NAME):
        download_from_drive(fs, tcga_path / GDC_CLIENT_ZIP_NAME, _local_zip)
    gdc_bin = install_gdc_client(_local_zip, WORK_DIR / "gdc_client")
    _use_gdc = gdc_bin is not None
    if _use_gdc:
        print(
            "gdc-client:",
            subprocess.run([str(gdc_bin), "--version"], capture_output=True, text=True).stdout.strip(),
            flush=True,
        )

    _idc_client = None
    if any(src["backend"] == "idc" for src in SOURCES.values()):
        import idc_index

        _idc_client = idc_index.IDCClient()
        print(f"idc-index ready: {len(_idc_client.index):,} series indexed", flush=True)

    # ---------- work selection (resume-aware) ----------
    if PRUNE_EMPTY:
        print(f"pruned {prune_empty_slide_folders(fs, slides_path)} empty slide folders", flush=True)
    _t = time.time()
    _done_keys = set() if OVERWRITE else completed_slide_keys(fs, slides_path)
    print(f"resume scan: {len(_done_keys)} complete slides found in {time.time() - _t:.1f}s", flush=True)
    _pending, _skipped = [], 0
    for _job in jobs:
        if _job["slide_key"] in _done_keys:
            _skipped += 1
            continue
        _pending.append(_job)
    if SLIDE_LIMIT:
        _pending = _pending[:SLIDE_LIMIT]
    if not _pending:
        mo.stop(True, mo.md(f"Nothing to do - all {_skipped} slides already complete."))

    _pending_gb = sum(j["size"] for j in _pending) / 1e9
    _prog = ProgressTracker(WORK_DIR, len(_pending), _pending_gb, DASHBOARD_EVERY)
    print(
        f"pending {len(_pending)} slides ({_pending_gb:.1f} GB) | workers {WORKERS} | "
        f"budget {TIME_BUDGET_H or 'unlimited'} h | skipped {_skipped}",
        flush=True,
    )

    def _push_dashboard():
        try:
            for _p in (_prog.html_path, _prog.txt_path, _prog.json_path):
                if _p.exists():
                    upload_file(fs, _p, processed_path / _p.name)
        except Exception as _e:  # telemetry must never kill the run
            print(f"  [dashboard push failed: {_e}]", flush=True)

    # ---------- fetchers ----------
    IDC_DOWNLOAD_TIMEOUT_S = 900  # a blocked IDC bucket must fail a slide, not wedge the job
    def _fetch_gdc(job, dl_dir):
        return gdc_download_single(
            job, dl_dir, gdc_bin=gdc_bin, prefer_gdc_client=_use_gdc,
            gdc_processes=GDC_PROCESSES, show_bar=False,
        )

    def _fetch_idc(job, dl_dir):
        _dest = Path(dl_dir) / job["id"]
        _hits = list(_dest.rglob("*.dcm")) if _dest.exists() else []
        if not _hits:
            # idc-index shells out to its own downloader with no timeout. On a node whose
            # egress to the IDC buckets is blackholed this blocks forever (observed: gpu1
            # sat 52 min with zero bytes while the same series pulled in 38 s from the login
            # node). Run it in a daemon thread so a blocked endpoint becomes a failed slide
            # with a legible reason instead of a wedged job.
            _err: list[BaseException] = []

            def _pull():
                try:
                    _idc_client.download_from_selection(
                        downloadDir=str(_dest), seriesInstanceUID=[job["id"]],
                        quiet=True, show_progress_bar=False,
                    )
                except BaseException as _exc:  # surface inside the worker, not a silent thread
                    _err.append(_exc)

            _t = threading.Thread(target=_pull, daemon=True)
            _t.start()
            _t.join(IDC_DOWNLOAD_TIMEOUT_S)
            if _t.is_alive():
                raise TimeoutError(
                    f"IDC download exceeded {IDC_DOWNLOAD_TIMEOUT_S}s for {job['id']} "
                    f"(no bytes: check egress to the IDC S3/GCS buckets from this node)"
                )
            if _err:
                raise _err[0]
            _hits = list(_dest.rglob("*.dcm"))
        if not _hits:
            raise RuntimeError(f"IDC returned no DICOM for {job['id']}")
        return _hits[0].parent

    # ---------- shared stop conditions ----------
    _dl_dir = WORK_DIR / "wsi_download"
    _out_root = WORK_DIR / "wsi_out"
    _deadline = time.time() + TIME_BUDGET_H * 3600 if TIME_BUDGET_H else None
    _gb_lock = threading.Lock()
    _state = {"gb": 0.0, "stop": None, "n": 0, "lock": threading.Lock()}

    def _should_stop() -> str | None:
        if _state["stop"]:
            return _state["stop"]
        if _deadline and time.time() > _deadline:
            _state["stop"] = f"time budget exhausted ({TIME_BUDGET_H} h)"
        elif MAX_GB and _state["gb"] >= MAX_GB:
            _state["stop"] = f"max_gb reached ({_state['gb']:.1f} GB)"
        return _state["stop"]

    # ---------- one slide, start to finish ----------
    def _process(_job):
        _key = _job["slide_key"]
        with _state["lock"]:
            _state["n"] += 1
            _idx = _state["n"]

        _out = _out_root / _key
        shutil.rmtree(_out, ignore_errors=True)
        _out.mkdir(parents=True, exist_ok=True)
        _src = None
        _t0 = time.time()
        _prog.start(_key, _idx, _job["size"])
        try:
            _prog.stage("downloading")
            _src = _fetch_gdc(_job, _dl_dir) if _job["backend"] == "gdc" else _fetch_idc(_job, _dl_dir)

            _prog.stage("tiling")
            _meta = tile_slide(
                _src, _key, _out, cfg,
                annotation=tumor_annotations.get(_job["barcode"]),
                show_tile_bar=False,
            )
            _meta.update(
                {
                    "cohort": _job["cohort"],
                    "patient_id": _job["patient_id"],
                    "slide_key": _key,
                    "source_backend": _job["backend"],
                    "source_id": _job["id"],
                    "reader": slide_backend(_src),
                    "tumor_annot_status": (
                        "annotated" if tumor_annotations.get(_job["barcode"]) else "no_annotation"
                    ),
                }
            )
            (_out / "slide_meta.json").write_text(json.dumps(_meta, indent=1, default=str))

            # release the multi-GB source before the upload
            if not KEEP_LOCAL_SVS:
                shutil.rmtree(_dl_dir / _job["id"], ignore_errors=True)
                gc.collect()

            _prog.stage("uploading")
            _remote = slides_path / _key
            for _name in ("tiles.tar", "tile_index.parquet", "rejected_samples.tar",
                          "thumbnail.jpg", "slide_meta.json"):
                upload_file(fs, _out / _name, _remote / _name)
                if _name != "slide_meta.json":
                    (_out / _name).unlink(missing_ok=True)
                gc.collect()
            if not remote_exists(fs, _remote / "slide_meta.json"):
                raise RuntimeError("post-upload verification failed")

            with _gb_lock:
                _state["gb"] += _job["size"] / 1e9
            _prog.finish(_key, _meta["n_kept"], _meta["n_candidates"], time.time() - _t0, _job["size"])
            print(
                f"[{_idx}/{len(_pending)}] {_key} ok {_meta['n_kept']}/{_meta['n_candidates']} tiles "
                f"{_meta['seconds']}s | ETA {_prog._eta_txt()}",
                flush=True,
            )
            return ("ok", _key, _meta)
        except Exception as _e:
            _err = f"{type(_e).__name__}: {_e}"
            _prog.fail(_key, _err)
            print(f"[{_idx}/{len(_pending)}] {_key} FAILED -> {_err}", flush=True)
            return ("fail", _key, _err)
        finally:
            shutil.rmtree(_out, ignore_errors=True)
            shutil.rmtree(_dl_dir / _job["id"], ignore_errors=True)
            gc.collect()

    # ---------- dispatch ----------
    results, failures = [], []
    _done = 0

    if WORKERS <= 1:
        for _job in _pending:
            if _should_stop():
                print(f"stopping: {_state['stop']}", flush=True)
                break
            _status, _key, _payload = _process(_job)
            (results.append(_payload) if _status == "ok" else failures.append((_key, _payload)))
            _done += 1
            if _done % DASHBOARD_EVERY == 0:
                _push_dashboard()
    else:
        with ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="tile") as _pool:
            _futs = {}
            for _job in _pending:
                if _should_stop():
                    print(f"stopping intake: {_state['stop']}", flush=True)
                    break
                _futs[_pool.submit(_process, _job)] = _job["slide_key"]
            for _fut in as_completed(_futs):
                _status, _key, _payload = _fut.result()
                (results.append(_payload) if _status == "ok" else failures.append((_key, _payload)))
                _done += 1
                if _done % DASHBOARD_EVERY == 0:
                    _push_dashboard()

    _push_dashboard()
    print(
        f"== finished: {len(results)} ok, {len(failures)} failed, {_skipped} skipped, "
        f"{_state['gb']:.1f} GB pulled | stop={_state['stop'] or 'queue empty'}",
        flush=True,
    )
    failures, results, skipped = failures, results, _skipped
    return failures, results, skipped


@app.cell
def _(WORK_DIR, failures, results, skipped):
    _rows = []
    for _m in results:
        _rows.append(
            {
                "cohort": _m.get("cohort", ""),
                "slide": _m.get("slide_key", ""),
                "kept": _m.get("n_kept", 0),
                "candidates": _m.get("n_candidates", 0),
                "kept_frac": round(
                    (_m.get("n_kept", 0) / max(1, _m.get("n_candidates", 1))), 3
                ),
                "mpp": round(float(_m.get("effective_mpp", 0) or 0), 3),
                "seconds": round(float(_m.get("seconds", 0) or 0), 1),
                "reader": _m.get("reader", ""),
                "annot": _m.get("tumor_annot_status", ""),
            }
        )

    if _rows:
        _df = pl.DataFrame(_rows)
        _by = (
            _df.group_by("cohort")
            .agg(
                pl.len().alias("slides"),
                pl.col("kept").sum().alias("tiles"),
                pl.col("kept_frac").mean().round(3).alias("mean_kept_frac"),
                pl.col("seconds").median().alias("median_s"),
            )
            .sort("cohort")
        )
        _summary_md = mo.md(
            f"""
            ### Session summary

            {mo.ui.table(_df.sort("cohort"), pagination=False, selection=None)}

            **Per cohort**

            {mo.ui.table(_by, pagination=False, selection=None)}

            skipped (already complete): **{skipped}** &nbsp;|&nbsp;
            succeeded: **{len(results)}** &nbsp;|&nbsp; failed: **{len(failures)}**
            """
        )
    else:
        _summary_md = mo.md(
            f"Nothing processed this run. Skipped {skipped}, failed {len(failures)}."
        )

    if failures:
        _fail_md = mo.md(
            "**Failures**\n\n"
            + "\n".join(f"- `{k}` - {v}" for k, v in failures[:30])
        )
    else:
        _fail_md = mo.md("")

    _dash = Path(WORK_DIR) / "dashboard.html"
    _dash_md = (
        mo.Html(_dash.read_text())
        if _dash.exists()
        else mo.md("_dashboard.html not written yet_")
    )

    mo.vstack([_summary_md, _fail_md, _dash_md])
    return


if __name__ == "__main__":
    app.run()
