"""Google Drive tile staging: per-slide materialize -> encode -> prune (quota-safe).

Uses the cached pydata OAuth credentials (~/.config/pydata/pydata_google_credentials.json) — the
same ones the CAMIL/DTFD notebooks use. Downloads ONE slide's tiles.tar at a time to node-local
/tmp; the caller prunes after encoding. No persistent NFS tile copy (30 GB home quota). The
The source tiles live only on Drive: tile256_mpp0.50_jpg95_tum50/slides/<slide_key>/tiles.tar.
"""
from __future__ import annotations

import os
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

CREDS = os.path.expanduser("~/.config/pydata/pydata_google_credentials.json")
# Drive folder IDs come from the environment (see .env.example). An empty value fails at use with the
# variable name, so no ID is committed.
TILE256_FOLDER = os.environ.get("UTERUS_TILE256_FOLDER_ID", "")

# phase_2/Proposed_ELF_NIC_TrackD/embeddings/slide_npy/<fm> — the shared upload target. Both the
# HPC chain and the Molab notebook write here, so a slide already pooled on Drive must be skipped
# by the HPC extractor (its local --store-dir done-check alone would re-encode Molab's slides).
SLIDE_NPY_FOLDERS = {
    fm: os.environ.get(f"UTERUS_SLIDE_NPY_{fm.upper()}_ID", "")
    for fm in ("uni", "conch", "gigapath", "virchow2", "h0")
}


def require_id(value: str, name: str) -> str:
    """Return a Drive folder ID, or fail with the environment variable that should hold it."""
    value = (value or "").strip()
    if not value:
        raise RuntimeError(f"set {name} to a Drive folder ID (see .env.example)")
    return value


def drive_done_keys(srv, fms) -> set:
    """Slide keys whose pooled .npy exists on Drive for EVERY fm in fms (intersection).

    Lets the HPC extractor skip slides the Molab notebook (or a prior run) already uploaded,
    so the two producers do not re-encode each other's completed slides.
    """
    sets = []
    for fm in fms:
        fid = require_id(SLIDE_NPY_FOLDERS[fm], f"UTERUS_SLIDE_NPY_{fm.upper()}_ID")
        names, tok = set(), None
        while True:
            r = srv.files().list(
                q=f"'{fid}' in parents and trashed=false",
                fields="nextPageToken,files(name)", pageSize=1000, pageToken=tok,
                supportsAllDrives=True, includeItemsFromAllDrives=True,
            ).execute(num_retries=3)
            names.update(f["name"][:-4] for f in r.get("files", []) if f["name"].endswith(".npy"))
            tok = r.get("nextPageToken")
            if not tok:
                break
        sets.append(names)
    return set.intersection(*sets) if sets else set()


def drive_service():
    creds = Credentials.from_authorized_user_file(CREDS)
    if creds.expired and creds.refresh_token:
        from google.auth.transport.requests import Request

        creds.refresh(Request())
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def child_id(srv, parent_id: str, name: str, *, folder: bool = True) -> str:
    mime = " and mimeType='application/vnd.google-apps.folder'" if folder else ""
    escaped = name.replace("'", "\\'")
    q = f"'{parent_id}' in parents and name='{escaped}' and trashed=false{mime}"
    r = srv.files().list(q=q, fields="files(id)", pageSize=10, supportsAllDrives=True,
                         includeItemsFromAllDrives=True).execute(num_retries=3)
    files = r.get("files", [])
    if not files:
        raise FileNotFoundError(f"Drive: {name!r} not found under {parent_id}")
    return files[0]["id"]


def slides_folder_id(srv, tile256: str | None = None) -> str:
    tile256 = require_id(tile256 or TILE256_FOLDER, "UTERUS_TILE256_FOLDER_ID")
    return child_id(srv, tile256, "slides")


def download_tiles_tar(srv, slides_id: str, slide_key: str, dest_dir: str | Path,
                       retries: int = 3) -> Path:
    """Materialize one slide's tiles.tar into dest_dir; return the local tar path.

    Validates the download (byte size against Drive metadata + a full tar member-table read) and
    retries on a truncated/corrupt file, so an interrupted transfer never leaves a bad tiles.tar
    that later crashes tile loading with tarfile.ReadError.
    """
    from mmf_tmb.elf_features.tiles import tiles_tar_ok

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    slide_id = child_id(srv, slides_id, slide_key)
    tar_id = child_id(srv, slide_id, "tiles.tar", folder=False)
    meta = srv.files().get(fileId=tar_id, fields="size", supportsAllDrives=True).execute(num_retries=3)
    expected = int(meta.get("size", 0))
    out = dest / "tiles.tar"
    for _attempt in range(retries):
        with open(out, "wb") as fh:
            dl = MediaIoBaseDownload(fh, srv.files().get_media(fileId=tar_id, supportsAllDrives=True))
            done = False
            while not done:
                _, done = dl.next_chunk()
        size_ok = expected == 0 or out.stat().st_size == expected
        if size_ok and tiles_tar_ok(out):
            return out
        out.unlink(missing_ok=True)
    raise OSError(f"tiles.tar for {slide_key} still corrupt after {retries} downloads")
