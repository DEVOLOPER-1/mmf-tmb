"""Google Drive tile staging: per-slide materialize -> encode -> prune (quota-safe).

Uses the cached pydata OAuth credentials (~/.config/pydata/pydata_google_credentials.json) — the
same ones the CAMIL/DTFD notebooks use. Downloads ONE slide's tiles.tar at a time to node-local
/tmp; the caller prunes after encoding. No persistent NFS tile copy (30 GB home quota). The
Track A tiles live only on Drive: tile256_mpp0.50_jpg95_tum50/slides/<slide_key>/tiles.tar.
"""
from __future__ import annotations

import os
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

CREDS = os.path.expanduser("~/.config/pydata/pydata_google_credentials.json")
TILE256_FOLDER = "1o6ilJCn20U0XSjMCr50MU5vVvxTF3H4Y"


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


def slides_folder_id(srv, tile256: str = TILE256_FOLDER) -> str:
    return child_id(srv, tile256, "slides")


def download_tiles_tar(srv, slides_id: str, slide_key: str, dest_dir: str | Path) -> Path:
    """Materialize one slide's tiles.tar into dest_dir; return the local tar path."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    slide_id = child_id(srv, slides_id, slide_key)
    tar_id = child_id(srv, slide_id, "tiles.tar", folder=False)
    out = dest / "tiles.tar"
    req = srv.files().get_media(fileId=tar_id, supportsAllDrives=True)
    with open(out, "wb") as fh:
        dl = MediaIoBaseDownload(fh, req)
        done = False
        while not done:
            _, done = dl.next_chunk()
    return out
