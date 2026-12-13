"""Upload completed proposed-approach (ELF + NIC) artifacts to the Drive phase_2 folder.

Mirrors scripts/upload_dtfd_folds.py: dedup by size, ensure_folder, resumable upload. Creates
phase_2/Proposed_ELF_NIC_TrackD and uploads each arm's run directory, the cross-arm comparison,
and the patient embedding parquet (+ its sha256). Runs once; the launcher loop can call it every
few minutes. Never uploads weights or tile images.
"""
from __future__ import annotations

import hashlib
import mimetypes
import os
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

PHASE2 = "1m9-taasmWh64ZKb8kmONzLTG1QzIQ99Y"
REPO = Path(os.environ.get("UTERUS_REPO", os.path.expanduser("~/mmf_tmb")))
RUNS = Path(os.environ.get("UTERUS_OUT", REPO / "runs/proposed_elf_nic"))
EMBEDDINGS = Path(os.environ.get("UTERUS_ELF_EMBEDDINGS", REPO / "work/elf/elf_patient_embeddings.parquet"))
CRED = os.path.expanduser("~/.config/pydata/pydata_google_credentials.json")

creds = Credentials.from_authorized_user_file(CRED)
if creds.expired and creds.refresh_token:
    from google.auth.transport.requests import Request

    creds.refresh(Request())
srv = build("drive", "v3", credentials=creds, cache_discovery=False)

_fc: dict[tuple[str, str], str] = {}


def ensure_folder(parent: str, name: str) -> str:
    key = (parent, name)
    if key in _fc:
        return _fc[key]
    q = (f"'{parent}' in parents and name='{name}' and "
         "mimeType='application/vnd.google-apps.folder' and trashed=false")
    r = srv.files().list(q=q, fields="files(id)", supportsAllDrives=True,
                         includeItemsFromAllDrives=True).execute(num_retries=3)
    if r.get("files"):
        fid = r["files"][0]["id"]
    else:
        fid = srv.files().create(
            body={"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent]},
            fields="id", supportsAllDrives=True).execute(num_retries=3)["id"]
    _fc[key] = fid
    return fid


def upload(local: Path, parent: str) -> bool:
    name, size = local.name, local.stat().st_size
    q = f"'{parent}' in parents and name='{name}' and trashed=false"
    r = srv.files().list(q=q, fields="files(id,size)", supportsAllDrives=True,
                         includeItemsFromAllDrives=True).execute(num_retries=3)
    files, keep = r.get("files", []), None
    for f in files:
        if keep is None:
            keep = f
        else:
            srv.files().update(fileId=f["id"], body={"trashed": True},
                               supportsAllDrives=True).execute(num_retries=3)
    if keep is not None and int(keep.get("size", -1)) == size:
        return False
    media = MediaFileUpload(str(local), mimetype=mimetypes.guess_type(name)[0] or "application/octet-stream",
                            resumable=True)
    if keep is not None:
        srv.files().update(fileId=keep["id"], media_body=media,
                           supportsAllDrives=True).execute(num_retries=3)
    else:
        srv.files().create(body={"name": name, "parents": [parent]}, media_body=media, fields="id",
                           supportsAllDrives=True).execute(num_retries=3)
    return True


def upload_tree(local_dir: Path, parent: str) -> int:
    n = 0
    for f in sorted(local_dir.rglob("*")):
        if f.is_file():
            rel_parent = parent
            for part in f.relative_to(local_dir).parent.parts:
                rel_parent = ensure_folder(rel_parent, part)
            if upload(f, rel_parent):
                n += 1
                print("uploaded", f.relative_to(local_dir), flush=True)
    return n


def main() -> None:
    root = ensure_folder(PHASE2, "Proposed_ELF_NIC_TrackD")
    n = 0
    if RUNS.is_dir():
        n += upload_tree(RUNS, root)
    if EMBEDDINGS.is_file():
        emb_dir = ensure_folder(root, "embeddings")
        if upload(EMBEDDINGS, emb_dir):
            n += 1
            print("uploaded embeddings/" + EMBEDDINGS.name, flush=True)
        digest = hashlib.sha256(EMBEDDINGS.read_bytes()).hexdigest()
        sha_file = EMBEDDINGS.with_suffix(".sha256")
        sha_file.write_text(f"{digest}  {EMBEDDINGS.name}\n")
        if upload(sha_file, emb_dir):
            n += 1
    print(f"uploaded {n} new files to phase_2/Proposed_ELF_NIC_TrackD", flush=True)


if __name__ == "__main__":
    main()
