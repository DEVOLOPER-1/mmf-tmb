"""Pull the shared Drive slide_npy store into the running HPC job's node-local ELF store.

The HPC extract's done-check is LOCAL (a slide is done once /tmp/elf_store/<fm>/<key>.npy exists),
so without this it would re-encode slides the Molab account already embedded and uploaded to Drive.
This sync downloads any Drive slide_npy/<fm>/<key>.npy missing locally, making the HPC pipeline
skip the other account's finished work. Additive only: it never deletes or overwrites a local npy
whose size already matches Drive. Run inside the live job (node-local /tmp) via:

    srun --jobid=<elf job> --overlap /tmp/elf-venv/bin/python scripts/sync_elf_store.py

Same Drive transport/credentials as upload_elf_embeddings.py (the reverse direction).
"""
import os
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

PHASE2 = "1m9-taasmWh64ZKb8kmONzLTG1QzIQ99Y"   # nature_inspired_project/phase_2
STORE = Path(os.environ.get("UTERUS_ELF_STORE", "/tmp/elf_store"))

creds = Credentials.from_authorized_user_file(os.path.expanduser("~/.config/pydata/pydata_google_credentials.json"))
if creds.expired and creds.refresh_token:
    from google.auth.transport.requests import Request
    creds.refresh(Request())
srv = build("drive", "v3", credentials=creds, cache_discovery=False)

_fc = {}
def ensure_folder(parent, name):
    key = (parent, name)
    if key in _fc:
        return _fc[key]
    q = f"'{parent}' in parents and name='{name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    r = srv.files().list(q=q, fields="files(id)", supportsAllDrives=True, includeItemsFromAllDrives=True).execute(num_retries=3)
    if r.get("files"):
        fid = r["files"][0]["id"]
    else:
        fid = srv.files().create(body={"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent]},
                                 fields="id", supportsAllDrives=True).execute(num_retries=3)["id"]
    _fc[key] = fid
    return fid

def list_children(parent):
    """Paginated name->(id,size) listing (the default page is 100; ~2k files need paging)."""
    out, token = {}, None
    while True:
        r = srv.files().list(q=f"'{parent}' in parents and trashed=false",
                             fields="nextPageToken, files(id,name,size)", pageSize=1000, pageToken=token,
                             supportsAllDrives=True, includeItemsFromAllDrives=True).execute(num_retries=3)
        for f in r.get("files", []):
            out[f["name"]] = (f["id"], int(f.get("size", -1)))
        token = r.get("nextPageToken")
        if not token:
            break
    return out

def download(fid, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp"
    req = srv.files().get_media(fileId=fid, supportsAllDrives=True)
    with open(tmp, "wb") as fh:
        dl = MediaIoBaseDownload(fh, req, chunksize=16 * 1024 * 1024)
        done = False
        while not done:
            _, done = dl.next_chunk(num_retries=3)
    tmp.replace(dest)

def main():
    root = ensure_folder(PHASE2, "Proposed_ELF_NIC_TrackD")
    emb = ensure_folder(root, "embeddings")
    npy_root = ensure_folder(emb, "slide_npy")
    n = 0
    for fm_dir in sorted(list_children(npy_root).items()):
        name, (fid, _) = fm_dir
        dst_root = STORE / name
        for fname, (file_id, size) in sorted(list_children(fid).items()):
            if not fname.endswith(".npy"):
                continue
            dest = dst_root / fname
            if dest.is_file() and (size < 0 or dest.stat().st_size == size):
                continue
            download(file_id, dest)
            n += 1
    print(f"synced {n} new ELF slide npy from Drive into {STORE}", flush=True)

if __name__ == "__main__":
    main()
