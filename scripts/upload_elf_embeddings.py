"""Upload per-slide ELF slide embeddings (.npy) to the Drive phase_2 folder as they are produced.

The extraction chunks write pooled slide vectors to a node-local store (/tmp/elf_store/<fm>).
Without an upload they live only on the compute node and are lost on reboot. This mirrors
upload_dtfd_clam.py: update-in-place, size-dedup, resumable. Runs after each chunk's convert step
and/or on a timer, so Drive shows live progress and the embeddings survive a node loss.
"""
import mimetypes
import os
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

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

def upload(local, parent):
    name = local.name
    size = local.stat().st_size
    q = f"'{parent}' in parents and name='{name}' and trashed=false"
    r = srv.files().list(q=q, fields="files(id,name,size)", supportsAllDrives=True, includeItemsFromAllDrives=True).execute(num_retries=3)
    files = r.get("files", [])
    keep = None
    for f in files:
        if keep is None:
            keep = f
        else:
            srv.files().update(fileId=f["id"], body={"trashed": True}, supportsAllDrives=True).execute(num_retries=3)
    if keep is not None and int(keep.get("size", -1)) == size:
        return False
    media = MediaFileUpload(str(local), mimetype=mimetypes.guess_type(name)[0] or "application/octet-stream", resumable=True)
    if keep is not None:
        srv.files().update(fileId=keep["id"], media_body=media, supportsAllDrives=True).execute(num_retries=3)
    else:
        srv.files().create(body={"name": name, "parents": [parent]}, media_body=media, fields="id",
                           supportsAllDrives=True).execute(num_retries=3)
    return True

def main():
    if not STORE.is_dir():
        print(f"no ELF store at {STORE}", flush=True)
        return
    root = ensure_folder(PHASE2, "Proposed_ELF_NIC_TrackD")
    emb = ensure_folder(root, "embeddings")
    npy_root = ensure_folder(emb, "slide_npy")
    n = 0
    for fmdir in sorted(STORE.iterdir()):
        if not fmdir.is_dir():
            continue
        dst = ensure_folder(npy_root, fmdir.name)
        for f in sorted(fmdir.glob("*.npy")):
            if upload(f, dst):
                n += 1
    print(f"uploaded {n} new ELF slide npy files to phase_2/Proposed_ELF_NIC_TrackD/embeddings/slide_npy", flush=True)

if __name__ == "__main__":
    main()
