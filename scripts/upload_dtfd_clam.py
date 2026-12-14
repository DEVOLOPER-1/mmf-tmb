"""Upload per-slide CLAM feature caches (.pt) to the DTFD Drive folder as they are extracted.

Gives live Drive progress during Step A (the fold/model uploads only exist after training).
Update-in-place + dedup, mirrors upload_dtfd_folds.py. Runs once per launcher loop tick.
"""
import os, mimetypes
from pathlib import Path
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

REPL = "1IVndDQSVxbb8d3-Wv8i-stAw8VrVYTPx"   # Zhang_2025_DTFD_Cell_MIL_Replication
CLAM = Path(os.environ.get("DTFD_CLAM_CACHE", "/tmp/dtfd_clam_cache"))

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
    name = local.name; size = local.stat().st_size
    q = f"'{parent}' in parents and name='{name}' and trashed=false"
    r = srv.files().list(q=q, fields="files(id,name,size)", supportsAllDrives=True, includeItemsFromAllDrives=True).execute(num_retries=3)
    files = r.get("files", []); keep = None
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
    dst = ensure_folder(REPL, "clam_features")
    n = 0
    for f in sorted(CLAM.glob("*.pt")):
        if upload(f, dst):
            n += 1
    print(f"uploaded {n} new CLAM feature files", flush=True)

if __name__ == "__main__":
    main()
