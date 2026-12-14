"""Upload completed DTFD fold results to the Drive replication folder as they finish.
Mirrors the notebook's Step F layout. Runs once (called by the launcher loop every 5 min).
"""
import os, mimetypes
from pathlib import Path
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

PHASE1 = "1WI5fDGcoPH_kLpr41wvRAgZ9kOv3MXfS"
WORK = Path(os.path.expanduser("~/mmf_tmb/work/dtfd"))
OUT = WORK / "dtfd_image_only"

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
    r = srv.files().list(q=q, fields="files(id,size)", supportsAllDrives=True, includeItemsFromAllDrives=True).execute(num_retries=3)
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
    repl = ensure_folder(PHASE1, "Zhang_2025_DTFD_Cell_MIL_Replication")
    n = 0
    for name in ["labels.csv", "cell_features.csv", "eval_summary.csv", "benchmark_vs_camil.csv",
                 "external_metrics.json", "cptac_patient_preds.csv"]:
        f = WORK / name
        if f.is_file() and upload(f, repl):
            n += 1; print("uploaded", name, flush=True)
    folds_dir = WORK / "data" / "dtfd"
    if folds_dir.is_dir():
        dst = ensure_folder(repl, "folds")
        for f in sorted(folds_dir.glob("*.csv")):
            if upload(f, dst):
                n += 1; print("uploaded folds/" + f.name, flush=True)
    mr = OUT / "model_results"
    if mr.is_dir():
        dst = ensure_folder(repl, "model_results")
        for f in sorted(mr.iterdir()):
            if f.is_file() and upload(f, dst):
                n += 1; print("uploaded model_results/" + f.name, flush=True)
    clam = Path(os.environ.get("DTFD_CLAM_CACHE", "/tmp/dtfd_clam_cache"))
    if clam.is_dir():
        cdst = ensure_folder(repl, "clam_features")
        for f in sorted(clam.glob("*.pt")):
            if upload(f, cdst):
                n += 1
    print(f"uploaded {n} new files", flush=True)

if __name__ == "__main__":
    main()
