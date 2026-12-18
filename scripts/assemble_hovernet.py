"""Assemble patient-level 20-d HoVer-Net nuclear features from Google Drive or a local folder.

Drive folder: the one named by UTERUS_HOVERNET_FOLDER_ID (DTFD HoVer-Net outputs), or --folder-id.
Supports:
  - `cell_features.csv` (`ID, f1..f20`, fast path)
  - `<barcode>/cell_vec.json`
  - `<barcode>/json.tar.gz` or loose `<barcode>/*.json`

Credentials are read from `~/.config/pydata/pydata_google_credentials.json` (never hardcoded).
Outputs a patient-level parquet with canonical `patient_id` and 20 biologically named `hv_*` columns.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from mmf_tmb.proposed.hovernet import (
    HOVERNET_DRIVE_FOLDER_ID,
    aggregate_hovernet_jsons,
    aggregate_hovernet_tar,
    build_slide_to_patient_map,
    load_hovernet_dir,
    load_hovernet_table,
)

DEFAULT_CRED = os.path.expanduser("~/.config/pydata/pydata_google_credentials.json")


def _drive_service(cred_path: str = DEFAULT_CRED):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = Credentials.from_authorized_user_file(cred_path)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _list_children(srv, folder_id: str) -> list[dict]:
    items: list[dict] = []
    page_token = None
    while True:
        resp = (
            srv.files()
            .list(
                q=f"'{folder_id}' in parents and trashed=false",
                fields="nextPageToken, files(id, name, mimeType, size)",
                pageSize=1000,
                pageToken=page_token,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute(num_retries=3)
        )
        items.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return items


def _download_bytes(srv, file_id: str) -> bytes:
    from googleapiclient.http import MediaIoBaseDownload

    req = srv.files().get_media(fileId=file_id, supportsAllDrives=True)
    buf = io.BytesIO()
    dl = MediaIoBaseDownload(buf, req)
    done = False
    while not done:
        _, done = dl.next_chunk(num_retries=3)
    return buf.getvalue()


def assemble_from_drive(
    folder_id: str,
    index_path: Path,
    cred_path: str = DEFAULT_CRED,
    prefer_csv: bool = True,
) -> pl.DataFrame:
    from mmf_tmb.proposed.hovernet import _pool_rows_to_patients

    srv = _drive_service(cred_path)
    children = _list_children(srv, folder_id)
    by_name = {c["name"]: c for c in children}

    if prefer_csv and "cell_features.csv" in by_name:
        raw = _download_bytes(srv, by_name["cell_features.csv"]["id"])
        df = pl.read_csv(io.BytesIO(raw))
        return load_hovernet_table(df, index_path=index_path)

    slide_map = build_slide_to_patient_map(index_path)
    rows: list[tuple[str, np.ndarray]] = []
    folders = [c for c in children if c.get("mimeType") == "application/vnd.google-apps.folder"]
    for folder in sorted(folders, key=lambda x: x["name"]):
        barcode = folder["name"]
        sub = {c["name"]: c for c in _list_children(srv, folder["id"])}
        if "cell_vec.json" in sub:
            payload = json.loads(_download_bytes(srv, sub["cell_vec.json"]["id"]).decode("utf-8"))
            raw_id = str(payload.get("barcode") or payload.get("patient_id") or barcode)
            rows.append((raw_id, np.asarray(payload["features"], dtype=np.float64)))
        elif "json.tar.gz" in sub:
            with tempfile.NamedTemporaryFile(suffix=".tar.gz") as tmp:
                tmp.write(_download_bytes(srv, sub["json.tar.gz"]["id"]))
                tmp.flush()
                rows.append((barcode, aggregate_hovernet_tar(tmp.name)))
        else:
            jitems = [v for k, v in sub.items() if k.endswith(".json") and k != "cell_vec.json"]
            if jitems:
                with tempfile.TemporaryDirectory() as tmpdir:
                    paths = []
                    for item in jitems:
                        p = Path(tmpdir) / item["name"]
                        p.write_bytes(_download_bytes(srv, item["id"]))
                        paths.append(p)
                    rows.append((barcode, aggregate_hovernet_jsons(sorted(paths))))

    return _pool_rows_to_patients(rows, slide_map)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder-id", default=HOVERNET_DRIVE_FOLDER_ID)
    ap.add_argument("--local-dir", type=Path, default=None, help="assemble from local dir instead of Drive")
    ap.add_argument("--index", type=Path, default=Path("manifests/dataset_index.parquet"))
    ap.add_argument("--cred", default=DEFAULT_CRED)
    ap.add_argument("--no-prefer-csv", action="store_true", help="read per-slide folders instead of cell_features.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.local_dir is not None:
        table = load_hovernet_dir(args.local_dir, index_path=args.index)
    else:
        if not args.folder_id:
            ap.error("set --folder-id or UTERUS_HOVERNET_FOLDER_ID (or pass --local-dir)")
        table = assemble_from_drive(
            args.folder_id,
            index_path=args.index,
            cred_path=args.cred,
            prefer_csv=not args.no_prefer_csv,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(args.out)
    print(f"wrote {table.height} patients x {table.width - 1} HoVer-Net features -> {args.out}")


if __name__ == "__main__":
    main()
