#!/usr/bin/env python3
"""Rebuild processed/dataset_index*.parquet and tiling_config.json from the artefacts on Drive.

Reads one slide_meta.json per slide (the completion marker), so it describes what is actually
in the tile tree rather than what a manifest hoped for. Labels are joined from the v6 UCEC index
(PanCanAtlas TMB) and from GDC CPTAC-3 masked MAFs (CPTAC TMB).

Usage:
    export GDRIVE_CREDENTIALS=~/.google_workspace_mcp/credentials/<you>.json
    export DRIVE_SLIDES_FOLDER_ID=<...>/processed/wsi_tiles/<tile dir>/slides
    python scripts/rebuild_dataset_index.py --out ./rebuilt

    # optionally also replace the files in Drive:
    python scripts/rebuild_dataset_index.py --out ./rebuilt --upload --processed-folder-id <id>
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import csv
import gzip
import hashlib
import io
import json
import os
import pathlib
import statistics
import time
import urllib.parse
import urllib.request

import polars as pl

SCOPES_TIMEOUT = 180
NONSYN = {"Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
          "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Translation_Start_Site",
          "Nonstop_Mutation", "Splice_Region"}
TERRITORY_MB = 30.0  # assumption for the CPTAC WES callable region; state it wherever TMB is used

TILING_CONFIG = {
    "tile_px": 256, "target_mpp": 0.5, "jpeg_quality": 95, "thumb_max_px": 2048,
    "median_blur_ksize": 7, "close_ksize": 5, "sat_floor": 8, "min_component_tiles": 0.25,
    "candidate_min_coverage": 0.10, "use_tumor_annotation": True,
    "require_tumor_annotation": False, "min_tumor_frac": 0.5,
    "tumor_annotation_source": "zenodo:5320076 (Loeffler & Kather 2021, CC BY 4.0)",
    "tile_sat_min": 15, "tile_white_gray_max": 235, "min_tissue_frac": 0.5,
    "max_pen_frac": 0.02, "max_dark_frac": 0.30, "min_laplacian_var": 20.0,
    "min_edge_frac": 0.01, "min_gray_std": 6.0, "rejected_samples_per_reason": 8,
    "pipeline_version": "7",
}


# ---------------------------------------------------------------- Drive plumbing
class Drive:
    def __init__(self, credentials_path: str):
        cred = json.loads(pathlib.Path(credentials_path).expanduser().read_text())
        body = urllib.parse.urlencode({
            "client_id": cred["client_id"], "client_secret": cred["client_secret"],
            "refresh_token": cred["refresh_token"], "grant_type": "refresh_token"}).encode()
        tok = json.loads(urllib.request.urlopen(urllib.request.Request(
            cred.get("token_uri", "https://oauth2.googleapis.com/token"), data=body),
            timeout=SCOPES_TIMEOUT).read())["access_token"]
        self.h = {"Authorization": "Bearer " + tok}

    def api(self, path: str):
        return json.loads(urllib.request.urlopen(urllib.request.Request(
            "https://www.googleapis.com/drive/v3" + path, headers=self.h),
            timeout=SCOPES_TIMEOUT).read())

    def media(self, fid: str) -> bytes:
        return urllib.request.urlopen(urllib.request.Request(
            f"https://www.googleapis.com/drive/v3/files/{fid}?alt=media", headers=self.h),
            timeout=SCOPES_TIMEOUT).read()

    def list_children(self, folder_id: str) -> list[dict]:
        out, token = [], None
        while True:
            q = urllib.parse.quote(f"'{folder_id}' in parents and trashed=false")
            r = self.api(f"/files?q={q}&fields=nextPageToken,files(id,name,mimeType,size)"
                         f"&pageSize=1000" + (f"&pageToken={token}" if token else ""))
            out += r["files"]
            token = r.get("nextPageToken")
            if not token:
                return out


def fetch_slide_metas(drive: Drive, slides_folder: str, workers: int = 24) -> list[dict]:
    folders = {f["id"]: f["name"] for f in drive.list_children(slides_folder)
               if f["mimeType"].endswith("folder")}
    marks, token = [], None
    while True:
        q = urllib.parse.quote("name='slide_meta.json' and trashed=false")
        r = drive.api(f"/files?q={q}&fields=nextPageToken,files(id,parents)&pageSize=1000"
                      + (f"&pageToken={token}" if token else ""))
        marks += r["files"]
        token = r.get("nextPageToken")
        if not token:
            break
    pairs = [(m["id"], m["parents"][0]) for m in marks
             if m.get("parents") and m["parents"][0] in folders]

    def grab(pair):
        fid, parent = pair
        for attempt in range(3):
            try:
                return parent, json.loads(drive.media(fid))
            except Exception:
                time.sleep(1 + attempt)
        return parent, None

    metas = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for parent, meta in ex.map(grab, pairs):
            if meta:
                meta["_folder"] = folders[parent]
                metas.append(meta)
    return metas


# ---------------------------------------------------------------- CPTAC labels (GDC)
def cptac_tmb_from_gdc() -> dict[str, dict]:
    payload = {"filters": {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": ["CPTAC-3"]}},
        {"op": "in", "content": {"field": "data_type", "value": ["Masked Somatic Mutation"]}},
        {"op": "in", "content": {"field": "cases.primary_site", "value": ["Uterus, NOS"]}}]},
        "fields": "file_id,file_name,cases.submitter_id", "size": 500, "format": "JSON"}
    req = urllib.request.Request("https://api.gdc.cancer.gov/files",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    hits = json.loads(urllib.request.urlopen(req, timeout=180).read())["data"]["hits"]

    def rows_of(text: str) -> list[dict]:
        lines = text.splitlines()
        start = next((i for i, l in enumerate(lines) if l.startswith("Hugo_Symbol")), None)
        return [] if start is None else list(
            csv.DictReader(io.StringIO("\n".join(lines[start:])), delimiter="\t"))

    def fetch(h):
        for attempt in range(4):
            try:
                raw = urllib.request.urlopen(
                    f"https://api.gdc.cancer.gov/data/{h['file_id']}", timeout=240).read()
                txt = (gzip.decompress(raw).decode("utf-8", "ignore") if raw[:2] == b"\x1f\x8b"
                       else raw.decode("utf-8", "ignore"))
                rs = rows_of(txt)
                return (h["cases"][0]["submitter_id"], len(rs),
                        sum(1 for r in rs if (r.get("Variant_Classification") or "").strip() in NONSYN))
            except Exception:
                time.sleep(2 * (attempt + 1))
        return h["cases"][0]["submitter_id"], -1, -1

    per_patient: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    with cf.ThreadPoolExecutor(max_workers=6) as ex:  # GDC resets connections above ~8
        for pid, total, nonsyn in ex.map(fetch, hits):
            if nonsyn >= 0:
                per_patient[pid].append((total, nonsyn))

    out = {}
    for pid, v in per_patient.items():
        # several aliquots per patient: take the largest, never the sum (that double counts)
        total, nonsyn = max(v, key=lambda t: t[1])
        out[pid] = {"nonsyn_total": nonsyn, "variants_total": total,
                    "tmb_mut_per_mb": round(nonsyn / TERRITORY_MB, 3),
                    "tmb_estimator": "cptac_wes_masked_maf_30Mb"}
    return out


# ---------------------------------------------------------------- build
def build(metas: list[dict], v6_index: dict[str, dict], cptac: dict[str, dict]):
    for m in metas:
        f = m["_folder"]
        m["cohort_r"] = m.get("cohort") or (f.split("__")[0] if "__" in f else "TCGA-UCEC")
        m["pid_r"] = m.get("patient_id") or (f.split("__")[1] if f.count("__") >= 2 else f)

    slides = []
    for m in metas:
        n_c = int(m.get("n_candidates") or 0)
        n_k = int(m.get("n_kept") or 0)
        slides.append({
            "slide_key": m["_folder"], "patient_id": m["pid_r"], "cohort": m["cohort_r"],
            "slide_dir": f"wsi_tiles/tile256_mpp0.50_jpg95_tum50/slides/{m['_folder']}",
            "n_candidates": n_c, "n_kept": n_k,
            "reject_rate": round(1 - (n_k / n_c), 4) if n_c else None,
            "tiles_tar_bytes": int(m.get("tar_bytes") or 0),
            "tile_px": int(m.get("tile_px") or 0),
            "target_mpp": float(m.get("target_mpp") or 0),
            "effective_mpp": float(m.get("effective_mpp") or 0),
            "mpp_source": m.get("mpp_source"),
            "tumor_annot_status": m.get("tumor_annot_status"),
            "tumor_annotated": bool(m.get("tumor_annotated")),
            "reader": m.get("reader"), "source_backend": m.get("source_backend"),
            "source_id": m.get("source_id"), "seconds": float(m.get("seconds") or 0),
            "pipeline_version": m.get("pipeline_version"),
            "config_fingerprint": m.get("config_fingerprint"),
        })

    by_patient: dict[str, list[dict]] = collections.defaultdict(list)
    for s in slides:
        by_patient[s["patient_id"]].append(s)

    patients = []
    for pid, grp in by_patient.items():
        row = {
            "patient_id": pid, "cohort": grp[0]["cohort"], "n_slides": len(grp),
            "slide_keys": ";".join(sorted(g["slide_key"] for g in grp)),
            "slide_dirs": ";".join(sorted(g["slide_dir"] for g in grp)),
            "n_tiles": sum(g["n_kept"] for g in grp),
            "tiles_gb": round(sum(g["tiles_tar_bytes"] for g in grp) / 1e9, 3),
            "tumor_annotated_any": any(g["tumor_annotated"] for g in grp),
            "effective_mpp": statistics.median([g["effective_mpp"] for g in grp]),
            "pipeline_version": ";".join(sorted({g["pipeline_version"] or "?" for g in grp})),
            "tmb": None, "tmb_unit": None, "tmb_estimator": None, "subtype": None,
            "msi_mantis": None, "os_months": None, "os_status": None,
        }
        if pid in v6_index:
            v = v6_index[pid]
            row.update({"tmb": v.get("TMB_NONSYNONYMOUS"), "tmb_unit": "mut/Mb",
                        "tmb_estimator": "tcga_pancan_atlas_2018(TMB_NONSYNONYMOUS)",
                        "subtype": v.get("SUBTYPE"), "msi_mantis": v.get("MSI_SCORE_MANTIS"),
                        "os_months": v.get("OS_MONTHS"), "os_status": v.get("OS_STATUS")})
        elif pid in cptac:
            row.update({"tmb": cptac[pid]["tmb_mut_per_mb"], "tmb_unit": "mut/Mb",
                        "tmb_estimator": cptac[pid]["tmb_estimator"]})
        patients.append(row)

    # infer_schema_length=None: the first rows can be all-null (reject_rate, mpp), and the
    # default sample of 100 rows then disagrees with later float values.
    slide_df = pl.DataFrame(slides, infer_schema_length=None).sort(["cohort", "patient_id", "slide_key"])
    pat_df = pl.DataFrame(patients, infer_schema_length=None).sort(["cohort", "patient_id"])
    return slide_df, pat_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./rebuilt")
    ap.add_argument("--credentials", default=os.environ.get("GDRIVE_CREDENTIALS",
                                                            "~/.google_workspace_mcp/credentials/default.json"))
    ap.add_argument("--slides-folder-id", default=os.environ.get("DRIVE_SLIDES_FOLDER_ID"))
    ap.add_argument("--v6-index", help="path or Drive file id of the previous per-patient index")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--processed-folder-id", default=os.environ.get("DRIVE_PROCESSED_FOLDER_ID"))
    args = ap.parse_args()

    if not args.slides_folder_id:
        ap.error("--slides-folder-id or DRIVE_SLIDES_FOLDER_ID is required")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    drive = Drive(args.credentials)

    print("reading slide_meta.json files ...", flush=True)
    metas = fetch_slide_metas(drive, args.slides_folder_id)
    print(f"  {len(metas)} slides", flush=True)

    v6 = {}
    if args.v6_index:
        raw = (drive.media(args.v6_index) if not pathlib.Path(args.v6_index).exists()
               else pathlib.Path(args.v6_index).read_bytes())
        v6 = {r["PATIENT_ID"]: r for r in pl.read_parquet(io.BytesIO(raw)).to_dicts()}
        print(f"  v6 labels: {len(v6)}", flush=True)

    print("fetching CPTAC MAFs from GDC ...", flush=True)
    cptac = cptac_tmb_from_gdc()
    print(f"  {len(cptac)} patients", flush=True)

    slide_df, pat_df = build(metas, v6, cptac)
    slide_df.write_parquet(out / "dataset_index_slides.parquet")
    pat_df.write_parquet(out / "dataset_index.parquet")

    cfg = dict(TILING_CONFIG)
    cfg["_fingerprint"] = hashlib.sha1(json.dumps(
        {k: v for k, v in cfg.items() if k != "rejected_samples_per_reason"},
        sort_keys=True).encode()).hexdigest()[:12]
    cfg["_tile_root"] = "processed/wsi_tiles/tile256_mpp0.50_jpg95_tum50"
    cfg["_note"] = ("Convenience copy. The authoritative record for a given slide is "
                    "config_fingerprint in that slide's slide_meta.json.")
    (out / "tiling_config.json").write_text(json.dumps(cfg, indent=2))

    print(slide_df.group_by("cohort").agg(
        pl.len().alias("slides"), pl.col("n_kept").sum().alias("tiles"),
        (pl.col("tiles_tar_bytes").sum() / 1e9).round(1).alias("gb")).sort("cohort"))
    print(f"patients: {pat_df.shape[0]}, labelled: "
          f"{pat_df.filter(pl.col('tmb').is_not_null()).shape[0]}")

    if args.upload:
        if not args.processed_folder_id:
            ap.error("--processed-folder-id is required with --upload")
        print("upload not implemented here: use the drive helper in the repo", flush=True)


if __name__ == "__main__":
    main()
