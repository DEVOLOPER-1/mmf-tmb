#!/usr/bin/env python3
"""Rebuild processed/dataset_index*.parquet and tiling_config.json from the artefacts on Drive.

Reads one slide_meta.json per slide (the completion marker), so the index describes the tile tree
rather than a manifest's intent. Labels come from three named bases:

  tcga_pancan_atlas_2018(TMB_NONSYNONYMOUS)  cBioPortal study API, covers most TCGA patients
  tcga_gdc_masked_maf_30Mb                   GDC masked MAF recount for TCGA cases absent from
                                             the atlas (MuTect2 calls / assumed 30 Mb)
  cptac_wes_masked_maf_30Mb                  same recount on CPTAC WES MAFs

Usage:
    export GDRIVE_CREDENTIALS=~/.google_workspace_mcp/credentials/<account>.json
    export DRIVE_SLIDES_FOLDER_ID=<...>/processed/wsi_tiles/<tile dir>/slides
    python scripts/rebuild_dataset_index.py --out ./rebuilt

Flags: --skip-cptac, --skip-gdc-fallback for a faster inventory-only rebuild.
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
TERRITORY_MB = 30.0  # assumed WES callable region for both recount bases; state it downstream

PAN_CAN_ATLAS = {"TCGA-UCEC": "ucec_tcga_pan_can_atlas_2018",
                 "TCGA-CESC": "cesc_tcga_pan_can_atlas_2018",
                 "TCGA-OV": "ov_tcga_pan_can_atlas_2018",
                 "TCGA-UCS": "ucs_tcga_pan_can_atlas_2018"}
SAMPLE_ATTRS = ["TMB_NONSYNONYMOUS", "MSI_SCORE_MANTIS", "MSI_SENSOR_SCORE"]
PATIENT_ATTRS = ["SUBTYPE", "OS_MONTHS", "OS_STATUS"]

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
            r = self.api(f"/files?q={q}&fields=nextPageToken,files(id,name,mimeType)"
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


# ---------------------------------------------------------------- label sources
def maf_rows(text: str) -> list[dict]:
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith("Hugo_Symbol")), None)
    return [] if start is None else list(
        csv.DictReader(io.StringIO("\n".join(lines[start:])), delimiter="\t"))


def pancan_labels() -> dict[str, dict]:
    """PanCanAtlas TMB per patient, from the cBioPortal study API."""
    def attr(study: str, a: str, dtype: str) -> list[dict]:
        out, page = [], 0
        while True:
            url = (f"https://www.cbioportal.org/api/studies/{study}/clinical-data?"
                   + urllib.parse.urlencode({"clinicalDataType": dtype, "attributeId": a,
                                             "projection": "SUMMARY", "pageSize": 10000,
                                             "pageNumber": page}))
            rows = json.loads(urllib.request.urlopen(url, timeout=SCOPES_TIMEOUT).read())
            out += rows
            if len(rows) < 10000:
                return out
            page += 1

    labels: dict[str, dict] = {}
    for cohort, study in PAN_CAN_ATLAS.items():
        samples: dict[str, dict] = collections.defaultdict(dict)
        for a in SAMPLE_ATTRS:
            for r in attr(study, a, "SAMPLE"):
                samples[r["patientId"]].setdefault(r["sampleId"], {})[a] = r["value"]
        pat: dict[str, dict] = collections.defaultdict(dict)
        for a in PATIENT_ATTRS:
            for r in attr(study, a, "PATIENT"):
                pat[r["patientId"]][a] = r["value"]
        for pid, sm in samples.items():
            with_tmb = {s: v for s, v in sm.items()
                        if v.get("TMB_NONSYNONYMOUS") not in (None, "", "NA")}
            if not with_tmb:
                continue
            # Prefer a primary aliquot that carries a value: matching "-01" alone misses -01A/-01B.
            prim = [s for s in with_tmb if s.split("-")[-1].startswith("01")] or list(with_tmb)
            chosen = sorted(prim)[0]
            labels[pid] = {"cohort": cohort, "tmb": float(with_tmb[chosen]["TMB_NONSYNONYMOUS"]),
                           "tmb_estimator": "tcga_pancan_atlas_2018(TMB_NONSYNONYMOUS)",
                           "tmb_sample_id": chosen,
                           "msi_mantis": with_tmb[chosen].get("MSI_SCORE_MANTIS") or None,
                           "msi_sensor": with_tmb[chosen].get("MSI_SENSOR_SCORE") or None,
                           "subtype": pat[pid].get("SUBTYPE"),
                           "os_months": pat[pid].get("OS_MONTHS"),
                           "os_status": pat[pid].get("OS_STATUS")}
    return labels


def gdc_files_for(project_patients: dict[str, set[str]]) -> dict[tuple[str, str], str]:
    payload = {"filters": {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": list(project_patients)}},
        {"op": "in", "content": {"field": "data_type", "value": ["Masked Somatic Mutation"]}}]},
        "fields": "file_id,cases.submitter_id,cases.project.project_id", "size": 6000,
        "format": "JSON"}
    req = urllib.request.Request("https://api.gdc.cancer.gov/files",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    hits = json.loads(urllib.request.urlopen(req, timeout=SCOPES_TIMEOUT).read())["data"]["hits"]
    return {(h["cases"][0]["project"]["project_id"], h["cases"][0]["submitter_id"]): h["file_id"]
            for h in hits
            if h["cases"][0]["submitter_id"] in project_patients.get(
                h["cases"][0]["project"]["project_id"], set())}


def gdc_counts(files: dict[tuple[str, str], str], workers: int = 6) -> dict[str, list[int]]:
    """submitter_id -> list of non-synonymous counts, one entry per MAF file."""
    def one(item):
        (_project, pid), fid = item
        for attempt in range(4):
            try:
                raw = urllib.request.urlopen(
                    f"https://api.gdc.cancer.gov/data/{fid}", timeout=300).read()
                txt = (gzip.decompress(raw).decode("utf-8", "ignore") if raw[:2] == b"\x1f\x8b"
                       else raw.decode("utf-8", "ignore"))
                rs = maf_rows(txt)
                return pid, sum(1 for r in rs
                                if (r.get("Variant_Classification") or "").strip() in NONSYN)
            except Exception:
                time.sleep(2 * (attempt + 1))
        return pid, -1

    per: dict[str, list[int]] = collections.defaultdict(list)
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:  # GDC resets connections above ~8
        for pid, ns in ex.map(one, files.items()):
            if ns >= 0:
                per[pid].append(ns)
    return per


def recount_label(ns: int, estimator: str, cohort: str) -> dict:
    return {"cohort": cohort, "tmb": round(ns / TERRITORY_MB, 3), "tmb_estimator": estimator,
            "tmb_sample_id": None, "msi_mantis": None, "msi_sensor": None, "subtype": None,
            "os_months": None, "os_status": None}


# ---------------------------------------------------------------- build
def build(metas: list[dict], labels: dict[str, dict]):
    for m in metas:
        f = m["_folder"]
        m["cohort_r"] = m.get("cohort") or (f.split("__")[0] if "__" in f else "TCGA-UCEC")
        m["pid_r"] = m.get("patient_id") or (f.split("__")[1] if f.count("__") >= 2 else f)

    slides = []
    for m in metas:
        n_c, n_k = int(m.get("n_candidates") or 0), int(m.get("n_kept") or 0)
        lab = labels.get(m["pid_r"], {})
        slides.append({
            "slide_key": m["_folder"], "patient_id": m["pid_r"], "cohort": m["cohort_r"],
            "slide_dir": f"wsi_tiles/tile256_mpp0.50_jpg95_tum50/slides/{m['_folder']}",
            "n_candidates": n_c, "n_kept": n_k,
            "reject_rate": round(1 - (n_k / n_c), 4) if n_c else None,
            "tiles_tar_bytes": int(m.get("tar_bytes") or 0), "tile_px": int(m.get("tile_px") or 0),
            "target_mpp": float(m.get("target_mpp") or 0),
            "effective_mpp": float(m.get("effective_mpp") or 0),
            "mpp_source": m.get("mpp_source"),
            "tumor_annot_status": m.get("tumor_annot_status"),
            "tumor_annotated": bool(m.get("tumor_annotated")), "reader": m.get("reader"),
            "source_backend": m.get("source_backend"), "source_id": m.get("source_id"),
            "seconds": float(m.get("seconds") or 0), "pipeline_version": m.get("pipeline_version"),
            "config_fingerprint": m.get("config_fingerprint"),
            "tmb": lab.get("tmb"), "tmb_unit": "mut/Mb" if lab else None,
            "tmb_estimator": lab.get("tmb_estimator"),
        })

    by_patient: dict[str, list[dict]] = collections.defaultdict(list)
    for s in slides:
        by_patient[s["patient_id"]].append(s)

    patients = []
    for pid, grp in by_patient.items():
        lab = labels.get(pid, {})
        patients.append({
            "patient_id": pid, "cohort": grp[0]["cohort"], "n_slides": len(grp),
            "slide_keys": ";".join(sorted(g["slide_key"] for g in grp)),
            "slide_dirs": ";".join(sorted(g["slide_dir"] for g in grp)),
            "n_tiles": sum(g["n_kept"] for g in grp),
            "tiles_gb": round(sum(g["tiles_tar_bytes"] for g in grp) / 1e9, 3),
            "tumor_annotated_any": any(g["tumor_annotated"] for g in grp),
            "effective_mpp": statistics.median([g["effective_mpp"] for g in grp]),
            "pipeline_version": ";".join(sorted({g["pipeline_version"] or "?" for g in grp})),
            "tmb": lab.get("tmb"), "tmb_unit": "mut/Mb" if lab else None,
            "tmb_estimator": lab.get("tmb_estimator"), "tmb_sample_id": lab.get("tmb_sample_id"),
            "subtype": lab.get("subtype"), "msi_mantis": lab.get("msi_mantis"),
            "msi_sensor": lab.get("msi_sensor"), "os_months": lab.get("os_months"),
            "os_status": lab.get("os_status"),
        })

    # infer_schema_length=None: the first rows can be all-null (reject_rate, mpp), and the
    # default sample of 100 rows then disagrees with later float values.
    slide_df = pl.DataFrame(slides, infer_schema_length=None).sort(
        ["cohort", "patient_id", "slide_key"])
    pat_df = pl.DataFrame(patients, infer_schema_length=None).sort(["cohort", "patient_id"])
    return slide_df, pat_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./rebuilt")
    ap.add_argument("--credentials",
                    default=os.environ.get("GDRIVE_CREDENTIALS",
                                           "~/.google_workspace_mcp/credentials/default.json"))
    ap.add_argument("--slides-folder-id", default=os.environ.get("DRIVE_SLIDES_FOLDER_ID"))
    ap.add_argument("--skip-cptac", action="store_true")
    ap.add_argument("--skip-gdc-fallback", action="store_true")
    args = ap.parse_args()

    if not args.slides_folder_id:
        ap.error("--slides-folder-id or DRIVE_SLIDES_FOLDER_ID is required")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    drive = Drive(args.credentials)

    print("reading slide_meta.json files ...", flush=True)
    metas = fetch_slide_metas(drive, args.slides_folder_id)
    print(f"  {len(metas)} slides", flush=True)

    print("PanCanAtlas labels via cBioPortal ...", flush=True)
    labels = pancan_labels()
    print(f"  {len(labels)} patients", flush=True)

    if not args.skip_gdc_fallback:
        need: dict[str, set[str]] = collections.defaultdict(set)
        for m in metas:
            f = m["_folder"]
            c = m.get("cohort") or (f.split("__")[0] if "__" in f else "TCGA-UCEC")
            p = m.get("patient_id") or (f.split("__")[1] if f.count("__") >= 2 else f)
            if c in PAN_CAN_ATLAS and p not in labels:
                need[c].add(p)
        if need:
            total = sum(len(v) for v in need.values())
            print(f"GDC fallback for {total} TCGA patients missing from the atlas ...", flush=True)
            counts = gdc_counts(gdc_files_for(dict(need)))
            for pid, ns_list in counts.items():
                cohort = next(c for c, ps in need.items() if pid in ps)
                labels[pid] = recount_label(max(ns_list), "tcga_gdc_masked_maf_30Mb", cohort)
            print(f"  {len(counts)} labelled from GDC MAFs "
                  f"({total - len(counts)} have no public WES)", flush=True)

    if not args.skip_cptac:
        print("CPTAC labels from GDC CPTAC-3 MAFs ...", flush=True)
        payload = {"filters": {"op": "and", "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": ["CPTAC-3"]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Masked Somatic Mutation"]}},
            {"op": "in", "content": {"field": "cases.primary_site", "value": ["Uterus, NOS"]}}]},
            "fields": "file_id,cases.submitter_id", "size": 600, "format": "JSON"}
        req = urllib.request.Request("https://api.gdc.cancer.gov/files",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        hits = json.loads(urllib.request.urlopen(req, timeout=SCOPES_TIMEOUT).read())["data"]["hits"]
        files = {(("CPTAC-3"), h["cases"][0]["submitter_id"]): h["file_id"] for h in hits}
        counts = gdc_counts(files)
        for pid, ns_list in counts.items():
            # several aliquots per patient: max, never the sum (that double counts)
            labels.setdefault(pid, recount_label(max(ns_list), "cptac_wes_masked_maf_30Mb",
                                                 "CPTAC-UCEC"))
        print(f"  {len(counts)} CPTAC patients", flush=True)

    slide_df, pat_df = build(metas, labels)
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
    print(pat_df.group_by("cohort").agg(
        pl.len().alias("patients"),
        pl.col("tmb").is_not_null().sum().alias("labelled")).sort("cohort"))


if __name__ == "__main__":
    main()
