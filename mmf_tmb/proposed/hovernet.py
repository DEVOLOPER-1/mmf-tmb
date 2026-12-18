"""HoVer-Net 20-d nuclear morphology loader, aggregator, and canonical patient mapper.

Follows the exact feature definition and storage layout of
`notebooks/benchmarking/Zhang_2025_DTFD_Cell_MIL_Replication/tcga_ucec_dtfd_cell_mil_replication_v2.py`:
  - `cell_features.csv` (`ID, f1..f20`, one row per slide)
  - `<barcode>/cell_vec.json` (`{"patient_id", "barcode", "features": [20 floats]}`)
  - `<barcode>/json.tar.gz` or `<barcode>/json/*.json` (per-patch HoVer-Net contour JSONs)
  - pre-assembled `.parquet` (`patient_id` + 20 `hv_*` or `f1..f20` columns)

All 20 features are derived solely from H&E nuclear segmentation (5 PanNuke cell-type
proportions + 15 per-nucleus polygon contour morphology means).
"""
from __future__ import annotations

import json
import os
import tarfile
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import polars as pl

from mmf_tmb.cohort import patient_key
from mmf_tmb.splits import to_patient

HOVERNET_DRIVE_FOLDER_ID = os.environ.get("UTERUS_HOVERNET_FOLDER_ID", "")  # see .env.example

HOVERNET_FEATURES: tuple[str, ...] = (
    "hv_prop_neoplastic",
    "hv_prop_inflammatory",
    "hv_prop_connective",
    "hv_prop_dead",
    "hv_prop_epithelial",
    "hv_morph_area",
    "hv_morph_perimeter",
    "hv_morph_solidity",
    "hv_morph_eq_diam",
    "hv_morph_bbox_w",
    "hv_morph_bbox_h",
    "hv_morph_aspect_wh",
    "hv_morph_aspect_hw",
    "hv_morph_centroid_dist_mean",
    "hv_morph_feret",
    "hv_morph_centroid_dist_std",
    "hv_morph_bbox_half_perim",
    "hv_morph_area_eq_diam_diff",
    "hv_morph_extent",
    "hv_morph_mean_type_id",
)

RAW_HOVERNET_COLS: tuple[str, ...] = tuple(f"f{i + 1}" for i in range(len(HOVERNET_FEATURES)))
HOVERNET_DIM = len(HOVERNET_FEATURES)


def aggregate_hovernet_jsons(json_paths: Iterable[str | Path], n_types: int = 6) -> np.ndarray:
    """Aggregate one slide's HoVer-Net per-patch JSONs into the 20-d nuclear feature vector."""
    type_counts = np.zeros(n_types, dtype=np.int64)
    morph_sums = np.zeros(15, dtype=np.float64)
    morph_n = 0

    for jp in json_paths:
        with open(jp, encoding="utf-8") as fh:
            data = json.load(fh)
        for _inst_id, inst in data.get("nuc", {}).items():
            t = int(inst.get("type") or 0)
            if t < 0 or t >= n_types:
                continue
            type_counts[t] += 1
            contour = np.asarray(inst.get("contour", []), dtype=np.float64)
            if contour.ndim == 2 and len(contour) >= 3:
                x, y = contour[:, 0], contour[:, 1]
                area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
                perimeter = float(
                    np.sum(np.hypot(np.diff(x), np.diff(y))) + np.hypot(x[0] - x[-1], y[0] - y[-1])
                )
                cx, cy = x.mean(), y.mean()
                dist = np.hypot(x - cx, y - cy)
                feret = float(dist.max() * 2.0) if len(dist) else 0.0
                bbox_w = float(x.max() - x.min() + 1.0)
                bbox_h = float(y.max() - y.min() + 1.0)
                eq_diam = float(2.0 * np.sqrt(area / np.pi)) if area > 0 else 0.0
                if area > 0 and perimeter > 0:
                    solidity = min(1.0, float(4.0 * np.pi * area / (perimeter**2)))
                else:
                    solidity = 0.0
                vals = [
                    area,
                    perimeter,
                    solidity,
                    eq_diam,
                    bbox_w,
                    bbox_h,
                    bbox_w / bbox_h if bbox_h > 0 else 0.0,
                    bbox_h / bbox_w if bbox_w > 0 else 0.0,
                    float(dist.mean()) if len(dist) else 0.0,
                    feret,
                    float(dist.std()) if len(dist) > 1 else 0.0,
                    bbox_w + bbox_h,
                    abs(area - eq_diam * eq_diam),
                    area / (bbox_w * bbox_h) if bbox_w * bbox_h > 0 else 0.0,
                    float(t),
                ]
                morph_sums += np.asarray(vals, dtype=np.float64)
                morph_n += 1

    total = type_counts.sum()
    proportions = (type_counts[1:] / total) if total > 0 else np.zeros(n_types - 1, dtype=np.float64)
    means = (morph_sums / morph_n) if morph_n > 0 else np.zeros(15, dtype=np.float64)
    return np.concatenate([proportions, means]).astype(np.float64)


def aggregate_hovernet_tar(tar_path: str | Path, n_types: int = 6) -> np.ndarray:
    """Extract a slide's `json.tar.gz` to a temporary directory and aggregate its JSONs."""
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(tar_path, "r:*") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".json")]
            for m in members:
                dest = Path(tmp) / Path(m.name).name
                src = tf.extractfile(m)
                if src is not None:
                    dest.write_bytes(src.read())
        return aggregate_hovernet_jsons(sorted(Path(tmp).glob("*.json")), n_types=n_types)


def build_slide_to_patient_map(index_path: str | Path | None = None) -> dict[str, str]:
    """Build lookup from slide key / barcode / stem -> canonical `patient_id`."""
    if index_path is None or not Path(index_path).is_file():
        return {}
    df = pl.read_parquet(index_path)
    mapping: dict[str, str] = {}
    for row in df.iter_rows(named=True):
        pid = str(row["patient_id"])
        mapping[pid] = pid
        for key in str(row.get("slide_keys") or "").split(";"):
            key = key.strip()
            if not key:
                continue
            mapping[key] = pid
            if "__" in key:
                parts = key.split("__")
                mapping[parts[-1]] = pid
                if len(parts) >= 2:
                    mapping[parts[1]] = pid
            stem = key.split(".")[0]
            mapping[stem] = pid
    return mapping


def canonical_patient_id(raw_id: str, slide_map: dict[str, str] | None = None) -> str:
    """Resolve any slide key, TCGA/CPTAC barcode, or patient id to canonical `patient_id`."""
    s = str(raw_id).strip()
    if slide_map:
        if s in slide_map:
            return slide_map[s]
        stem = Path(s).stem
        if stem in slide_map:
            return slide_map[stem]
    # CPTAC slide barcodes use `<C3L|C3N>-<5-digit-case>-<slide-suffix>` (e.g. C3L-00006-21).
    parts = s.split("-")
    if len(parts) >= 3 and parts[0].upper() in ("C3L", "C3N"):
        cptac_pid = "-".join(parts[:2])
        if not slide_map or cptac_pid in slide_map:
            return slide_map[cptac_pid] if (slide_map and cptac_pid in slide_map) else cptac_pid
    return to_patient(patient_key(s))


def _is_valid_vec(vec: np.ndarray) -> bool:
    if vec.size != HOVERNET_DIM:
        return False
    if not np.isfinite(vec).all():
        return False
    # Zero-nuclei slides produce an all-zero vector; drop them rather than corrupting normalisation.
    return bool(not np.allclose(vec, 0.0))


def _pool_rows_to_patients(
    rows: list[tuple[str, np.ndarray]],
    slide_map: dict[str, str] | None = None,
) -> pl.DataFrame:
    grouped: dict[str, list[np.ndarray]] = {}
    for raw_id, vec in rows:
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        if not _is_valid_vec(arr):
            continue
        pid = canonical_patient_id(raw_id, slide_map)
        grouped.setdefault(pid, []).append(arr)

    if not grouped:
        schema = {"patient_id": pl.Utf8, **dict.fromkeys(HOVERNET_FEATURES, pl.Float32)}
        return pl.DataFrame(schema=schema)

    pids = sorted(grouped)
    pooled = np.stack([np.mean(grouped[p], axis=0) for p in pids]).astype(np.float32)
    data: dict[str, object] = {"patient_id": pids}
    for j, col in enumerate(HOVERNET_FEATURES):
        data[col] = pooled[:, j]
    return pl.DataFrame(data)


def load_hovernet_table(
    source: str | Path | pl.DataFrame,
    index_path: str | Path | None = "manifests/dataset_index.parquet",
) -> pl.DataFrame:
    """Load HoVer-Net 20-d features from parquet, `cell_features.csv`, or a local slide directory.

    Drops degenerate zero-nuclei and non-finite rows, maps IDs to canonical `patient_id`, and
    mean-pools multi-slide patients. Returns a DataFrame with `patient_id` + `HOVERNET_FEATURES`.
    """
    slide_map = build_slide_to_patient_map(index_path)

    if isinstance(source, pl.DataFrame):
        df = source
    else:
        p = Path(source)
        if p.is_dir():
            return load_hovernet_dir(p, index_path=index_path)
        if p.suffix.lower() == ".parquet":
            df = pl.read_parquet(p)
        elif p.suffix.lower() == ".csv":
            df = pl.read_csv(p)
        else:
            raise ValueError(f"unsupported HoVer-Net source: {p}")

    id_col = "patient_id" if "patient_id" in df.columns else ("ID" if "ID" in df.columns else None)
    if id_col is None:
        raise ValueError(f"HoVer-Net table must contain 'patient_id' or 'ID'; got {df.columns}")

    if all(c in df.columns for c in HOVERNET_FEATURES):
        feat_cols = list(HOVERNET_FEATURES)
    elif all(c in df.columns for c in RAW_HOVERNET_COLS):
        feat_cols = list(RAW_HOVERNET_COLS)
    else:
        raise ValueError(
            "HoVer-Net table must contain either hv_* columns or f1..f20; "
            f"got {df.columns[:8]}"
        )

    ids = df[id_col].cast(pl.Utf8).to_list()
    mat = df.select(feat_cols).to_numpy().astype(np.float64)
    rows = [(ids[i], mat[i]) for i in range(len(ids))]
    return _pool_rows_to_patients(rows, slide_map)


def load_hovernet_dir(
    root: str | Path,
    index_path: str | Path | None = "manifests/dataset_index.parquet",
) -> pl.DataFrame:
    """Load HoVer-Net features from a directory matching the Drive export layout.

    Precedence:
      1. `root/cell_features.csv` if present alongside no richer per-slide entries (or merged with
         per-slide subdirectories when present).
      2. Each `<barcode>/` subdirectory: `cell_vec.json` -> `json.tar.gz` -> `json/*.json`.
    """
    root = Path(root)
    slide_map = build_slide_to_patient_map(index_path)
    rows: list[tuple[str, np.ndarray]] = []
    seen_ids: set[str] = set()

    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        barcode = sub.name
        vec_json = sub / "cell_vec.json"
        tar_gz = sub / "json.tar.gz"
        json_dir = sub / "json"
        raw_id = barcode
        vec: np.ndarray | None = None

        if vec_json.is_file():
            payload = json.loads(vec_json.read_text(encoding="utf-8"))
            raw_id = str(payload.get("barcode") or payload.get("patient_id") or barcode)
            vec = np.asarray(payload["features"], dtype=np.float64)
        elif tar_gz.is_file():
            vec = aggregate_hovernet_tar(tar_gz)
        elif json_dir.is_dir():
            jfs = sorted(json_dir.glob("*.json"))
            if jfs:
                vec = aggregate_hovernet_jsons(jfs)
        else:
            loose = sorted(sub.glob("*.json"))
            if loose:
                vec = aggregate_hovernet_jsons(loose)

        if vec is not None:
            rows.append((raw_id, vec))
            seen_ids.add(barcode)
            seen_ids.add(raw_id)
            seen_ids.add(canonical_patient_id(raw_id, slide_map))

    csv_path = root / "cell_features.csv"
    if csv_path.is_file():
        if not rows:
            return load_hovernet_table(csv_path, index_path=index_path)
        csv_df = load_hovernet_table(csv_path, index_path=index_path)
        mat = csv_df.select(list(HOVERNET_FEATURES)).to_numpy().astype(np.float64)
        for pid, vec in zip(csv_df["patient_id"].to_list(), mat, strict=True):
            if pid not in seen_ids:
                rows.append((pid, vec))

    return _pool_rows_to_patients(rows, slide_map)
