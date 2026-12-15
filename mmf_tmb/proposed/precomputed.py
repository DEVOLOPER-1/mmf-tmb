"""Load precomputed ELF and HoVer-Net features without generating image features."""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mmf_tmb.protocol import (
    TRACK_FILES,
    assert_no_metadata_features,
    iter_development_folds,
    parse_slide_key,
    resolve_data_paths,
    validate_split_contract,
)

LOGGER = logging.getLogger(__name__)

ELF_BACKBONE_ORDER = ("uni", "conch_v1_5", "gigapath", "virchow2", "h0")
ELF_BACKBONE_DIMS = {
    "uni": 1024,
    "conch_v1_5": 768,
    "gigapath": 1536,
    "virchow2": 1280,
    "h0": 1536,
}
ELF_SHARED_FEATURE_WIDTH = 768
ELF_REPRESENTATION_WIDTHS: dict[str, int | None] = {
    "features_dim": None,
    "features": ELF_SHARED_FEATURE_WIDTH,
}
ELF_TOTAL_WIDTHS = {
    "features_dim": sum(ELF_BACKBONE_DIMS.values()),
    "features": len(ELF_BACKBONE_ORDER) * ELF_SHARED_FEATURE_WIDTH,
}

HOVERNET_GROUPS: dict[str, tuple[int, ...]] = {
    "hv_size_area": tuple(range(0, 8)),
    "hv_shape_extent": tuple(range(8, 12)),
    "hv_centroid_type": tuple(range(12, 15)),
    "hv_cell_proportions": tuple(range(15, 20)),
}
HOVERNET_FEATURES: tuple[str, ...] = (
    "hv_morph_area",
    "hv_morph_area_eq_diff",
    "hv_morph_eq_diam",
    "hv_morph_feret_diam",
    "hv_morph_perimeter",
    "hv_morph_bbox_w",
    "hv_morph_bbox_h",
    "hv_morph_bbox_half_perim",
    "hv_morph_aspect_hw",
    "hv_morph_aspect_wh",
    "hv_morph_extent",
    "hv_morph_solidity",
    "hv_morph_centroid_dist_mean",
    "hv_morph_centroid_dist_std",
    "hv_morph_mean_type_id",
    "hv_prop_neoplastic",
    "hv_prop_epithelial",
    "hv_prop_connective",
    "hv_prop_dead",
    "hv_prop_inflammatory",
)
HOVERNET_DIM = len(HOVERNET_FEATURES)
_NPZ_METADATA_KEYS = {
    "slide_key", "patient_id", "cohort", "split", "n_tiles", "sampled_count",
    "attention_weights_path", "attention_path",
}
_ELF_RESERVED_KEYS = _NPZ_METADATA_KEYS | {
    "features", "features_dim", "embedding", "attention_weights",
}


def validate_hovernet_groups() -> None:
    """Ensure the four semantic groups partition the canonical 20 feature coordinates."""
    flattened = [index for indices in HOVERNET_GROUPS.values() for index in indices]
    sizes = tuple(len(indices) for indices in HOVERNET_GROUPS.values())
    if (
        tuple(HOVERNET_GROUPS) != (
            "hv_size_area", "hv_shape_extent", "hv_centroid_type", "hv_cell_proportions"
        )
        or sizes != (8, 4, 3, 5)
        or len(flattened) != HOVERNET_DIM
        or set(flattened) != set(range(HOVERNET_DIM))
    ):
        raise ValueError("HoVer-Net semantic groups must partition all 20 feature coordinates once")


@dataclass(frozen=True)
class PrecomputedFeatures:
    """Patient-aligned feature matrix and non-model metadata."""

    patient_ids: tuple[str, ...]
    X: np.ndarray
    feature_names: tuple[str, ...]
    block_slices: tuple[tuple[str, int, int], ...]
    metadata: pl.DataFrame
    attention_weights_paths: Mapping[str, Mapping[str, tuple[str, ...]]]
    elf_repr: str
    modality_mode: str

    @property
    def blocks(self) -> dict[str, slice]:
        return {name: slice(start, end) for name, start, end in self.block_slices}


@dataclass(frozen=True)
class DevelopmentFeatureFold:
    """Features for one development fold, sourced only through the protocol fold iterator."""

    fold: int
    patient_ids: tuple[str, ...]
    X: np.ndarray


@dataclass(frozen=True)
class _Record:
    key: str
    key_kind: str
    vector: np.ndarray
    cohort: str | None = None
    split: str | None = None
    weight: float | None = None
    attention_path: str | None = None


def _expected_width(backbone: str, elf_repr: str) -> int:
    if backbone not in ELF_BACKBONE_DIMS:
        raise ValueError(f"unknown ELF backbone {backbone!r}; expected {ELF_BACKBONE_ORDER}")
    if elf_repr not in ELF_REPRESENTATION_WIDTHS:
        raise ValueError("elf_repr must be 'features_dim' or 'features'")
    return (
        ELF_BACKBONE_DIMS[backbone]
        if elf_repr == "features_dim"
        else ELF_SHARED_FEATURE_WIDTH
    )


def _checked_vector(value: Any, width: int, context: str) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.size != width:
        raise ValueError(f"{context}: expected feature width {width}, got {vector.size}")
    if not np.isfinite(vector).all():
        raise ValueError(f"{context}: feature vector contains NaN or inf")
    return vector


def _scalar(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        if value.size == 1:
            return value.reshape(-1)[0].item()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _optional_text(value: Any) -> str | None:
    value = _scalar(value)
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _positive_weight(row: Mapping[str, Any]) -> float | None:
    for name in ("n_tiles", "sampled_count"):
        value = row.get(name)
        if value is None:
            continue
        try:
            number = float(_scalar(value))
        except (TypeError, ValueError):
            continue
        if np.isfinite(number) and number > 0:
            return number
    return None


def _record_from_key(
    key: str,
    key_kind: str,
    vector: Any,
    width: int,
    row: Mapping[str, Any],
    context: str,
) -> _Record:
    if not key:
        raise ValueError(f"{context}: empty patient_id or slide_key")
    cohort = _optional_text(row.get("cohort"))
    split = _optional_text(row.get("split"))
    patient_id = _optional_text(row.get("patient_id"))
    if key_kind == "slide_key":
        derived_cohort, derived_patient, _ = parse_slide_key(key)
        if patient_id is not None and patient_id != derived_patient:
            raise ValueError(
                f"{context}: patient_id {patient_id!r} does not exactly match slide key "
                f"patient {derived_patient!r}"
            )
        if cohort is not None and cohort != derived_cohort:
            raise ValueError(
                f"{context}: cohort {cohort!r} does not match slide key cohort "
                f"{derived_cohort!r}"
            )
        cohort = derived_cohort
    elif key_kind != "patient_id":
        raise ValueError(f"{context}: unsupported feature key {key_kind!r}")

    path = _optional_text(row.get("attention_weights_path"))
    if path is None:
        path = _optional_text(row.get("attention_path"))
    return _Record(
        key=key,
        key_kind=key_kind,
        vector=_checked_vector(vector, width, context),
        cohort=cohort,
        split=split,
        weight=_positive_weight(row),
        attention_path=path,
    )


def _embedding_feature_columns(
    columns: list[str], backbone: str, elf_repr: str, width: int
) -> list[str]:
    for name in (elf_repr, "embedding", backbone):
        if name in columns:
            return [name]

    prefixes = (f"{elf_repr}_", f"{backbone}_", "feature_", "features_")
    for prefix in prefixes:
        indexed = [f"{prefix}{i}" for i in range(width)]
        if all(name in columns for name in indexed):
            return indexed
    one_indexed = [f"f{i + 1}" for i in range(width)]
    if all(name in columns for name in one_indexed):
        return one_indexed
    raise ValueError(
        f"{backbone} table must contain a {elf_repr!r} vector column or {width} feature columns"
    )


def _vector_columns(frame: pl.DataFrame, backbone: str, elf_repr: str, width: int) -> np.ndarray:
    selected = _embedding_feature_columns(frame.columns, backbone, elf_repr, width)
    if len(selected) == 1:
        name = selected[0]
        values = frame.get_column(name).to_list()
        try:
            matrix = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"embedding column {name!r} is not a numeric vector column") from exc
        if matrix.ndim == 1 and frame.height == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2 or matrix.shape[0] != frame.height:
            raise ValueError(f"embedding column {name!r} must contain one vector per row")
        if matrix.shape[1] != width:
            raise ValueError(
                f"{backbone} {elf_repr}: expected feature width {width}, got {matrix.shape[1]}"
            )
        return matrix
    matrix = frame.select(selected).to_numpy().astype(np.float64, copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{backbone} {elf_repr}: feature table contains NaN or inf")
    return matrix


def _metadata_columns(columns: list[str]) -> list[str]:
    candidates = (
        "slide_key", "patient_id", "cohort", "split", "n_tiles", "sampled_count",
        "attention_weights_path", "attention_path",
    )
    return [name for name in candidates if name in columns]


def _frame_records(
    frame: pl.DataFrame,
    vectors: np.ndarray,
    width: int,
    context: str,
    fallback_key: str | None = None,
) -> list[_Record]:
    if vectors.shape != (frame.height, width):
        raise ValueError(
            f"{context}: expected feature matrix shape ({frame.height}, {width}), "
            f"got {vectors.shape}"
        )
    if "slide_key" in frame.columns:
        id_column, key_kind = "slide_key", "slide_key"
    elif "patient_id" in frame.columns:
        id_column, key_kind = "patient_id", "patient_id"
    elif fallback_key is not None:
        id_column, key_kind = None, "slide_key"
    else:
        raise ValueError(f"{context}: table must be keyed by exact 'slide_key' or 'patient_id'")

    records: list[_Record] = []
    seen: set[str] = set()
    rows = frame.iter_rows(named=True)
    for index, row in enumerate(rows):
        key = fallback_key if id_column is None else _optional_text(row.get(id_column))
        if key is None:
            raise ValueError(f"{context}: null {id_column or 'slide_key'} at row {index}")
        if key in seen:
            raise ValueError(f"{context}: duplicate {key_kind} {key!r}")
        seen.add(key)
        records.append(_record_from_key(key, key_kind, vectors[index], width, row, context))
    return records


def _npz_records(
    path: Path,
    backbone: str,
    elf_repr: str,
    width: int,
) -> list[_Record]:
    with np.load(path, allow_pickle=False) as archive:
        names = set(archive.files)
        try:
            parse_slide_key(path.stem)
            path_slide_key = path.stem
        except ValueError:
            path_slide_key = None
        key_name = "slide_key" if "slide_key" in names else (
            "patient_id" if "patient_id" in names else None
        )
        feature_name = next(
            (name for name in (elf_repr, "embedding", backbone, "features_dim", "features")
             if name in names),
            None,
        )
        if key_name == "patient_id" and path_slide_key is not None and feature_name is not None:
            matrix = np.asarray(archive[feature_name])
            if matrix.ndim == 1 or (matrix.ndim == 2 and matrix.shape[0] == 1):
                key_name = "slide_key"
                keys = np.asarray([path_slide_key])
            else:
                keys = np.asarray(archive[key_name]).reshape(-1)
        elif key_name is not None:
            keys = np.asarray(archive[key_name]).reshape(-1)
        else:
            keys = np.asarray([])
        if key_name is not None and feature_name is not None:
            matrix = np.asarray(archive[feature_name])
            if matrix.ndim == 1 and len(keys) == 1:
                matrix = matrix.reshape(1, -1)
            if matrix.ndim != 2 or matrix.shape[0] != len(keys):
                raise ValueError(f"{path}: feature matrix does not align with {key_name}")
            if matrix.shape[1] != width:
                raise ValueError(
                    f"{path}: {backbone} {elf_repr} expected width {width}, got {matrix.shape[1]}"
                )
            records = []
            seen = set()
            for index, raw_key in enumerate(keys):
                key = _optional_text(raw_key)
                if key is None:
                    raise ValueError(f"{path}: null {key_name} at row {index}")
                if key in seen:
                    raise ValueError(f"{path}: duplicate {key_name} {key!r}")
                seen.add(key)
                row = {
                    name: _optional_text(archive[name][index])
                    if name in names and archive[name].ndim > 0 and archive[name].size > 1
                    else _scalar(archive[name]) if name in names else None
                    for name in ("patient_id", "cohort", "split", "attention_weights_path", "attention_path")
                }
                for name in ("n_tiles", "sampled_count"):
                    if name in names:
                        values = archive[name]
                        row[name] = values[index] if values.ndim > 0 and values.size > 1 else _scalar(values)
                records.append(_record_from_key(
                    key, key_name, matrix[index], width, row, str(path)
                ))
            return records

        reserved = _ELF_RESERVED_KEYS | {elf_repr, "embedding", backbone}
        keyed_arrays = [
            name for name in archive.files
            if name not in reserved and np.asarray(archive[name]).size == width
        ]
        if keyed_arrays:
            records = []
            for name in keyed_arrays:
                parse_slide_key(name)
                row = {"slide_key": name}
                if "n_tiles" in names:
                    row["n_tiles"] = _scalar(archive["n_tiles"])
                if "sampled_count" in names:
                    row["sampled_count"] = _scalar(archive["sampled_count"])
                if "attention_weights_path" in names:
                    row["attention_weights_path"] = _scalar(archive["attention_weights_path"])
                records.append(_record_from_key(
                    name, "slide_key", archive[name], width, row, f"{path}:{name}"
                ))
            return records

        if feature_name is not None:
            matrix = np.asarray(archive[feature_name])
            if matrix.ndim == 1:
                matrix = matrix.reshape(1, -1)
            if matrix.shape != (1, width):
                raise ValueError(
                    f"{path}: {backbone} {elf_repr} expected one vector of width {width}, "
                    f"got {matrix.shape}"
                )
            key = _optional_text(archive["slide_key"]) if "slide_key" in names else path.stem
            row = {
                name: _scalar(archive[name]) if name in names else None
                for name in ("patient_id", "cohort", "split", "n_tiles", "sampled_count",
                             "attention_weights_path", "attention_path")
            }
            return [_record_from_key(key, "slide_key", matrix[0], width, row, str(path))]
        raise ValueError(f"{path}: no {elf_repr!r} embedding array found")


def _torch_records(path: Path, backbone: str, elf_repr: str, width: int) -> list[_Record]:
    try:
        import torch
    except ImportError as exc:
        raise ValueError(f"loading .pt ELF features requires the optional torch dependency: {path}") from exc
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"{path}: could not safely read precomputed tensor payload") from exc
    row: Mapping[str, Any] = payload if isinstance(payload, Mapping) else {}
    if isinstance(payload, Mapping):
        feature = next(
            (payload[name] for name in (elf_repr, "embedding", backbone, "features_dim", "features")
             if name in payload),
            None,
        )
    else:
        feature = payload
    if feature is None:
        raise ValueError(f"{path}: no {elf_repr!r} embedding tensor found")
    key = _optional_text(row.get("slide_key")) or path.stem
    return [_record_from_key(key, "slide_key", feature, width, row, str(path))]


def _load_elf_source(
    source: str | Path | pl.DataFrame,
    backbone: str,
    elf_repr: str,
) -> list[_Record]:
    width = _expected_width(backbone, elf_repr)
    if isinstance(source, pl.DataFrame):
        frame = source
        vectors = _vector_columns(frame, backbone, elf_repr, width)
        return _frame_records(frame, vectors, width, backbone)

    path = Path(source)
    if path.is_dir():
        files = sorted(
            file for file in path.iterdir()
            if file.is_file() and file.suffix.lower() in {".npz", ".pt"}
        )
        if not files:
            raise ValueError(f"{path}: no per-slide .npz or .pt ELF artifacts found")
        records = []
        seen = set()
        for file in files:
            loaded = (
                _npz_records(file, backbone, elf_repr, width)
                if file.suffix.lower() == ".npz"
                else _torch_records(file, backbone, elf_repr, width)
            )
            for record in loaded:
                if record.key in seen:
                    raise ValueError(f"{path}: duplicate {record.key_kind} {record.key!r}")
                seen.add(record.key)
                records.append(record)
        return records

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        schema_columns = pl.scan_parquet(path).collect_schema().names()
        feature_columns = _embedding_feature_columns(schema_columns, backbone, elf_repr, width)
        selected = list(dict.fromkeys(_metadata_columns(schema_columns) + feature_columns))
        frame = pl.read_parquet(path, columns=selected)
        return _frame_records(
            frame, _vector_columns(frame, backbone, elf_repr, width), width, str(path)
        )
    if suffix == ".npz":
        return _npz_records(path, backbone, elf_repr, width)
    if suffix == ".pt":
        return _torch_records(path, backbone, elf_repr, width)
    raise ValueError(f"{path}: unsupported ELF feature source; use .parquet, .npz, .pt, or a directory")


def _read_hovernet_frame(frame: pl.DataFrame, context: str) -> list[_Record]:
    feature_missing = [name for name in HOVERNET_FEATURES if name not in frame.columns]
    if feature_missing:
        raise ValueError(f"{context}: missing HoVer-Net features: {feature_missing}")
    id_column = "slide_key" if "slide_key" in frame.columns else (
        "patient_id" if "patient_id" in frame.columns else None
    )
    if id_column is None:
        raise ValueError(f"{context}: HoVer-Net table must be keyed by exact patient_id or slide_key")
    matrix = frame.select(HOVERNET_FEATURES).to_numpy().astype(np.float64, copy=False)
    if matrix.shape[1] != HOVERNET_DIM:
        raise ValueError(f"{context}: expected {HOVERNET_DIM} HoVer-Net features")
    records = _frame_records(frame, matrix, HOVERNET_DIM, context)
    if id_column == "patient_id" and any(record.key_kind != "patient_id" for record in records):
        raise ValueError(f"{context}: inconsistent HoVer-Net key columns")
    return records


def _load_hovernet_source(source: str | Path | pl.DataFrame) -> list[_Record]:
    if isinstance(source, pl.DataFrame):
        return _read_hovernet_frame(source, "HoVer-Net table")
    path = Path(source)
    if path.is_dir():
        records = []
        seen: set[str] = set()
        for slide_dir in sorted(item for item in path.iterdir() if item.is_dir()):
            slide_key = slide_dir.name
            parse_slide_key(slide_key)
            cell_path = slide_dir / "cell_vec.json"
            if not cell_path.is_file():
                continue
            payload = json.loads(cell_path.read_text(encoding="utf-8"))
            missing = {"patient_id", "barcode", "features"} - set(payload)
            if missing:
                raise ValueError(f"{cell_path}: payload missing required fields {sorted(missing)}")
            if str(payload["barcode"]).strip() == "":
                raise ValueError(f"{cell_path}: barcode must not be empty")
            if slide_key in seen:
                raise ValueError(f"{path}: duplicate slide_key {slide_key!r}")
            seen.add(slide_key)
            records.append(_record_from_key(
                slide_key,
                "slide_key",
                payload["features"],
                HOVERNET_DIM,
                {"patient_id": payload["patient_id"]},
                str(cell_path),
            ))
        if not records:
            raise ValueError(f"{path}: no per-slide cell_vec.json HoVer-Net artifacts found")
        return records
    if path.suffix.lower() == ".parquet":
        schema_columns = pl.scan_parquet(path).collect_schema().names()
        selected = [name for name in (
            "slide_key", "patient_id", "cohort", "split", "n_tiles", "sampled_count",
            *HOVERNET_FEATURES,
        ) if name in schema_columns]
        return _read_hovernet_frame(pl.read_parquet(path, columns=selected), str(path))
    if path.suffix.lower() == ".csv":
        schema_columns = pl.read_csv(path, n_rows=0).columns
        selected = [name for name in (
            "slide_key", "patient_id", "cohort", "split", "n_tiles", "sampled_count",
            *HOVERNET_FEATURES,
        ) if name in schema_columns]
        return _read_hovernet_frame(pl.read_csv(path, columns=selected), str(path))
    raise ValueError(f"{path}: unsupported HoVer-Net source; use .csv, .parquet, or a directory")


def _split_metadata(split_table: pl.DataFrame | Any | None) -> dict[str, tuple[str, str]]:
    if split_table is None:
        return {}
    if not isinstance(split_table, pl.DataFrame) and hasattr(split_table, "table"):
        split_table = split_table.table
    if not isinstance(split_table, pl.DataFrame):
        raise TypeError("split_table must be a polars.DataFrame or split validation summary")
    required = {"patient_id", "cohort", "split"}
    if not required <= set(split_table.columns):
        raise ValueError(f"split_table must contain columns {sorted(required)}")
    if split_table.height == 0:
        raise ValueError("split_table contains no patients")
    for column in required:
        if split_table.get_column(column).null_count():
            raise ValueError(f"split_table contains null values in {column!r}")
    mapping = {}
    for patient_id, rows in split_table.group_by("patient_id", maintain_order=True):
        raw_patient = patient_id[0] if isinstance(patient_id, tuple) else patient_id
        if raw_patient is None:
            raise ValueError("split_table contains a null patient_id")
        patient = str(raw_patient)
        if rows.get_column("cohort").null_count() or rows.get_column("split").null_count():
            raise ValueError(f"split_table contains null metadata for patient_id {patient!r}")
        assignments = {
            (str(cohort), str(split))
            for cohort, split in rows.select("cohort", "split").iter_rows()
        }
        if len(assignments) != 1:
            raise ValueError(
                f"split_table has multiple cohort/split assignments for patient_id {patient!r}; "
                "filter Track C to one held_out slice before loading"
            )
        mapping[patient] = next(iter(assignments))
    return mapping


def _resolve_record_metadata(
    records: list[_Record], split_metadata: Mapping[str, tuple[str, str]]
) -> list[tuple[_Record, str, str | None, str | None]]:
    resolved = []
    for record in records:
        patient_id = (
            parse_slide_key(record.key)[1] if record.key_kind == "slide_key" else record.key
        )
        cohort, split = record.cohort, record.split
        authoritative = split_metadata.get(patient_id)
        if authoritative is not None:
            expected_cohort, expected_split = authoritative
            if cohort is not None and cohort != expected_cohort:
                raise ValueError(
                    f"patient_id {patient_id!r} cohort {cohort!r} does not match split "
                    f"cohort {expected_cohort!r}"
                )
            if split is not None and split != expected_split:
                raise ValueError(
                    f"patient_id {patient_id!r} split {split!r} does not match split "
                    f"assignment {expected_split!r}"
                )
            cohort, split = expected_cohort, expected_split
        if record.key_kind == "slide_key" and split is None:
            raise ValueError(
                f"slide-level features for patient_id {patient_id!r} need split metadata "
                "in the artifact or split_table"
            )
        resolved.append((record, patient_id, cohort, split))
    return resolved


def _aggregate_records(
    records: list[_Record],
    split_metadata: Mapping[str, tuple[str, str]],
    context: str,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[str | None, str | None, int, float | None]],
           dict[str, tuple[str, ...]], set[str]]:
    resolved = _resolve_record_metadata(records, split_metadata)
    grouped: dict[str, list[tuple[_Record, str | None, str | None]]] = defaultdict(list)
    seen_slide_keys: set[str] = set()
    patient_level_ids: set[str] = set()
    for record, patient_id, cohort, split in resolved:
        if record.key_kind == "slide_key":
            if record.key in seen_slide_keys:
                raise ValueError(f"{context}: duplicate slide_key {record.key!r}")
            seen_slide_keys.add(record.key)
        else:
            if patient_id in patient_level_ids:
                raise ValueError(f"{context}: duplicate patient_id {patient_id!r}")
            patient_level_ids.add(patient_id)
        grouped[patient_id].append((record, cohort, split))

    vectors: dict[str, np.ndarray] = {}
    metadata: dict[str, tuple[str | None, str | None, int, float | None]] = {}
    attention_paths: dict[str, tuple[str, ...]] = {}
    single_slide = multi_slide = 0
    has_slide_keys = any(record.key_kind == "slide_key" for record in records)
    for patient_id, rows in grouped.items():
        assignments = {(cohort, split) for _, cohort, split in rows}
        if len(assignments) > 1:
            raise ValueError(
                f"{context}: slides for patient_id {patient_id!r} map to different "
                f"cohort/split assignments: {sorted(map(str, assignments))}"
            )
        if len(rows) > 1 and (None, None) in assignments:
            raise ValueError(
                f"{context}: cannot verify cohort and split for multi-slide patient_id "
                f"{patient_id!r}"
            )
        values = np.stack([record.vector for record, _, _ in rows])
        weights = [record.weight for record, _, _ in rows]
        if len(rows) > 1 and all(weight is not None for weight in weights):
            vector = np.average(values, axis=0, weights=np.asarray(weights, dtype=np.float64))
            total_tiles = float(sum(weight for weight in weights if weight is not None))
        else:
            vector = values.mean(axis=0)
            total_tiles = (
                float(sum(weight for weight in weights if weight is not None))
                if all(weight is not None for weight in weights)
                else None
            )
        if has_slide_keys:
            if len(rows) == 1:
                single_slide += 1
            else:
                multi_slide += 1
        cohort, split = next(iter(assignments))
        vectors[patient_id] = vector.astype(np.float32)
        metadata[patient_id] = (cohort, split, len(rows), total_tiles)
        paths = tuple(sorted({
            record.attention_path for record, _, _ in rows if record.attention_path
        }))
        if paths:
            attention_paths[patient_id] = paths
    if has_slide_keys:
        LOGGER.info(
            "%s aggregation: %d single-slide and %d multi-slide patients",
            context, single_slide, multi_slide,
        )
    else:
        LOGGER.info("%s loaded %d patient-level feature rows", context, len(grouped))
    return vectors, metadata, attention_paths, seen_slide_keys


def load_precomputed_features(
    elf_sources: Mapping[str, str | Path | pl.DataFrame],
    *,
    elf_repr: str = "features_dim",
    hovernet_path: str | Path | pl.DataFrame | None = None,
    modality_mode: str = "fusion",
    split_table: pl.DataFrame | Any | None = None,
    source_root: str | Path | None = None,
    track: str = "D",
) -> PrecomputedFeatures:
    """Load exact-ID ELF/HoVer-Net artifacts and aggregate slide rows to patients.

    ``source_root`` loads and validates the requested protocol split when ``split_table`` is not
    supplied. This reads only split metadata; it never opens remote data or image artifacts.
    """
    if elf_repr not in ELF_REPRESENTATION_WIDTHS:
        raise ValueError("elf_repr must be 'features_dim' or 'features'")
    if modality_mode not in {"fusion", "elf_only"}:
        raise ValueError("modality_mode must be 'fusion' or 'elf_only'")
    validate_hovernet_groups()
    missing_backbones = set(ELF_BACKBONE_ORDER) - set(elf_sources)
    extra_backbones = set(elf_sources) - set(ELF_BACKBONE_ORDER)
    if missing_backbones or extra_backbones:
        raise ValueError(
            f"ELF sources must have exactly {ELF_BACKBONE_ORDER}; missing "
            f"{sorted(missing_backbones)}, unexpected {sorted(extra_backbones)}"
        )
    if source_root is not None and split_table is None:
        track_key = str(track).upper()
        if track_key not in TRACK_FILES:
            raise ValueError(f"unknown split track {track!r}; expected one of {tuple(TRACK_FILES)}")
        split_path = resolve_data_paths(source_root).split_files[track_key]
        if not isinstance(split_path, Path):
            raise ValueError("split metadata loading is local-only; remote connections are not opened")
        split_table = validate_split_contract(pl.read_csv(split_path), track_key).table
    split_metadata = _split_metadata(split_table)

    loaded: dict[str, tuple[dict[str, np.ndarray],
                            dict[str, tuple[str | None, str | None, int, float | None]],
                            dict[str, tuple[str, ...]], set[str]]] = {}
    for backbone in ELF_BACKBONE_ORDER:
        records = _load_elf_source(elf_sources[backbone], backbone, elf_repr)
        loaded[backbone] = _aggregate_records(records, split_metadata, backbone)

    first_backbone = ELF_BACKBONE_ORDER[0]
    patient_ids = set(loaded[first_backbone][0])
    if not patient_ids:
        raise ValueError(f"{first_backbone}: no precomputed patient features were loaded")
    for backbone in ELF_BACKBONE_ORDER[1:]:
        found = set(loaded[backbone][0])
        if found != patient_ids:
            raise ValueError(
                f"patient ID mismatch for {backbone}: missing {sorted(patient_ids - found)[:5]}, "
                f"unexpected {sorted(found - patient_ids)[:5]}"
            )
        slide_keys_a, slide_keys_b = loaded[first_backbone][3], loaded[backbone][3]
        if slide_keys_a and slide_keys_b and slide_keys_a != slide_keys_b:
            raise ValueError(
                f"slide_key mismatch for {backbone}: missing "
                f"{sorted(slide_keys_a - slide_keys_b)[:5]}, unexpected "
                f"{sorted(slide_keys_b - slide_keys_a)[:5]}"
            )

    use_hovernet = hovernet_path is not None and modality_mode != "elf_only"
    hover_vectors: dict[str, np.ndarray] = {}
    hover_meta: dict[str, tuple[str | None, str | None, int, float | None]] = {}
    hover_paths: dict[str, tuple[str, ...]] = {}
    hover_slide_keys: set[str] = set()
    if use_hovernet:
        hover_records = _load_hovernet_source(hovernet_path)
        hover_vectors, hover_meta, hover_paths, hover_slide_keys = _aggregate_records(
            hover_records, split_metadata, "hovernet"
        )
        missing_hover = patient_ids - set(hover_vectors)
        extra_hover = set(hover_vectors) - patient_ids
        if missing_hover or extra_hover:
            raise ValueError(
                f"HoVer-Net patient ID mismatch: missing {sorted(missing_hover)[:5]}, "
                f"unexpected {sorted(extra_hover)[:5]}"
            )
        elf_slide_keys = loaded[first_backbone][3]
        if elf_slide_keys and hover_slide_keys and elf_slide_keys != hover_slide_keys:
            raise ValueError(
                "HoVer-Net slide_key mismatch: missing "
                f"{sorted(elf_slide_keys - hover_slide_keys)[:5]}, unexpected "
                f"{sorted(hover_slide_keys - elf_slide_keys)[:5]}"
            )

    metadata_sources = [entry[1] for entry in loaded.values()]
    if use_hovernet:
        metadata_sources.append(hover_meta)
    for patient_id in patient_ids:
        assignments = {
            (metadata[patient_id][0], metadata[patient_id][1])
            for metadata in metadata_sources
            if patient_id in metadata and any(metadata[patient_id][:2])
        }
        if len(assignments) > 1:
            raise ValueError(
                f"precomputed modalities disagree on cohort/split for patient_id "
                f"{patient_id!r}: {sorted(map(str, assignments))}"
            )

    requested_ids = set(split_metadata) if split_metadata else patient_ids
    missing_features = requested_ids - patient_ids
    if missing_features:
        raise ValueError(f"split patients have no ELF features: {sorted(missing_features)[:5]}")
    patient_ids = requested_ids
    ordered_ids = tuple(sorted(patient_ids))

    feature_names: list[str] = []
    blocks: list[tuple[str, int, int]] = []
    matrices = []
    metadata_rows: list[dict[str, Any]] = []
    attention_paths: dict[str, dict[str, tuple[str, ...]]] = {
        backbone: {} for backbone in ELF_BACKBONE_ORDER
    }
    offset = 0
    for backbone in ELF_BACKBONE_ORDER:
        vectors, block_meta, block_paths, _ = loaded[backbone]
        width = _expected_width(backbone, elf_repr)
        blocks.append((backbone, offset, offset + width))
        matrices.append(np.stack([vectors[patient_id] for patient_id in ordered_ids]))
        feature_names.extend(f"{backbone}_{index}" for index in range(width))
        offset += width
        for patient_id, paths in block_paths.items():
            if patient_id in patient_ids:
                attention_paths[backbone][patient_id] = paths

    if use_hovernet:
        blocks.append(("hovernet", offset, offset + HOVERNET_DIM))
        matrices.append(np.stack([hover_vectors[patient_id] for patient_id in ordered_ids]))
        feature_names.extend(HOVERNET_FEATURES)
        offset += HOVERNET_DIM
        attention_paths["hovernet"] = {
            patient_id: paths for patient_id, paths in hover_paths.items()
            if patient_id in patient_ids
        }

    assert_no_metadata_features(feature_names)
    X = np.concatenate(matrices, axis=1).astype(np.float32, copy=False)
    expected_total = ELF_TOTAL_WIDTHS[elf_repr] + (HOVERNET_DIM if use_hovernet else 0)
    if X.shape != (len(ordered_ids), expected_total):
        raise ValueError(f"internal feature layout mismatch: got {X.shape}, expected width {expected_total}")
    if not np.isfinite(X).all():
        raise ValueError("loaded feature matrix contains NaN or inf")

    for patient_id in ordered_ids:
        authoritative = split_metadata.get(patient_id)
        metadata_sources = [entry[1] for entry in loaded.values()]
        if use_hovernet:
            metadata_sources.append(hover_meta)
        candidates = [
            (metadata[patient_id][0], metadata[patient_id][1])
            for metadata in metadata_sources
            if patient_id in metadata and any(metadata[patient_id][:2])
        ]
        cohort, split = authoritative if authoritative is not None else (
            candidates[0] if candidates else (None, None)
        )
        slide_counts = [
            meta[patient_id][2] for _, meta, _, _ in loaded.values() if patient_id in meta
        ]
        n_tiles = next(
            (meta[patient_id][3] for _, meta, _, _ in loaded.values()
             if patient_id in meta and meta[patient_id][3] is not None),
            None,
        )
        metadata_rows.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "split": split,
            "n_slides": max(slide_counts, default=1),
            "n_tiles": n_tiles,
        })

    return PrecomputedFeatures(
        patient_ids=ordered_ids,
        X=X,
        feature_names=tuple(feature_names),
        block_slices=tuple(blocks),
        metadata=pl.DataFrame(metadata_rows, infer_schema_length=None),
        attention_weights_paths=attention_paths,
        elf_repr=elf_repr,
        modality_mode="fusion" if use_hovernet else "elf_only",
    )


def load_development_feature_folds(
    split_table: pl.DataFrame,
    features: PrecomputedFeatures,
    track: str | None = None,
) -> Iterator[DevelopmentFeatureFold]:
    """Align the Commit 1 development-only fold iterator to precomputed patient features."""
    index = {patient_id: position for position, patient_id in enumerate(features.patient_ids)}
    for fold_rows in iter_development_folds(split_table, track):
        ids = tuple(fold_rows.get_column("patient_id").cast(pl.Utf8).to_list())
        missing = [patient_id for patient_id in ids if patient_id not in index]
        if missing:
            raise ValueError(f"development fold contains patients without features: {missing[:5]}")
        fold_values = fold_rows.get_column("fold").unique().to_list()
        if len(fold_values) != 1:
            raise ValueError(f"expected one fold id per development fold, got {fold_values}")
        matrix = features.X[[index[patient_id] for patient_id in ids]]
        yield DevelopmentFeatureFold(fold=int(fold_values[0]), patient_ids=ids, X=matrix)
