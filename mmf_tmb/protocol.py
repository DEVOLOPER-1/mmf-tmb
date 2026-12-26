"""Protocol v1 data paths, split contracts, and leakage guards."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import polars as pl
from upath import UPath

TRACK_FILES = {
    "A": "track_a_ucec_development_cptac_external.csv",
    "B": "track_b_pooled.csv",
    "C": "track_c_leave_one_cohort_out.csv",
    "D": "track_d_all_but_cptac_external_test.csv",
}
DEFAULT_TRACK = "D"
TRACK_SEED = 20261206
TRAIN_ONLY_COHORTS = frozenset({"TCGA-OV", "TCGA-UCS"})
TMB_HIGH_CUTOFF = 10.0

BINARY_OPTIMIZER_KEYS = (
    "gwo", "bgwo2", "gsk", "agsk", "aco", "ga", "aga", "woa", "imowoa", "emofs",
)
MULTI_OBJECTIVE_BINARY_KEYS = frozenset({"imowoa", "emofs"})
CONTINUOUS_OPTIMIZER_KEYS = ("pso", "gwo", "gsk", "agsk")

REQUIRED_SPLIT_COLUMNS = frozenset({
    "patient_id", "cohort", "tmb", "tmb_high", "tmb_estimator", "subtype", "n_slides",
    "track", "split", "fold", "role",
})
FORBIDDEN_METADATA_FEATURES = frozenset({
    "patient_id", "cohort", "tmb", "tmb_high", "tmb_estimator", "tmb_sample_id",
    "slide_id", "slide_key", "filename", "subtype", "split", "fold", "role", "held_out",
})


@dataclass(frozen=True)
class DataPaths:
    """Resolved protocol data paths; resolving paths does not access their contents."""

    source_root: Any
    dataset_index: Any
    split_files: dict[str, Any]
    tiling_config: Any
    slide_registry: Any
    slides_dir: Any

    def slide_dir(self, slide_key: str) -> Any:
        cohort, patient_id, slide_id = parse_slide_key(slide_key)
        return self.slides_dir / f"{cohort}__{patient_id}__{slide_id}"


@dataclass(frozen=True)
class SplitValidationSummary:
    """Validated, labelled split rows and counts derived from the loaded table."""

    table: pl.DataFrame
    row_count: int
    patient_count: int
    positive_count: int
    excluded_unlabelled_count: int


def resolve_data_paths(source_root: str | Path) -> DataPaths:
    """Resolve the Protocol v1 layout for a local path or a cloud URI."""
    root_text = str(source_root)
    root = UPath(root_text) if urlparse(root_text).scheme else Path(root_text)
    processed = root / "processed"
    tile_root = processed / "wsi_tiles" / "tile256_mpp0.50_jpg95_tum50"
    return DataPaths(
        source_root=root,
        dataset_index=processed / "dataset_index.parquet",
        split_files={key: processed / "splits" / filename
                     for key, filename in TRACK_FILES.items()},
        tiling_config=tile_root / "tiling_config.json",
        slide_registry=tile_root / "slide_registry.parquet",
        slides_dir=tile_root / "slides",
    )


def parse_slide_key(slide_key: str) -> tuple[str, str, str]:
    """Parse ``<COHORT>__<PATIENT>__<SLIDE>`` and reject malformed keys."""
    if not isinstance(slide_key, str):
        raise ValueError(f"slide key must be a string, got {type(slide_key).__name__}")
    parts = slide_key.split("__")
    if len(parts) != 3 or any(not part.strip() for part in parts):
        raise ValueError(
            f"malformed slide key {slide_key!r}; expected <COHORT>__<PATIENT>__<SLIDE>"
        )
    return parts[0], parts[1], parts[2]


def _infer_track(table: pl.DataFrame, track: str | None) -> str:
    if track is not None:
        key = str(track).upper()
        if key not in TRACK_FILES:
            raise ValueError(f"unknown track {track!r}; expected one of {tuple(TRACK_FILES)}")
        return key
    if "track" not in table.columns:
        raise ValueError("split table is missing required column 'track'")
    values = table.get_column("track").drop_nulls().cast(pl.Utf8).unique().to_list()
    keys = {
        key for key in TRACK_FILES
        if any(value == key or value.startswith(f"{key}_") for value in values)
    }
    if len(keys) != 1:
        raise ValueError(
            f"cannot identify one protocol track from track values {values!r}; "
            "pass track='A', 'B', 'C', or 'D'"
        )
    return keys.pop()


def _partition_group_columns(track: str) -> list[str]:
    return ["held_out", "patient_id"] if track == "C" else ["patient_id"]


def _diagnostic_values(frame: pl.DataFrame, column: str) -> list[str]:
    return [str(value) for value in frame.get_column(column).to_list()[:5]]


def _check_patient_partitions(table: pl.DataFrame, track: str) -> None:
    groups = _partition_group_columns(track)
    partition = [column for column in ("role", "split", "fold") if column in table.columns]
    distinct = table.group_by(groups).agg(
        pl.struct(partition).n_unique().alias("partition_count")
    )
    leaked = distinct.filter(pl.col("partition_count") > 1)
    if leaked.height:
        raise ValueError(
            "patient assigned to more than one role/split/fold "
            f"(within held_out slice for Track C): {_diagnostic_values(leaked, 'patient_id')}"
        )

    cohort_counts = table.group_by("patient_id").agg(pl.col("cohort").n_unique().alias("n_cohorts"))
    cross_cohort = cohort_counts.filter(pl.col("n_cohorts") > 1)
    if cross_cohort.height:
        raise ValueError(
            "patient_id appears in more than one cohort: "
            f"{_diagnostic_values(cross_cohort, 'patient_id')}"
        )


def _check_split_overlaps(table: pl.DataFrame, track: str) -> None:
    scopes = [table]
    if track == "C":
        scopes = [group for _, group in table.partition_by("held_out", as_dict=True).items()]
    known_splits = {
        "train", "training", "train_only", "development", "val", "validation",
        "test", "internal_test", "external_test",
    }

    for scoped in scopes:
        patients: dict[str, set[str]] = {
            "training": set(),
            "validation": set(),
            "internal test": set(),
            "external_test": set(),
        }
        for row in scoped.select("patient_id", "split", "role").iter_rows(named=True):
            split = str(row["split"]).lower()
            role = str(row["role"]).lower()
            if split in {"train", "training", "train_only", "development"} or (
                split not in known_splits and role in {"train", "training", "development"}
            ):
                patients["training"].add(row["patient_id"])
            if split in {"val", "validation"} or (
                split not in known_splits and role == "validation"
            ):
                patients["validation"].add(row["patient_id"])
            if (
                split in {"test", "internal_test"}
                or (split not in known_splits and role in {"test", "internal_test"})
            ) and role != "external_test":
                patients["internal test"].add(row["patient_id"])
            if split == "external_test" or role == "external_test":
                patients["external_test"].add(row["patient_id"])

        names = tuple(patients)
        for i, left_name in enumerate(names):
            for right_name in names[i + 1:]:
                overlap = patients[left_name] & patients[right_name]
                if overlap:
                    raise ValueError(
                        f"patient overlap between {left_name} and {right_name}: "
                        f"{sorted(overlap)[:5]}"
                    )


def _check_development_folds(table: pl.DataFrame, track: str) -> None:
    if track == "C":
        scopes = [group for _, group in table.partition_by("held_out", as_dict=True).items()]
    else:
        scopes = [table]
    for scoped in scopes:
        development = scoped.filter(
            (pl.col("role") == "development") & pl.col("fold").is_between(0, 4)
        )
        for fold in range(5):
            val_patients = set(
                development.filter(pl.col("fold") == fold).get_column("patient_id").to_list()
            )
            train_patients = set(
                development.filter(pl.col("fold") != fold).get_column("patient_id").to_list()
            )
            overlap = train_patients & val_patients
            if overlap:
                raise ValueError(
                    f"development fold {fold} has train/validation patient overlap: "
                    f"{sorted(overlap)[:5]}"
                )


def validate_split_contract(
    table: pl.DataFrame, track: str | None = None
) -> SplitValidationSummary:
    """Validate a loaded split table, excluding rows with missing TMB from the returned table."""
    if not isinstance(table, pl.DataFrame):
        raise TypeError("table must be a polars.DataFrame")
    key = _infer_track(table, track)
    required = set(REQUIRED_SPLIT_COLUMNS)
    if key == "C":
        required.add("held_out")
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"Track {key} split table missing required columns: {missing}")

    track_values = table.get_column("track").drop_nulls().cast(pl.Utf8).unique().to_list()
    if any(value != key and not value.startswith(f"{key}_") for value in track_values):
        raise ValueError(
            f"Track {key} split table contains unexpected track values: {track_values!r}"
        )

    nonempty_columns = ["patient_id", "cohort", "track", "role", "split"]
    if key == "C":
        nonempty_columns.append("held_out")
    for column in nonempty_columns:
        invalid = table.filter(pl.col(column).is_null() | (pl.col(column).cast(pl.Utf8).str.strip_chars() == ""))
        if invalid.height:
            raise ValueError(f"split table contains null or empty values in {column!r}")

    _check_patient_partitions(table, key)
    _check_split_overlaps(table, key)
    _check_development_folds(table, key)

    unlabelled = pl.col("tmb").is_null()
    if table.schema["tmb"].is_float():
        unlabelled = unlabelled | pl.col("tmb").is_nan()
    excluded = table.filter(unlabelled).height
    labelled = table.filter(~unlabelled)
    positives = labelled.filter(pl.col("tmb_high").cast(pl.Boolean, strict=False).fill_null(False))
    return SplitValidationSummary(
        table=labelled,
        row_count=labelled.height,
        patient_count=labelled.get_column("patient_id").n_unique(),
        positive_count=positives.height,
        excluded_unlabelled_count=excluded,
    )


def load_track_split(
    source_root: str | Path, track: str = DEFAULT_TRACK
) -> SplitValidationSummary:
    """Load and validate one committed split CSV; this function never writes split files."""
    key = str(track).upper()
    if key not in TRACK_FILES:
        raise ValueError(f"unknown track {track!r}; expected one of {tuple(TRACK_FILES)}")
    path = resolve_data_paths(source_root).split_files[key]
    table = pl.read_csv(path, try_parse_dates=True)
    return validate_split_contract(table, key)


def assert_no_metadata_features(feature_cols: list[str] | tuple[str, ...]) -> None:
    """Reject protocol metadata fields from model input features."""
    forbidden = sorted(set(feature_cols) & FORBIDDEN_METADATA_FEATURES)
    if forbidden:
        raise ValueError(f"metadata columns cannot be model features: {forbidden}")


def assert_evaluable_binary_cohort(cohort: str) -> None:
    """Reject per-cohort binary metrics where the positive class is too sparse."""
    if cohort in TRAIN_ONLY_COHORTS:
        raise ValueError(
            f"{cohort} is train-only for binary evaluation; do not compute per-cohort "
            "classification metrics"
        )


def iter_development_folds(
    table: pl.DataFrame, track: str | None = None
) -> Iterator[pl.DataFrame]:
    """Yield per-fold development rows without exposing any external-test patients."""
    key = _infer_track(table, track)
    if key not in {"A", "D"}:
        raise ValueError(f"development-fold iteration is only defined for Track A or D, not {key}")

    if key == "D":
        development = table.filter(pl.col("role") == "development")
    else:
        development = table.filter(
            (pl.col("cohort") != "CPTAC-UCEC") & (pl.col("role") != "external_test")
        )
        if "development" in table.get_column("role").unique().to_list():
            development = development.filter(pl.col("role") == "development")
    development = development.filter(pl.col("fold").is_between(0, 4))
    for fold in range(5):
        rows = development.filter(pl.col("fold") == fold)
        if rows.height:
            yield rows
