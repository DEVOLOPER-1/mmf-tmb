"""Offline tests for Protocol v1 split contracts and leakage guards."""
from __future__ import annotations

import hashlib
import json

import polars as pl
import pytest
from protocol_fixtures import build_protocol_fixture

from mmf_tmb.protocol import (
    BINARY_OPTIMIZER_KEYS,
    CONTINUOUS_OPTIMIZER_KEYS,
    MULTI_OBJECTIVE_BINARY_KEYS,
    assert_evaluable_binary_cohort,
    assert_no_metadata_features,
    iter_development_folds,
    load_track_split,
    parse_slide_key,
    resolve_data_paths,
    validate_split_contract,
)


@pytest.fixture
def protocol_root(tmp_path):
    return build_protocol_fixture(tmp_path, include_precomputed=False)


@pytest.mark.parametrize("track", ("A", "B", "C", "D"))
def test_loads_tracks_and_excludes_unlabelled_rows(protocol_root, track):
    result = load_track_split(protocol_root, track)
    split_path = resolve_data_paths(protocol_root).split_files[track]
    source = pl.read_csv(split_path)
    assert result.excluded_unlabelled_count == source.filter(pl.col("tmb").is_null()).height
    assert result.row_count == result.table.height
    assert result.patient_count == result.table.get_column("patient_id").n_unique()
    assert result.positive_count == result.table.filter(pl.col("tmb_high")).height
    assert result.table.get_column("tmb").null_count() == 0


def test_excludes_nan_tmb_values(protocol_root):
    source = pl.read_csv(resolve_data_paths(protocol_root).split_files["D"])
    table = source.with_columns(
        pl.when(pl.col("patient_id") == "TCGA-UCS-SYN005")
        .then(float("nan"))
        .otherwise(pl.col("tmb"))
        .alias("tmb")
    )
    result = validate_split_contract(table, "D")
    assert result.excluded_unlabelled_count == source.filter(pl.col("tmb").is_null()).height
    assert result.table.get_column("tmb").null_count() == 0


def test_rejects_patient_in_multiple_development_folds(protocol_root):
    table = load_track_split(protocol_root, "D").table
    duplicate = table.filter(pl.col("role") == "development").head(1).with_columns(
        ((pl.col("fold") + 1) % 5).alias("fold")
    )
    with pytest.raises(ValueError, match="more than one role/split/fold"):
        validate_split_contract(pl.concat([table, duplicate]), "D")


def test_rejects_patient_assigned_to_multiple_cohorts(protocol_root):
    table = load_track_split(protocol_root, "D").table
    duplicate = table.head(1).with_columns(pl.lit("TCGA-CESC").alias("cohort"))
    with pytest.raises(ValueError, match="more than one cohort"):
        validate_split_contract(pl.concat([table, duplicate]), "D")


@pytest.mark.parametrize("feature", ("patient_id", "tmb_estimator", "slide_key", "held_out"))
def test_rejects_metadata_features(feature):
    with pytest.raises(ValueError, match="metadata columns"):
        assert_no_metadata_features(["embedding_0", feature])


@pytest.mark.parametrize("cohort", ("TCGA-OV", "TCGA-UCS"))
def test_rejects_binary_evaluation_of_train_only_cohorts(cohort):
    with pytest.raises(ValueError, match="train-only"):
        assert_evaluable_binary_cohort(cohort)


@pytest.mark.parametrize("key", ("", "TCGA-UCEC__patient", "a__b__c__d", "__patient__slide"))
def test_rejects_malformed_slide_keys(key):
    with pytest.raises(ValueError, match="malformed slide key"):
        parse_slide_key(key)


def test_development_fold_iterator_never_yields_external_test(protocol_root):
    for track in ("A", "D"):
        table = load_track_split(protocol_root, track).table
        fold_frames = list(iter_development_folds(table, track))
        assert len(fold_frames) == 5
        assert all("CPTAC-UCEC" not in frame.get_column("cohort").to_list()
                   for frame in fold_frames)
        assert all("external_test" not in frame.get_column("role").to_list()
                   for frame in fold_frames)


def test_optimizer_registry_contracts():
    assert BINARY_OPTIMIZER_KEYS == (
        "gwo", "bgwo2", "gsk", "agsk", "aco", "ga", "aga", "woa", "imowoa", "emofs",
    )
    assert frozenset({"imowoa", "emofs"}) == MULTI_OBJECTIVE_BINARY_KEYS
    assert set(BINARY_OPTIMIZER_KEYS) >= MULTI_OBJECTIVE_BINARY_KEYS
    assert CONTINUOUS_OPTIMIZER_KEYS == ("pso", "gwo", "gsk", "agsk")


def test_resolves_layout_and_parses_slide_key(protocol_root):
    paths = resolve_data_paths(protocol_root)
    assert paths.dataset_index.is_file()
    assert paths.split_files["D"].is_file()
    assert parse_slide_key("TCGA-UCEC__patient-1__slide-2") == (
        "TCGA-UCEC", "patient-1", "slide-2"
    )
    assert paths.slide_dir("TCGA-UCEC__patient-1__slide-2").name == (
        "TCGA-UCEC__patient-1__slide-2"
    )


def test_fixture_covers_required_metadata_and_fingerprints_config(protocol_root):
    paths = resolve_data_paths(protocol_root)
    index = pl.read_parquet(paths.dataset_index)
    assert set(index.get_column("subtype").to_list()) == {"POLE", "MSI", "CN_HIGH", "CN_LOW", "NONE"}
    assert set(index.get_column("tmb_estimator").to_list()) == {
        "PanCanAtlas", "GDC recount", "CPTAC recount"
    }
    assert index.filter(pl.col("n_slides") > 1).height > 0
    assert index.get_column("tmb").null_count() > 0

    config = json.loads(paths.tiling_config.read_text())
    serialized = json.dumps(config["config"], sort_keys=True, separators=(",", ":"))
    assert config["sha1"] == hashlib.sha1(serialized.encode("utf-8")).hexdigest()


def test_resolves_cloud_paths_without_opening_remote_data():
    paths = resolve_data_paths("s3://example-bucket/uterus_tmb_data")
    assert str(paths.dataset_index) == (
        "s3://example-bucket/uterus_tmb_data/processed/dataset_index.parquet"
    )
