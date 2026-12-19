"""Tests for precomputed-only ELF and HoVer-Net loaders."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from protocol_fixtures import build_protocol_fixture

from mmf_tmb.proposed.precomputed import (
    ELF_BACKBONE_ORDER,
    HOVERNET_FEATURES,
    load_development_feature_folds,
    load_precomputed_features,
)
from mmf_tmb.protocol import resolve_data_paths


@pytest.fixture(scope="module")
def artifact_data(tmp_path_factory):
    root = build_protocol_fixture(tmp_path_factory.mktemp("precomputed"))
    split_table = pl.read_csv(resolve_data_paths(root).split_files["D"])
    return root, split_table


def sources_for(root: Path, elf_repr: str, container: str = "parquet") -> dict[str, Path]:
    directory = root / "processed" / "elf_embeddings"
    if container == "parquet":
        return {name: directory / elf_repr / f"{name}.parquet" for name in ELF_BACKBONE_ORDER}
    if container == "npz":
        return {
            name: directory / f"{elf_repr}_npz" / f"{name}.npz"
            for name in ELF_BACKBONE_ORDER
        }
    raise ValueError(container)


@pytest.mark.parametrize(
    ("elf_repr", "with_hovernet", "expected_width"),
    (
        ("features_dim", True, 6164),
        ("features", True, 3860),
        ("features_dim", False, 6144),
        ("features", False, 3840),
    ),
)
def test_loads_exact_widths_and_weighted_patient_aggregation(
    artifact_data, elf_repr, with_hovernet, expected_width
):
    root, split_table = artifact_data
    hovernet_path = (
        root / "processed" / "hovernet" / "hovernet.parquet" if with_hovernet else None
    )
    result = load_precomputed_features(
        sources_for(root, elf_repr),
        elf_repr=elf_repr,
        hovernet_path=hovernet_path,
        split_table=split_table,
    )
    assert result.X.shape == (split_table.height, expected_width)
    assert len(result.feature_names) == expected_width
    assert all("CPTAC-UCEC" not in name for name in result.feature_names)
    assert result.modality_mode == ("fusion" if with_hovernet else "elf_only")
    first = result.patient_ids.index("TCGA-UCEC-SYN000")
    assert np.allclose(result.X[first], 2.5)
    metadata = result.metadata.filter(pl.col("patient_id") == "TCGA-UCEC-SYN000").row(0, named=True)
    assert metadata["n_slides"] == 2
    assert metadata["n_tiles"] == 4.0
    assert result.attention_weights_paths["uni"]["TCGA-UCEC-SYN000"]


def test_npz_consolidated_and_per_slide_sources_align_exactly(artifact_data, tmp_path):
    root, split_table = artifact_data
    sources = sources_for(root, "features_dim", container="npz")
    parquet = pl.read_parquet(
        root / "processed" / "elf_embeddings" / "features_dim" / "uni.parquet"
    )
    slide_dir = tmp_path / "uni_per_slide"
    slide_dir.mkdir()
    for row in parquet.iter_rows(named=True):
        np.savez(
            slide_dir / f"{row['slide_key']}.npz",
            features_dim=np.asarray(row["features_dim"]),
            patient_id=row["patient_id"],
            cohort=row["cohort"],
            split=row["split"],
            n_tiles=row["n_tiles"],
            attention_weights_path=row["attention_weights_path"],
        )
    sources["uni"] = slide_dir
    result = load_precomputed_features(sources, split_table=split_table)
    assert result.X.shape == (split_table.height, 6144)


def test_loads_hovernet_per_slide_json_layout(artifact_data):
    root, split_table = artifact_data
    result = load_precomputed_features(
        sources_for(root, "features"),
        elf_repr="features",
        hovernet_path=root / "processed" / "hovernet" / "per_slide",
        split_table=split_table,
    )
    assert result.X.shape == (split_table.height, 3860)
    assert tuple(result.feature_names[-len(HOVERNET_FEATURES):]) == HOVERNET_FEATURES


def test_loads_hovernet_consolidated_csv(artifact_data, tmp_path):
    root, split_table = artifact_data
    hovernet = pl.read_parquet(root / "processed" / "hovernet" / "hovernet.parquet")
    csv_path = tmp_path / "hovernet.csv"
    hovernet.write_csv(csv_path)
    result = load_precomputed_features(
        sources_for(root, "features_dim"),
        hovernet_path=csv_path,
        split_table=split_table,
    )
    assert result.X.shape == (split_table.height, 6164)


def test_elf_only_mode_ignores_hovernet_path(artifact_data):
    root, split_table = artifact_data
    result = load_precomputed_features(
        sources_for(root, "features"),
        elf_repr="features",
        hovernet_path=root / "missing-hovernet-directory",
        modality_mode="elf_only",
        split_table=split_table,
    )
    assert result.X.shape == (split_table.height, 3840)
    assert result.modality_mode == "elf_only"


def test_unweighted_fallback_for_multi_slide_patient(artifact_data):
    root, split_table = artifact_data
    sources = {}
    for backbone, path in sources_for(root, "features_dim").items():
        table = pl.read_parquet(path).drop("n_tiles")
        sources[backbone] = table
    result = load_precomputed_features(sources, split_table=split_table)
    index = result.patient_ids.index("TCGA-UCEC-SYN000")
    assert np.allclose(result.X[index], 2.0)


def test_loads_per_slide_pt_with_safe_lazy_torch_import(artifact_data, tmp_path, monkeypatch):
    root, split_table = artifact_data
    sources = sources_for(root, "features_dim")
    parquet = pl.read_parquet(root / "processed" / "elf_embeddings" / "features_dim" / "uni.parquet")
    payloads = {}
    pt_dir = tmp_path / "uni_pt"
    pt_dir.mkdir()
    for row in parquet.iter_rows(named=True):
        path = pt_dir / f"{row['slide_key']}.pt"
        path.touch()
        payloads[str(path)] = {
            "features_dim": row["features_dim"],
            "patient_id": row["patient_id"],
            "cohort": row["cohort"],
            "split": row["split"],
            "n_tiles": row["n_tiles"],
        }

    fake_torch = types.SimpleNamespace(
        load=lambda path, **kwargs: payloads[str(path)]
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    sources["uni"] = pt_dir
    loaded = load_precomputed_features(sources, split_table=split_table)
    assert loaded.X.shape == (split_table.height, 6144)


def test_rejects_mismatched_backbone_width(artifact_data):
    root, split_table = artifact_data
    sources = sources_for(root, "features_dim")
    table = pl.read_parquet(sources["uni"])
    shortened = [row[:-1] for row in table.get_column("features_dim").to_list()]
    sources["uni"] = table.with_columns(pl.Series("features_dim", shortened))
    with pytest.raises(ValueError, match="expected feature width"):
        load_precomputed_features(sources, split_table=split_table)


@pytest.mark.parametrize("bad_value", (float("nan"), float("inf")))
def test_rejects_non_finite_embedding_values(artifact_data, bad_value):
    root, split_table = artifact_data
    sources = sources_for(root, "features_dim")
    table = pl.read_parquet(sources["uni"])
    vectors = table.get_column("features_dim").to_list()
    vectors[0][0] = bad_value
    sources["uni"] = table.with_columns(pl.Series("features_dim", vectors))
    with pytest.raises(ValueError, match="NaN or inf"):
        load_precomputed_features(sources, split_table=split_table)


def test_rejects_duplicate_slide_keys(artifact_data):
    root, split_table = artifact_data
    sources = sources_for(root, "features_dim")
    table = pl.read_parquet(sources["uni"])
    sources["uni"] = pl.concat([table, table.head(1)])
    with pytest.raises(ValueError, match="duplicate slide_key"):
        load_precomputed_features(sources, split_table=split_table)


def test_does_not_canonicalize_prefix_only_patient_barcodes(artifact_data):
    root, split_table = artifact_data
    sources = sources_for(root, "features_dim")
    table = pl.read_parquet(sources["uni"]).with_columns(
        pl.when(pl.col("slide_key") == "TCGA-UCEC__TCGA-UCEC-SYN000__SLIDE0")
        .then(pl.lit("TCGA-UCEC-SYN"))
        .otherwise(pl.col("patient_id"))
        .alias("patient_id")
    )
    sources["uni"] = table
    with pytest.raises(ValueError, match="does not exactly match"):
        load_precomputed_features(sources, split_table=split_table)


def test_rejects_slides_with_conflicting_split_assignments(artifact_data):
    root, split_table = artifact_data
    sources = sources_for(root, "features_dim")
    table = pl.read_parquet(sources["uni"]).with_columns(
        pl.when(pl.col("slide_key") == "TCGA-UCEC__TCGA-UCEC-SYN000__SLIDE1")
        .then(pl.lit("test"))
        .otherwise(pl.col("split"))
        .alias("split")
    )
    sources["uni"] = table
    with pytest.raises(ValueError, match="does not match split assignment"):
        load_precomputed_features(sources, split_table=split_table)


def test_iterated_development_features_exclude_external_patients(artifact_data):
    root, split_table = artifact_data
    features = load_precomputed_features(sources_for(root, "features_dim"), split_table=split_table)
    folds = list(load_development_feature_folds(split_table, features, "D"))
    assert len(folds) == 5
    assert all("CPTAC-UCEC-SYN" not in fold.patient_ids for fold in folds)


def test_resolves_split_file_from_data_root(artifact_data):
    root, _ = artifact_data
    features = load_precomputed_features(
        sources_for(root, "features_dim"),
        source_root=root,
    )
    assert features.X.shape == (25, 6144)
