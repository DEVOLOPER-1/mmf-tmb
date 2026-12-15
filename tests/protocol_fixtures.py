"""Deterministic, offline Protocol v1 data fixture builder."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import polars as pl

from mmf_tmb.protocol import TMB_HIGH_CUTOFF, TRACK_FILES, TRACK_SEED

COHORTS = ("TCGA-UCEC", "CPTAC-UCEC", "TCGA-CESC", "TCGA-OV", "TCGA-UCS")
SUBTYPES = ("POLE", "MSI", "CN_HIGH", "CN_LOW", "NONE")
ESTIMATORS = ("PanCanAtlas", "GDC recount", "CPTAC recount")


def build_protocol_fixture(tmp_path: Path) -> Path:
    """Create a small synthetic ``uterus_tmb_data`` tree and return its root."""
    rng = random.Random(TRACK_SEED)
    root = tmp_path / "uterus_tmb_data"
    split_dir = root / "processed" / "splits"
    tile_root = root / "processed" / "wsi_tiles" / "tile256_mpp0.50_jpg95_tum50"
    split_dir.mkdir(parents=True)
    (tile_root / "slides").mkdir(parents=True)

    patients: dict[str, dict] = {}
    for cohort in COHORTS:
        for index in range(6):
            ordinal = len(patients)
            patient_id = f"{cohort}-SYN{index:03d}"
            tmb = None if index == 5 else float(rng.randrange(1, 21))
            patients[patient_id] = {
                "patient_id": patient_id,
                "cohort": cohort,
                "tmb": tmb,
                "tmb_high": bool(tmb is not None and tmb >= TMB_HIGH_CUTOFF),
                "tmb_estimator": ESTIMATORS[ordinal % len(ESTIMATORS)],
                "subtype": SUBTYPES[ordinal % len(SUBTYPES)],
                "n_slides": 2 if index == 0 else 1,
                "track": "",
                "split": "",
                "fold": -1,
                "role": "",
            }

    # A patient-level index records multiple slide keys for patients with multiple slides.
    index_rows = []
    for patient in patients.values():
        slide_ids = [f"SLIDE{i}" for i in range(patient["n_slides"])]
        slide_keys = [
            f"{patient['cohort']}__{patient['patient_id']}__{slide_id}"
            for slide_id in slide_ids
        ]
        index_rows.append({
            **patient,
            "slide_keys": ";".join(slide_keys),
        })
    pl.DataFrame(index_rows).write_parquet(root / "processed" / "dataset_index.parquet")

    def row(patient_id: str, track: str, split: str, fold: int, role: str,
            held_out: str | None = None) -> dict:
        result = {**patients[patient_id], "track": track, "split": split, "fold": fold, "role": role}
        if held_out is not None:
            result["held_out"] = held_out
        return result

    rows_by_track: dict[str, list[dict]] = {key: [] for key in TRACK_FILES}
    for patient_id, patient in patients.items():
        cohort = patient["cohort"]
        if cohort == "TCGA-UCEC":
            rows_by_track["A"].append(row(patient_id, "A_dev", ("train", "val", "test")[int(patient_id[-3:]) % 3],
                                          int(patient_id[-3:]) % 5, "development"))
        elif cohort == "CPTAC-UCEC":
            rows_by_track["A"].append(row(patient_id, "A_dev", "external_test", -1, "external_test"))

        if cohort in {"TCGA-OV", "TCGA-UCS"}:
            split, role = "train_only", "train_only"
        else:
            split = ("train", "val", "test")[int(patient_id[-3:]) % 3]
            role = {"train": "training", "val": "validation", "test": "internal_test"}[split]
        rows_by_track["B"].append(row(patient_id, "B_pooled", split, -1, role))

        if cohort in {"TCGA-UCEC", "CPTAC-UCEC", "TCGA-CESC"}:
            for held_out in ("TCGA-UCEC", "CPTAC-UCEC", "TCGA-CESC"):
                split = "test" if cohort == held_out else "train"
                role = "internal_test" if split == "test" else "development"
                rows_by_track["C"].append(
                    row(patient_id, "C_loco", split, -1, role, held_out=held_out)
                )

        if cohort == "CPTAC-UCEC":
            rows_by_track["D"].append(row(patient_id, "D_dev_all_but_cptac", "external_test", -1,
                                          "external_test"))
        elif patient_id == "TCGA-UCEC-SYN003":
            rows_by_track["D"].append(row(patient_id, "D_dev_all_but_cptac", "validation", -1,
                                          "validation"))
        else:
            rows_by_track["D"].append(row(patient_id, "D_dev_all_but_cptac", "development",
                                          int(patient_id[-3:]) % 5, "development"))

    for key, rows in rows_by_track.items():
        pl.DataFrame(rows, infer_schema_length=None).write_csv(split_dir / TRACK_FILES[key])

    config = {"tile_size": 256, "mpp": 0.50, "quality": 95, "tissue_threshold": 0.50}
    serialized = json.dumps(config, sort_keys=True, separators=(",", ":"))
    (tile_root / "tiling_config.json").write_text(json.dumps({
        "config": config,
        "sha1": hashlib.sha1(serialized.encode("utf-8")).hexdigest(),
    }, indent=2) + "\n")
    pl.DataFrame({
        "slide_key": [row["slide_keys"].split(";")[0] for row in index_rows],
        "cohort": [row["cohort"] for row in index_rows],
        "patient_id": [row["patient_id"] for row in index_rows],
    }).write_parquet(tile_root / "slide_registry.parquet")
    return root
