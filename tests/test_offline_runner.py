from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace

import polars as pl
import pytest
from protocol_fixtures import build_protocol_fixture

from mmf_tmb.proposed import offline_runner
from mmf_tmb.proposed.offline_runner import RunnerConfig, derive_unit_seed, runtime_config


def test_runtime_config_precedence_and_stable_seed():
    settings = runtime_config(
        ["--track", "A", "--budget", "17", "--no-resume"],
        environ={
            "UTERUS_TRACK": "D",
            "UTERUS_BUDGET": "19",
            "UTERUS_RESUME": "1",
        },
    )
    assert settings.track == "A"
    assert settings.budget == 17
    assert settings.resume is False
    assert settings.source_root == "uterus_tmb_data"
    seed_a = derive_unit_seed(9, "D", "M0", None, None, 2, 1)
    seed_b = derive_unit_seed(9, "D", "M0", None, None, 2, 1)
    assert seed_a == seed_b
    assert seed_a != derive_unit_seed(9, "D", "M0", None, None, 2, 2)


def test_offline_pipeline_resume_outputs_and_elf_only(tmp_path, monkeypatch):
    root = build_protocol_fixture(tmp_path, include_precomputed=True)
    out_dir = tmp_path / "multimodal-run"
    monkeypatch.setenv("UTERUS_HEADLESS", "1")
    settings = RunnerConfig(
        track="D",
        source_root=str(root),
        elf_path=str(root / "processed" / "elf_embeddings"),
        hovernet_features_path=str(root / "processed" / "hovernet" / "hovernet.parquet"),
        elf_repr="features",
        modality_mode="multimodal",
        ablation_mode="custom",
        pairs="agsk:pso,imowoa:pso",
        seed=20261206,
        budget=6,
        n_bootstrap=50,
        out_dir=str(out_dir),
    )
    observed_payloads = []
    original_worker = offline_runner._execute_fold_task

    def checked_worker(payload):
        task_config, task_data = payload[:2]
        assert not any(task_data.cohort == "CPTAC-UCEC")
        assert not any(task_data.role == "external_test")
        observed_payloads.append(task_config.name)
        return original_worker(payload)

    monkeypatch.setattr(offline_runner, "_execute_fold_task", checked_worker)
    result = offline_runner.run_pipeline(settings)
    assert result["config_count"] == 3
    assert result["outer_fold_units"] == 15
    assert result["refit_units"] == 3
    assert result["external_patient_ids_in_fold_workers"] == 0
    assert len(observed_payloads) == 15

    expected_outputs = {
        "ablation_results_summary.csv",
        "oof_predictions_all_trials.parquet",
        "sensitivity_results.csv",
        "shap_modality_attribution.csv",
        "group_selection_stability.csv",
        "run_manifest.json",
    }
    assert {path.name for path in out_dir.iterdir() if path.is_file()} == expected_outputs
    summary = pl.read_csv(out_dir / "ablation_results_summary.csv")
    assert summary.height == 3
    predictions = pl.read_parquet(out_dir / "oof_predictions_all_trials.parquet")
    assert predictions.columns == [
        "patient_id", "cohort", "tmb_estimator", "subtype", "fold", "role",
        "config_id", "binary_key", "continuous_key", "y_true_tmb", "y_true_log",
        "y_pred_log", "y_pred_tmb",
    ]
    assert predictions.filter(pl.col("role") == "external_test").height > 0
    assert set(predictions.filter(pl.col("role") == "external_test")["cohort"].to_list()) == {
        "CPTAC-UCEC"
    }
    assert not any("TCGA-OV" in name or "TCGA-UCS" in name for name in summary.columns)

    shap = pl.read_csv(out_dir / "shap_modality_attribution.csv")
    assert set(shap["block"].unique().to_list()) == {
        "uni", "conch_v1_5", "gigapath", "virchow2", "h0", "hovernet"
    }
    for _, part in shap.group_by(["config_id", "fold"]):
        assert part["normalized_share"].sum() == pytest.approx(1.0, abs=1e-6)
    stability = pl.read_csv(out_dir / "group_selection_stability.csv")
    assert {"group_name", "selection_frequency", "mean_pairwise_jaccard"} <= set(stability.columns)
    manifest = json.loads((out_dir / "run_manifest.json").read_text())
    assert manifest["precomputed_inputs_only"] is True
    assert manifest["elf_tile_encoders"] == ["uni", "conch_v1_5", "gigapath", "virchow2", "h0"]

    fold_checkpoints = sorted((out_dir / "checkpoints" / "D").glob("*/fold_*.json"))
    assert len(fold_checkpoints) == 15
    fold_fit_count = sum(
        json.loads(path.read_text())["result"]["inner_fits"]
        for path in fold_checkpoints
    )
    assert fold_fit_count == 180
    untouched = {
        path: (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in fold_checkpoints
        if path.name != "fold_0.json" or path.parent.name != "M0"
    }
    missing_checkpoint = out_dir / "checkpoints" / "D" / "M0" / "fold_0.json"
    missing_checkpoint.unlink()
    observed_payloads.clear()
    resumed = offline_runner.run_pipeline(replace(settings, resume=True))
    assert resumed["outer_fold_units"] == 15
    assert observed_payloads == ["M0"]
    for path, state in untouched.items():
        assert (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()) == state
    assert not list(out_dir.rglob("*.tmp.*"))
    with pytest.raises(ValueError, match="configuration mismatch"):
        offline_runner.run_pipeline(replace(settings, budget=7, resume=True))
    with pytest.raises(ValueError, match="configuration mismatch"):
        offline_runner.run_pipeline(replace(settings, seed=settings.seed + 1, resume=True))

    elf_only_dir = tmp_path / "elf-only-run"
    subprocess.run(
        [
            sys.executable,
            "notebooks/proposed_protocol_v1.py",
            "--track", "D",
            "--source-root", str(root),
            "--elf-path", str(root / "processed" / "elf_embeddings"),
            "--elf-repr", "features",
            "--modality-mode", "multimodal",
            "--ablation-mode", "custom",
            "--pairs", "agsk:pso",
            "--budget", "1",
            "--n-bootstrap", "10",
            "--out-dir", str(elf_only_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "UTERUS_HEADLESS": "1"},
    )
    subprocess.run(
        [
            sys.executable, "-m", "marimo", "export", "html",
            "notebooks/proposed_protocol_v1.py",
            "-o", str(tmp_path / "protocol-v1.html"),
            "--force", "--",
            "--track", "D",
            "--source-root", str(root),
            "--elf-path", str(root / "processed" / "elf_embeddings"),
            "--elf-repr", "features",
            "--modality-mode", "elf_only",
            "--ablation-mode", "custom",
            "--pairs", "agsk:pso",
            "--budget", "1",
            "--n-bootstrap", "10",
            "--out-dir", str(elf_only_dir),
            "--resume",
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "UTERUS_HEADLESS": "1"},
    )
    assert (tmp_path / "protocol-v1.html").is_file()
    elf_shap = pl.read_csv(elf_only_dir / "shap_modality_attribution.csv")
    assert set(elf_shap["block"].unique().to_list()) == {
        "uni", "conch_v1_5", "gigapath", "virchow2", "h0"
    }
    for _, part in elf_shap.group_by(["config_id", "fold"]):
        assert part["normalized_share"].sum() == pytest.approx(1.0, abs=1e-6)
    assert json.loads((elf_only_dir / "run_manifest.json").read_text())["modality_mode"] == "elf_only"

    check = subprocess.run(
        [sys.executable, "-m", "marimo", "check", "notebooks/proposed_protocol_v1.py"],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "UTERUS_HEADLESS": "1"},
    )
    assert "cycle" not in check.stdout.lower()
    assert "duplicate" not in check.stdout.lower()
