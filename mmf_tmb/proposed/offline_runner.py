"""Offline Protocol v1 runner used by the pure marimo entrypoint."""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_variable, "1")
os.environ.setdefault("POLARS_MAX_THREADS", "2")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from mmf_tmb.proposed.data import Dataset, from_log, to_log  # noqa: E402
from mmf_tmb.proposed.experiment_matrix import ExperimentConfig, experiment_matrix  # noqa: E402
from mmf_tmb.proposed.grouping import GroupPartitioner, PostMaskBlockNormalizer  # noqa: E402
from mmf_tmb.proposed.head import HeadConfig, fit_predict  # noqa: E402
from mmf_tmb.proposed.inner_cv import InnerCVObjective, InnerSearchResult  # noqa: E402
from mmf_tmb.proposed.precomputed import ELF_BACKBONE_ORDER, load_precomputed_features  # noqa: E402
from mmf_tmb.proposed.protocol_evaluation import (  # noqa: E402
    _metric_values,
    evaluate_internal_external,
    evaluate_predictions,
    permutation_block_attribution,
    protocol_sensitivity_slices,
)
from mmf_tmb.protocol import (  # noqa: E402
    BINARY_OPTIMIZER_KEYS,
    CONTINUOUS_OPTIMIZER_KEYS,
    iter_development_folds,
    resolve_data_paths,
    validate_split_contract,
)

PROTOCOL_VERSION = "v1_2026-12-06"
CHECKPOINT_SCHEMA_VERSION = 1
OUTPUT_FILES = (
    "ablation_results_summary.csv",
    "oof_predictions_all_trials.parquet",
    "sensitivity_results.csv",
    "shap_modality_attribution.csv",
    "group_selection_stability.csv",
    "run_manifest.json",
)


@dataclass(frozen=True)
class RunnerConfig:
    track: str = "D"
    source_root: str = "uterus_tmb_data"
    split_file: str | None = None
    index_file: str | None = None
    elf_path: str | None = None
    hovernet_features_path: str | None = None
    elf_repr: str = "features_dim"
    modality_mode: str = "multimodal"
    ablation_mode: str = "star"
    pairs: str | None = None
    seed: int = 20261206
    budget: int = 300
    fidelity: str = "mlp"
    n_bootstrap: int = 1000
    workers: int = 1
    out_dir: str | None = None
    resume: bool = False


def _arguments_as_mapping(args: Any) -> dict[str, Any]:
    if args is None:
        return {}
    if isinstance(args, Mapping) or callable(getattr(args, "items", None)):
        normalized = {
            str(key).replace("-", "_").lstrip("_"): value
            for key, value in args.items()
        }
        if "no_resume" in normalized:
            normalized["resume"] = not bool(normalized.pop("no_resume"))
        if normalized.get("resume") == "":
            normalized["resume"] = True
        return normalized
    if hasattr(args, "__dict__"):
        return {str(key).replace("-", "_"): value for key, value in vars(args).items()}
    if isinstance(args, Sequence) and not isinstance(args, (str, bytes)):
        import argparse

        parser = argparse.ArgumentParser(add_help=False)
        for name in (
            "track", "source_root", "split_file", "index_file", "elf_path",
            "hovernet_features_path", "elf_repr", "modality_mode", "ablation_mode",
            "pairs", "seed", "budget", "fidelity", "n_bootstrap", "workers", "out_dir",
        ):
            parser.add_argument(f"--{name.replace('_', '-')}")
        parser.add_argument("--resume", action="store_true", default=None)
        parser.add_argument("--no-resume", dest="resume", action="store_false", default=None)
        parsed, _ = parser.parse_known_args(list(args))
        return {key: value for key, value in vars(parsed).items() if value is not None}
    raise TypeError("marimo CLI arguments must be a mapping, namespace, or argument sequence")


def runtime_config(
    cli_args: Any = None,
    environ: Mapping[str, str] | None = None,
) -> RunnerConfig:
    """Resolve CLI > environment > defaults and validate all protocol settings."""
    cli = _arguments_as_mapping(cli_args)
    env = os.environ if environ is None else environ
    environment_names = {
        "track": "UTERUS_TRACK",
        "source_root": "UTERUS_SOURCE_ROOT",
        "split_file": "UTERUS_SPLIT_FILE",
        "index_file": "UTERUS_INDEX_FILE",
        "elf_path": "UTERUS_ELF_FEATURES_PATH",
        "hovernet_features_path": "UTERUS_HOVERNET_FEATURES_PATH",
        "elf_repr": "UTERUS_ELF_REPR",
        "modality_mode": "UTERUS_MODALITY_MODE",
        "ablation_mode": "UTERUS_ABLATION_MODE",
        "pairs": "UTERUS_OPTIMIZER_PAIRS",
        "seed": "UTERUS_SEED",
        "budget": "UTERUS_BUDGET",
        "fidelity": "UTERUS_FIDELITY",
        "n_bootstrap": "UTERUS_N_BOOTSTRAP",
        "workers": "UTERUS_WORKERS",
        "out_dir": "UTERUS_OUTPUT_DEST",
        "resume": "UTERUS_RESUME",
    }
    defaults = RunnerConfig()
    values: dict[str, Any] = {}
    for field in defaults.__dataclass_fields__:
        if field in cli and cli[field] is not None:
            values[field] = cli[field]
        elif environment_names[field] in env:
            values[field] = env[environment_names[field]]
    for name in ("seed", "budget", "n_bootstrap", "workers"):
        if name in values:
            try:
                values[name] = int(values[name])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be an integer") from exc
    if "resume" in values:
        value = values["resume"]
        values["resume"] = (
            value if isinstance(value, bool) else str(value).strip().lower() in {"1", "true", "yes"}
        )
    config = RunnerConfig(**values)
    if config.track not in {"A", "B", "C", "D"}:
        raise ValueError("track must be one of A, B, C, or D")
    if config.elf_repr not in {"features_dim", "features"}:
        raise ValueError("elf_repr must be 'features_dim' or 'features'")
    if config.modality_mode not in {"multimodal", "elf_only"}:
        raise ValueError("modality_mode must be 'multimodal' or 'elf_only'")
    if config.ablation_mode not in {"star", "cartesian", "custom"}:
        raise ValueError("ablation_mode must be 'star', 'cartesian', or 'custom'")
    if config.fidelity not in {"mlp", "two_stage"}:
        raise ValueError("fidelity must be 'mlp' or 'two_stage'")
    if config.seed < 0 or config.budget < 1 or config.n_bootstrap < 1 or config.workers < 1:
        raise ValueError("seed must be nonnegative and budget/bootstrap/workers must be positive")
    if config.ablation_mode == "custom" and not config.pairs:
        raise ValueError("--pairs is required when ablation mode is custom")
    return config


def _parse_pairs(value: str | None) -> list[tuple[str, str]] | None:
    if value is None:
        return None
    parsed: list[tuple[str, str]] = []
    for item in value.split(","):
        parts = item.strip().lower().split(":")
        if len(parts) != 2 or not all(parts):
            raise ValueError(f"invalid optimizer pair {item!r}; expected binary:continuous")
        if parts[0] not in BINARY_OPTIMIZER_KEYS:
            raise ValueError(f"unknown binary optimizer {parts[0]!r}")
        if parts[1] not in CONTINUOUS_OPTIMIZER_KEYS:
            raise ValueError(f"unknown continuous optimizer {parts[1]!r}")
        parsed.append((parts[0], parts[1]))
    return parsed


def _stable_string_seed(value: str) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode("utf-8"), digest_size=4).digest(), "big")


def derive_unit_seed(
    seed: int,
    track: str,
    config_id: str,
    binary_key: str | None,
    continuous_key: str | None,
    outer_fold: int,
    inner_split: int,
) -> int:
    """Derive a stable unit seed without Python's process-randomized hash()."""
    parts = (
        int(seed) & 0xFFFFFFFF,
        _stable_string_seed(str(track)),
        _stable_string_seed(str(config_id)),
        _stable_string_seed(binary_key or "none"),
        _stable_string_seed(continuous_key or "none"),
        int(outer_fold),
        int(inner_split),
    )
    if any(value < 0 for value in (int(seed), int(outer_fold), int(inner_split))):
        raise ValueError("seed, outer_fold, and inner_split must be nonnegative")
    return int(np.random.SeedSequence(parts).generate_state(1, dtype=np.uint32)[0])


def _pin_worker_threads() -> None:
    for variable in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    os.environ["POLARS_MAX_THREADS"] = "2"
    try:
        import torch

        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.set_num_threads(1)
    except ImportError:
        pass


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{uuid.uuid4().hex}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_frame(path: Path, frame: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{uuid.uuid4().hex}")
    try:
        if path.suffix == ".parquet":
            frame.write_parquet(temporary)
            with temporary.open("rb+") as stream:
                stream.flush()
                os.fsync(stream.fileno())
        else:
            with temporary.open("w", encoding="utf-8", newline="") as stream:
                frame.write_csv(stream)
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _fingerprint(config: RunnerConfig, config_id: str) -> dict[str, Any]:
    return {
        "seed": config.seed,
        "track": config.track,
        "elf_repr": config.elf_repr,
        "modality_mode": config.modality_mode,
        "budget": config.budget,
        "fidelity": config.fidelity,
        "config_id": config_id,
    }


def _checkpoint_path(out_dir: Path, track: str, config_id: str, fold: int | None) -> Path:
    leaf = f"fold_{fold}.json" if fold is not None else "refit.json"
    return out_dir / "checkpoints" / track / config_id / leaf


def _load_checkpoint(path: Path, expected_fingerprint: Mapping[str, Any]) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION
        or not isinstance(payload.get("fingerprint"), dict)
        or not isinstance(payload.get("result"), dict)
    ):
        raise ValueError(f"checkpoint schema mismatch: {path}")
    if payload["fingerprint"] != dict(expected_fingerprint):
        raise ValueError(f"checkpoint configuration mismatch: {path}")
    return payload["result"]


def _dataset_subset(data: Dataset, indices: np.ndarray) -> Dataset:
    return Dataset(
        patient_ids=data.patient_ids[indices].copy(),
        X=data.X[indices].copy(),
        tmb=data.tmb[indices].copy(),
        role=data.role[indices].copy(),
        fold=data.fold[indices].copy(),
        blocks=data.blocks.copy(),
        block_names=data.block_names.copy(),
        cohort=data.cohort[indices].copy(),
        feature_names=data.feature_names.copy(),
        subtype=data.subtype[indices].copy(),
        tmb_estimator=data.tmb_estimator[indices].copy(),
    )


def _dataset_from_inputs(table: pl.DataFrame, features: Any) -> Dataset:
    feature_index = {patient_id: i for i, patient_id in enumerate(features.patient_ids)}
    ids = table.get_column("patient_id").cast(pl.Utf8).to_list()
    missing = [patient_id for patient_id in ids if patient_id not in feature_index]
    if missing:
        raise ValueError(f"{len(missing)} labelled split patients lack precomputed features: {missing[:5]}")
    matrix = features.X[[feature_index[patient_id] for patient_id in ids]]
    blocks = [slice(start, stop) for _, start, stop in features.block_slices]
    names = [name for name, _, _ in features.block_slices]
    return Dataset(
        patient_ids=np.asarray(ids, dtype=str),
        X=np.asarray(matrix, dtype=np.float32),
        tmb=table.get_column("tmb").to_numpy().astype(np.float64),
        role=table.get_column("role").cast(pl.Utf8).to_numpy().astype(str),
        fold=table.get_column("fold").to_numpy().astype(int),
        blocks=blocks,
        block_names=names,
        cohort=table.get_column("cohort").cast(pl.Utf8).to_numpy().astype(str),
        feature_names=list(features.feature_names),
        subtype=table.get_column("subtype").cast(pl.Utf8).to_numpy().astype(str),
        tmb_estimator=table.get_column("tmb_estimator").cast(pl.Utf8).to_numpy().astype(str),
    )


def _elf_source_map(elf_path: str | Path, elf_repr: str) -> dict[str, Path]:
    root = Path(elf_path)
    candidates = [root]
    if root.name != elf_repr:
        candidates.extend(
            [root / elf_repr, root / "processed" / "elf_embeddings" / elf_repr]
        )
    for candidate in candidates:
        if candidate.is_dir() and all((candidate / f"{name}.parquet").is_file() for name in ELF_BACKBONE_ORDER):
            return {name: candidate / f"{name}.parquet" for name in ELF_BACKBONE_ORDER}
        consolidated = sorted(candidate.glob("*.parquet")) if candidate.is_dir() else []
        if len(consolidated) == 1:
            return dict.fromkeys(ELF_BACKBONE_ORDER, consolidated[0])
    if root.is_file():
        return dict.fromkeys(ELF_BACKBONE_ORDER, root)
    raise FileNotFoundError(
        f"could not resolve all five {elf_repr} ELF tables below {root}; expected "
        f"{ELF_BACKBONE_ORDER} parquet files"
    )


def _unit_result(
    config: ExperimentConfig,
    data: Dataset,
    split_table: pl.DataFrame,
    settings: RunnerConfig,
    *,
    outer_fold: int | None,
) -> dict[str, Any]:
    train_indices = (
        np.arange(len(data.patient_ids), dtype=int)
        if outer_fold is None
        else np.flatnonzero(data.fold != outer_fold)
    )
    seed = derive_unit_seed(
        settings.seed, settings.track, config.name, config.binary_key, config.continuous_key,
        5 if outer_fold is None else outer_fold, 3,
    )
    internal_mode = "elf_only" if settings.modality_mode == "elf_only" else "fusion"
    inner_seeds = [
        derive_unit_seed(
            settings.seed, settings.track, config.name, config.binary_key,
            config.continuous_key, 5 if outer_fold is None else outer_fold, inner_split,
        )
        for inner_split in range(3)
    ]
    objective = InnerCVObjective(
        data,
        train_indices,
        budget=settings.budget,
        seed=seed,
        modality_mode=internal_mode,
        fidelity_mode=settings.fidelity,
        elf_repr=settings.elf_repr,
        inner_seeds=inner_seeds,
    )
    if config.anchor:
        mask = objective.anchor_mask()
        vector = objective.anchor_vector()
        result = InnerSearchResult(
            mask=mask, continuous=vector, objective=0.0,
            evaluations=0, inner_fits=0,
            pareto_front=np.empty((0, 2)), modality_mode=internal_mode,
        )
    else:
        result = objective.optimize(config.binary_key or "", config.continuous_key or "")

    output: dict[str, Any] = {
        "mask": result.mask.astype(bool).tolist(),
        "continuous": result.continuous.astype(float).tolist(),
        "objective": list(result.objective) if isinstance(result.objective, tuple) else result.objective,
        "evaluations": result.evaluations,
        "inner_fits": result.inner_fits,
        "pareto_front": result.pareto_front.astype(float).tolist(),
        "seed": seed,
    }
    weight_decay, dropout, learning_rate, hidden, free_log_alphas = objective._decode(
        result.continuous
    )
    output["head_parameters"] = {
        "weight_decay": weight_decay,
        "dropout": dropout,
        "learning_rate": learning_rate,
        "hidden": hidden,
        "free_log_alphas": np.pad(
            free_log_alphas.astype(float), (0, max(0, 5 - len(free_log_alphas)))
        )[:5].tolist(),
    }
    if outer_fold is not None:
        validation_indices = np.flatnonzero(data.fold == outer_fold)
        predicted_log, model, normalizer, view = _fit_from_selection(
            data, train_indices, validation_indices, output, settings,
        )
        feature_indices, layout = view
        output["predictions"] = [
            _prediction_row(data, index, prediction, config, "development_oof", outer_fold)
            for index, prediction in zip(validation_indices, predicted_log, strict=True)
        ]
        output["selected_groups"] = [
            group_name
            for active, group_name in zip(result.mask, layout.group_names, strict=True)
            if active
        ]
        transformed = normalizer.transform(data.X[validation_indices][:, feature_indices])
        block_ranges = list(layout.block_slices.values())
        block_names = list(layout.block_slices)
        import torch

        def _predict_features(values: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                tensor = torch.from_numpy(np.asarray(values, dtype=np.float32))
                return model(tensor).squeeze(-1).cpu().numpy()

        attribution = permutation_block_attribution(
            _predict_features,
            transformed,
            to_log(data.tmb[validation_indices], transform="log10_eps"),
            block_ranges,
            block_names,
            fold=f"fold_{outer_fold}",
            seed=seed,
            n_repeats=3,
        )
        output["attribution"] = dict(
            zip(attribution["block"].to_list(), attribution["normalized_share"].to_list(), strict=True)
        )
    return output


def _fit_from_selection(
    data: Dataset,
    train_indices: np.ndarray,
    target_indices: np.ndarray,
    result: Mapping[str, Any],
    settings: RunnerConfig,
    *,
    target_data: Dataset | None = None,
) -> tuple[list[float], Any, Any, Any]:
    mask = np.asarray(result["mask"], dtype=bool)
    mode = "elf_only" if settings.modality_mode == "elf_only" else "fusion"
    feature_indices = np.arange(data.X.shape[1])
    if mode == "elf_only" and "hovernet" in data.block_names:
        hv = data.blocks[data.block_names.index("hovernet")]
        feature_indices = np.concatenate((np.arange(hv.start), np.arange(hv.stop, data.X.shape[1])))
    target_source = data if target_data is None else target_data
    x_train = data.X[train_indices][:, feature_indices]
    x_target = target_source.X[target_indices][:, feature_indices]
    partitioner = GroupPartitioner(settings.elf_repr, mode)
    layout = partitioner.fit(x_train)
    params = result["head_parameters"]
    weight_decay = float(params["weight_decay"])
    dropout = float(params["dropout"])
    learning_rate = float(params["learning_rate"])
    hidden = int(params["hidden"])
    free_log_alphas = np.asarray(params["free_log_alphas"], dtype=float)
    normalizer = PostMaskBlockNormalizer(layout).fit(
        x_train, mask.astype(float), free_log_alphas
    )
    z_train = normalizer.transform(x_train)
    z_target = normalizer.transform(x_target)
    head_config = HeadConfig(
        hidden=hidden,
        dropout=dropout,
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    predicted_log, model = fit_predict(
        z_train,
        to_log(data.tmb[train_indices], transform="log10_eps"),
        [z_target],
        head_config,
        max_epochs=100,
        patience=20,
        eval_every=5,
        seed=int(result["seed"]),
        return_model=True,
    )
    return (
        predicted_log[0].astype(float).tolist(),
        model,
        normalizer,
        (feature_indices, layout),
    )


def _execute_fold_task(payload: tuple[Any, ...]) -> tuple[str, int, dict[str, Any]]:
    config, data, split_table, settings, fingerprint, fold, checkpoint = payload
    _pin_worker_threads()
    if any(data.cohort == "CPTAC-UCEC") or any(data.role == "external_test"):
        raise AssertionError("external_test patients entered an outer-fold worker payload")
    result = _unit_result(config, data, split_table, settings, outer_fold=fold)
    envelope = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "fingerprint": fingerprint,
        "result": result,
    }
    _atomic_json(Path(checkpoint), envelope)
    return config.name, fold, result


def _flatten_report(prefix: str, report: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    metrics = report.get("metrics", {})
    ci = report.get("ci95", {})
    for name, value in metrics.items():
        row[f"{prefix}_{name}"] = value
    for name, value in ci.items():
        row[f"{prefix}_{name}_ci95_low"] = value[0]
        row[f"{prefix}_{name}_ci95_high"] = value[1]
    return row


def _manifest(
    settings: RunnerConfig,
    split_table: pl.DataFrame,
    excluded_unlabelled: int,
    index_path: Path,
) -> dict[str, Any]:
    counts = {
        str(key): int(value)
        for key, value in split_table.group_by("tmb_estimator").len().iter_rows()
    }
    return {
        "seed": settings.seed,
        "protocol_version": PROTOCOL_VERSION,
        "track": settings.track,
        "elf_repr": settings.elf_repr,
        "modality_mode": settings.modality_mode,
        "ablation_mode": settings.ablation_mode,
        "budget": settings.budget,
        "fidelity": settings.fidelity,
        "n_bootstrap": settings.n_bootstrap,
        "precomputed_inputs_only": True,
        "excluded_unlabelled_patient_count": excluded_unlabelled,
        "dataset_index_path": str(index_path),
        "tmb_estimator_counts": counts,
        "gdc_recount_subset_note": "38-patient GDC recount subset; TMB territory assumption is 30 Mb.",
        "gdc_recount_territory_assumption_mb": 30,
        "elf_tile_encoders": list(ELF_BACKBONE_ORDER),
        "elf_slide_encoder": {
            "name": "ELFSlideEncoder",
            "checkpoint": "elf_slide_encoder.pth",
            "embedding_dim": 768,
            "attention_pooling": "8-head gated BatchedABMIL",
            "checkpoint_metadata_source": "upstream ELF checkpoint; precomputed embeddings only",
        },
        "upstream_self_supervised_pretraining_overlap_disclosure": (
            "The five upstream foundation encoders use self-supervised pretraining. "
            "Patient-level overlap between upstream pretraining corpora and this retrospective "
            "evaluation cohort cannot be independently ruled out from the supplied artifacts."
        ),
    }


def _metric_rows(predictions: pl.DataFrame, n_bootstrap: int, seed: int) -> list[dict[str, Any]]:
    predictions = predictions.rename({"y_true_tmb": "y_true", "y_pred_tmb": "y_score"})
    slices = protocol_sensitivity_slices(
        predictions, n_bootstrap=n_bootstrap, seed=seed
    )
    rows: list[dict[str, Any]] = []
    unmasked = slices["unmasked_TCGA-UCEC_vs_CPTAC-UCEC"]
    for cohort in ("TCGA-UCEC", "CPTAC-UCEC"):
        rows.append({
            "slice": "unmasked_TCGA-UCEC_vs_CPTAC-UCEC",
            "cohort": cohort,
            **_flatten_report("metric", unmasked[cohort]),
        })
    rows.append({
        "slice": "unmasked_TCGA-UCEC_vs_CPTAC-UCEC",
        "cohort": "external_minus_internal_gap",
        **{
            f"metric_{name}": value
            for name, value in unmasked["generalization_gap_external_minus_internal"].items()
        },
    })
    rows.append({
        "slice": "annotated_only_TCGA-UCEC_TCGA-CESC_TCGA-OV",
        "cohort": None,
        **_flatten_report(
            "metric", slices["annotated_only_TCGA-UCEC_TCGA-CESC_TCGA-OV"]
        ),
    })
    for estimator, report in slices["by_tmb_estimator"].items():
        rows.append({
            "slice": f"tmb_estimator:{estimator}",
            "cohort": None,
            "subset_note": report.get("metadata", {}).get("subset_note"),
            "territory_assumption_mb": report.get("metadata", {}).get(
                "territory_assumption_mb"
            ),
            **_flatten_report("metric", report),
        })
    return rows


def _write_outputs(
    out_dir: Path,
    settings: RunnerConfig,
    configs: list[ExperimentConfig],
    dev_predictions: dict[str, list[dict[str, Any]]],
    test_predictions: dict[str, list[dict[str, Any]]],
    fold_results: dict[str, list[dict[str, Any]]],
    full_data: Dataset,
    split_table: pl.DataFrame,
    excluded_unlabelled: int,
    index_path: Path,
) -> None:
    all_records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []
    shap_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    for config in configs:
        config_id = config.name
        oof = dev_predictions.get(config_id, [])
        tests = test_predictions.get(config_id, [])
        test_frame = pl.DataFrame(tests) if tests else pl.DataFrame(
            schema={
                "patient_id": pl.Utf8, "cohort": pl.Utf8, "tmb_estimator": pl.Utf8,
                "y_true_tmb": pl.Float64, "y_pred_tmb": pl.Float64,
                "y_true_log": pl.Float64, "y_pred_log": pl.Float64,
            }
        )
        evaluation_frame = test_frame.rename(
            {"y_true_tmb": "y_true", "y_pred_tmb": "y_score"}
        )
        for row in oof + tests:
            all_records.append(row)
        report = evaluate_internal_external(
            evaluation_frame.filter(pl.col("cohort").is_in(["TCGA-UCEC", "CPTAC-UCEC"])),
            n_bootstrap=settings.n_bootstrap,
            seed=settings.seed,
        )
        summary: dict[str, Any] = {
            "config_id": config_id,
            "binary_key": config.binary_key or "",
            "continuous_key": config.continuous_key or "",
        }
        fold_metrics: dict[str, list[float]] = {}
        for fold in fold_results.get(config_id, []):
            records = fold.get("predictions", [])
            if not records:
                continue
            metrics = _metric_values(
                np.asarray([row["y_true_tmb"] for row in records], dtype=float),
                np.asarray([row["y_pred_tmb"] for row in records], dtype=float),
            )
            for metric, value in metrics.items():
                if np.isfinite(value):
                    fold_metrics.setdefault(metric, []).append(float(value))
        for metric, values in fold_metrics.items():
            summary[f"development_cv_{metric}_mean"] = float(np.mean(values))
            summary[f"development_cv_{metric}_sd"] = float(np.std(values))
        if oof:
            development_report = evaluate_predictions(
                pl.DataFrame(oof).rename(
                    {"y_true_tmb": "y_true", "y_pred_tmb": "y_score"}
                ),
                n_bootstrap=settings.n_bootstrap,
                seed=settings.seed,
            )
            summary.update(_flatten_report("development_oof", development_report))
        summary.update(_flatten_report("internal", report["TCGA-UCEC"]))
        summary.update(_flatten_report("external", report["CPTAC-UCEC"]))
        for metric, value in report["generalization_gap_external_minus_internal"].items():
            summary[f"generalization_gap_{metric}"] = value
        summary_rows.append(summary)
        sensitivity_rows.extend(
            {"config_id": config_id, **row}
            for row in _metric_rows(
                test_frame, settings.n_bootstrap, derive_unit_seed(
                    settings.seed, settings.track, config_id, config.binary_key,
                    config.continuous_key, 5, 3,
                )
            )
        )

        selected_by_fold = [set(result.get("selected_groups", []))
                            for result in fold_results.get(config_id, [])]
        for group_name in sorted(set().union(*selected_by_fold) if selected_by_fold else set()):
            frequency = sum(group_name in selected for selected in selected_by_fold) / max(
                1, len(selected_by_fold)
            )
            stability_rows.append({
                "config_id": config_id,
                "group_name": group_name,
                "selection_frequency": frequency,
                "mean_pairwise_jaccard": _mean_pairwise_jaccard(selected_by_fold),
            })

        for fold_result in fold_results.get(config_id, []):
            for block, share in fold_result.get("attribution", {}).items():
                shap_rows.append({
                    "config_id": config_id,
                    "fold": str(fold_result["fold"]),
                    "block": block,
                    "normalized_share": share,
                })
        pooled = _normalized_selection_attribution(fold_results.get(config_id, []), full_data)
        for block, share in pooled.items():
            shap_rows.append({
                "config_id": config_id,
                "fold": "pooled",
                "block": block,
                "normalized_share": share,
            })

    schema = [
        "patient_id", "cohort", "tmb_estimator", "subtype", "fold", "role",
        "config_id", "binary_key", "continuous_key", "y_true_tmb", "y_true_log",
        "y_pred_log", "y_pred_tmb",
    ]
    predictions_table = pl.DataFrame(all_records).select(schema) if all_records else pl.DataFrame(
        schema=dict.fromkeys(schema, pl.Utf8)
    )
    _atomic_frame(out_dir / OUTPUT_FILES[0], pl.DataFrame(summary_rows, infer_schema_length=None))
    _atomic_frame(out_dir / OUTPUT_FILES[1], predictions_table)
    _atomic_frame(
        out_dir / OUTPUT_FILES[2],
        pl.DataFrame(sensitivity_rows, infer_schema_length=None),
    )
    _atomic_frame(
        out_dir / OUTPUT_FILES[3],
        pl.DataFrame(
            shap_rows,
            schema={
                "config_id": pl.Utf8, "fold": pl.Utf8, "block": pl.Utf8,
                "normalized_share": pl.Float64,
            },
            infer_schema_length=None,
        ),
    )
    _atomic_frame(
        out_dir / OUTPUT_FILES[4],
        pl.DataFrame(stability_rows, infer_schema_length=None)
        if stability_rows else pl.DataFrame(schema={
            "config_id": pl.Utf8, "group_name": pl.Utf8,
            "selection_frequency": pl.Float64, "mean_pairwise_jaccard": pl.Float64,
        }),
    )
    _atomic_json(
        out_dir / OUTPUT_FILES[5],
        _manifest(settings, split_table, excluded_unlabelled, index_path),
    )


def _mean_pairwise_jaccard(selections: list[set[int]]) -> float:
    if len(selections) < 2:
        return 1.0 if selections else 0.0
    scores = []
    for left_index, left in enumerate(selections):
        for right in selections[left_index + 1:]:
            union = left | right
            scores.append(len(left & right) / len(union) if union else 1.0)
    return float(np.mean(scores))


def _normalized_selection_attribution(
    results: list[dict[str, Any]],
    data: Dataset,
) -> dict[str, float]:
    sums = dict.fromkeys(data.block_names, 0.0)
    for result in results:
        attribution = result.get("attribution", {})
        for block in sums:
            sums[block] += float(attribution.get(block, 0.0))
    total = sum(sums.values())
    return {name: (value / total if total else 1.0 / len(sums)) for name, value in sums.items()}


def run_pipeline(settings: RunnerConfig) -> dict[str, Any]:
    """Run all development units, refits, then the one-shot internal/external evaluation."""
    if settings.modality_mode == "multimodal" and not settings.hovernet_features_path:
        settings = replace(settings, modality_mode="elf_only")
    data_paths = resolve_data_paths(settings.source_root)
    split_path = Path(settings.split_file) if settings.split_file else Path(
        data_paths.split_files[settings.track]
    )
    index_path = Path(settings.index_file) if settings.index_file else Path(data_paths.dataset_index)
    if not index_path.is_file():
        raise FileNotFoundError(f"dataset index does not exist: {index_path}")
    index_table = pl.read_parquet(index_path)
    if "patient_id" not in index_table.columns:
        raise ValueError(f"dataset index is missing patient_id: {index_path}")
    if index_table.get_column("patient_id").n_unique() != index_table.height:
        raise ValueError(f"dataset index must contain one row per patient: {index_path}")
    source_root = Path(settings.source_root)
    elf_root = settings.elf_path or str(source_root / "processed" / "elf_embeddings")
    split_summary = validate_split_contract(pl.read_csv(split_path), settings.track)
    split_table = split_summary.table
    if settings.track not in {"A", "D"}:
        raise ValueError("the proposed outer-fold experiment runner currently supports Protocol tracks A and D")
    modality = "elf_only" if settings.modality_mode == "elf_only" else "fusion"
    hovernet_path = None if modality == "elf_only" else settings.hovernet_features_path
    features = load_precomputed_features(
        _elf_source_map(elf_root, settings.elf_repr),
        elf_repr=settings.elf_repr,
        hovernet_path=hovernet_path,
        modality_mode=modality,
        split_table=split_table,
        track=settings.track,
    )
    full_data = _dataset_from_inputs(split_table, features)
    dev_indices = np.flatnonzero(full_data.role == "development")
    external_indices = np.flatnonzero(full_data.role == "external_test")
    internal_indices = np.flatnonzero(
        np.isin(full_data.role, ["internal_test", "test", "validation"])
        & (full_data.cohort == "TCGA-UCEC")
    )
    dev_data = _dataset_subset(full_data, dev_indices)
    dev_split = split_table.filter(pl.col("role") == "development")
    folds = list(iter_development_folds(dev_split, settings.track))
    if len(folds) != 5:
        raise ValueError(f"expected five development folds, found {len(folds)}")
    fold_numbers = sorted(int(frame["fold"][0]) for frame in folds)
    if fold_numbers != list(range(5)):
        raise ValueError(f"development folds must be exactly 0..4, got {fold_numbers}")

    custom_pairs = _parse_pairs(settings.pairs)
    configs = experiment_matrix(settings.ablation_mode, custom_pairs)
    output_dir = Path(settings.out_dir or (
        Path(tempfile.gettempdir()) / f"mmf_tmb_protocol_{settings.track}_{settings.seed}"
    ))
    output_dir.mkdir(parents=True, exist_ok=True)
    dev_predictions: dict[str, list[dict[str, Any]]] = {}
    fold_results: dict[str, list[dict[str, Any]]] = {}
    todo_payloads = []
    completed: dict[str, dict[int, dict[str, Any]]] = {}
    completed_refits: dict[str, dict[str, Any]] = {}

    # Build worker payloads from development-only rows; external IDs never cross this boundary.
    for experiment in configs:
        completed[experiment.name] = {}
        fingerprint = _fingerprint(settings, experiment.name)
        refit_checkpoint = _checkpoint_path(output_dir, settings.track, experiment.name, None)
        if settings.resume and refit_checkpoint.is_file():
            completed_refits[experiment.name] = _load_checkpoint(refit_checkpoint, fingerprint)
        for fold in range(5):
            checkpoint = _checkpoint_path(output_dir, settings.track, experiment.name, fold)
            if settings.resume and checkpoint.is_file():
                completed[experiment.name][fold] = _load_checkpoint(checkpoint, fingerprint)
                continue
            todo_payloads.append((
                experiment, dev_data, dev_split, settings, fingerprint, fold, str(checkpoint),
            ))
    if settings.workers > 1 and todo_payloads:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=settings.workers,
            mp_context=context,
            initializer=_pin_worker_threads,
        ) as pool:
            for config_id, fold, result in pool.map(_execute_fold_task, todo_payloads):
                completed[config_id][fold] = result
    else:
        for payload in todo_payloads:
            config_id, fold, result = _execute_fold_task(payload)
            completed[config_id][fold] = result

    for experiment in configs:
        fingerprint = _fingerprint(settings, experiment.name)
        for fold in range(5):
            if fold not in completed[experiment.name]:
                raise RuntimeError(f"missing completed fold unit {experiment.name}/{fold}")
            result = completed[experiment.name][fold]
            checkpoint = _checkpoint_path(output_dir, settings.track, experiment.name, fold)
            if not checkpoint.is_file():
                _atomic_json(checkpoint, {
                    "schema_version": CHECKPOINT_SCHEMA_VERSION,
                    "fingerprint": fingerprint,
                    "result": result,
                })
            fold_results.setdefault(experiment.name, []).append({"fold": fold, **result})
            dev_predictions.setdefault(experiment.name, []).extend(result.get("predictions", []))

    refits: dict[str, dict[str, Any]] = {}
    for experiment in configs:
        checkpoint = _checkpoint_path(output_dir, settings.track, experiment.name, None)
        fingerprint = _fingerprint(settings, experiment.name)
        if experiment.name in completed_refits:
            refit = completed_refits[experiment.name]
        else:
            refit = _unit_result(experiment, dev_data, dev_split, settings, outer_fold=None)
            _atomic_json(checkpoint, {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "fingerprint": fingerprint,
                "result": refit,
            })
        refits[experiment.name] = refit

    # The single-shot evaluation is deliberately after all folds and refits.
    evaluation_indices = np.concatenate((internal_indices, external_indices))
    if any(dev_data.cohort == "CPTAC-UCEC"):
        raise AssertionError("external CPTAC-UCEC IDs entered development data")
    evaluation_data = _dataset_subset(full_data, evaluation_indices)
    evaluation_predictions: dict[str, list[dict[str, Any]]] = {}
    for experiment in configs:
        refit = refits[experiment.name]
        prediction_log, _, _, _ = _fit_from_selection(
            dev_data,
            np.arange(len(dev_data.patient_ids)),
            np.arange(len(evaluation_data.patient_ids)),
            refit,
            settings,
            target_data=evaluation_data,
        )
        rows = []
        for index, prediction in zip(evaluation_indices, prediction_log, strict=True):
            role = "external_test" if full_data.role[index] == "external_test" else "internal_test"
            rows.append(_prediction_row(
                full_data, index, prediction, experiment, role,
                fold=-1,
            ))
        evaluation_predictions[experiment.name] = rows

    _write_outputs(
        output_dir, settings, configs, dev_predictions, evaluation_predictions,
        fold_results, full_data, split_table,
        split_summary.excluded_unlabelled_count, index_path,
    )
    return {
        "out_dir": str(output_dir),
        "config_count": len(configs),
        "outer_fold_units": sum(len(values) for values in completed.values()),
        "refit_units": len(refits),
        "output_files": [str(output_dir / filename) for filename in OUTPUT_FILES],
        "external_patient_ids_in_fold_workers": 0,
    }


def _prediction_row(
    data: Dataset,
    index: int,
    prediction_log: float,
    config: ExperimentConfig,
    role: str,
    fold: int,
) -> dict[str, Any]:
    return {
        "patient_id": str(data.patient_ids[index]),
        "cohort": str(data.cohort[index]),
        "tmb_estimator": str(data.tmb_estimator[index]),
        "subtype": str(data.subtype[index]),
        "fold": int(fold),
        "role": role,
        "config_id": config.name,
        "binary_key": config.binary_key or "",
        "continuous_key": config.continuous_key or "",
        "y_true_tmb": float(data.tmb[index]),
        "y_true_log": float(to_log(np.asarray([data.tmb[index]]), transform="log10_eps")[0]),
        "y_pred_log": float(prediction_log),
        "y_pred_tmb": float(from_log(np.asarray([prediction_log]), transform="log10_eps")[0]),
    }


if __name__ == "__main__":
    print(json.dumps(run_pipeline(runtime_config(sys.argv[1:])), sort_keys=True))
