"""Validated optimizer pair schedules for the Protocol v1 ablation matrix."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from mmf_tmb.protocol import BINARY_OPTIMIZER_KEYS, CONTINUOUS_OPTIMIZER_KEYS


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    binary_key: str | None = None
    continuous_key: str | None = None
    anchor: bool = False
    all_groups_active: bool = False
    default_mlp: bool = False
    log_alpha: float = 0.0


def experiment_matrix(
    ablation_mode: str = "star",
    custom_pairs: Iterable[tuple[str, str]] | None = None,
) -> list[ExperimentConfig]:
    """Return M0 plus optimizer configurations for star, cartesian, or custom schedules."""
    if ablation_mode not in {"star", "cartesian", "custom"}:
        raise ValueError("ablation_mode must be 'star', 'cartesian', or 'custom'")
    configs = [
        ExperimentConfig(
            "M0",
            anchor=True,
            all_groups_active=True,
            default_mlp=True,
            log_alpha=0.0,
        )
    ]
    if ablation_mode == "star":
        pairs = [(binary, "pso") for binary in BINARY_OPTIMIZER_KEYS]
        pairs.extend(
            ("agsk", continuous)
            for continuous in CONTINUOUS_OPTIMIZER_KEYS
            if continuous != "pso"
        )
    elif ablation_mode == "cartesian":
        pairs = [
            (binary, continuous)
            for binary in BINARY_OPTIMIZER_KEYS
            for continuous in CONTINUOUS_OPTIMIZER_KEYS
        ]
    else:
        if custom_pairs is None:
            raise ValueError("custom_pairs is required when ablation_mode='custom'")
        pairs = list(custom_pairs)
        if not pairs:
            raise ValueError("custom_pairs must contain at least one optimizer pair")
    seen: set[tuple[str, str]] = set()
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"optimizer pair must contain (binary_key, continuous_key): {pair!r}")
        binary, continuous = pair
        if binary not in BINARY_OPTIMIZER_KEYS:
            raise ValueError(f"unknown binary optimizer {binary!r}")
        if continuous not in CONTINUOUS_OPTIMIZER_KEYS:
            raise ValueError(f"unknown continuous optimizer {continuous!r}")
        key = (binary, continuous)
        if key in seen:
            raise ValueError(f"duplicate optimizer pair {key!r}")
        seen.add(key)
        configs.append(ExperimentConfig(f"{binary}+{continuous}", binary, continuous))
    return configs
