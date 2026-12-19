"""Fold-isolated feature groups, scalers, and post-mask block normalization."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from mmf_tmb.proposed.precomputed import (
    ELF_BACKBONE_DIMS,
    ELF_BACKBONE_ORDER,
    ELF_REPRESENTATION_WIDTHS,
    HOVERNET_GROUPS,
    validate_hovernet_groups,
)

BLOCK_NAMES = (*ELF_BACKBONE_ORDER, "hovernet")
LOG_ALPHA_BOUND = math.log(2.0)
_STD_FLOOR = 1e-8


@dataclass(frozen=True)
class GroupLayout:
    """Immutable original-coordinate membership for every FM band and HoVer-Net group."""

    groups: tuple[tuple[int, ...], ...]
    group_names: tuple[str, ...]
    group_blocks: tuple[str, ...]
    block_ranges: tuple[tuple[str, int, int], ...]
    feature_count: int
    elf_repr: str
    modality_mode: str

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def block_slices(self) -> dict[str, slice]:
        return {name: slice(start, stop) for name, start, stop in self.block_ranges}

    @property
    def blocks(self) -> tuple[str, ...]:
        return tuple(name for name, _, _ in self.block_ranges)


@dataclass(frozen=True)
class BlockScalers:
    """Per-coordinate centering and scale statistics fitted on one training fold."""

    mean: np.ndarray
    std: np.ndarray

    def __post_init__(self) -> None:
        if self.mean.ndim != 1 or self.std.shape != self.mean.shape:
            raise ValueError("scaler mean and std must be one-dimensional arrays of equal size")
        self.mean.setflags(write=False)
        self.std.setflags(write=False)

    def transform(self, X: np.ndarray) -> np.ndarray:
        values = _as_feature_matrix(X, self.mean.size)
        return ((values - self.mean) / self.std).astype(np.float32)


def _as_feature_matrix(X: np.ndarray, width: int | None = None) -> np.ndarray:
    values = np.asarray(X, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"X must be a two-dimensional matrix, got shape {values.shape}")
    if values.shape[0] == 0:
        raise ValueError("X must contain at least one patient")
    if width is not None and values.shape[1] != width:
        raise ValueError(f"X has width {values.shape[1]}, expected {width}")
    if not np.isfinite(values).all():
        raise ValueError("X contains non-finite values")
    return values


def fit_block_scalers(X_train: np.ndarray, *, std_floor: float = _STD_FLOOR) -> BlockScalers:
    """Fit per-coordinate centering/scaling statistics using training patients only."""
    train = _as_feature_matrix(X_train)
    if not math.isfinite(std_floor) or std_floor <= 0:
        raise ValueError("std_floor must be finite and positive")
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std < std_floor] = 1.0
    return BlockScalers(mean=mean, std=std)


def _first_component_order(block: np.ndarray) -> np.ndarray:
    """Order coordinates by absolute first-PC loading, keeping constant columns index-stable."""
    centered = block - block.mean(axis=0)
    std = centered.std(axis=0)
    variable = std >= _STD_FLOOR
    if not variable.any():
        return np.arange(block.shape[1], dtype=np.int64)

    standardized = centered[:, variable] / std[variable]
    if not np.any(standardized):
        return np.arange(block.shape[1], dtype=np.int64)

    if standardized.shape[0] <= standardized.shape[1]:
        gram = standardized @ standardized.T
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        first_left = eigenvectors[:, int(np.argmax(eigenvalues))]
        loading = standardized.T @ first_left
    else:
        _, _, right = np.linalg.svd(standardized, full_matrices=False)
        loading = right[0]

    full_loading = np.zeros(block.shape[1], dtype=np.float64)
    full_loading[variable] = np.abs(loading)
    return np.argsort(-full_loading, kind="stable").astype(np.int64)


class GroupPartitioner:
    """Partition each ELF block into four fold-fitted bands and append semantic HV groups."""

    def __init__(self, elf_repr: str = "features_dim", modality_mode: str = "fusion"):
        if elf_repr not in ELF_REPRESENTATION_WIDTHS:
            raise ValueError(f"unsupported elf_repr {elf_repr!r}")
        if modality_mode not in {"fusion", "elf_only"}:
            raise ValueError("modality_mode must be 'fusion' or 'elf_only'")
        self.elf_repr = elf_repr
        self.modality_mode = modality_mode
        self.layout_: GroupLayout | None = None

    def fit(self, X_train: np.ndarray) -> GroupLayout:
        validate_hovernet_groups()
        widths = {
            name: ELF_REPRESENTATION_WIDTHS[self.elf_repr]
            if self.elf_repr == "features"
            else ELF_BACKBONE_DIMS[name]
            for name in ELF_BACKBONE_ORDER
        }
        expected_width = sum(widths.values())
        if self.modality_mode != "elf_only":
            expected_width += sum(len(indices) for indices in HOVERNET_GROUPS.values())
        train = _as_feature_matrix(X_train, expected_width)

        groups: list[tuple[int, ...]] = []
        group_names: list[str] = []
        group_blocks: list[str] = []
        ranges: list[tuple[str, int, int]] = []
        offset = 0
        for name, width in widths.items():
            end = offset + width
            ranges.append((name, offset, end))
            order = _first_component_order(train[:, offset:end])
            band_width = width // 4
            if width % 4:
                raise ValueError(f"ELF block {name!r} width {width} cannot be split into four bands")
            for band in range(4):
                local = order[band * band_width:(band + 1) * band_width]
                groups.append(tuple((local + offset).tolist()))
                group_names.append(f"{name}_band_{band}")
                group_blocks.append(name)
            offset = end

        if self.modality_mode != "elf_only":
            hv_end = offset + sum(len(indices) for indices in HOVERNET_GROUPS.values())
            ranges.append(("hovernet", offset, hv_end))
            for name, local_indices in HOVERNET_GROUPS.items():
                groups.append(tuple(offset + index for index in local_indices))
                group_names.append(name)
                group_blocks.append("hovernet")
            offset = hv_end

        layout = GroupLayout(
            groups=tuple(groups),
            group_names=tuple(group_names),
            group_blocks=tuple(group_blocks),
            block_ranges=tuple(ranges),
            feature_count=offset,
            elf_repr=self.elf_repr,
            modality_mode=self.modality_mode,
        )
        _validate_group_coverage(layout)
        self.layout_ = layout
        return layout

    def fit_block_scalers(self, X_train: np.ndarray) -> BlockScalers:
        """Fit fold-only scalers after checking this partitioner's configured feature width."""
        if self.layout_ is None:
            self.fit(X_train)
        layout = self.layout_
        if layout is None:
            raise RuntimeError("partitioner layout was not created")
        return fit_block_scalers(_as_feature_matrix(X_train, layout.feature_count))


def _validate_group_coverage(layout: GroupLayout) -> None:
    flattened = [index for group in layout.groups for index in group]
    if len(flattened) != layout.feature_count or set(flattened) != set(range(layout.feature_count)):
        raise ValueError("feature groups must cover every coordinate exactly once")
    if len(flattened) != len(set(flattened)):
        raise ValueError("feature groups overlap")


def _expanded_log_alphas(
    values: Sequence[float] | Mapping[str, float] | None,
    anchor_block: str,
) -> tuple[float, ...]:
    if anchor_block not in BLOCK_NAMES:
        raise ValueError(f"unknown anchor block {anchor_block!r}")
    free_blocks = tuple(name for name in BLOCK_NAMES if name != anchor_block)
    if values is None:
        provided: dict[str, float] = {}
    elif isinstance(values, Mapping):
        unknown = set(values) - set(BLOCK_NAMES)
        if unknown:
            raise ValueError(f"unknown log-weight blocks: {sorted(unknown)}")
        provided = {name: float(value) for name, value in values.items()}
        if anchor_block in provided and provided[anchor_block] != 0.0:
            raise ValueError(f"anchor block {anchor_block!r} must have log-weight 0.0")
    else:
        sequence = tuple(float(value) for value in values)
        if len(sequence) == len(free_blocks):
            provided = dict(zip(free_blocks, sequence, strict=True))
        elif len(sequence) == len(BLOCK_NAMES):
            provided = dict(zip(BLOCK_NAMES, sequence, strict=True))
            if provided[anchor_block] != 0.0:
                raise ValueError(f"anchor block {anchor_block!r} must have log-weight 0.0")
        else:
            raise ValueError(
                f"log_alphas must contain {len(free_blocks)} free values or "
                f"{len(BLOCK_NAMES)} block values"
            )
    alphas = tuple(0.0 if name == anchor_block else provided.get(name, 0.0)
                   for name in BLOCK_NAMES)
    if any(not math.isfinite(value) for value in alphas):
        raise ValueError("log weights must be finite")
    if any(abs(value) > LOG_ALPHA_BOUND for value in alphas):
        raise ValueError(f"free log weights must be within [-{LOG_ALPHA_BOUND}, {LOG_ALPHA_BOUND}]")
    return alphas


def _feature_gates(layout: GroupLayout, gates: Sequence[float]) -> np.ndarray:
    values = np.asarray(gates, dtype=np.float64)
    if values.shape != (layout.n_groups,):
        raise ValueError(f"expected {layout.n_groups} group gates, got shape {values.shape}")
    if not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("group gates must be finite values in [0, 1]")
    feature_gate = np.zeros(layout.feature_count, dtype=np.float64)
    for gate, indices in zip(values, layout.groups, strict=True):
        feature_gate[list(indices)] = gate
    return feature_gate


class PostMaskBlockNormalizer:
    """Apply group gates, fold-RMS or row-L2 block normalization, and log weights."""

    def __init__(
        self,
        layout: GroupLayout,
        *,
        norm_mode: str = "fold_rms",
        anchor_block: str = "uni",
    ):
        if norm_mode not in {"fold_rms", "row_l2"}:
            raise ValueError("norm_mode must be 'fold_rms' or 'row_l2'")
        self.layout = layout
        self.norm_mode = norm_mode
        self.anchor_block = anchor_block
        self.group_gates_: np.ndarray | None = None
        self.log_alphas_: tuple[float, ...] | None = None
        self.block_scales_: dict[str, float] | None = None

    def fit(
        self,
        X_train: np.ndarray,
        gates: Sequence[float],
        log_alphas: Sequence[float] | Mapping[str, float] | None = None,
    ) -> PostMaskBlockNormalizer:
        train = _as_feature_matrix(X_train, self.layout.feature_count)
        feature_gates = _feature_gates(self.layout, gates)
        self.group_gates_ = np.asarray(gates, dtype=np.float64).copy()
        self.group_gates_.setflags(write=False)
        self.log_alphas_ = _expanded_log_alphas(log_alphas, self.anchor_block)
        self.block_scales_ = {}
        for name, block in self.layout.block_slices.items():
            gated = train[:, block] * feature_gates[block]
            if self.norm_mode == "row_l2":
                self.block_scales_[name] = 1.0
            elif not np.any(feature_gates[block] > 0):
                self.block_scales_[name] = 0.0
            else:
                mean_squared_norm = float(np.mean(np.sum(gated * gated, axis=1)))
                self.block_scales_[name] = (
                    1.0 / math.sqrt(mean_squared_norm) if mean_squared_norm > 0 else 0.0
                )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.group_gates_ is None or self.log_alphas_ is None or self.block_scales_ is None:
            raise RuntimeError("fit must be called before transform")
        values = _as_feature_matrix(X, self.layout.feature_count)
        feature_gates = _feature_gates(self.layout, self.group_gates_)
        output = np.zeros_like(values)
        log_alpha_by_name = dict(zip(BLOCK_NAMES, self.log_alphas_, strict=True))
        for name, block in self.layout.block_slices.items():
            gated = values[:, block] * feature_gates[block]
            if not np.any(feature_gates[block] > 0):
                continue
            if self.norm_mode == "row_l2":
                norms = np.linalg.norm(gated, axis=1)
                scale = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
                gated = gated * scale[:, None]
            else:
                gated = gated * self.block_scales_[name]
            output[:, block] = gated * math.exp(log_alpha_by_name[name])
        return output.astype(np.float32)

    def fit_transform(
        self,
        X_train: np.ndarray,
        gates: Sequence[float],
        log_alphas: Sequence[float] | Mapping[str, float] | None = None,
    ) -> np.ndarray:
        return self.fit(X_train, gates, log_alphas).transform(X_train)


def log_alpha_prior_penalty(free_log_alphas: Sequence[float], coeff: float = 0.001) -> float:
    """Quadratic regularization prior for the five non-anchor block log weights."""
    values = np.asarray(free_log_alphas, dtype=np.float64)
    if values.shape != (len(BLOCK_NAMES) - 1,) or not np.isfinite(values).all():
        raise ValueError(f"free_log_alphas must contain {len(BLOCK_NAMES) - 1} finite values")
    if not math.isfinite(coeff) or coeff < 0:
        raise ValueError("coeff must be finite and non-negative")
    return float(coeff * np.sum(values * values))
