"""Block-wise feature normalisation, fit on training rows only.

ELF backbone blocks use StandardScaler followed by / sqrt(W_b). The optional HoVer-Net block
uses Yeo-Johnson PowerTransformer -> StandardScaler -> / sqrt(20) (with a StandardScaler
fallback on constant columns) scaled by `alpha_hover`. Always fit on full blocks before slicing
selected columns so inner-CV search and final fit see identical per-feature scaling.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.preprocessing import PowerTransformer


class BlockNormalizer:
    """Standardise each column, then divide each block by sqrt(block width).

    After that every block has the same expected squared norm (1), so a wide backbone cannot
    dominate a narrow one by dimension alone. `fit` must only ever see training rows; callers
    refit it inside every outer and inner fold.
    """

    def __init__(
        self,
        blocks: list[slice],
        block_names: list[str] | None = None,
        alpha_hover: float = 1.0,
    ):
        self.blocks = blocks
        self.block_names = block_names or [f"block_{i}" for i in range(len(blocks))]
        self.alpha_hover = float(alpha_hover)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self._hover_slice: slice | None = None
        self._hover_pt: PowerTransformer | None = None
        self._hover_nonconst: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> BlockNormalizer:
        x64 = np.asarray(x, dtype=np.float64)
        mean = x64.mean(axis=0)
        std = x64.std(axis=0)
        std[std < 1e-8] = 1.0
        scale = std.copy()

        self._hover_slice = None
        self._hover_pt = None
        self._hover_nonconst = None

        for b, name in zip(self.blocks, self.block_names, strict=True):
            width = b.stop - b.start
            sqrt_w = float(np.sqrt(max(1, width)))
            if name == "hovernet":
                self._hover_slice = b
                sub = x64[:, b]
                nonconst = sub.std(axis=0) >= 1e-8
                self._hover_nonconst = nonconst
                if nonconst.any() and len(sub) >= 3:
                    pt = PowerTransformer(method="yeo-johnson", standardize=True)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            pt.fit(sub[:, nonconst])
                            self._hover_pt = pt
                        except Exception:
                            self._hover_pt = None
                scale[b] = std[b] * sqrt_w / max(self.alpha_hover, 1e-8)
            else:
                scale[b] = std[b] * sqrt_w

        self.mean_ = mean
        self.scale_ = scale
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("fit before transform")
        x64 = np.asarray(x, dtype=np.float64)
        out = (x64 - self.mean_) / self.scale_
        if self._hover_slice is not None and self._hover_pt is not None and self._hover_nonconst is not None:
            b = self._hover_slice
            width = b.stop - b.start
            sqrt_w = float(np.sqrt(max(1, width)))
            sub = x64[:, b]
            z_hv = np.zeros_like(sub, dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                z_hv[:, self._hover_nonconst] = self._hover_pt.transform(sub[:, self._hover_nonconst])
            z_hv = np.nan_to_num(z_hv, nan=0.0, posinf=0.0, neginf=0.0)
            out[:, b] = z_hv * (self.alpha_hover / sqrt_w)
        return out.astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)
