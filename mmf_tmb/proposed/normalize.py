"""Block-wise feature normalisation, fit on training rows only."""
from __future__ import annotations

import numpy as np


class BlockNormalizer:
    """Standardise each column, then divide each backbone block by sqrt(block width).

    After that every block has the same expected squared norm (1), so a wide backbone cannot
    dominate a narrow one by dimension alone. `fit` must only ever see training rows; callers
    refit it inside every outer and inner fold.
    """

    def __init__(self, blocks: list[slice]):
        self.blocks = blocks
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> BlockNormalizer:
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0)
        std[std < 1e-8] = 1.0
        scale = std.copy()
        for b in self.blocks:
            scale[b] = std[b] * np.sqrt(b.stop - b.start)
        self.scale_ = scale
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("fit before transform")
        return ((x - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)
