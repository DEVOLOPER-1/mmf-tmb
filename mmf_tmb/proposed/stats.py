"""Cross-arm statistics: Friedman, Holm-corrected Wilcoxon against a reference, stability."""
from __future__ import annotations

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon


def friedman(per_fold: dict[str, list[float]]) -> tuple[float, float]:
    """Friedman chi-square over arms (needs at least 3), blocks are the outer folds."""
    stat, p = friedmanchisquare(*per_fold.values())
    return float(stat), float(p)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    order = sorted(pvalues, key=pvalues.get)
    m, running, out = len(order), 0.0, {}
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[name]))
        out[name] = running
    return out


def paired_vs_reference(per_fold: dict[str, list[float]], reference: str) -> dict[str, float]:
    """Holm-corrected two-sided Wilcoxon p-value of each arm against `reference`.

    With five folds the smallest attainable two-sided p is 0.0625, so this test cannot reach
    p < 0.05. Report it as descriptive and lean on effect sizes and the CPTAC bootstrap.
    """
    raw = {}
    for arm, vals in per_fold.items():
        if arm == reference:
            continue
        diff = np.asarray(vals) - np.asarray(per_fold[reference])
        raw[arm] = 1.0 if not diff.any() else float(wilcoxon(diff).pvalue)
    return holm(raw)


def jaccard_stability(selections: list[np.ndarray]) -> float:
    """Mean pairwise Jaccard similarity of selected feature sets across folds."""
    sets = [set(map(int, s)) for s in selections]
    sims = [
        len(a & b) / max(1, len(a | b))
        for i, a in enumerate(sets)
        for b in sets[i + 1 :]
    ]
    return float(np.mean(sims)) if sims else 1.0


def backbone_share(selected: np.ndarray, blocks: list[slice], names: list[str]) -> dict[str, float]:
    total = max(1, len(selected))
    return {
        n: float(np.sum((selected >= b.start) & (selected < b.stop)) / total)
        for n, b in zip(names, blocks, strict=True)
    }
