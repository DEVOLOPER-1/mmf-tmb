"""Tests for the unified evaluation module. Run: python tests/test_evaluation.py"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import polars as pl

from mmf_tmb.evaluation import (
    Evaluation, assert_disjoint, bootstrap_ci, classification_metrics, evaluate,
    fold_roles, load_splits, regression_metrics,
)

PASS = 0


def check(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"{name} FAILED {detail}")
    PASS += 1
    print(f"ok  {name}")


def test_auroc_extremes():
    # values straddle the clinical cutoff (10 mut/Mb), not 0/1
    y = np.array([1, 2, 3, 15, 20, 30], dtype=float)
    check("auroc perfect", abs(classification_metrics(y, np.array([1, 2, 3, 4, 5, 6.0]))["auroc"] - 1.0) < 1e-9)
    check("auroc reversed", abs(classification_metrics(y, np.array([6, 5, 4, 3, 2, 1.0]))["auroc"]) < 1e-9)
    check("auroc all ties", abs(classification_metrics(y, np.ones(6))["auroc"] - 0.5) < 1e-9)


def test_auroc_matches_rank_definition():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 40, 200)          # TMB-scale, so some patients are above the cutoff
    y_bin = (y >= 10).astype(int)
    s = y + rng.normal(0, 6, 200)
    a = classification_metrics(y, s)["auroc"]
    pos, neg = s[y_bin == 1], s[y_bin == 0]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    check("auroc equals pairwise", abs(a - brute) < 1e-9, f"{a} vs {brute}")


def test_spearman():
    y = np.array([1, 2, 3, 4, 5], dtype=float)
    check("spearman monotone", abs(regression_metrics(y, y ** 3)["spearman"] - 1.0) < 1e-9)
    check("spearman reversed", abs(regression_metrics(y, -y)["spearman"] + 1.0) < 1e-9)
    ys = np.array([1, 2, 2, 3], dtype=float)
    ss = np.array([1, 2, 2, 4], dtype=float)
    check("spearman with ties finite", math.isfinite(regression_metrics(ys, ss)["spearman"]))


def test_regression_and_classification_bundle():
    y = np.array([1, 2, 12, 30, 3, 15], dtype=float)
    s = np.array([1.1, 2.2, 11.0, 28.0, 3.5, 9.0])
    reg = regression_metrics(y, s)
    cls = classification_metrics(y, s)
    check("bundle has both families", {"spearman", "mae", "r2"} <= set(reg) and {"auroc", "auprc", "f1"} <= set(cls))
    check("positives counted at 10", cls["positives"] == int((y >= 10).sum()), str(cls))
    check("mae hand calc", abs(reg["mae"] - np.abs(y - s).mean()) < 1e-12)


def test_bootstrap_ci_shape():
    rng = np.random.default_rng(1)
    y = rng.uniform(0, 40, 120)
    s = y + rng.normal(0, 3, 120)
    ci = bootstrap_ci(y, s, n_boot=200, seed=7)
    point = regression_metrics(y, s)["spearman"]
    lo, hi = ci["spearman"]
    check("ci brackets point", lo <= point <= hi, f"{lo:.3f} {point:.3f} {hi:.3f}")
    check("ci ordered", lo < hi)
    check("ci has classification metrics", "auroc" in ci)


def test_split_loading_and_guards(tmp_path: Path):
    good = pl.DataFrame({"patient_id": ["a", "b", "c", "d"],
                         "role": ["development"] * 3 + ["external_test"],
                         "fold": [0, 1, 0, -1]})
    p = tmp_path / "splits.csv"
    good.write_csv(p)
    df = load_splits(p)
    check("load_splits reads roles", set(df["role"].unique()) == {"development", "external_test"})

    bad = pl.concat([good, good.head(1)])
    p2 = tmp_path / "bad.csv"
    bad.write_csv(p2)
    try:
        load_splits(p2)
        check("duplicate patient rejected", False)
    except ValueError:
        check("duplicate patient rejected", True)

    try:
        assert_disjoint(["a", "b"], ["b", "c"])
        check("overlap rejected", False)
    except AssertionError:
        check("overlap rejected", True)

    train, test = fold_roles(df, 0)
    check("fold 0 disjoint", not (set(train) & set(test)))
    check("fold 0 test is the fold", test == ["a", "c"] or test == ["c", "a"], str(test))
    check("external never in fold train", "d" not in train)


def test_evaluate_role_filtering(tmp_path: Path):
    splits = pl.DataFrame({"patient_id": ["a", "b", "c", "e1", "e2", "e3", "e4"],
                           "role": ["development"] * 3 + ["external_test"] * 4,
                           "fold": [0, 1, 0, -1, -1, -1, -1]})
    p = tmp_path / "s2.csv"
    splits.write_csv(p)
    preds = pl.DataFrame({"patient_id": ["a", "b", "c", "e1", "e2", "e3", "e4"],
                          "y_true": [1.0, 2.0, 30.0, 12.0, 3.0, 25.0, 8.0],
                          "y_score": [1.2, 1.8, 25.0, 11.0, 4.0, 20.0, 9.0]})
    ev, missing = evaluate(preds, load_splits(p), "external_test", n_boot=50)
    check("evaluate filters role", ev.metrics["n"] == 4 and missing == 0, str(ev.metrics))
    check("evaluate returns Evaluation", isinstance(ev, Evaluation))
    check("as_dict serialises", set(ev.as_dict()) == {"metrics", "ci95"})


def test_probability_score_threshold():
    # a binary classifier's probability output is thresholded at 0.5, not at 10 mut/Mb
    y = np.array([1, 2, 3, 20, 25, 30], dtype=float)
    s = np.array([0.1, 0.2, 0.6, 0.9, 0.95, 0.4])
    cls = classification_metrics(y, s)
    check("prob pred uses 0.5", cls["positives"] == 3 and cls["sensitivity"] == 2 / 3
          and cls["specificity"] == 2 / 3, str(cls))
    cls_mut = classification_metrics(y, np.array([1, 2, 3, 20, 25, 9.0]))
    check("mut/Mb pred still uses 10", cls_mut["sensitivity"] == 2 / 3 and cls_mut["specificity"] == 1.0,
          str(cls_mut))


def main():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_auroc_extremes()
        test_auroc_matches_rank_definition()
        test_spearman()
        test_regression_and_classification_bundle()
        test_bootstrap_ci_shape()
        test_split_loading_and_guards(tmp)
        test_evaluate_role_filtering(tmp)
        test_probability_score_threshold()
    print(f"\nall {PASS} evaluation tests passed")


if __name__ == "__main__":
    main()
