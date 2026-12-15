#!/usr/bin/env python3
"""Generate the split assignments described in docs/SPLIT_PROTOCOL.md.

Reads processed/dataset_index.parquet and writes patient-level split tables. Grouping is by
patient by construction: every row here is a patient, so no slide can straddle two splits.

Tracks
  A  development on TCGA-UCEC: stratified 70/15/15 holdout + 5-fold CV, CPTAC-UCEC as external test
  B  pooled multi-cohort 70/15/15, cohort-stratified; cohorts too small to evaluate stay train-only
  C  leave-one-cohort-out, for the cohorts that carry enough positives

Usage:
  python scripts/make_splits.py --index dataset_index.parquet --out splits/
"""
from __future__ import annotations

import argparse
import collections
import pathlib
import random

import polars as pl

SEED = 20261206
TMB_HIGH = 10.0          # mut/Mb
MIN_EVAL_POSITIVES = 15  # below this a cohort cannot be evaluated on the classification task
MIN_POS_PER_SPLIT = 5    # a val/test split below this cannot support an AUROC estimate worth reporting


def strat_key(rec: dict) -> tuple:
    """TMB class crossed with the strongest available nuisance variable."""
    if rec["cohort"] == "TCGA-UCEC" and rec.get("subtype"):
        return (rec["tmb_high"], rec["subtype"])
    if rec["cohort"] == "TCGA-UCEC":
        return (rec["tmb_high"], "UCEC_no_subtype")
    return (rec["tmb_high"], rec["cohort"])


def split_70_15_15(records: list[dict], rng: random.Random) -> dict[str, str]:
    """Stratified 70/15/15 by strat_key. Guarantees >=1 positive in val and test when possible."""
    out: dict[str, str] = {}
    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in records:
        groups[strat_key(r)].append(r)
    for key, group in sorted(groups.items(), key=lambda kv: str(kv[0])):
        group = sorted(group, key=lambda r: r["patient_id"])
        rng.shuffle(group)
        n = len(group)
        n_val = max(1, round(0.15 * n)) if n >= 6 else 0
        n_test = max(1, round(0.15 * n)) if n >= 6 else 0
        n_train = n - n_val - n_test
        if n_train < 1:                      # tiny stratum: keep it in train
            n_train, n_val, n_test = n, 0, 0
        for i, r in enumerate(group):
            out[r["patient_id"]] = ("train" if i < n_train
                                    else "val" if i < n_train + n_val else "test")
    return out


def holdout(records: list[dict], frac: float, rng: random.Random) -> set[str]:
    """Stratified holdout, used to carve validation out of the development pool."""
    out: set[str] = set()
    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in records:
        groups[strat_key(r)].append(r)
    for key, group in sorted(groups.items(), key=lambda kv: str(kv[0])):
        group = sorted(group, key=lambda r: r["patient_id"])
        rng.shuffle(group)
        n = max(1, round(frac * len(group))) if len(group) >= 10 else 0
        out.update(r["patient_id"] for r in group[:n])
    return out


def folds(records: list[dict], k: int, rng: random.Random) -> dict[str, int]:
    """Round-robin folds inside each stratum, so every fold keeps the class balance."""
    out: dict[str, int] = {}
    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in records:
        groups[strat_key(r)].append(r)
    for key, group in sorted(groups.items(), key=lambda kv: str(kv[0])):
        group = sorted(group, key=lambda r: r["patient_id"])
        rng.shuffle(group)
        for i, r in enumerate(group):
            out[r["patient_id"]] = i % k
    return out


def summarise(df: pl.DataFrame, label_col: str) -> None:
    rows = (df.group_by(["cohort", label_col])
              .agg(pl.len().alias("n"), pl.col("tmb_high").sum().alias("pos"))
              .sort(["cohort", label_col]))
    print(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="dataset_index.parquet")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    idx = pl.read_parquet(args.index).filter(pl.col("tmb").is_not_null())
    recs = [{"patient_id": r["patient_id"], "cohort": r["cohort"], "tmb": float(r["tmb"]),
             "tmb_high": bool(float(r["tmb"]) >= TMB_HIGH), "tmb_estimator": r["tmb_estimator"],
             "subtype": r["subtype"], "n_slides": int(r["n_slides"])}
            for r in idx.to_dicts()]

    by_cohort: dict[str, list[dict]] = collections.defaultdict(list)
    for r in recs:
        by_cohort[r["cohort"]].append(r)

    positives = {c: sum(r["tmb_high"] for r in v) for c, v in by_cohort.items()}
    print("positives per cohort:", positives)
    evaluable = {c for c, p in positives.items() if p >= MIN_EVAL_POSITIVES}
    print("evaluable cohorts (>= %d positives): %s" % (MIN_EVAL_POSITIVES, sorted(evaluable)))

    # ---------------- Track A: TCGA-UCEC development, CPTAC-UCEC external
    rng = random.Random(args.seed)
    ucec = by_cohort["TCGA-UCEC"]
    a_split = split_70_15_15(ucec, random.Random(args.seed))
    a_fold = folds(ucec, 5, random.Random(args.seed + 1))

    rows_a = []
    for r in ucec:
        rows_a.append({**r, "track": "A_dev", "split": a_split[r["patient_id"]],
                       "fold": a_fold[r["patient_id"]], "role": "development"})
    for r in by_cohort["CPTAC-UCEC"]:
        rows_a.append({**r, "track": "A_dev", "split": "external_test", "fold": -1,
                       "role": "external_test"})
    df_a = pl.DataFrame(rows_a).sort(["split", "patient_id"])
    df_a.write_csv(out / "track_a_ucec_development_cptac_external.csv")
    print("\nTrack A:")
    summarise(df_a, "split")

    # ---------------- Track B: pooled, cohort-stratified
    rng_b = random.Random(args.seed + 2)
    b_rows = []
    for offset, (cohort, group) in enumerate(sorted(by_cohort.items())):
        if cohort in evaluable:
            # enumerate instead of hash(): hash() is salted per process and would not reproduce
            assign = split_70_15_15(group, random.Random(args.seed + 2 + offset))
            for r in group:
                split = assign[r["patient_id"]]
                role = {"train": "training", "val": "validation", "test": "internal_test"}[split]
                b_rows.append({**r, "track": "B_pooled", "split": split, "fold": -1,
                               "role": role})
        else:
            for r in group:
                b_rows.append({**r, "track": "B_pooled", "split": "train_only", "fold": -1,
                               "role": "train_only"})
    df_b = pl.DataFrame(b_rows, infer_schema_length=None).sort(["split", "cohort", "patient_id"])
    df_b.write_csv(out / "track_b_pooled.csv")
    print("\nTrack B (train_only = too few positives to evaluate):")
    summarise(df_b, "split")

    # ---------------- Track C: leave-one-cohort-out
    c_rows = []
    for held in sorted(evaluable):
        for cohort, group in sorted(by_cohort.items()):
            for r in group:
                split = "test" if cohort == held else "train"
                role = "internal_test" if split == "test" else "development"
                c_rows.append({**r, "track": "C_loco", "held_out": held,
                               "split": split, "fold": -1, "role": role})
    df_c = pl.DataFrame(c_rows, infer_schema_length=None).sort(["held_out", "split", "patient_id"])
    df_c.write_csv(out / "track_c_leave_one_cohort_out.csv")
    print("\nTrack C:")
    print(df_c.group_by(["held_out", "split"]).agg(pl.len().alias("n"),
                                                   pl.col("tmb_high").sum().alias("pos"))
              .sort(["held_out", "split"]))

    # ---------------- Track D: everything except CPTAC trains, CPTAC is external test
    # Maximum-sample option that still leaves a clean external cohort. Validation is 10% of the
    # development pool, held out for early stopping and the final refit; the remaining 90% carries
    # the CV folds used for hyperparameters.
    dev = [r for r in recs if r["cohort"] != "CPTAC-UCEC"]
    val_ids = holdout(dev, 0.10, random.Random(args.seed + 4))
    cv_pool = [r for r in dev if r["patient_id"] not in val_ids]
    d_fold = folds(cv_pool, 5, random.Random(args.seed + 3))
    d_rows = []
    for r in recs:
        if r["cohort"] == "CPTAC-UCEC":
            d_rows.append({**r, "track": "D_dev_all_but_cptac", "role": "external_test",
                           "split": "external_test", "fold": -1})
        elif r["patient_id"] in val_ids:
            d_rows.append({**r, "track": "D_dev_all_but_cptac", "role": "validation",
                           "split": "validation", "fold": -1})
        else:
            d_rows.append({**r, "track": "D_dev_all_but_cptac", "role": "development",
                           "split": "development", "fold": d_fold[r["patient_id"]]})
    df_d = pl.DataFrame(d_rows, infer_schema_length=None).sort(["role", "cohort", "patient_id"])
    df_d.write_csv(out / "track_d_all_but_cptac_external_test.csv")
    print("\nTrack D (max training samples, CPTAC external, 10% validation):")
    print(df_d.group_by(["role", "cohort"]).agg(pl.len().alias("n"),
                                                pl.col("tmb_high").sum().alias("pos"))
              .sort(["role", "cohort"]))
    print("fold sizes:",
          dict(df_d.filter(pl.col("fold") >= 0).group_by("fold").agg(pl.len().alias("n")).sort("fold").rows()))

    # ---------------- integrity assertions
    for name, df in (("A", df_a), ("B", df_b)):
        dup = df.group_by("patient_id").agg(pl.struct(["track", "split"]).n_unique().alias("k"))
        assert dup.filter(pl.col("k") > 1).height == 0, f"patient in two splits in track {name}"
    assert df_a["patient_id"].n_unique() == df_a.height
    print("\nintegrity: every patient appears in exactly one split, no cross-split duplicates")
    print("seed:", args.seed, "| TMB-high threshold:", TMB_HIGH, "mut/Mb")


if __name__ == "__main__":
    main()
