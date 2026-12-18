#!/usr/bin/env python3
"""Generate splits/track_d.csv, the patient-level split used by every model in this repository.

Track D: all TCGA cohorts (UCEC, CESC, OV, UCS) form the development pool. Ten percent of that
pool, stratified by TMB class and cohort, is held out as the validation role for early stopping. The
rest carries five grouped folds for model selection. CPTAC-UCEC is the external test role and is never
used for fitting, selection, or early stopping.

Each row is one patient, so no slide can straddle two roles.

Usage:
  PYTHONPATH=. python scripts/make_splits.py --index manifests/dataset_index.parquet --out splits/ --seed 20261206
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import random

import polars as pl

SEED = 20261206
TMB_HIGH = 10.0  # mut/Mb
VALIDATION_FRACTION = 0.10
N_FOLDS = 5
SPLIT_NAME = "D_dev_all_but_cptac"


def strat_key(rec: dict) -> tuple:
    """Stratum for every split step: TMB class crossed with the cohort or, for UCEC, its subtype."""
    if rec["cohort"] == "TCGA-UCEC" and rec.get("subtype"):
        return (rec["tmb_high"], rec["subtype"])
    if rec["cohort"] == "TCGA-UCEC":
        return (rec["tmb_high"], "UCEC_no_subtype")
    return (rec["tmb_high"], rec["cohort"])


def holdout(records: list[dict], frac: float, rng: random.Random) -> set[str]:
    """Stratified holdout. Strata with fewer than 10 patients contribute nothing to validation."""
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


def build_track_d(recs: list[dict], seed: int) -> pl.DataFrame:
    dev = [r for r in recs if r["cohort"] != "CPTAC-UCEC"]
    val_ids = holdout(dev, VALIDATION_FRACTION, random.Random(seed + 4))
    cv_pool = [r for r in dev if r["patient_id"] not in val_ids]
    fold_of = folds(cv_pool, N_FOLDS, random.Random(seed + 3))
    rows = []
    for r in recs:
        if r["cohort"] == "CPTAC-UCEC":
            role, split, fold = "external_test", "external_test", -1
        elif r["patient_id"] in val_ids:
            role, split, fold = "validation", "validation", -1
        else:
            role, split, fold = "development", "development", fold_of[r["patient_id"]]
        rows.append({**r, "track": SPLIT_NAME, "role": role, "split": split, "fold": fold})
    df = pl.DataFrame(rows, infer_schema_length=None).sort(["role", "cohort", "patient_id"])
    assert df["patient_id"].n_unique() == df.height, "a patient appears more than once"
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="manifests/dataset_index.parquet")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = pl.read_parquet(args.index).filter(pl.col("tmb").is_not_null())
    recs = [
        {"patient_id": r["patient_id"], "cohort": r["cohort"], "tmb": float(r["tmb"]),
         "tmb_high": bool(float(r["tmb"]) >= TMB_HIGH), "tmb_estimator": r["tmb_estimator"],
         "subtype": r["subtype"], "n_slides": int(r["n_slides"])}
        for r in idx.to_dicts()
    ]
    df = build_track_d(recs, args.seed)
    path = out / "track_d.csv"
    df.write_csv(path)
    print(path, df.height, "patients")
    print(df.group_by(["role", "cohort"]).agg(pl.len().alias("patients"),
                                              pl.col("tmb_high").sum().alias("tmb_high"))
          .sort(["role", "cohort"]))


if __name__ == "__main__":
    main()
