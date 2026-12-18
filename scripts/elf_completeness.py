#!/usr/bin/env python3
"""Count per-slide ELF outputs on disk against the frozen Track D index.

Usage:
  python scripts/elf_completeness.py --store <dir with slide_npy/ and slide_npy_768/> [--strict]

Exit status is 1 when any backbone is missing a slide, has an extra file, or has an invalid file,
and 0 otherwise. With --strict, a missing 768 folder also fails the run.

Run from the repository root with PYTHONPATH set: PYTHONPATH=. python scripts/elf_completeness.py ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from mmf_tmb.elf_features.checks import audit_store


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, type=Path)
    ap.add_argument("--index", type=Path, default=Path("manifests/dataset_index.parquet"))
    ap.add_argument("--splits", type=Path, default=Path("splits/track_d.csv"))
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    index = pl.read_parquet(args.index)
    split = pl.read_csv(args.splits)
    report = audit_store(args.store, index, split)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, fmt_str_lengths=60):
        print(report)
    bad = report.filter((pl.col("missing") > 0) | (pl.col("extra") > 0) | (pl.col("invalid") > 0))
    if args.strict:
        bad = report
    return 1 if bad.height else 0


if __name__ == "__main__":
    sys.exit(main())
