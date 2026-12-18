#!/usr/bin/env python3
"""Check features_768 against features_dim for a set of slides.

Usage:
  python scripts/elf_sanity_check.py --dim-dir <dir/slide_npy/conch> --768-dir <dir/slide_npy_768/conch> \
      --slides TCGA-2W-A8YY TCGA-4J-AA1J TCGA-BI-A0VR TCGA-BI-A0VS

Tolerances (defaults): cosine in [0.99, 0.9999] when the widths match (CONCH only), norms in [5, 100],
all values finite. The bounds are sanity limits, not fitted values. Exit status 1 if any slide fails.

Run from the repository root with PYTHONPATH set: PYTHONPATH=. python scripts/elf_sanity_check.py ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from mmf_tmb.elf_features.checks import pair_sanity


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim-dir", required=True, type=Path)
    ap.add_argument("--768-dir", dest="dir768", required=True, type=Path)
    ap.add_argument("--slides", nargs="+", required=True)
    ap.add_argument("--cos-min", type=float, default=0.99)
    ap.add_argument("--cos-max", type=float, default=0.9999)
    ap.add_argument("--norm-min", type=float, default=5.0)
    ap.add_argument("--norm-max", type=float, default=100.0)
    args = ap.parse_args()

    failed = 0
    header = f"{'slide':<28}{'cos':>9}{'max|d|':>9}{'norm768':>9}{'normdim':>9}  pass"
    print(header)
    for key in args.slides:
        dim_vec = np.load(args.dim_dir / f"{key}.npy")
        vec768 = np.load(args.dir768 / f"{key}.npy")
        r = pair_sanity(dim_vec, vec768, cos_min=args.cos_min, cos_max=args.cos_max,
                        norm_min=args.norm_min, norm_max=args.norm_max)
        cos = "n/a" if r["cosine"] is None else f"{r['cosine']:.4f}"
        mad = "n/a" if r["max_abs_diff"] is None else f"{r['max_abs_diff']:.3f}"
        print(f"{key:<28}{cos:>9}{mad:>9}{r['norm_768']:>9.2f}{r['norm_dim']:>9.2f}  "
              f"{'yes' if r['pass'] else 'NO'}")
        failed += not r["pass"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
