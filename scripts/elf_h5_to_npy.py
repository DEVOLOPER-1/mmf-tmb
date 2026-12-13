"""Convert ELF slide-pooling output (features_dim h5) to the per-slide .npy store.

ELF writes <fm>_elf/<slide_key>.h5 with features_dim [1, C]. This writes <out-dir>/<key>/<slide_key>.npy
using OUR backbone key (conch, not conch_v1_5) and the native slide width, ready for embed_elf.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from mmf_tmb.elf_features.io import elf_dir_to_npy
from mmf_tmb.elf_features.specs import FM_SPECS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--elf-dir", required=True, type=Path, help="ELF <fm>_elf output directory")
    ap.add_argument("--fm", required=True, choices=list(FM_SPECS))
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    spec = FM_SPECS[args.fm]
    n = elf_dir_to_npy(args.elf_dir, spec.key, args.out_dir, spec.slide_dim)
    print(f"converted {n} ELF slides -> {args.out_dir / spec.key} (dim {spec.slide_dim})", flush=True)


if __name__ == "__main__":
    main()
