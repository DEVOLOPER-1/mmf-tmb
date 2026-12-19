"""Convert ELF slide-pooling output h5 to the per-slide .npy store(s).

ELF writes <fm>_elf/<slide_key>.h5 with:
  features_dim [1, C]  native width (uni 1024, conch 768, gigapath 1536, virchow2 1280, h0 1536)
  features     [1, 768] the same attention pooled in the interpolated 768-d space

--out-dir writes the features_dim npy store (<dir>/<fm>/<slide_key>.npy);
--out-dir-768 writes the features_768 store (same layout, 768 floats). Either or both may be
given. OUR backbone key is used (conch, not conch_v1_5), ready for embed_elf.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from mmf_tmb.elf_features.io import elf_dir_to_npy
from mmf_tmb.elf_features.specs import FM_SPECS, SLIDE_DIM_768


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--elf-dir", required=True, type=Path, help="ELF <fm>_elf output directory")
    ap.add_argument("--fm", required=True, choices=list(FM_SPECS))
    ap.add_argument("--out-dir", type=Path, default=None, help="features_dim npy store")
    ap.add_argument("--out-dir-768", type=Path, default=None, help="features_768 npy store")
    args = ap.parse_args()
    if args.out_dir is None and args.out_dir_768 is None:
        ap.error("give --out-dir, --out-dir-768, or both")
    spec = FM_SPECS[args.fm]
    if args.out_dir is not None:
        n = elf_dir_to_npy(args.elf_dir, spec.key, args.out_dir, spec.slide_dim)
        print(f"converted {n} ELF slides -> {args.out_dir / spec.key} (dim {spec.slide_dim})", flush=True)
    if args.out_dir_768 is not None:
        n = elf_dir_to_npy(args.elf_dir, spec.key, args.out_dir_768, SLIDE_DIM_768,
                           dataset="features")
        print(f"converted {n} ELF slides -> {args.out_dir_768 / spec.key} (dim {SLIDE_DIM_768})",
              flush=True)


if __name__ == "__main__":
    main()
