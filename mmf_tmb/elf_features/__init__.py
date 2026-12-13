"""ELF tile-feature extraction: 5 foundation-model encoders, patch h5 IO, slide conversion.

ELF slide pooling (lilab-stanford/ELF, GPL, run outside this repo) consumes per-slide h5 of
tile patch features (dataset 'features', [N, C]). This package builds those h5 files with our
own HF-encoder adapters (MIT repo, no GPL code copied), then converts ELF's features_dim output
to the per-slide .npy store that scripts/embed_elf.py assembles into the patient parquet.
"""
from mmf_tmb.elf_features.specs import FM_SPECS, FMSpec

__all__ = ["FM_SPECS", "FMSpec"]
