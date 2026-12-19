"""Foundation-model registry. Dimensions and recipes verified against the HF model cards and
ELF's inference/preprocess_patch_features (virchow2 2560 -> 1280 reduction happens inside ELF).

patch_dim = width of the h5 'features' we write; slide_dim = width of ELF features_dim, which
must equal mmf_tmb.proposed.data.BACKBONES[key]. All five FMs are 20X-native (0.5 um/px), which
matches the source tiles (tile256_mpp0.50); ELF's README says "10X" but the encoders themselves
are 0.5 mpp, so default target_mpp=0.5 (native). Confirm against ELF published embeddings on the
cluster before the full run.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FMSpec:
    key: str          # our store dir / BACKBONES key
    elf_flag: str     # ELF --feature-models flag
    hf_repo: str
    loader: str       # "timm" | "trident"
    input_px: int
    patch_dim: int
    slide_dim: int
    norm_mean: tuple[float, float, float]
    norm_std: tuple[float, float, float]
    resize_px: int
    recipe: str


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# Width of ELF's shared slide output `features` [1, 768] (the same attention pooled in the
# interpolated 768-d space) for every backbone; the concatenated 5-backbone vector is 3,840-d.
SLIDE_DIM_768 = 768

FM_SPECS: dict[str, FMSpec] = {
    "uni": FMSpec(
        "uni", "uni", "MahmoodLab/UNI", "timm", 224, 1024, 1024,
        _IMAGENET_MEAN, _IMAGENET_STD, 224,
        "timm.create_model('hf-hub:MahmoodLab/uni', pretrained=True, init_values=1e-5, "
        "dynamic_img_size=True); create_transform(resolve_data_config); model(x) -> [B,1024]",
    ),
    "conch": FMSpec(
        "conch", "conch_v1_5", "MahmoodLab/conchv1_5", "trident", 448, 768, 768,
        _IMAGENET_MEAN, _IMAGENET_STD, 448,
        "TRIDENT encoder_factory('conch_v15') (author-recommended); ViT-L/16 @448 + attentional "
        "pooler -> [B,768]; Resize448 BICUBIC + CenterCrop448 + ImageNet norm",
    ),
    "gigapath": FMSpec(
        "gigapath", "gigapath", "prov-gigapath/prov-gigapath", "timm", 224, 1536, 1536,
        _IMAGENET_MEAN, _IMAGENET_STD, 256,
        "timm.create_model('hf_hub:prov-gigapath/prov-gigapath', pretrained=True); "
        "Resize256 BICUBIC + CenterCrop224 + ImageNet norm; model(x) -> [B,1536]; 0.5 mpp",
    ),
    "virchow2": FMSpec(
        "virchow2", "virchow2", "paige-ai/Virchow2", "timm", 224, 2560, 1280,
        _IMAGENET_MEAN, _IMAGENET_STD, 224,
        "timm.create_model('hf-hub:paige-ai/Virchow2', pretrained=True, mlp_layer=SwiGLUPacked, "
        "act_layer=SiLU); out=model(x) [B,261,1280]; cat(out[:,0], out[:,5:].mean(1)) -> [B,2560]; "
        "ELF preprocess reduces 2560 -> 1280",
    ),
    "h0": FMSpec(
        "h0", "h0", "bioptimus/H-optimus-0", "timm", 224, 1536, 1536,
        (0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517), 224,
        "timm.create_model('hf-hub:bioptimus/H-optimus-0', pretrained=True, init_values=1e-5, "
        "dynamic_img_size=False); ToTensor + Normalize(H0 mean/std); model(x) -> [B,1536]; 0.5 mpp",
    ),
}


# Pretrained ELF slide encoder (luoxd96/ELF, GPL-3.0 weights). Every loader that touches this file
# must verify it against the pin below before use. Verified 2026-12-18 against the HF file.
ELF_SLIDE_ENCODER_REPO = "luoxd96/ELF"
ELF_SLIDE_ENCODER_FILE = "elf_slide_encoder.pth"
ELF_SLIDE_ENCODER_BYTES = 621629
ELF_SLIDE_ENCODER_SHA256 = "84464b4c83834f4b82df8e12b569c51af77e52a3d5010b8b4e2310431d5da23d"
