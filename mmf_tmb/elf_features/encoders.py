"""Tile-encoder adapters for the five ELF foundation models.

Concrete loaders follow the HF model-card recipes (specs.FMSpec.recipe). They import
torch/timm/trident lazily and need the gated weights + HF_TOKEN, so they are validated on the
cluster, not in the local unit tests. The data pipeline (specs/io/tiles) is testable without them.
"""
from __future__ import annotations

import numpy as np

from mmf_tmb.elf_features.specs import FM_SPECS, FMSpec


class TileEncoder:
    """Interface: load once, encode batches of uint8 RGB tiles -> [B, patch_dim] float32."""

    def __init__(self, spec: FMSpec, device: str = "cuda"):
        self.spec = spec
        self.device = device
        self._model = None
        self._transform = None

    def load(self):
        raise NotImplementedError

    def encode_batch(self, tiles_uint8: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _stack(self, tiles_uint8: np.ndarray):
        import torch
        from PIL import Image

        imgs = [Image.fromarray(t) for t in tiles_uint8]
        return torch.stack([self._transform(im) for im in imgs]).to(self.device)

    def _autocast(self):
        import torch

        if str(self.device).startswith("cuda"):
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        from contextlib import nullcontext

        return nullcontext()


class TimmEncoder(TileEncoder):
    """UNI, Prov-GigaPath, Virchow2, H-optimus-0 via timm hf-hub loaders."""

    def load(self):
        import timm
        import torch
        from timm.data import resolve_data_config
        from timm.data.transforms_factory import create_transform
        from torchvision import transforms

        key = self.spec.key
        if key == "uni":
            self._model = timm.create_model(
                "hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True
            )
            self._transform = create_transform(
                **resolve_data_config(self._model.pretrained_cfg, model=self._model)
            )
        elif key == "gigapath":
            self._model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
            self._transform = transforms.Compose([
                transforms.Resize(self.spec.resize_px, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(self.spec.input_px),
                transforms.ToTensor(),
                transforms.Normalize(self.spec.norm_mean, self.spec.norm_std),
            ])
        elif key == "virchow2":
            from timm.layers import SwiGLUPacked

            self._model = timm.create_model(
                "hf-hub:paige-ai/Virchow2", pretrained=True,
                mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU,
            )
            self._transform = create_transform(
                **resolve_data_config(self._model.pretrained_cfg, model=self._model)
            )
        elif key == "h0":
            self._model = timm.create_model(
                "hf-hub:bioptimus/H-optimus-0", pretrained=True,
                init_values=1e-5, dynamic_img_size=False,
            )
            self._transform = transforms.Compose([
                transforms.Resize(self.spec.input_px, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(self.spec.input_px),
                transforms.ToTensor(),
                transforms.Normalize(self.spec.norm_mean, self.spec.norm_std),
            ])
        else:
            raise ValueError(f"no timm recipe for {key!r}")
        self._model.to(self.device).eval()
        if str(self.device).startswith("cuda"):
            self._model = self._model.half()  # fp16 weights so all five fit one 20 GB MIG slice
        for p in self._model.parameters():
            p.requires_grad_(False)
        return self

    def _forward(self, x):
        import torch

        if self.spec.key == "virchow2":
            out = self._model(x)  # [B, 1+4+256, 1280]; tokens 1-4 are registers
            return torch.cat([out[:, 0], out[:, 5:].mean(1)], dim=-1)  # [B, 2560]
        return self._model(x)  # uni / gigapath / h0 -> [B, C]

    def encode_batch(self, tiles_uint8: np.ndarray) -> np.ndarray:
        import torch

        x = self._stack(tiles_uint8)
        with torch.inference_mode(), self._autocast():
            out = self._forward(x)
        return out.float().cpu().numpy().astype(np.float32)


class TridentEncoder(TileEncoder):
    """CONCH v1.5 via TRIDENT (author-recommended; handles the attentional pooler -> 768).

    TRIDENT's encoder interface varies by version; validated on the cluster. encode_image is
    preferred when present, else a direct forward.
    """

    def load(self):
        import torch
        from trident.patch_encoder_models import encoder_factory

        self._model = encoder_factory(model_name="conch_v15")
        self._model = self._model.to(self.device).eval()
        # CONCH v1.5's own eval_transforms (measured on the cluster: Resize448 BILINEAR +
        # CenterCrop448 + ToTensor + ImageNet norm, fp16). An earlier "CLIP-style" comment was wrong.
        self._transform = self._model.eval_transforms
        self._precision = getattr(self._model, "precision", torch.float16)
        print(f"[conch] TRIDENT conch_v15 on {self.device}, precision={self._precision}", flush=True)
        return self

    def encode_batch(self, tiles_uint8: np.ndarray) -> np.ndarray:
        import torch

        x = self._stack(tiles_uint8)
        with torch.inference_mode():
            if str(self.device).startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=self._precision):
                    out = self._model(x)
            else:
                out = self._model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.float().cpu().numpy().astype(np.float32)


def make_encoder(key: str, device: str = "cuda") -> TileEncoder:
    spec = FM_SPECS[key]
    cls = TridentEncoder if spec.loader == "trident" else TimmEncoder
    return cls(spec, device).load()


def encode_slide(encoder: TileEncoder, tiles_uint8: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
    """Encode a slide's tiles -> [N, patch_dim]."""
    if not tiles_uint8:
        raise ValueError("no tiles to encode")
    outs = []
    for i in range(0, len(tiles_uint8), batch_size):
        batch = np.stack(tiles_uint8[i : i + batch_size])
        outs.append(encoder.encode_batch(batch))
    return np.concatenate(outs, axis=0)
