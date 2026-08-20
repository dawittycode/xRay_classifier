from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def load_dinov2_vits14(weights_path: Path, device: str) -> Any:
    """Load the standard offline DINOv2 ViT-S/14 state dict without network access."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - depends on production ML extra
        raise RuntimeError("PyTorch ML runtime is not installed") from exc

    class PatchEmbed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Conv2d(3, 384, kernel_size=14, stride=14)

        def forward(self, value):
            return self.proj(value).flatten(2).transpose(1, 2)

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = 6
            self.scale = (384 // self.num_heads) ** -0.5
            self.qkv = nn.Linear(384, 384 * 3, bias=True)
            self.proj = nn.Linear(384, 384, bias=True)

        def forward(self, value):
            batch, tokens, channels = value.shape
            qkv = self.qkv(value).reshape(batch, tokens, 3, self.num_heads, channels // self.num_heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            attention = (q * self.scale) @ k.transpose(-2, -1)
            attention = attention.softmax(dim=-1)
            return self.proj((attention @ v).transpose(1, 2).reshape(batch, tokens, channels))

    class Mlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(384, 1536, bias=True)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(1536, 384, bias=True)

        def forward(self, value):
            return self.fc2(self.act(self.fc1(value)))

    class LayerScale(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gamma = nn.Parameter(torch.ones(384) * 1e-5)

        def forward(self, value):
            return value * self.gamma

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(384, eps=1e-6)
            self.attn = Attention()
            self.ls1 = LayerScale()
            self.norm2 = nn.LayerNorm(384, eps=1e-6)
            self.mlp = Mlp()
            self.ls2 = LayerScale()

        def forward(self, value):
            value = value + self.ls1(self.attn(self.norm1(value)))
            return value + self.ls2(self.mlp(self.norm2(value)))

    class DinoVisionTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_embed = PatchEmbed()
            self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
            self.mask_token = nn.Parameter(torch.zeros(1, 384))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1370, 384))
            self.blocks = nn.ModuleList([Block() for _ in range(12)])
            self.norm = nn.LayerNorm(384, eps=1e-6)
            self.head = nn.Identity()

        def _positional_encoding(self, height: int, width: int):
            patch_positions = self.pos_embed[:, 1:]
            source_size = int(math.sqrt(patch_positions.shape[1]))
            target_h, target_w = height // 14, width // 14
            if source_size == target_h == target_w:
                return self.pos_embed
            positions = patch_positions.reshape(1, source_size, source_size, 384).permute(0, 3, 1, 2)
            positions = torch.nn.functional.interpolate(
                positions, size=(target_h, target_w), mode="bicubic", align_corners=False
            )
            positions = positions.permute(0, 2, 3, 1).reshape(1, target_h * target_w, 384)
            return torch.cat((self.pos_embed[:, :1], positions), dim=1)

        def forward_features(self, value):
            tokens = self.patch_embed(value)
            cls = self.cls_token.expand(tokens.shape[0], -1, -1)
            tokens = torch.cat((cls, tokens), dim=1)
            tokens = tokens + self._positional_encoding(value.shape[-2], value.shape[-1])
            for block in self.blocks:
                tokens = block(tokens)
            tokens = self.norm(tokens)
            return tokens[:, 0], tokens[:, 1:]

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "teacher"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise RuntimeError("approved DINOv2 asset is not a state dictionary")
    prefixes = ("module.", "backbone.", "teacher.backbone.")
    state: dict[str, Any] = {}
    for key, value in checkpoint.items():
        clean = str(key)
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if clean.startswith(prefix):
                    clean = clean[len(prefix) :]
                    changed = True
        state[clean] = value
    model = DinoVisionTransformer()
    incompatible = model.load_state_dict(state, strict=False)
    critical_missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith("head.") and key not in {"mask_token"}
    ]
    if critical_missing:
        raise RuntimeError("approved DINOv2 state dictionary is incompatible")
    model.eval().to(device)
    return model
