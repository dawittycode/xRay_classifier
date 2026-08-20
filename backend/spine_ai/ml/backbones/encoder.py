from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class FeatureSet:
    global_embedding: np.ndarray
    patch_embeddings: np.ndarray
    patch_mask: np.ndarray


class FeatureEncoder:
    identifier: str

    def extract(self, image: np.ndarray, mask: np.ndarray) -> FeatureSet:
        raise NotImplementedError


class TinyFunctionalEncoder(FeatureEncoder):
    """Deterministic CPU encoder used only for software tests and local demos."""

    identifier = "tiny_functional_test_encoder"

    def extract(self, image: np.ndarray, mask: np.ndarray) -> FeatureSet:
        image = np.asarray(image, dtype=np.float32)
        grid = 16
        patches: list[np.ndarray] = []
        valid: list[bool] = []
        for row in range(grid):
            for col in range(grid):
                y0, y1 = row * image.shape[0] // grid, (row + 1) * image.shape[0] // grid
                x0, x1 = col * image.shape[1] // grid, (col + 1) * image.shape[1] // grid
                tile = image[y0:y1, x0:x1]
                tile_mask = mask[y0:y1, x0:x1]
                if tile.size == 0:
                    continue
                gx = np.diff(tile, axis=1).mean() if tile.shape[1] > 1 else 0.0
                gy = np.diff(tile, axis=0).mean() if tile.shape[0] > 1 else 0.0
                vector = np.array(
                    [tile.mean(), tile.std(), tile.min(), tile.max(), gx, gy, float(row / grid), float(col / grid)],
                    dtype=np.float32,
                )
                vector = np.pad(vector, (0, 24), mode="wrap")
                vector /= max(float(np.linalg.norm(vector)), 1e-8)
                patches.append(vector)
                valid.append(bool(np.mean(tile_mask) > 0.2))
        patch_array = np.asarray(patches, dtype=np.float32)
        patch_mask = np.asarray(valid, dtype=bool)
        global_vector = np.array(
            [image[mask].mean(), image[mask].std(), image[mask].min(), image[mask].max(), np.mean(mask)],
            dtype=np.float32,
        )
        global_vector = np.pad(global_vector, (0, 27), mode="wrap")
        global_vector /= max(float(np.linalg.norm(global_vector)), 1e-8)
        return FeatureSet(global_vector, patch_array, patch_mask)


class DINOv2ViTS14Encoder(FeatureEncoder):
    """Offline standard DINOv2 ViT-S/14 feature extractor."""

    identifier = "dinov2_vits14"

    def __init__(self, manifest_path: Path):
        self.manifest_path = manifest_path
        self.asset_path = self._approved_asset()
        self.asset_sha256 = hashlib.sha256(self.asset_path.read_bytes()).hexdigest()
        self._model = None
        self._device = "cpu"

    def _approved_asset(self) -> Path:
        if not self.manifest_path.exists():
            raise RuntimeError("approved DINOv2 asset manifest is missing")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("backbone_id") != self.identifier or manifest.get("licence") != "Apache-2.0":
            raise RuntimeError("DINOv2 asset manifest is not approved")
        asset = Path(str(manifest.get("path", ""))).resolve()
        if not asset.is_file():
            raise RuntimeError("approved DINOv2 weight asset is unavailable")
        digest = hashlib.sha256(asset.read_bytes()).hexdigest()
        if digest != manifest.get("sha256"):
            raise RuntimeError("DINOv2 weight integrity check failed")
        return asset

    def extract(self, image: np.ndarray, mask: np.ndarray) -> FeatureSet:
        try:
            import torch
            import torch.nn.functional as functional
        except ImportError as exc:
            raise RuntimeError("PyTorch ML runtime is not installed") from exc
        if self._model is None:
            requested = os.environ.get("SPINE_DEVICE", "auto")
            self._device = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
            if self._device == "auto":
                self._device = "cpu"
            from spine_ai.ml.backbones.dinov2 import load_dinov2_vits14

            self._model = load_dinov2_vits14(self.asset_path, self._device)
        pixels = np.asarray(image, dtype=np.float32)
        if pixels.ndim != 2:
            raise ValueError("DINOv2 expects a preprocessed grayscale image")
        tensor = torch.from_numpy(pixels).unsqueeze(0).repeat(3, 1, 1).unsqueeze(0)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        tensor = ((tensor - mean) / std).to(self._device)
        with torch.inference_mode():
            global_token, patch_tokens = self._model.forward_features(tensor)
            global_token = functional.normalize(global_token, dim=-1)
            patch_tokens = functional.normalize(patch_tokens, dim=-1)
        grid = int(round(patch_tokens.shape[1] ** 0.5))
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
        patch_mask = functional.interpolate(mask_tensor, size=(grid, grid), mode="area").reshape(-1) > 0.2
        return FeatureSet(
            global_token[0].cpu().numpy().astype(np.float32),
            patch_tokens[0].cpu().numpy().astype(np.float32),
            patch_mask.cpu().numpy().astype(bool),
        )


def make_encoder(backbone_id: str, manifest_path: Path, test_backbone: str = "") -> FeatureEncoder:
    if test_backbone == "tiny" or backbone_id == "tiny_functional_test_encoder":
        return TinyFunctionalEncoder()
    if backbone_id == "dinov2_vits14":
        return DINOv2ViTS14Encoder(manifest_path)
    raise ValueError("backbone is not in the approved registry")
