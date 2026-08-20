from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image as PILImage
from pydicom.pixels import apply_modality_lut, apply_voi_lut

PREPROCESS_VERSION = "spine_preprocess_v1"
MASK_VERSION = "peripheral_mask_v1"


@dataclass(frozen=True)
class QCFeatures:
    width: int
    height: int
    saturation_fraction: float
    black_border_fraction: float
    blur_variance: float
    foreground_fraction: float
    aspect_ratio: float
    hard_failure: bool


@dataclass(frozen=True)
class PreprocessedImage:
    image: np.ndarray
    mask: np.ndarray
    qc: QCFeatures
    version: str = PREPROCESS_VERSION


def _to_float(dataset: Any) -> np.ndarray:
    pixels = np.asarray(dataset.pixel_array)
    if pixels.ndim != 2:
        raise ValueError("only single-frame 2D radiographs are supported")
    pixels = pixels.astype(np.float32)
    try:
        pixels = np.asarray(apply_modality_lut(pixels, dataset), dtype=np.float32)
    except (AttributeError, ValueError, TypeError):
        pixels = pixels.copy()
    used_window = False
    try:
        windowed = np.asarray(apply_voi_lut(pixels, dataset), dtype=np.float32)
        has_window = getattr(dataset, "WindowCenter", None) is not None and getattr(dataset, "WindowWidth", None) is not None
        if has_window and windowed.size and np.isfinite(windowed).all():
            pixels = windowed
            used_window = True
    except (AttributeError, ValueError, TypeError):
        pixels = pixels.copy()
    if str(getattr(dataset, "PhotometricInterpretation", "MONOCHROME2")) == "MONOCHROME1":
        pixels = np.max(pixels) - pixels
    finite = np.isfinite(pixels)
    if not finite.all():
        raise ValueError("pixel data contains non-finite values")
    lo, hi = (float(np.min(pixels)), float(np.max(pixels))) if used_window else np.percentile(pixels, [0.5, 99.5])
    if hi <= lo:
        raise ValueError("pixel data has no usable dynamic range")
    return np.clip((pixels - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _mask(image: np.ndarray) -> np.ndarray:
    height, width = image.shape
    mask = np.ones_like(image, dtype=bool)
    border_y, border_x = max(1, int(height * 0.03)), max(1, int(width * 0.03))
    mask[:border_y, :] = False
    mask[-border_y:, :] = False
    mask[:, :border_x] = False
    mask[:, -border_x:] = False
    # Suppress only very bright peripheral specks; central pixels are untouched.
    peripheral = np.zeros_like(mask)
    peripheral[: int(height * 0.18), :] = True
    peripheral[-int(height * 0.18) :, :] = True
    peripheral[:, : int(width * 0.12)] = True
    peripheral[:, -int(width * 0.12) :] = True
    mask &= ~(peripheral & (image > 0.995))
    return mask


def preprocess_array(image: np.ndarray, target_size: int = 518) -> PreprocessedImage:
    raw = np.asarray(image, dtype=np.float32)
    if raw.ndim != 2 or raw.size == 0:
        raise ValueError("expected non-empty 2D image")
    if not np.isfinite(raw).all():
        raise ValueError("non-finite image")
    lo, hi = np.percentile(raw, [0.5, 99.5])
    if hi <= lo:
        raise ValueError("pixel data has no usable dynamic range")
    normalized = np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
    h, w = normalized.shape
    scale = min(target_size / h, target_size / w)
    resized = PILImage.fromarray((normalized * 65535).astype(np.uint16)).resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), PILImage.Resampling.BILINEAR
    )
    canvas = np.full((target_size, target_size), float(np.median(normalized)), dtype=np.float32)
    arr = np.asarray(resized, dtype=np.float32) / 65535.0
    top, left = (target_size - arr.shape[0]) // 2, (target_size - arr.shape[1]) // 2
    canvas[top : top + arr.shape[0], left : left + arr.shape[1]] = arr
    mask = _mask(canvas)
    dy = np.diff(canvas, axis=0)
    dx = np.diff(canvas, axis=1)
    blur_variance = float(np.var(dx) + np.var(dy))
    border = np.concatenate((canvas[: max(1, target_size // 20), :].ravel(), canvas[-max(1, target_size // 20) :, :].ravel()))
    qc = QCFeatures(
        width=w,
        height=h,
        saturation_fraction=float(np.mean((raw <= lo) | (raw >= hi))),
        black_border_fraction=float(np.mean(border < 0.02)),
        blur_variance=blur_variance,
        foreground_fraction=float(np.mean(mask)),
        aspect_ratio=float(w / h),
        hard_failure=bool(w < 32 or h < 32 or w / h > 8 or h / w > 8 or np.mean(mask) < 0.05),
    )
    return PreprocessedImage(canvas, mask, qc)


def preprocess_dataset(dataset: Any, target_size: int = 518) -> PreprocessedImage:
    return preprocess_array(_to_float(dataset), target_size)
