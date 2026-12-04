"""Frequency separation (tezlik ayrımı) ilə dəri teksturası.

128px swapper və ya yumşaq restorer dərini "plastik" edir: məsamələr,
xırda qırışlar və dəri qeyri-bərabərliyi itir.  Ağır diffusion refiner hər
kadrda bahalıdır və temporal titrəmə gətirir.

Frequency separation iki tezliyə ayırır:

* **aşağı tezlik** -- üzün rəngi, işığı və böyük kölgələri (swap-dan gəlir),
* **yüksək tezlik** -- məsamə, tük, xırda tekstura (hədəf kadrından götürülür).

Yalnız yüksək tezlik dəyişdirildiyi üçün identity və işıq qorunur, dəri isə
hədəfin kamera imzasına uyğunlaşır.  Maska xaricində heç bir piksel dəyişmir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from .harmonize import mask_from_points


def _as_u8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def low_pass(image: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Gaussian low-frequency layer as ``float32``."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return cv2.GaussianBlur(
        _as_u8_rgb(image).astype(np.float32), (0, 0), float(sigma)
    )


def high_pass(image: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Zero-mean high-frequency layer as ``float32`` (``image - low``)."""
    source = _as_u8_rgb(image).astype(np.float32)
    return source - low_pass(source, sigma=sigma)


def split_frequencies(
    image: np.ndarray, sigma: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(low, high)`` float layers whose sum reconstructs ``image``."""
    source = _as_u8_rgb(image).astype(np.float32)
    low = cv2.GaussianBlur(source, (0, 0), float(sigma))
    return low, source - low


def frequency_separation(
    swapped: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    *,
    sigma: float = 3.0,
    strength: float = 0.5,
    color_order: str = "rgb",
) -> np.ndarray:
    """Replace the high-frequency layer of ``swapped`` with ``reference``'s.

    ``strength=0`` is a bit-exact no-op; ``1`` fully adopts the target texture.
    Values around ``0.4-0.7`` add pores without importing blemishes or noise.
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    if color_order not in ("rgb", "bgr"):
        raise ValueError("color_order must be 'rgb' or 'bgr'")

    current = _as_u8_rgb(swapped)
    target = _as_u8_rgb(reference)
    if current.shape != target.shape:
        raise ValueError("swapped and reference must have the same size")
    if color_order == "bgr":
        current = current[:, :, ::-1].copy()
        target = target[:, :, ::-1].copy()

    region = np.asarray(mask)
    if region.shape[:2] != current.shape[:2]:
        raise ValueError("mask must match the image size")
    if strength <= 0.0 or int(region.max()) == 0:
        output = current
    else:
        low_current, high_current = split_frequencies(current, sigma=sigma)
        _, high_target = split_frequencies(target, sigma=sigma)
        mixed_high = high_current * (1.0 - float(strength)) + high_target * float(
            strength
        )
        textured = low_current + mixed_high

        alpha = (region.astype(np.float32) / 255.0)[..., None]
        blended = (
            current.astype(np.float32) * (1.0 - alpha)
            + textured * alpha
        )
        output = np.where(
            alpha > 0.0, blended + 0.5, current.astype(np.float32)
        )
        output = np.clip(output, 0.0, 255.0).astype(np.uint8)

    if color_order == "bgr":
        output = output[:, :, ::-1].copy()
    return output


@dataclass
class FrequencySeparationRefiner:
    """Refiner adapter that transplants target skin texture onto the swap."""

    sigma: float = 3.0
    strength: float = 0.5
    feather: float = 0.08
    color_order: str = "rgb"

    def __post_init__(self) -> None:
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength must be in [0, 1]")
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")

    def __call__(
        self,
        image: np.ndarray,
        *,
        reference: Optional[np.ndarray] = None,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        mask: Optional[np.ndarray] = None,
        **_: object,
    ) -> np.ndarray:
        if reference is None:
            raise ValueError("FrequencySeparationRefiner needs a reference frame")
        current = _as_u8_rgb(image)
        if mask is None:
            if mask_points is None:
                raise ValueError("pass mask_points or mask")
            mask = mask_from_points(
                mask_points, current.shape[:2], feather=self.feather
            )
        return frequency_separation(
            current,
            reference,
            mask,
            sigma=self.sigma,
            strength=self.strength,
            color_order=self.color_order,
        )


__all__ = [
    "FrequencySeparationRefiner",
    "frequency_separation",
    "high_pass",
    "low_pass",
    "split_frequencies",
]
