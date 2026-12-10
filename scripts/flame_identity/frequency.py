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


def feature_region_mask(
    points: Sequence[Sequence[float]],
    shape: Sequence[int],
    *,
    padding: float = 0.04,
) -> Optional[np.ndarray]:
    """Mask of identity-defining edges (brows, eyes, lips) for iBUG-68 faces.

    Frequency separation must not transplant the *target's* brow / lash / lip
    edges 50/50 over the swap: two different faces have their feature edges in
    slightly different places, and mixing both reads as a second eyebrow or a
    doubled lip.  Pores and skin grain are unaffected because they live outside
    these polygons.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 2 and pts.shape[1] > 2:
        pts = pts[:, :2]
    pts = pts.reshape(-1, 2)
    if pts.shape[0] != 68:
        return None

    height, width = int(shape[0]), int(shape[1])
    span = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    if span < 4.0:
        return None

    mask = np.zeros((height, width), dtype=np.uint8)
    for indices in (
        range(17, 27),  # eyebrows
        range(36, 42),  # right eye
        range(42, 48),  # left eye
        range(48, 60),  # outer lips
        range(60, 68),  # inner lips
    ):
        polygon = np.round(pts[list(indices)]).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(polygon), 255)

    pad = int(round(float(padding) * span))
    if pad > 0:
        mask = cv2.dilate(mask, np.ones((2 * pad + 1,) * 2, dtype=np.uint8))
    return mask


def frequency_separation(
    swapped: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    *,
    sigma: float = 3.0,
    strength: float = 0.5,
    color_order: str = "rgb",
    protect_edges: bool = False,
    max_detail: float = 0.0,
    protect: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Replace the high-frequency layer of ``swapped`` with ``reference``'s.

    ``strength=0`` is a bit-exact no-op; ``1`` fully adopts the target texture.
    Values around ``0.4-0.7`` add pores without importing blemishes or noise.

    ``protect_edges=True`` damps the transfer where the target frame has a
    strong edge (brows, lash line, lip border, nostrils).  Without that guard
    the target's *identity-defining* edges are pasted 50/50 over the swap's own
    edges, which is precisely how a second eyebrow / doubled lip appears.
    ``max_detail`` additionally clamps the imported high-pass amplitude (in
    0-255 levels); pores survive, a hard brow edge does not.

    ``protect`` is an optional ``uint8`` mask (usually
    :func:`feature_region_mask`) where no target high frequency is imported at
    all.  :class:`FrequencySeparationRefiner` builds it from the 68 landmarks,
    which is the most direct guard against "two eyebrows / doubled lip".
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    if color_order not in ("rgb", "bgr"):
        raise ValueError("color_order must be 'rgb' or 'bgr'")
    if max_detail < 0.0:
        raise ValueError("max_detail must be >= 0")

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
        if max_detail > 0.0:
            high_target = np.clip(
                high_target, -float(max_detail), float(max_detail)
            )

        weight = np.full(current.shape[:2], float(strength), dtype=np.float32)
        if protect is not None:
            protected = np.asarray(protect)
            if protected.shape[:2] != current.shape[:2]:
                raise ValueError("protect mask must match the image size")
            # Keep the swap's own brows / lashes / lips; only skin texture is
            # imported there.
            weight[protected > 127] = 0.0
        if protect_edges:
            gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
            smooth = cv2.GaussianBlur(gray, (0, 0), 1.0)
            gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
            edges = cv2.magnitude(gx, gy)
            scale = max(float(np.percentile(edges, 95.0)), 1e-3)
            edge = np.clip(edges / scale, 0.0, 1.0)
            # 1.25x makes the suppression reach zero a little before the
            # strongest edge, so a brow line never survives at half strength.
            weight *= np.clip(1.0 - 1.25 * edge, 0.0, 1.0)

        mixed_high = (
            high_current * (1.0 - weight[..., None])
            + high_target * weight[..., None]
        )
        textured = low_current + mixed_high

        alpha = (
            (region.astype(np.float32) / 255.0) * weight
        )[..., None]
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
    protect_edges: bool = True
    max_detail: float = 18.0
    protect_features: bool = True
    # Colour/texture only: the face geometry is unchanged, so the swapper does
    # not need to re-detect landmarks after this stage.
    moves_geometry = False

    def __post_init__(self) -> None:
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength must be in [0, 1]")
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")
        if self.max_detail < 0.0:
            raise ValueError("max_detail must be >= 0")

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
        protect = None
        if mask is None:
            if mask_points is None:
                raise ValueError("pass mask_points or mask")
            mask = mask_from_points(
                mask_points, current.shape[:2], feather=self.feather
            )
            if self.protect_features:
                protect = feature_region_mask(
                    mask_points, current.shape[:2]
                )
        elif self.protect_features and mask_points is not None:
            protect = feature_region_mask(mask_points, current.shape[:2])
        return frequency_separation(
            current,
            reference,
            mask,
            sigma=self.sigma,
            strength=self.strength,
            color_order=self.color_order,
            protect_edges=self.protect_edges,
            max_detail=self.max_detail,
            protect=protect,
        )


__all__ = [
    "FrequencySeparationRefiner",
    "feature_region_mask",
    "frequency_separation",
    "high_pass",
    "low_pass",
    "split_frequencies",
]
