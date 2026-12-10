"""Laplacian pyramid (multiband) blending for the face seam.

Adi alpha / feather maska iki problem yaradır: sərhəd ya kəskin görünür, ya da
"kölgəli halo" verir.  Səbəb odur ki, bütün tezliklər eyni enli keçidlə
qarışdırılır -- halbuki ümumi işıq/rəng (aşağı tezlik) geniş zona boyunca
yumşaq, dəri teksturası (yüksək tezlik) isə kəskin keçməlidir.

Multiband blending maskanı Gaussian piramidasına, təsvirləri Laplacian
piramidasına ayırır və hər səviyyəni öz maskası ilə qarışdırır::

    fixed = multiband_blend(swapped, target, mask)

``PyramidBlender`` eyni əməliyyatı ``Refiner`` kimi təqdim edir, ona görə
``FaceCropRefiner`` və ya ``RetargetResult.refine`` ilə birbaşa işlədilə bilər.
Maskadan kənar piksellər həmişə bit-exact olaraq fondan götürülür.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np

from .harmonize import mask_from_points


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _as_float(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"expected HxW or HxWxC image, got {arr.shape}")
    if arr.dtype == np.uint8:
        return arr.astype(np.float32)
    return arr.astype(np.float32)


def _up(image: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """``pyrUp`` and force the exact target size (odd sizes drift otherwise)."""
    up = cv2.pyrUp(image)
    target = (int(shape[1]), int(shape[0]))
    if up.shape[:2] != (target[1], target[0]):
        up = cv2.resize(up, target, interpolation=cv2.INTER_LINEAR)
    return up


def default_levels(
    shape: Sequence[int], *, min_size: int = 8, max_levels: int = 8
) -> int:
    """Number of pyramid reductions that keeps the top level >= ``min_size``."""
    smallest = int(min(shape[0], shape[1]))
    levels = 0
    while levels < max_levels and smallest // 2 >= int(min_size):
        smallest //= 2
        levels += 1
    return max(1, levels)


def gaussian_pyramid(image: np.ndarray, levels: int) -> List[np.ndarray]:
    """``[image, down(image), ...]`` with ``levels + 1`` entries."""
    if levels < 0:
        raise ValueError("levels must be >= 0")
    pyramid = [_as_float(image)]
    for _ in range(int(levels)):
        pyramid.append(cv2.pyrDown(pyramid[-1]))
    return pyramid


def laplacian_pyramid(image: np.ndarray, levels: int) -> List[np.ndarray]:
    """High-pass bands plus the final low-pass residual."""
    gaussian = gaussian_pyramid(image, levels)
    laplacian: List[np.ndarray] = []
    for index in range(int(levels)):
        up = _up(gaussian[index + 1], gaussian[index].shape)
        laplacian.append(gaussian[index] - up)
    laplacian.append(gaussian[-1])
    return laplacian


def collapse_laplacian(pyramid: Sequence[np.ndarray]) -> np.ndarray:
    """Reconstruct a float image from a Laplacian pyramid."""
    if not pyramid:
        raise ValueError("empty pyramid")
    current = np.asarray(pyramid[-1], dtype=np.float32)
    for level in reversed(pyramid[:-1]):
        level = np.asarray(level, dtype=np.float32)
        current = _up(current, level.shape) + level
    return current


def _mask_float(mask: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    region = np.asarray(mask)
    if region.ndim == 3:
        region = region[:, :, 0]
    if region.ndim != 2:
        raise ValueError(f"mask must be HxW, got {region.shape}")
    if region.shape[:2] != tuple(shape[:2]):
        raise ValueError("mask must match the image size")
    if region.dtype == np.uint8:
        return region.astype(np.float32) / 255.0
    return np.clip(region.astype(np.float32), 0.0, 1.0)


# --------------------------------------------------------------------------- #
# public blending
# --------------------------------------------------------------------------- #
def cover_changed_region(
    foreground: np.ndarray,
    background: np.ndarray,
    *,
    base_mask: Optional[np.ndarray] = None,
    threshold: int = 6,
    grow: float = 0.02,
) -> np.ndarray:
    """Mask that covers every pixel the foreground actually changed.

    A landmark hull only covers the eyes/nose/mouth region.  A swapper repaints
    the whole face -- jaw, cheeks, forehead -- so feeding a hull to
    :func:`multiband_blend` makes the background (the *target* face) win over
    the outer swap and the identity silently reverts.  Union the hull with the
    pixels that really differ, then close/dilate small holes.  The mask stays
    binary on purpose: the multiband pyramid provides the smoothing.
    """
    fg = np.asarray(foreground)
    bg = np.asarray(background)
    if fg.shape != bg.shape:
        raise ValueError(
            f"foreground and background differ in size: {fg.shape} vs {bg.shape}"
        )
    diff = cv2.absdiff(fg, bg)
    if diff.ndim == 3:
        diff = diff.max(axis=2)
    changed = np.where(diff > int(threshold), 255, 0).astype(np.uint8)

    if base_mask is None:
        mask = changed
    else:
        base = np.asarray(base_mask)
        if base.ndim == 3:
            base = base[:, :, 0]
        if base.shape[:2] != changed.shape[:2]:
            raise ValueError("base_mask must match the image size")
        mask = np.maximum(base.astype(np.uint8), changed)

    if int(changed.max()) == 0:
        return mask

    ys, xs = np.nonzero(changed)
    span = float(max(int(xs.max()) - int(xs.min()), int(ys.max()) - int(ys.min()), 1))
    radius = max(2, min(int(round(float(grow) * span)), 24))
    kernel = np.ones((2 * radius + 1,) * 2, dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, kernel)
    # Do NOT blur here.  ``multiband_blend`` already feathers every frequency
    # band; pre-blurring turned the alpha into a wide ramp, so the coarsest band
    # mixed the *target* face's lighting deep inside the swapped face and
    # undid the refiner / relight work (visible as a halo around the face).
    return mask


def multiband_blend(
    foreground: np.ndarray,
    background: np.ndarray,
    mask: np.ndarray,
    *,
    levels: Optional[int] = None,
    min_size: int = 8,
) -> np.ndarray:
    """Blend ``foreground`` over ``background`` using a multiband mask.

    ``mask`` is ``uint8`` (0/255) or float (0..1).  Low frequencies cross the
    seam over a wide region, high frequencies stay sharp; pixels where the mask
    is zero are copied from ``background`` bit-exactly.
    """
    fg = _as_float(foreground)
    bg = _as_float(background)
    if fg.shape != bg.shape:
        raise ValueError(
            f"foreground and background differ in size: {fg.shape} vs {bg.shape}"
        )
    alpha = _mask_float(mask, fg.shape[:2])

    count = default_levels(fg.shape[:2], min_size=min_size) if levels is None else int(levels)
    if count < 1:
        raise ValueError("levels must be >= 1")

    fg_pyramid = laplacian_pyramid(fg, count)
    bg_pyramid = laplacian_pyramid(bg, count)
    mask_pyramid = gaussian_pyramid(alpha, count)

    blended: List[np.ndarray] = []
    for fg_level, bg_level, mask_level in zip(
        fg_pyramid, bg_pyramid, mask_pyramid
    ):
        if fg_level.ndim == 3:
            alpha_level = mask_level[:, :, None]
        else:
            alpha_level = mask_level
        blended.append(fg_level * alpha_level + bg_level * (1.0 - alpha_level))

    result = collapse_laplacian(blended)
    result = np.clip(result + 0.5, 0.0, 255.0).astype(np.uint8)

    # Guarantee bit-exact background outside the mask even after float geometry.
    keep = alpha > 0.0
    if fg.ndim == 3:
        keep = keep[:, :, None]
    result = np.where(keep, result, np.asarray(background, dtype=np.uint8))
    return np.ascontiguousarray(result)


def pyramid_blend(
    foreground: np.ndarray,
    background: np.ndarray,
    *,
    mask_points: Optional[Sequence[Sequence[float]]] = None,
    mask: Optional[np.ndarray] = None,
    feather: float = 0.08,
    levels: Optional[int] = None,
    min_size: int = 8,
) -> np.ndarray:
    """Build a feathered mask (if needed) and multiband-blend two images."""
    if mask is None:
        if mask_points is None:
            raise ValueError("pass mask_points or mask")
        mask = mask_from_points(
            mask_points, np.asarray(foreground).shape[:2], feather=feather
        )
    return multiband_blend(
        foreground, background, mask, levels=levels, min_size=min_size
    )


@dataclass
class PyramidBlender:
    """Refiner that composites the swap with a Laplacian pyramid seam.

    ``reference`` is the target frame *before* the swap and acts as the
    background; ``mask_points`` defaults to the face landmarks.  Use it as the
    final compositor instead of (or after) a plain alpha blend.
    """

    feather: float = 0.08
    levels: Optional[int] = None
    min_size: int = 8
    color_order: str = "rgb"

    def __post_init__(self) -> None:
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")
        if self.levels is not None and self.levels < 1:
            raise ValueError("levels must be >= 1 or None")

    def __call__(
        self,
        image: np.ndarray,
        *,
        reference: Optional[np.ndarray] = None,
        background: Optional[np.ndarray] = None,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        mask: Optional[np.ndarray] = None,
        **_: object,
    ) -> np.ndarray:
        base = reference if reference is not None else background
        if base is None:
            raise ValueError("PyramidBlender needs reference= (the target frame)")
        if mask_points is None and mask is None:
            raise ValueError("PyramidBlender needs mask_points or mask")
        return pyramid_blend(
            image,
            base,
            mask_points=mask_points,
            mask=mask,
            feather=self.feather,
            levels=self.levels,
            min_size=self.min_size,
        )
