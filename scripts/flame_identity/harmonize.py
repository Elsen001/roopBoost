"""Colour / lighting harmonisation for a composited face region.

After a swap the pasted face carries the *source* photo's exposure and white
balance, while the neck, ears and background keep the target's.  Even a perfect
geometric fit then reads as "stuck on", because the seam is a lighting
discontinuity, not a shape one.

The correct reference is the target frame *before* the swap: the goal is to keep
the target's lighting, not to copy the surroundings.  Only the low-frequency
colour (LAB mean / standard deviation) is transferred, so all shading detail
inside the face survives::

    swapped = ...
    fixed = harmonize_colors(swapped, face_points, reference=target_frame)

A reference is required: with nothing to compare against there is no honest way
to tell "too bright" from "correct", and guessing from the surrounding pixels
drags the skin towards the background.

Anything heavier (learned relighting, diffusion refiner) plugs in through
:class:`Refiner` / :class:`CallableRefiner`; this module ships no model and does
not pretend to synthesise pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Sequence, runtime_checkable

import cv2
import numpy as np


@runtime_checkable
class Refiner(Protocol):
    """Anything that can post-process a composited image in place of a model."""

    def __call__(
        self,
        image: np.ndarray,
        *,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        **kwargs,
    ) -> np.ndarray:  # pragma: no cover - protocol definition
        ...


@dataclass
class CallableRefiner:
    """Adapter that turns any function into a :class:`Refiner`."""

    fn: Callable[..., np.ndarray]

    def __call__(self, image: np.ndarray, **kwargs) -> np.ndarray:
        return np.asarray(self.fn(image, **kwargs))


def mask_from_points(
    points: Sequence[Sequence[float]],
    shape: Sequence[int],
    feather: float = 0.08,
    dilation: float = 0.02,
) -> np.ndarray:
    """Soft ``uint8`` mask of the face polygon, feathered *inwards*.

    Feathering inwards (erode, then blur) keeps alpha at zero on the silhouette
    itself, so no skin is painted over the background.  ``feather`` and
    ``dilation`` are fractions of the face span, i.e. resolution independent.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    height, width = int(shape[0]), int(shape[1])
    span = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    if span < 4.0:
        raise ValueError("mask points are too small to describe a face")

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pts).astype(np.int32)), 255)

    if dilation > 0:
        radius = max(1, int(round(dilation * span)))
        mask = cv2.dilate(mask, np.ones((2 * radius + 1,) * 2, dtype=np.uint8))

    if feather > 0:
        feather_px = max(2, int(round(feather * span)))
        mask = cv2.erode(mask, np.ones((2 * feather_px + 1,) * 2, dtype=np.uint8))
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, feather_px / 2.5))
    return mask


def _to_lab(image: np.ndarray, color_order: str = "rgb") -> np.ndarray:
    if color_order not in ("rgb", "bgr"):
        raise ValueError(f"color_order must be 'rgb' or 'bgr', got {color_order!r}")
    img = np.asarray(image)
    if img.dtype != np.uint8:
        raise ValueError(f"expected uint8 image, got {img.dtype}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {img.shape}")
    code = cv2.COLOR_BGR2LAB if color_order == "bgr" else cv2.COLOR_RGB2LAB
    return cv2.cvtColor(img, code).astype(np.float32)


def _stats(
    lab: np.ndarray, selection: np.ndarray
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    values = lab[selection]
    if values.shape[0] < 16:
        return None
    return values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6)


def harmonize_colors(
    image: np.ndarray,
    mask_points: Optional[Sequence[Sequence[float]]] = None,
    *,
    mask: Optional[np.ndarray] = None,
    reference: np.ndarray,
    strength: float = 0.6,
    feather: float = 0.08,
    max_gain: float = 0.15,
    color_order: str = "rgb",
) -> np.ndarray:
    """Match the colour statistics of a region to ``reference`` (in LAB).

    ``reference`` must be the *same frame before the swap*.  That transfers the
    target's exposure / white balance onto the swapped face while keeping every
    shading detail inside the mask.

    A reference is mandatory on purpose: matching to the ring of pixels around
    the face instead (mostly hair and background) silently drags the skin towards
    the background colour, which is worse than doing nothing.

    ``color_order`` describes the channel order of both arrays: ``"rgb"``
    (Pillow / the pipeline) or ``"bgr"`` (OpenCV frames).  Swapping it by mistake
    does not crash -- it just corrects the wrong chromatic axis -- so state it
    explicitly in OpenCV pipelines.

    ``max_gain`` clamps how much the per-channel standard deviation may change
    (0.15 = +-15 %), which keeps a noisy reference from flattening the skin.
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if max_gain < 0:
        raise ValueError("max_gain must be >= 0")

    lab = _to_lab(image, color_order)
    if strength == 0.0:
        return np.asarray(image).copy()

    if mask is None:
        if mask_points is None:
            raise ValueError("pass mask_points or mask")
        mask = mask_from_points(mask_points, lab.shape, feather=feather)
    mask = np.asarray(mask)
    if mask.shape[:2] != lab.shape[:2]:
        raise ValueError("mask must match the image size")

    inner = mask > 127
    if inner.sum() < 16:
        raise ValueError("face mask is empty")

    current = _stats(lab, inner)
    if current is None:
        raise ValueError("face mask is empty")
    current_mean, current_std = current

    ref_lab = _to_lab(reference, color_order)
    if ref_lab.shape != lab.shape:
        raise ValueError("reference must have the same size as the image")
    target = _stats(ref_lab, inner)
    if target is None:
        return np.asarray(image).copy()
    target_mean, target_std = target

    gain = np.clip(
        target_std / current_std, 1.0 - max_gain, 1.0 + max_gain
    ).astype(np.float32)
    corrected = (lab - current_mean) * gain + target_mean

    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    back = cv2.COLOR_LAB2BGR if color_order == "bgr" else cv2.COLOR_LAB2RGB
    corrected_rgb = cv2.cvtColor(
        np.clip(corrected, 0.0, 255.0).astype(np.uint8), back
    ).astype(np.float32)

    # Composite in RGB, not LAB: where alpha is zero the output must be bit-exact
    # with the input, and a LAB round trip is not lossless (~1/255 per channel).
    img = np.asarray(image).astype(np.float32)
    blended = img * (1.0 - alpha) + corrected_rgb * alpha
    return np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)


@dataclass
class ColorHarmonizer:
    """Local relighting: keep the target's exposure on the swapped face.

    ``reference`` is the pre-swap frame, so the swapped face is pulled back to
    the target's lighting.  ``mask_points`` defaults to the plan's retargeted
    landmarks when used through :meth:`RetargetResult.refine`.
    """

    strength: float = 0.6
    feather: float = 0.08
    max_gain: float = 0.15
    color_order: str = "rgb"

    def __call__(
        self,
        image: np.ndarray,
        *,
        reference: np.ndarray,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        mask: Optional[np.ndarray] = None,
        **_: object,
    ) -> np.ndarray:
        return harmonize_colors(
            image,
            mask_points,
            mask=mask,
            reference=reference,
            strength=self.strength,
            feather=self.feather,
            max_gain=self.max_gain,
            color_order=self.color_order,
        )
