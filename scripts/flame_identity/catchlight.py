"""Eye catchlight transfer (göz parıltısının köçürülməsi).

Real fotoda göz bəbəyində kiçik, kəskin ağ işıq nöqtəsi (catchlight) olur.
Swap-dan sonra bu nöqtə ya itir, ya da mənbə şəxsin gözünün işığı hədəfin
işığına uyğun gəlmir.  Nəticə "ölü baxış" və ya iki fərqli işıq mənbəyi
təəssüratıdır.

Bu modul catchlight-i model olmadan tapır:

* göz ətrafındakı ellips daxilində,
* yüksək parlaqlıq,
* aşağı doyum (ağ / neytral),
* kiçik sahə (bir neçə piksel).

Sonra hədəf kadrın catchlight maskəsini swap olunmuş gözlərə yumşaq alfa ilə
köçürür.  Göz bölgəsindən kənar piksel bit-exact qalır.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .gaze import LEFT_EYE, RIGHT_EYE, eye_region_mask
from .landmarks import validate_landmarks


def _as_u8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


@dataclass(frozen=True)
class Catchlight:
    """One detected specular highlight inside an eye."""

    side: str
    centroid: Tuple[float, float]
    area: int
    brightness: float
    mask: np.ndarray

    def as_dict(self) -> dict:
        return {
            "side": self.side,
            "centroid": [float(v) for v in self.centroid],
            "area": int(self.area),
            "brightness": float(self.brightness),
        }


def find_catchlights(
    image: np.ndarray,
    points68: Sequence[Sequence[float]],
    *,
    sides: Sequence[str] = ("right", "left"),
    threshold: float = 0.72,
    saturation_max: float = 0.42,
    contrast: float = 0.12,
    min_area: int = 2,
) -> List[Catchlight]:
    """Detect catchlights in the requested eyes.

    ``threshold`` is the absolute minimum value (0..1).  ``contrast`` requires a
    highlight to be brighter than the eye-region median by at least that much,
    which rejects uniformly bright skin inside the ellipse.
    """
    rgb = _as_u8_rgb(image)
    points = validate_landmarks(points68)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    value = hsv[:, :, 2] / 255.0
    chroma = hsv[:, :, 1] / 255.0

    catches: List[Catchlight] = []
    for side in sides:
        if side not in ("right", "left"):
            raise ValueError(f"unknown eye side {side!r}")
        region = eye_region_mask(
            points, rgb.shape[:2], sides=(side,), feather=0.0
        ) > 0
        if int(region.sum()) < 16:
            continue
        local = value[region]
        cut = max(float(threshold), float(np.median(local)) + float(contrast))
        bright = region & (value >= cut) & (chroma <= float(saturation_max))

        mask = (bright.astype(np.uint8) * 255)
        if int(mask.sum()) == 0:
            continue
        kernel = np.ones((2, 2), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        eye_area = int(region.sum())
        for index in range(1, count):
            area = int(stats[index, cv2.CC_STAT_AREA])
            if area < int(min_area) or area > max(4, eye_area // 3):
                continue
            component = (labels == index).astype(np.uint8) * 255
            catches.append(
                Catchlight(
                    side=side,
                    centroid=(float(centroids[index][0]), float(centroids[index][1])),
                    area=area,
                    brightness=float(value[labels == index].max()),
                    mask=component,
                )
            )
    return catches


def catchlight_mask(
    image: np.ndarray,
    points68: Sequence[Sequence[float]],
    *,
    sides: Sequence[str] = ("right", "left"),
    feather: float = 0.35,
    **kwargs,
) -> np.ndarray:
    """Union of all catchlight components as a soft ``uint8`` mask."""
    rgb = _as_u8_rgb(image)
    union = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for item in find_catchlights(rgb, points68, sides=sides, **kwargs):
        union = np.maximum(union, item.mask)
    if feather > 0 and int(union.max()) > 0:
        radius = max(1.0, float(feather) * 4.0)
        union = cv2.GaussianBlur(union, (0, 0), radius)
    return union


def transfer_catchlight(
    swapped: np.ndarray,
    reference: np.ndarray,
    points68: Sequence[Sequence[float]],
    *,
    strength: float = 1.0,
    feather: float = 0.35,
    suppress_source: bool = False,
    sides: Sequence[str] = ("right", "left"),
    color_order: str = "rgb",
) -> np.ndarray:
    """Copy the target frame's eye highlights onto the swapped eyes.

    ``suppress_source`` first dims a *different* catchlight already present in
    the swap (local low-pass blend) before drawing the target one; this avoids
    two competing highlights.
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

    points = validate_landmarks(points68)
    target_mask = catchlight_mask(
        target, points, sides=sides, feather=feather
    )
    if int(target_mask.max()) == 0:
        output = current
    else:
        if suppress_source:
            source_mask = catchlight_mask(
                current, points, sides=sides, feather=feather
            )
            if int(source_mask.max()) > 0:
                smoothed = cv2.GaussianBlur(current, (0, 0), 2.0)
                damp = (source_mask.astype(np.float32) / 255.0)[..., None] * 0.65
                current = np.clip(
                    current.astype(np.float32) * (1.0 - damp)
                    + smoothed.astype(np.float32) * damp,
                    0.0,
                    255.0,
                ).astype(np.uint8)

        alpha = (target_mask.astype(np.float32) / 255.0) * float(strength)
        alpha_3 = alpha[..., None]
        blended = (
            target.astype(np.float32) * alpha_3
            + current.astype(np.float32) * (1.0 - alpha_3)
        )
        output = np.where(
            alpha_3 > 0.0, blended + 0.5, current.astype(np.float32)
        )
        output = np.clip(output, 0.0, 255.0).astype(np.uint8)

    if color_order == "bgr":
        output = output[:, :, ::-1].copy()
    return output


@dataclass
class EyeCatchlightTransfer:
    """Refiner adapter for :func:`transfer_catchlight`."""

    # Catchlights are local highlights; face geometry is unchanged.
    moves_geometry = False

    strength: float = 1.0
    feather: float = 0.35
    suppress_source: bool = True
    color_order: str = "rgb"
    requires_68: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength must be in [0, 1]")
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")

    def __call__(
        self,
        image: np.ndarray,
        *,
        reference: np.ndarray,
        mask_points: Sequence[Sequence[float]],
        **_: object,
    ) -> np.ndarray:
        return transfer_catchlight(
            image,
            reference,
            mask_points,
            strength=self.strength,
            feather=self.feather,
            suppress_source=self.suppress_source,
            color_order=self.color_order,
        )


__all__ = [
    "Catchlight",
    "EyeCatchlightTransfer",
    "catchlight_mask",
    "find_catchlights",
    "transfer_catchlight",
]
