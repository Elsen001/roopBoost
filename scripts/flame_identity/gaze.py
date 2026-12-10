"""Göz baxışı (gaze lock) və göz qırpma fazasının qorunması.

Swap-dan sonra göz bəbəyi cüzi yayına bilər: mənbə şəxsin baxışı hədəfin
baxışına uyğun gəlmir, refiner isə bəbəyi hər kadrda bir az fərqli çəkir.
Gözlər qırpılanda daha pis olur -- mənbədə açıq göz varsa, hədəfin bağlı
göz qapağının üzərinə açıq göz swap olunur.

Bu modul 68 nöqtədən göz açıqlığını (blink skoru) və iris ofsetini (gaze)
ölçür.  Lazım olduqda orijinal hədəf kadrından göz bölgəsini geri qaytarır::

    lock = GazeLock(blink_threshold=0.6, drift_threshold=0.25)
    fixed = lock(swapped_rgb, reference=target_rgb, mask_points=points,
                 iris=iris_points, reference_iris=target_iris)

Yalnız qırpılan və ya baxışı sürüşən göz qorunur; açıq və düz baxan göz
toxunulmaz qalır (maskadan kənar piksellər bit-exact).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from .landmarks import validate_landmarks


RIGHT_EYE = tuple(range(36, 42))
LEFT_EYE = tuple(range(42, 48))

IrisLike = Union[
    np.ndarray,
    Sequence[Sequence[float]],
    Dict[str, Sequence[float]],
]


# --------------------------------------------------------------------------- #
# eye geometry
# --------------------------------------------------------------------------- #
def _eye_ratio(points: np.ndarray, indices: Sequence[int]) -> float:
    pts = points[list(indices)]
    width = float(np.linalg.norm(pts[0] - pts[3]))  # outer corner -> inner corner
    upper = float(np.linalg.norm(pts[1] - pts[5]))
    lower = float(np.linalg.norm(pts[2] - pts[4]))
    return (0.5 * (upper + lower)) / max(width, 1e-9)


def eye_openness(points68: Sequence[Sequence[float]]) -> Tuple[float, float]:
    """``(right, left)`` eye opening ratio (height / width)."""
    points = validate_landmarks(points68)
    return _eye_ratio(points, RIGHT_EYE), _eye_ratio(points, LEFT_EYE)


def blink_scores(
    points68: Sequence[Sequence[float]], *, open_ratio: float = 0.32
) -> Tuple[float, float]:
    """``(right, left)`` blink score in ``0..1`` (1 = fully closed)."""
    if open_ratio <= 0.0:
        raise ValueError("open_ratio must be positive")
    right, left = eye_openness(points68)
    return (
        float(np.clip(1.0 - right / open_ratio, 0.0, 1.0)),
        float(np.clip(1.0 - left / open_ratio, 0.0, 1.0)),
    )


def blink_score(
    points68: Sequence[Sequence[float]], *, open_ratio: float = 0.32
) -> float:
    """Mean blink score of both eyes (convenience scalar)."""
    right, left = blink_scores(points68, open_ratio=open_ratio)
    return float(0.5 * (right + left))


def is_blink(
    points68: Sequence[Sequence[float]],
    *,
    threshold: float = 0.6,
    open_ratio: float = 0.32,
) -> bool:
    return blink_score(points68, open_ratio=open_ratio) >= threshold


def eye_centres(points68: Sequence[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
    points = validate_landmarks(points68)
    return points[list(RIGHT_EYE)].mean(axis=0), points[list(LEFT_EYE)].mean(axis=0)


# --------------------------------------------------------------------------- #
# iris / gaze
# --------------------------------------------------------------------------- #
def _normalise_iris(iris: Optional[IrisLike]) -> Optional[Dict[str, np.ndarray]]:
    if iris is None:
        return None
    if isinstance(iris, dict):
        result: Dict[str, np.ndarray] = {}
        for key in ("right", "left"):
            if key in iris:
                point = np.asarray(iris[key], dtype=np.float64).reshape(-1)
                if point.size < 2:
                    raise ValueError(f"iris[{key!r}] must be a 2D point")
                result[key] = point[:2]
        if len(result) != 2:
            raise ValueError("iris dict must contain 'right' and 'left'")
        return result

    arr = np.asarray(iris, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size < 2:
            raise ValueError("iris point must have two coordinates")
        # A single point is ambiguous: apply it to both eyes.
        point = arr[:2]
        return {"right": point.copy(), "left": point.copy()}
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"unsupported iris shape {arr.shape}")
    if arr.shape[0] >= 478:  # MediaPipe FaceMesh with iris refinement
        return {"right": arr[468, :2].copy(), "left": arr[473, :2].copy()}
    if arr.shape[0] == 2:
        return {"right": arr[0, :2].copy(), "left": arr[1, :2].copy()}
    if arr.shape[0] >= 10:  # 5 points per eye: [centre, boundary...]
        return {"right": arr[0, :2].copy(), "left": arr[5, :2].copy()}
    raise ValueError(
        "iris must be a (2, 2) array, a MediaPipe 478-point set, or a dict"
    )


def gaze_offset(
    eye_points: Sequence[Sequence[float]], iris_centre: Sequence[float]
) -> np.ndarray:
    """Iris position inside the eye box, normalised to ``[-1, 1]`` per axis."""
    pts = np.asarray(eye_points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 3:
        raise ValueError("an eye needs at least three points")
    iris = np.asarray(iris_centre, dtype=np.float64).reshape(-1)
    if iris.size < 2:
        raise ValueError("iris centre must have two coordinates")

    low = pts.min(axis=0)
    high = pts.max(axis=0)
    centre = 0.5 * (low + high)
    half = np.maximum(0.5 * (high - low), 1e-6)
    offset = (iris[:2] - centre) / half
    return np.clip(offset, -1.5, 1.5)


def gaze_offsets(
    points68: Sequence[Sequence[float]], iris: Optional[IrisLike] = None
) -> Optional[Dict[str, np.ndarray]]:
    """Normalised right/left iris offsets, or ``None`` without iris data."""
    centres = _normalise_iris(iris)
    if centres is None:
        return None
    points = validate_landmarks(points68)
    return {
        "right": gaze_offset(points[list(RIGHT_EYE)], centres["right"]),
        "left": gaze_offset(points[list(LEFT_EYE)], centres["left"]),
    }


def gaze_drift(
    reference_points: Sequence[Sequence[float]],
    swapped_points: Sequence[Sequence[float]],
    reference_iris: Optional[IrisLike],
    swapped_iris: Optional[IrisLike],
) -> float:
    """Largest change of normalised iris offset between reference and swap."""
    ref = gaze_offsets(reference_points, reference_iris)
    cur = gaze_offsets(swapped_points, swapped_iris)
    if ref is None or cur is None:
        return 0.0
    return float(
        max(
            np.linalg.norm(ref[key] - cur[key])
            for key in ("right", "left")
        )
    )


# --------------------------------------------------------------------------- #
# eye masks and locking
# --------------------------------------------------------------------------- #
def eye_region_mask(
    points68: Sequence[Sequence[float]],
    shape: Sequence[int],
    *,
    sides: Sequence[str] = ("right", "left"),
    feather: float = 0.05,
    padding: float = 0.45,
) -> np.ndarray:
    """Union of soft ellipses around the requested eyes (covers lids too)."""
    points = validate_landmarks(points68)
    height, width = int(shape[0]), int(shape[1])
    mask = np.zeros((height, width), dtype=np.uint8)

    mapping = {"right": RIGHT_EYE, "left": LEFT_EYE}
    for side in sides:
        if side not in mapping:
            raise ValueError(f"unknown eye side {side!r}")
        pts = points[list(mapping[side])]
        low = pts.min(axis=0)
        high = pts.max(axis=0)
        centre = 0.5 * (low + high)
        axes = (
            max(1, int(round(0.5 * (high[0] - low[0]) * (1.0 + padding)))),
            max(1, int(round(0.5 * (high[1] - low[1]) * (1.0 + 2.0 * padding)))),
        )
        cv2.ellipse(
            mask,
            (int(round(centre[0])), int(round(centre[1]))),
            axes,
            0.0,
            0.0,
            360.0,
            255,
            -1,
        )

    if feather > 0:
        span = float(max(np.ptp(points[:, 0]), np.ptp(points[:, 1])))
        radius = max(1.0, feather * span)
        mask = cv2.GaussianBlur(mask, (0, 0), radius / 2.5)
    return mask


def lock_eyes(
    swapped: np.ndarray,
    reference: np.ndarray,
    points68: Sequence[Sequence[float]],
    *,
    sides: Sequence[str] = ("right", "left"),
    feather: float = 0.05,
    padding: float = 0.45,
    strength: float = 1.0,
    color_order: str = "rgb",
) -> np.ndarray:
    """Copy the original eye region back onto the swap."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    current = np.asarray(swapped)
    base = np.asarray(reference)
    if current.shape != base.shape:
        raise ValueError(
            f"swapped and reference differ in size: {current.shape} vs {base.shape}"
        )
    if current.dtype != np.uint8 or base.dtype != np.uint8:
        current = np.clip(current, 0, 255).astype(np.uint8)
        base = np.clip(base, 0, 255).astype(np.uint8)

    mask = eye_region_mask(
        points68, current.shape[:2], sides=sides, feather=feather, padding=padding
    )
    alpha = (mask.astype(np.float32) / 255.0) * float(strength)
    if current.ndim == 3:
        alpha = alpha[..., None]
    blended = base.astype(np.float32) * alpha + current.astype(np.float32) * (1.0 - alpha)
    output = np.where(alpha > 0.0, blended + 0.5, current.astype(np.float32))
    return np.clip(output, 0.0, 255.0).astype(np.uint8)


@dataclass
class GazeLock:
    """Refiner that restores eyes during blinks or when the gaze drifts.

    Parameters
    ----------
    blink_threshold:
        Blink score (0..1) above which the eye is taken from the target frame.
        The score is computed from the *target* landmarks, not the source.
    drift_threshold:
        Maximum allowed change of normalised iris offset.  Requires ``iris`` and
        ``reference_iris``; without them gaze is not evaluated.
    always:
        Lock both eyes on every call (useful for a very strong identity match).
    open_ratio:
        Eye opening (height / width) considered fully open; see
        :func:`blink_scores`.
    """

    # Pixels inside the eye region change; the face itself does not move.
    moves_geometry = False

    blink_threshold: float = 0.6
    drift_threshold: float = 0.25
    open_ratio: float = 0.32
    feather: float = 0.05
    padding: float = 0.45
    strength: float = 1.0
    always: bool = False
    color_order: str = "rgb"

    #: Eye indices are iBUG-68; the integrator can skip this refiner when the
    #: detector only reports 106-point landmarks.
    requires_68 = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.blink_threshold <= 1.0:
            raise ValueError("blink_threshold must be in [0, 1]")
        if self.drift_threshold < 0.0:
            raise ValueError("drift_threshold must be >= 0")
        if self.open_ratio <= 0.0:
            raise ValueError("open_ratio must be positive")
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength must be in [0, 1]")
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")

    def _locked_sides(
        self,
        points68: Sequence[Sequence[float]],
        iris: Optional[IrisLike],
        reference_iris: Optional[IrisLike],
        reference_points: Optional[Sequence[Sequence[float]]],
    ) -> Tuple[str, ...]:
        if self.always:
            return ("right", "left")

        right_blink, left_blink = blink_scores(
            points68, open_ratio=self.open_ratio
        )
        sides = []
        if right_blink >= self.blink_threshold:
            sides.append("right")
        if left_blink >= self.blink_threshold:
            sides.append("left")
        if sides:
            return tuple(sides)

        if iris is not None and reference_iris is not None:
            ref_points = reference_points if reference_points is not None else points68
            drift = gaze_drift(ref_points, points68, reference_iris, iris)
            if drift >= self.drift_threshold:
                return ("right", "left")
        return ()

    def __call__(
        self,
        image: np.ndarray,
        *,
        reference: np.ndarray,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        reference_points: Optional[Sequence[Sequence[float]]] = None,
        iris: Optional[IrisLike] = None,
        reference_iris: Optional[IrisLike] = None,
        **_: object,
    ) -> np.ndarray:
        points = reference_points if reference_points is not None else mask_points
        if points is None:
            raise ValueError("GazeLock needs mask_points (68 landmarks)")
        points = validate_landmarks(points)

        sides = self._locked_sides(points, iris, reference_iris, reference_points)
        if not sides:
            return np.asarray(image).copy()

        current = np.asarray(image)
        base = np.asarray(reference)
        if self.color_order == "bgr":
            current = current[:, :, ::-1].copy()
            base = base[:, :, ::-1].copy()
        output = lock_eyes(
            current,
            base,
            points,
            sides=sides,
            feather=self.feather,
            padding=self.padding,
            strength=self.strength,
        )
        if self.color_order == "bgr":
            output = output[:, :, ::-1].copy()
        return output
