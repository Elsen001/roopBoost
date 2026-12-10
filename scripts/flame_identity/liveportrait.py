"""LivePortrait adapter (mimika və baş bucağı → swap).

LivePortrait bir mənbə portretini hərəkət edən "driving" kadrına uyğun
canlandırır: göz qırpımı, gülüş, qaş qalxması və baş bucağı driving-dən gəlir,
identity isə source-dan qalır.  Face swap zəncirində bu, swap-dan **sonra**
işləməlidir:

``target frame → HyperSwap-256 → LivePortrait(driving=target frame) → refiner``

Bu modul model ağırlıqları daşımır; istənilən LivePortrait pipeline-ını
``Refiner`` interfeysinə sarır və əlavə olaraq model-siz baş bucağı / ifadə
ölçüləri verir (keyfiyyət qapısı, loq və test üçün)::

    adapter = LivePortraitAdapter(pipe)
    animated = adapter.animate(swapped_rgb, driving=target_rgb,
                               mask_points=points)

    pose = estimate_head_pose(points)      # yaw / pitch / roll
    expr = expression_signature(points)    # mouth_open, smile, eye_open, ...
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

from .gaze import eye_openness
from .harmonize import mask_from_points
from .landmarks import validate_landmarks
from .mouth import mouth_openness


def _as_u8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"expected HxWx3 image, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[:, :, :3])


@dataclass(frozen=True)
class HeadPose:
    """Approximate head rotation in degrees (model-free, 68 landmarks)."""

    yaw: float
    pitch: float
    roll: float

    def as_dict(self) -> dict:
        return {
            "yaw": float(self.yaw),
            "pitch": float(self.pitch),
            "roll": float(self.roll),
        }


def estimate_head_pose(points68: Sequence[Sequence[float]]) -> HeadPose:
    """Estimate yaw / pitch / roll from landmark geometry.

    This is intentionally a *geometric* estimate, not a 3DMM fit: it is stable
    on a single frame, needs no camera intrinsics and is good enough for
    logging, quality gating and deciding when a profile view should be skipped.
    """
    points = validate_landmarks(points68)
    right_eye = points[36:42].mean(axis=0)
    left_eye = points[42:48].mean(axis=0)
    interocular = float(np.linalg.norm(left_eye - right_eye))
    if interocular < 1e-6:
        raise ValueError("degenerate eye distance")
    eye_mid = 0.5 * (right_eye + left_eye)
    nose = points[30]
    mouth_mid = 0.5 * (points[48] + points[54])

    roll = float(
        np.degrees(np.arctan2(left_eye[1] - right_eye[1], left_eye[0] - right_eye[0]))
    )
    yaw = float(
        np.clip(
            np.degrees(np.arctan2(nose[0] - eye_mid[0], interocular * 0.45)),
            -75.0,
            75.0,
        )
    )
    above = max(float(nose[1] - eye_mid[1]), 1e-6)
    below = max(float(mouth_mid[1] - nose[1]), 1e-6)
    pitch = float(np.clip((below / above - 1.0) * 35.0, -60.0, 60.0))
    return HeadPose(yaw=yaw, pitch=pitch, roll=roll)


@dataclass(frozen=True)
class ExpressionSignature:
    """Small, scale-free expression descriptor for one frame."""

    mouth_open: float
    smile: float
    eye_open: float
    brow_raise: float

    def vector(self) -> np.ndarray:
        return np.asarray(
            [self.mouth_open, self.smile, self.eye_open, self.brow_raise],
            dtype=np.float64,
        )

    def as_dict(self) -> dict:
        return {
            "mouth_open": float(self.mouth_open),
            "smile": float(self.smile),
            "eye_open": float(self.eye_open),
            "brow_raise": float(self.brow_raise),
        }


def expression_signature(points68: Sequence[Sequence[float]]) -> ExpressionSignature:
    points = validate_landmarks(points68)
    right_eye = points[36:42].mean(axis=0)
    left_eye = points[42:48].mean(axis=0)
    interocular = max(float(np.linalg.norm(left_eye - right_eye)), 1e-6)
    mouth_width = float(np.linalg.norm(points[48] - points[54]))
    eye_right, eye_left = eye_openness(points)
    brow_mid = 0.5 * (points[19:22].mean(axis=0) + points[22:25].mean(axis=0))
    eye_mid = 0.5 * (right_eye + left_eye)
    brow_raise = float(np.linalg.norm(brow_mid - eye_mid) / interocular)
    return ExpressionSignature(
        mouth_open=float(mouth_openness(points)),
        smile=float(mouth_width / interocular),
        eye_open=float(0.5 * (eye_right + eye_left)),
        brow_raise=brow_raise,
    )


def expression_distance(
    a: ExpressionSignature, b: ExpressionSignature
) -> float:
    """Weighted L1 distance; ``0`` means identical expression."""
    weights = np.asarray([1.5, 1.0, 1.0, 0.5], dtype=np.float64)
    return float(np.sum(np.abs(a.vector() - b.vector()) * weights))


def _extract_image(result: Any) -> np.ndarray:
    images = getattr(result, "images", result)
    if isinstance(images, (list, tuple)):
        if not images:
            raise ValueError("LivePortrait pipeline returned no images")
        images = images[0]
    if isinstance(images, dict):
        for key in ("image", "images", "output", "result"):
            if key in images:
                images = images[key]
                break
    if hasattr(images, "convert"):
        images = images.convert("RGB")
    return _as_u8_rgb(np.asarray(images))


@dataclass
class LivePortraitAdapter:
    """Wrap a LivePortrait-style pipeline as an image-to-image animator.

    ``pipeline`` must accept a source image and a driving image.  Both keyword
    (``source_image=`` / ``driving_image=``) and positional call styles are
    supported; ``pipeline_kwargs`` carries model-specific options.
    """

    pipeline: Callable[..., Any]
    call_style: str = "keywords"
    source_key: str = "source_image"
    driving_key: str = "driving_image"
    pass_reference: bool = False
    reference_key: str = "reference_image"
    pipeline_kwargs: Mapping[str, Any] = field(default_factory=dict)
    feather: float = 0.08
    color_order: str = "rgb"

    def __post_init__(self) -> None:
        if not callable(self.pipeline):
            raise TypeError("LivePortraitAdapter expects a callable pipeline")
        if self.call_style not in ("keywords", "positional"):
            raise ValueError("call_style must be 'keywords' or 'positional'")
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")

    def animate(
        self,
        image: np.ndarray,
        *,
        driving: Optional[np.ndarray] = None,
        reference: Optional[np.ndarray] = None,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        if driving is None:
            raise ValueError("LivePortrait needs a driving frame")
        source = _as_u8_rgb(image)
        if self.color_order == "bgr":
            source = source[:, :, ::-1].copy()
        driving_rgb = _as_u8_rgb(driving)
        if self.color_order == "bgr":
            driving_rgb = driving_rgb[:, :, ::-1].copy()

        call_kwargs = dict(self.pipeline_kwargs)
        call_kwargs.update(kwargs)
        call_kwargs.pop("mask_points", None)

        from PIL import Image

        source_pil = Image.fromarray(source)
        driving_pil = Image.fromarray(driving_rgb)
        if self.call_style == "positional":
            result = self.pipeline(source_pil, driving_pil, **call_kwargs)
        else:
            call_kwargs.setdefault(self.source_key, source_pil)
            call_kwargs.setdefault(self.driving_key, driving_pil)
            if reference is not None and self.pass_reference:
                ref = _as_u8_rgb(reference)
                if self.color_order == "bgr":
                    ref = ref[:, :, ::-1].copy()
                call_kwargs.setdefault(self.reference_key, Image.fromarray(ref))
            result = self.pipeline(**call_kwargs)

        animated = _extract_image(result)
        if animated.shape[:2] != source.shape[:2]:
            animated = cv2.resize(
                animated,
                (source.shape[1], source.shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )

        if mask_points is not None:
            mask = mask_from_points(
                mask_points, source.shape[:2], feather=self.feather
            )
            alpha = (mask.astype(np.float32) / 255.0)[..., None]
            animated = np.where(
                alpha > 0.0,
                animated.astype(np.float32) * alpha
                + source.astype(np.float32) * (1.0 - alpha)
                + 0.5,
                source.astype(np.float32),
            )
            animated = np.clip(animated, 0.0, 255.0).astype(np.uint8)

        if self.color_order == "bgr":
            animated = animated[:, :, ::-1].copy()
        return animated


@dataclass
class LivePortraitRefiner(LivePortraitAdapter):
    """Use LivePortrait as the final refiner in a swap pipeline.

    In a video swap the natural driving frame is the target's own pre-swap
    frame: it carries the real expression and head pose while the swapped face
    supplies identity.  Set ``use_reference_as_driving=False`` to require an
    explicit ``driving=`` keyword instead.
    """

    # LivePortrait re-crops and re-aligns the head; the returned face can sit a
    # few pixels away from the input landmarks.  Re-detect before the next stage.
    moves_geometry = True

    use_reference_as_driving: bool = True

    def __call__(
        self,
        image: np.ndarray,
        *,
        reference: Optional[np.ndarray] = None,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        driving: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        if driving is None and self.use_reference_as_driving:
            driving = reference
        if driving is None:
            return np.asarray(image).copy()
        return self.animate(
            image,
            driving=driving,
            reference=reference,
            mask_points=mask_points,
            **kwargs,
        )


__all__ = [
    "ExpressionSignature",
    "HeadPose",
    "LivePortraitAdapter",
    "LivePortraitRefiner",
    "estimate_head_pose",
    "expression_distance",
    "expression_signature",
]
