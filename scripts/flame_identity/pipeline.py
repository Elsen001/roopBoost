"""High-level entry points.

Typical use::

    from scripts.flame_identity import retarget_identity_geometry

    result = retarget_identity_geometry(target_image, source_image, strength=0.6)
    result.image.save("normalised.png")
    print(result.report.improvement)

The intended place in a swap pipeline is *before* texture transfer: normalising
the target's own geometry toward the source identity means inswapper/LivePortrait
receives a face whose proportions already match, instead of fighting them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import cv2
import numpy as np
from PIL import Image

from .extractors import InsightFaceProvider, LandmarkProvider
from .flame import FlameFit, FlameModel, shape_from_flame
from .harmonize import Refiner
from .landmarks import shape_from_points, validate_landmarks
from .retarget import RetargetPlan, plan_retarget
from .tps import warp_image
from .types import MODES, FaceShape, LandmarksUnavailable, RetargetReport

ImageLike = Union[Image.Image, np.ndarray, str, Path]


def to_rgb_array(image: ImageLike) -> np.ndarray:
    """Normalise any image-like input to a contiguous ``uint8`` RGB array."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as handle:
            return np.asarray(handle.convert("RGB"), dtype=np.uint8)

    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"unsupported image shape {arr.shape}")

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(arr.max(initial=0)) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


@dataclass
class RetargetResult:
    image: Image.Image
    report: RetargetReport
    plan: RetargetPlan

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        self.image.save(path)
        return path

    def as_array(self) -> np.ndarray:
        return np.asarray(self.image)

    def refine(self, refiner: Refiner, **kwargs: Any) -> "RetargetResult":
        """Run a colour/relighting refiner over the result.

        ``mask_points`` defaults to the plan's retargeted landmarks, so a refiner
        such as :class:`~scripts.flame_identity.harmonize.ColorHarmonizer` only
        touches the face.  Pass ``mask_points=`` (or ``mask=``) to override.
        """
        mask_points = kwargs.pop("mask_points", self.plan.retargeted)
        refined = refiner(self.as_array(), mask_points=mask_points, **kwargs)
        return RetargetResult(
            Image.fromarray(np.asarray(refined)), self.report, self.plan
        )


def _json_payload(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_source_shape(
    source: Any,
    *,
    provider: Optional[LandmarkProvider] = None,
    face_index: int = 0,
    flame_model: Optional[FlameModel] = None,
    flame_model_path: Optional[str | Path] = None,
) -> FaceShape:
    """Obtain the identity descriptor from anything sensible.

    Accepted inputs: :class:`FaceShape`, ``(68, 2)`` landmarks, a ``FlameFit`` or
    a mapping with shape coefficients, a ``.json``/``.npz`` path, or an image
    (detected through ``provider``).
    """
    if isinstance(source, FaceShape):
        return source

    if isinstance(source, FlameFit):
        model = flame_model or FlameModel(flame_model_path)
        return shape_from_flame(model, source)

    if isinstance(source, Mapping):
        if "points" in source or "landmarks" in source:
            return shape_from_points(source.get("points", source.get("landmarks")))
        model = flame_model or FlameModel(flame_model_path)
        return shape_from_flame(model, FlameFit.from_mapping(source))

    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if not path.is_file():
            raise LandmarksUnavailable(f"source not found: {path}")
        if path.suffix == ".json":
            payload = _json_payload(path)
            if isinstance(payload, Mapping) and (
                "points" in payload or "landmarks" in payload
            ):
                return shape_from_points(
                    payload.get("points", payload.get("landmarks"))
                )
            model = flame_model or FlameModel(flame_model_path)
            return shape_from_flame(model, FlameFit.from_mapping(payload))
        model = flame_model or FlameModel(flame_model_path)
        return shape_from_flame(model, FlameFit.from_file(path))

    arr = np.asarray(source)
    if arr.ndim == 2 and arr.shape[0] == 68 and arr.shape[1] in (2, 3):
        return shape_from_points(arr)

    provider = provider or InsightFaceProvider(face_index=face_index)
    points = provider.detect(to_rgb_array(source))
    return shape_from_points(points)


def detect_landmarks(
    image: ImageLike,
    *,
    provider: Optional[LandmarkProvider] = None,
    face_index: int = 0,
    landmarks: Optional[Sequence[Sequence[float]]] = None,
) -> np.ndarray:
    """Landmarks for the face that will be modified."""
    if landmarks is not None:
        return validate_landmarks(landmarks)
    provider = provider or InsightFaceProvider(face_index=face_index)
    return validate_landmarks(provider.detect(to_rgb_array(image)))


def retarget_identity_geometry(
    image: ImageLike,
    source: Any,
    *,
    target_landmarks: Optional[Sequence[Sequence[float]]] = None,
    provider: Optional[LandmarkProvider] = None,
    face_index: int = 0,
    strength: float = 0.6,
    feather: float = 0.25,
    anchor_scale: float = 1.35,
    modes: Sequence[str] = MODES,
    flame_model: Optional[FlameModel] = None,
    flame_model_path: Optional[str | Path] = None,
) -> RetargetResult:
    """Warp the target face so its proportions move toward the source identity.

    ``strength`` 0 keeps the image untouched, 1 applies the full measured gap.
    Realistic range is 0.4-0.8: past that, hair, ears and background start to be
    dragged by the spline.
    """
    rgb = to_rgb_array(image)
    provider = provider or InsightFaceProvider(face_index=face_index)

    if not isinstance(source, FaceShape):
        source = extract_source_shape(
            source,
            provider=provider,
            face_index=face_index,
            flame_model=flame_model,
            flame_model_path=flame_model_path,
        )

    points = detect_landmarks(
        rgb, provider=provider, face_index=face_index, landmarks=target_landmarks
    )
    plan = plan_retarget(points, source, strength=strength, modes=modes)

    if plan.is_identity:
        return RetargetResult(Image.fromarray(rgb), plan.report, plan)

    warped = warp_image(
        rgb,
        src_points=plan.landmarks,
        dst_points=plan.retargeted,
        feather=feather,
        anchor_scale=anchor_scale,
    )
    return RetargetResult(Image.fromarray(warped), plan.report, plan)
