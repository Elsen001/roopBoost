"""Direct FLAME 3D shape warping (10 nisbətdən daha çoxu).

``flame.shape_from_flame`` yalnız on ölçüsüz nisbət çıxarır və
``plan_retarget`` həmin nisbətləri hədəfə doğru həll edir.  Bu fayl FLAME
mesh-inin **bütün 68 landmarkını** birbaşa hədəfə köçürür:

1. FLAME β əmsalları ilə neytral (və ya ifadəli) mesh qurulur,
2. 3D landmark-lar yaw / pitch / roll ilə proyeksiya olunur,
3. mənbə landmark-ları hədəfə similarity ilə hizalanır,
4. qalan fərq TPS üçün hədəf yerdəyişməsi kimi istifadə olunur.

Nəticə :class:`~scripts.flame_identity.retarget.RetargetPlan`-dır, yəni
``warp_image``, ``warp_points`` və ``TemporalSmoother`` ilə eyni şəkildə
işlədilir.  Model faylı yoxdursa heç nə endirilmir.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .flame import FlameFit, FlameModel
from .landmarks import validate_landmarks
from .retarget import RetargetPlan, plan_retarget_to_landmarks
from .tps import warp_image


def _rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Rz(roll) @ Ry(yaw) @ Rx(pitch) in degrees."""
    yaw_r, pitch_r, roll_r = np.radians([yaw, pitch, roll])
    cx, sx = np.cos(pitch_r), np.sin(pitch_r)
    cy, sy = np.cos(yaw_r), np.sin(yaw_r)
    cz, sz = np.cos(roll_r), np.sin(roll_r)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def flame_landmarks_2d(
    model: FlameModel,
    fit: FlameFit,
    *,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    use_expression: bool = False,
) -> np.ndarray:
    """Project the fitted FLAME 68 landmarks to a front-facing 2D set.

    The result is only defined up to scale / translation; the caller aligns it
    to the target face, so no camera intrinsics are needed.
    """
    if not isinstance(fit, FlameFit):
        fit = FlameFit.from_mapping(fit)  # type: ignore[arg-type]
    points = model.landmark_points(
        shape=fit.shape,
        expression=fit.expression if use_expression else None,
    )
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (68, 3):
        raise ValueError(f"expected 68 3D landmarks, got {points.shape}")
    centred = points - points.mean(axis=0)
    rotated = centred @ _rotation_matrix(yaw, pitch, roll).T
    # FLAME metrikası Y-oxunu yuxarı sayır, şəkil koordinatları isə aşağı;
    # çevirməsək similarity hizalanması heç vaxt oturmayacaq (residual ~190px).
    return rotated[:, :2] * np.array([1.0, -1.0])


def plan_retarget_from_flame(
    target_landmarks: Sequence[Sequence[float]],
    model: FlameModel,
    fit: FlameFit,
    *,
    strength: float = 0.6,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    use_expression: bool = False,
    max_displacement: float = 0.15,
) -> RetargetPlan:
    """Build a full-landmark retarget plan from a FLAME identity fit."""
    target = validate_landmarks(target_landmarks)
    source = flame_landmarks_2d(
        model,
        fit,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        use_expression=use_expression,
    )
    return plan_retarget_to_landmarks(
        target,
        source,
        strength=strength,
        max_displacement=max_displacement,
    )


def retarget_image_to_flame(
    image_rgb: np.ndarray,
    target_landmarks: Sequence[Sequence[float]],
    model: FlameModel,
    fit: FlameFit,
    *,
    strength: float = 0.6,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    use_expression: bool = False,
    feather: float = 0.25,
    anchor_scale: float = 1.35,
) -> Tuple[np.ndarray, RetargetPlan]:
    """Warp a face image toward the FLAME identity and return the plan."""
    plan = plan_retarget_from_flame(
        target_landmarks,
        model,
        fit,
        strength=strength,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        use_expression=use_expression,
    )
    warped = warp_image(
        image_rgb,
        plan.landmarks,
        plan.retargeted,
        feather=feather,
        anchor_scale=anchor_scale,
    )
    return warped, plan


__all__ = [
    "flame_landmarks_2d",
    "plan_retarget_from_flame",
    "retarget_image_to_flame",
]
