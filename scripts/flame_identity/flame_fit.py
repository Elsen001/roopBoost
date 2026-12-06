"""Avtomatik FLAME uyğunlaşdırması və baş bucağı (pose) qiymətləndirməsi.

``flame.FlameFit.from_file`` yalnız hazır ``.npz``/``.json`` faylını oxuyur —
istifadəçinin əlində belə fayl olmur.  Bu modul həmin faylı **şəkilin özündən**
hesablayır:

1. FAN-ın 68 nöqtəsi ilə neytral FLAME mesh-inin proyeksiyaları müqayisə olunur
   və ən kiçik qalığı verən **yaw / pitch** tapılır (kobud tor + dəqiqləşdirmə),
   roll isə similarity hizalanmasının fırlanmasından götürülür.
2. Həmin bucaqda şəkil əmsalları (β) qapalı formada həll olunur: proyeksiya
   β-yə görə xəttidir, ona görə ridge least squares kifayətdir.
3. Addımlar bir-iki dəfə təkrarlanır ki, β öz yaratdığı bucağı görsün.

Nəticə :class:`FlamePoseFit`-dir: ``fit`` (β), ``yaw``, ``pitch``, ``roll``.
Bucaqlar məhz "çətin bucaq" halı üçündür — profil üzdə mesh də həmin bucaqdan
proyeksiya olunur, əks halda warp yanlış istiqamətə çəkir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .flame import FlameFit, FlameModel
from .flame_warp import _rotation_matrix
from .landmarks import apply_similarity, similarity_fit, validate_landmarks

__all__ = [
    "FlamePoseFit",
    "estimate_head_pose",
    "fit_flame_identity",
    "landmark_basis",
]


@dataclass
class FlamePoseFit:
    """Nəticə: həndəsə əmsalları + baş bucağı."""

    fit: FlameFit
    yaw: float
    pitch: float
    roll: float
    residual: float = float("nan")

    def pose(self) -> Tuple[float, float, float]:
        return (self.yaw, self.pitch, self.roll)


def landmark_basis(
    model: FlameModel, n_shape: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """``(68, 3)`` neytral landmark-lar və onların β-yə görə törəmələri.

    İkinci massiv ``(68, 3, K)`` formasındadır: ``base + dirs @ β`` mesh-in
    həmin 68 nöqtəsini verir, yəni bütün mesh-i yenidən qurmağa ehtiyac yoxdur.
    """
    base = np.asarray(model.landmark_points(), dtype=np.float64)
    if base.shape != (68, 3):
        raise ValueError(f"FLAME modeli 68 landmark vermədi: {base.shape}")

    total = 0 if model.shapedirs is None else int(model.shapedirs.shape[1])
    k = total if n_shape is None else max(0, min(int(n_shape), total))
    if k == 0:
        return base, np.zeros(base.shape + (0,), dtype=np.float64)

    dirs = np.asarray(model.shapedirs, dtype=np.float64).reshape(
        model.n_vertices, 3, total
    )
    if model.landmark_faces is not None and model.landmark_barycentric is not None:
        corners = np.asarray(model.faces)[np.asarray(model.landmark_faces)]
        weights = np.asarray(model.landmark_barycentric, dtype=np.float64)
        out = np.zeros(base.shape + (k,), dtype=np.float64)
        for corner in range(3):
            out += weights[:, corner][:, None, None] * dirs[
                corners[:, corner], :, :k
            ]
        return base, out

    indices = model.landmark_indices()
    return base, dirs[indices, :, :k]


_Y_FLIP = np.array([1.0, -1.0])


def _project(points: np.ndarray, yaw: float, pitch: float, roll: float) -> np.ndarray:
    """3D mesh nöqtələrini şəkil koordinatlarına proyeksiya et (Y aşağı)."""
    rotated = np.asarray(points, dtype=np.float64) @ _rotation_matrix(
        yaw, pitch, roll
    ).T
    return rotated[:, :2] * _Y_FLIP


def _align_residual(
    projected: np.ndarray, target: np.ndarray
) -> Tuple[float, Optional[np.ndarray]]:
    try:
        scale, rot, shift = similarity_fit(projected, target)
    except ValueError:
        return float("inf"), None
    aligned = apply_similarity(projected, scale, rot, shift)
    residual = float(np.mean(np.linalg.norm(aligned - target, axis=1)))
    return residual, rot


def estimate_head_pose(
    points68: Sequence[Sequence[float]],
    *,
    model: Optional[FlameModel] = None,
    base: Optional[np.ndarray] = None,
    yaw_range: float = 80.0,
    pitch_limit: float = 35.0,
    coarse_step: float = 5.0,
) -> Tuple[float, float, float, float]:
    """68 nöqtədən baş bucağını (dərəcə) tap.

    ``model`` və ya əvvəlcədən hesablanmış ``base`` landmark-lar verilməlidir.
    Qaytarır ``(yaw, pitch, roll, residual)``; ``residual`` piksel ilə ifadə
    olunmur — nisbi qiymətdir, ancaq müqayisə üçündür.
    """
    target = validate_landmarks(points68)
    if base is None:
        if model is None:
            raise ValueError("model və ya base verilməlidir")
        base, _ = landmark_basis(model, n_shape=0)
    base = np.asarray(base, dtype=np.float64)

    best_residual = float("inf")
    best_yaw = 0.0
    best_pitch = 0.0
    for yaw in np.arange(-yaw_range, yaw_range + 1e-6, coarse_step):
        for pitch in np.arange(-pitch_limit, pitch_limit + 1e-6, 7.0):
            residual, _ = _align_residual(_project(base, yaw, pitch, 0.0), target)
            if residual < best_residual:
                best_residual, best_yaw, best_pitch = residual, float(yaw), float(pitch)

    yaw, pitch = best_yaw, best_pitch
    step_yaw, step_pitch = coarse_step / 2.0, 3.5
    while step_yaw > 0.5:
        improved = False
        for d_yaw, d_pitch in (
            (step_yaw, 0.0),
            (-step_yaw, 0.0),
            (0.0, step_pitch),
            (0.0, -step_pitch),
        ):
            candidate_yaw = float(np.clip(yaw + d_yaw, -yaw_range, yaw_range))
            candidate_pitch = float(
                np.clip(pitch + d_pitch, -pitch_limit, pitch_limit)
            )
            residual, _ = _align_residual(
                _project(base, candidate_yaw, candidate_pitch, 0.0), target
            )
            if residual < best_residual:
                best_residual = residual
                yaw, pitch = candidate_yaw, candidate_pitch
                improved = True
                break
        if not improved:
            step_yaw /= 2.0
            step_pitch /= 2.0

    residual, rot = _align_residual(_project(base, yaw, pitch, 0.0), target)
    if residual < best_residual:
        best_residual = residual
    roll = 0.0
    if rot is not None:
        roll = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
    return yaw, pitch, roll, best_residual


def fit_flame_identity(
    model: FlameModel,
    points68: Sequence[Sequence[float]],
    *,
    pose: Optional[Sequence[float]] = None,
    n_shape: int = 50,
    regularization: float = 0.05,
    beta_limit: float = 3.0,
    iterations: int = 3,
) -> FlamePoseFit:
    """68 nöqtəyə uyğun FLAME β əmsallarını və baş bucağını hesabla."""
    target = validate_landmarks(points68)
    base, dirs = landmark_basis(model, n_shape=n_shape)

    if pose is None:
        yaw, pitch, roll, _ = estimate_head_pose(points68, base=base)
    else:
        values = list(pose) + [0.0, 0.0, 0.0]
        yaw, pitch, roll = (float(v) for v in values[:3])

    beta = np.zeros(dirs.shape[2], dtype=np.float64)
    residual = float("nan")

    for _ in range(max(1, int(iterations))):
        rot = _rotation_matrix(yaw, pitch, roll)
        base_proj = (base @ rot.T)[:, :2] * _Y_FLIP
        dirs_proj = np.einsum("ljc,jk->lkc", dirs, rot)[:, :2, :] * _Y_FLIP[
            None, :, None
        ]
        proj = base_proj + dirs_proj @ beta

        residual, rotation = _align_residual(proj, target)
        if rotation is None:
            break
        scale, _, shift = similarity_fit(proj, target)
        constant = scale * (base_proj @ rotation.T) + shift
        jacobian = scale * np.einsum("jk,lkc->ljc", rotation, dirs_proj)
        jacobian = jacobian.reshape(-1, dirs.shape[2])
        rhs = (target - constant).reshape(-1)

        gram = jacobian.T @ jacobian
        # Nisbi damping: cərimə Gram matrisinin orta diaqonalına görə ölçülür,
        # ona görə mesh-in metrik vahidləri (santimetr) nəticəyə təsir etmir.
        damping = regularization * max(float(np.mean(np.diag(gram))), 1e-12)
        gram.flat[:: gram.shape[0] + 1] += damping
        try:
            beta = np.linalg.solve(gram, jacobian.T @ rhs)
        except np.linalg.LinAlgError:
            break
        beta = np.clip(beta, -beta_limit, beta_limit)

    return FlamePoseFit(
        fit=FlameFit(shape=beta),
        yaw=float(yaw),
        pitch=float(pitch),
        roll=float(roll),
        residual=float(residual),
    )


def auto_flame_fit(
    model: FlameModel,
    points68: Sequence[Sequence[float]],
    *,
    n_shape: int = 50,
    pose: Optional[Sequence[float]] = None,
) -> FlamePoseFit:
    """Qısa yol: bucaq + β bir çağırışda."""
    return fit_flame_identity(model, points68, pose=pose, n_shape=n_shape)
