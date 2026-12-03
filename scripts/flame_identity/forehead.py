"""Alın / saç xətti üçün genişləndirilmiş mesh və retargetinq.

68 nöqtəli iBUG şablonu qaşlarda bitir: alın hündürlüyü və gicgah bölgəsi
üzərində heç bir kontrol nöqtəsi yoxdur.  Ona görə ``plan_retarget`` yalnız
çənə/gicgah həndəsəsini dəyişir, alın isə TPS-in ekstrapolyasiyasına qalır və
ya yerində sayır, ya da sürüşür.

Bu modul iki mənbəyi dəstəkləyir:

* **MediaPipe 468-nöqtəli FaceMesh** -- alın, saç xətti və gicgahlar üçün real
  kontrol nöqtələri (``MediaPipeFaceMesh``, lazy import, model endirmir);
* **sintetik alın qövsü** -- mesh olmadıqda qaş xəttindən yuxarı həndəsi qövs.

Hər iki halda əlavə nöqtələr mövcud retargetinqin *affine* komponenti ilə
hərəkət etdirilir, sonra ``warp_image``-a verilir::

    plan = plan_retarget_with_forehead(points68, source_shape, mesh=mesh)
    warped = warp_with_forehead(image, plan)

Yeni nöqtələr 68-lik planı dəyişmir; ``ForeheadPlan.landmarks`` və
``ForeheadPlan.retargeted`` sadəcə 68 + K nöqtə qaytarır.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .landmarks import face_span, shape_from_points, validate_landmarks
from .retarget import RetargetPlan, plan_retarget
from .tps import warp_image
from .types import FaceShape


#: Canonical MediaPipe FaceMesh indices covering the forehead, hairline and
#: temples.  The 468-point topology is stable; override with ``indices=`` if a
#: different mesh is used.
FOREHEAD_MESH_INDICES: Tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454,  # hairline arc
    151, 9, 8,                                   # centre forehead
    107, 66, 105, 336, 296, 334,                 # just above the brows
    127, 234, 93, 323, 361, 288,                 # temples
)


class FaceMeshUnavailable(RuntimeError):
    """Raised when MediaPipe FaceMesh is requested but cannot run."""


class MeshProvider:
    """Protocol-like base: anything that returns ``(N, 2)`` mesh points."""

    def detect(self, image_rgb: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


@dataclass
class ArrayMeshProvider:
    """Static mesh, useful for tests and pre-computed geometry."""

    points: np.ndarray

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] not in (2, 3):
            raise ValueError(f"mesh must be (N, 2) or (N, 3), got {pts.shape}")
        self.points = pts[:, :2].copy()

    def detect(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.points.copy()


class MediaPipeFaceMesh:
    """Lazy MediaPipe FaceMesh wrapper (468 points, optional iris refinement).

    MediaPipe is *optional*: importing this class never imports it, and
    :attr:`available` reports whether it can run.  No model file is downloaded
    by this repository; MediaPipe ships its own graph.
    """

    def __init__(
        self,
        *,
        static_image_mode: bool = True,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
    ) -> None:
        self.static_image_mode = bool(static_image_mode)
        self.max_num_faces = int(max_num_faces)
        self.refine_landmarks = bool(refine_landmarks)
        self.min_detection_confidence = float(min_detection_confidence)
        self._mesh = None

    @property
    def available(self) -> bool:
        try:
            import mediapipe  # noqa: F401
        except Exception:
            return False
        return True

    def _ensure(self):
        if self._mesh is not None:
            return self._mesh
        try:
            import mediapipe as mp
        except Exception as exc:  # pragma: no cover - environment dependent
            raise FaceMeshUnavailable(
                "mediapipe is not installed; use ArrayMeshProvider or the "
                "synthetic forehead arc"
            ) from exc
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=self.static_image_mode,
            max_num_faces=self.max_num_faces,
            refine_landmarks=self.refine_landmarks,
            min_detection_confidence=self.min_detection_confidence,
        )
        return self._mesh

    def detect(self, image_rgb: np.ndarray) -> np.ndarray:
        mesh = self._ensure()
        image = np.asarray(image_rgb)
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        height, width = image.shape[:2]
        result = mesh.process(np.ascontiguousarray(image))
        faces = getattr(result, "multi_face_landmarks", None)
        if not faces:
            raise FaceMeshUnavailable("MediaPipe found no face")
        landmarks = faces[0].landmark
        points = np.array(
            [[lm.x * width, lm.y * height] for lm in landmarks],
            dtype=np.float64,
        )
        return points

    def detect_or_none(self, image_rgb: np.ndarray) -> Optional[np.ndarray]:
        try:
            return self.detect(image_rgb)
        except FaceMeshUnavailable:
            return None


# --------------------------------------------------------------------------- #
# forehead control points
# --------------------------------------------------------------------------- #
def mesh_forehead_points(
    mesh: Sequence[Sequence[float]],
    *,
    points68: Optional[Sequence[Sequence[float]]] = None,
    indices: Sequence[int] = FOREHEAD_MESH_INDICES,
    max_points: Optional[int] = None,
) -> np.ndarray:
    """Select forehead / hairline control points from a mesh.

    If the requested indices do not exist in ``mesh`` (a non-MediaPipe mesh, or
    a truncated test mesh), the function falls back to every mesh point above
    the eyebrow line.  ``points68`` supplies that eyebrow line; without it the
    top 20 % of the mesh is used.
    """
    pts = np.asarray(mesh, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(f"mesh must be (N, 2) or (N, 3), got {pts.shape}")
    pts = pts[:, :2]

    chosen: Optional[np.ndarray] = None
    valid = [int(i) for i in indices if 0 <= int(i) < len(pts)]
    if len(valid) == len(indices):
        chosen = pts[valid]
    else:
        if points68 is not None:
            brow = validate_landmarks(points68)
            brow_y = float(np.mean(brow[17:27, 1]))
            top = brow_y
        else:
            top = float(np.percentile(pts[:, 1], 20.0))
        selected = pts[pts[:, 1] < top]
        if selected.size == 0:
            selected = pts[np.argsort(pts[:, 1])[: max(3, len(pts) // 10)]]
        chosen = selected

    if chosen is None or len(chosen) == 0:
        raise ValueError("could not find forehead points in the mesh")
    if max_points is not None and len(chosen) > int(max_points):
        step = int(np.ceil(len(chosen) / int(max_points)))
        chosen = chosen[::step]
    return np.asarray(chosen, dtype=np.float64)


def derive_forehead_points(
    points68: Sequence[Sequence[float]],
    *,
    count: int = 9,
    height_ratio: float = 0.55,
    temple_drop: float = 0.45,
) -> np.ndarray:
    """Synthesise a hairline arc above the eyebrows.

    ``height_ratio`` is the forehead height as a fraction of the brow-to-chin
    distance.  The arc is highest at the centre and drops toward the temples,
    matching a typical hairline instead of a flat bar.
    """
    points = validate_landmarks(points68)
    if count < 3:
        raise ValueError("count must be at least 3")

    brow_y = float(np.mean(points[17:27, 1]))
    chin_y = float(points[8, 1])
    brow_to_chin = max(abs(chin_y - brow_y), 1e-6)
    forehead_height = float(height_ratio) * brow_to_chin

    left = float(points[0, 0])
    right = float(points[16, 0])
    centre_x = 0.5 * (left + right)
    half_width = max(0.5 * (right - left), 1e-6)

    centre_y = brow_y - forehead_height
    side_y = centre_y + float(temple_drop) * forehead_height
    xs = np.linspace(-1.0, 1.0, int(count))
    ys = centre_y + (side_y - centre_y) * (xs ** 2)
    # The hairline is narrower than the jaw/cheek width (landmarks 0 and 16).
    x_pixels = centre_x + xs * half_width * 0.95
    return np.stack([x_pixels, ys], axis=1)


# --------------------------------------------------------------------------- #
# extended retarget plan
# --------------------------------------------------------------------------- #
def _affine_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """``(3, 3)`` homogeneous affine from a robust fit (LMedS + LS fallback)."""
    src = np.asarray(src, dtype=np.float32)
    dst = np.asarray(dst, dtype=np.float32)
    matrix, _ = cv2.estimateAffine2D(src, dst, method=cv2.LMEDS)
    if matrix is None:
        design = np.column_stack([src, np.ones(len(src), dtype=np.float32)])
        solution, *_ = np.linalg.lstsq(design, dst, rcond=None)
        matrix = solution.T
    homogeneous = np.eye(3, dtype=np.float64)
    homogeneous[:2] = np.asarray(matrix, dtype=np.float64)
    return homogeneous


def _clamp_displacement(
    source: np.ndarray, target: np.ndarray, max_displacement: float
) -> np.ndarray:
    delta = target - source
    lengths = np.linalg.norm(delta, axis=1)
    too_far = lengths > max_displacement
    if np.any(too_far):
        target = target.copy()
        target[too_far] = source[too_far] + delta[too_far] * (
            max_displacement / lengths[too_far]
        )[:, None]
    return target


@dataclass
class ForeheadPlan:
    """68-point retarget plan extended with ``K`` forehead control points."""

    base: RetargetPlan
    forehead_source: np.ndarray
    forehead_target: np.ndarray

    def __post_init__(self) -> None:
        source = np.asarray(self.forehead_source, dtype=np.float64).reshape(-1, 2)
        target = np.asarray(self.forehead_target, dtype=np.float64).reshape(-1, 2)
        if source.shape != target.shape:
            raise ValueError("forehead source/target shapes differ")
        self.forehead_source = source
        self.forehead_target = target

    @property
    def landmarks(self) -> np.ndarray:
        return np.vstack([self.base.landmarks, self.forehead_source])

    @property
    def retargeted(self) -> np.ndarray:
        return np.vstack([self.base.retargeted, self.forehead_target])

    @property
    def displacement(self) -> np.ndarray:
        return self.retargeted - self.landmarks

    @property
    def is_identity(self) -> bool:
        return bool(np.allclose(self.landmarks, self.retargeted, atol=1e-9))

    @property
    def report(self):
        return self.base.report


def extend_forehead(
    plan: RetargetPlan,
    *,
    mesh: Optional[Sequence[Sequence[float]]] = None,
    forehead_points: Optional[Sequence[Sequence[float]]] = None,
    strength: float = 1.0,
    max_displacement: float = 0.25,
    count: int = 9,
    indices: Sequence[int] = FOREHEAD_MESH_INDICES,
    height_ratio: float = 0.55,
) -> ForeheadPlan:
    """Add forehead / temple control points driven by the plan's affine motion."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")

    if forehead_points is not None:
        source = np.asarray(forehead_points, dtype=np.float64).reshape(-1, 2)
    elif mesh is not None:
        source = mesh_forehead_points(
            mesh, points68=plan.landmarks, indices=indices
        )
    else:
        source = derive_forehead_points(
            plan.landmarks, count=count, height_ratio=height_ratio
        )
    if source.shape[0] < 1:
        raise ValueError("no forehead control points")

    affine = _affine_from_points(plan.landmarks, plan.retargeted)
    homogeneous = np.column_stack(
        [source, np.ones(len(source), dtype=np.float64)]
    )
    predicted = (homogeneous @ affine.T)[:, :2]

    limited = _clamp_displacement(
        source, predicted, float(max_displacement) * face_span(plan.landmarks)
    )
    target = source + float(strength) * (limited - source)
    return ForeheadPlan(base=plan, forehead_source=source, forehead_target=target)


def plan_retarget_with_forehead(
    target_landmarks: Sequence[Sequence[float]],
    source_shape: FaceShape,
    *,
    mesh: Optional[Sequence[Sequence[float]]] = None,
    forehead_points: Optional[Sequence[Sequence[float]]] = None,
    indices: Sequence[int] = FOREHEAD_MESH_INDICES,
    count: int = 9,
    height_ratio: float = 0.55,
    max_displacement: float = 0.25,
    **plan_kwargs,
) -> ForeheadPlan:
    """Full plan: 68-point retargeting plus forehead/temple extension."""
    base = plan_retarget(target_landmarks, source_shape, **plan_kwargs)
    return extend_forehead(
        base,
        mesh=mesh,
        forehead_points=forehead_points,
        indices=indices,
        count=count,
        height_ratio=height_ratio,
        max_displacement=max_displacement,
    )


def warp_with_forehead(
    image: np.ndarray,
    plan,
    *,
    mesh: Optional[Sequence[Sequence[float]]] = None,
    **warp_kwargs,
) -> np.ndarray:
    """Warp ``image`` with a :class:`ForeheadPlan` (or a plain plan + mesh)."""
    if isinstance(plan, RetargetPlan):
        plan = extend_forehead(plan, mesh=mesh)
    if not isinstance(plan, ForeheadPlan):
        raise TypeError("plan must be RetargetPlan or ForeheadPlan")

    warp_kwargs.setdefault("mask_points", plan.retargeted)
    # The forehead points extend the hull upward; keep the same feather span.
    return warp_image(
        image,
        src_points=plan.landmarks,
        dst_points=plan.retargeted,
        **warp_kwargs,
    )


def forehead_report(
    points68: Sequence[Sequence[float]],
    source_shape: FaceShape,
    **kwargs,
) -> dict:
    """Convenience diagnostic for CLI/demo output."""
    plan = plan_retarget_with_forehead(points68, source_shape, **kwargs)
    delta = plan.forehead_target - plan.forehead_source
    return {
        "forehead_points": int(len(plan.forehead_source)),
        "mean_displacement_px": float(np.mean(np.linalg.norm(delta, axis=1))),
        "max_displacement_px": float(np.max(np.linalg.norm(delta, axis=1))),
        "base_shape": shape_from_points(plan.retargeted[:68]).as_dict(),
    }
