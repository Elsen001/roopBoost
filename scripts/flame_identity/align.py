"""Face alignment helpers shared by the swapper / embedding adapters.

Every recognition model (ArcFace, AdaFace, ...) and every 256/512 swapper
expects the face in its own canonical pose: eyes level, nose centred, mouth at a
fixed height.  This module implements the standard ArcFace 5-point template and
the similarity transform that maps a detected face onto it, using the same
Umeyama solver as the geometry stage (numpy only, no model download).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .landmarks import similarity_fit

#: Canonical 5-point template used by ArcFace / AdaFace / most 112px models.
ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],  # left eye (image left)
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float64,
)

#: Normalised 5-point template used by FaceFusion's ``arcface_128`` warp.
#:
#: This is *not* a rescaling of :data:`ARCFACE_TEMPLATE_112`: at the same
#: output size it places the eyes higher and the mouth slightly higher, so the
#: face occupies a smaller part of the frame.  HyperSwap (and every FaceFusion
#: ``arcface_128`` swapper) was trained on this crop, so using the 112 template
#: zooms the face in by ~14% and shifts it down by ~26% -- exactly the kind of
#: misalignment that makes a swap look unchanged / smeared.
ARCFACE_TEMPLATE_128 = np.array(
    [
        [0.36167656, 0.40387734],  # left eye (image left)
        [0.63696719, 0.40235469],  # right eye
        [0.50019687, 0.56044219],  # nose tip
        [0.38710391, 0.72160547],  # left mouth corner
        [0.61507734, 0.72034453],  # right mouth corner
    ],
    dtype=np.float64,
)

#: Accepted names for :func:`estimate_norm` / :func:`align_face`.
TEMPLATES = ("arcface_112", "arcface_128", "facefusion")


def _template_scale(size: int | Tuple[int, int]) -> Tuple[int, int]:
    if isinstance(size, (tuple, list)):
        width, height = int(size[0]), int(size[1])
    else:
        width = height = int(size)
    if width < 16 or height < 16:
        raise ValueError("alignment size must be at least 16x16")
    return width, height


def arcface_template(size: int | Tuple[int, int] = 112) -> np.ndarray:
    """Return the 112px-style 5-point template scaled to ``size``."""
    width, height = _template_scale(size)
    return np.stack(
        [
            ARCFACE_TEMPLATE_112[:, 0] * width / 112.0,
            ARCFACE_TEMPLATE_112[:, 1] * height / 112.0,
        ],
        axis=1,
    )


def arcface_128_template(size: int | Tuple[int, int] = 128) -> np.ndarray:
    """Return the FaceFusion ``arcface_128`` template scaled to ``size``.

    ``size`` is interpreted as ``(width, height)`` when a tuple/list is given.
    """
    width, height = _template_scale(size)
    return np.stack(
        [
            ARCFACE_TEMPLATE_128[:, 0] * width,
            ARCFACE_TEMPLATE_128[:, 1] * height,
        ],
        axis=1,
    )


def resolve_template(
    template: Optional[str | Sequence[Sequence[float]]],
    size: int | Tuple[int, int],
) -> np.ndarray:
    """Resolve a template name (or explicit array) to pixel coordinates."""
    if template is None:
        return arcface_template(size)
    if isinstance(template, str):
        if template == "arcface_112":
            return arcface_template(size)
        if template in ("arcface_128", "facefusion"):
            return arcface_128_template(size)
        raise ValueError(
            f"unknown alignment template {template!r}; expected one of {TEMPLATES}"
        )
    points = np.asarray(template, dtype=np.float64).reshape(-1, 2)
    if points.shape[0] != 5:
        raise ValueError("a custom alignment template needs exactly five points")
    width, height = _template_scale(size)
    # Normalised templates (0..~1) are scaled to the requested size; pixel-space
    # templates are used as-is.
    if float(points.max()) <= 2.0:
        points = points * np.array([width, height], dtype=np.float64)
    return points


def five_points_from_68(points68: Sequence[Sequence[float]]) -> np.ndarray:
    """Take the five ArcFace keypoints out of a 68 iBUG landmark set."""
    pts = np.asarray(points68, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] != 68:
        raise ValueError(f"expected 68 landmarks, got {pts.shape[0]}")
    left_eye = pts[36:42].mean(axis=0)
    right_eye = pts[42:48].mean(axis=0)
    nose = pts[30]
    mouth_left = pts[48]
    mouth_right = pts[54]
    return np.stack([left_eye, right_eye, nose, mouth_left, mouth_right], axis=0)


def estimate_norm(
    kps: Sequence[Sequence[float]],
    size: int | Tuple[int, int] = 112,
    *,
    template: Optional[str | Sequence[Sequence[float]]] = None,
) -> np.ndarray:
    """Similarity matrix mapping image keypoints onto the canonical template.

    Returns a ``2x3`` affine matrix.  Using the same least-squares similarity
    fit as the retargeting code keeps the result deterministic and avoids the
    occasionally unstable RANSAC path of ``cv2.estimateAffinePartial2D``.

    ``template`` selects the canonical pose: ``None`` / ``"arcface_112"`` (the
    default, used by recognition models), ``"arcface_128"`` / ``"facefusion"``
    (HyperSwap / FaceFusion swappers), or an explicit ``(5, 2)`` array.
    """
    source = np.asarray(kps, dtype=np.float64).reshape(-1, 2)
    if source.shape[0] < 5:
        raise ValueError("alignment needs five keypoints")
    target = resolve_template(template, size)
    scale, rot, t = similarity_fit(source[:5], target)
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rot
    matrix[:, 2] = t
    return matrix


def align_face(
    image_rgb: np.ndarray,
    *,
    kps: Optional[Sequence[Sequence[float]]] = None,
    points68: Optional[Sequence[Sequence[float]]] = None,
    size: int | Tuple[int, int] = 112,
    template: Optional[str | Sequence[Sequence[float]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop and align a face; returns ``(aligned_rgb, matrix)``.

    ``matrix`` maps original image coordinates to the aligned crop, so it can be
    inverted with :func:`invert_affine` for paste-back.  ``template`` has the
    same meaning as in :func:`estimate_norm`.
    """
    if kps is None:
        if points68 is None:
            raise ValueError("pass kps or points68")
        kps = five_points_from_68(points68)
    if isinstance(size, (tuple, list)):
        width, height = int(size[0]), int(size[1])
    else:
        width = height = int(size)
    matrix = estimate_norm(kps, (width, height), template=template)
    crop = cv2.warpAffine(
        np.asarray(image_rgb),
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return crop, matrix


def invert_affine(matrix: np.ndarray) -> np.ndarray:
    """Inverse of a 2x3 affine matrix."""
    return cv2.invertAffineTransform(np.asarray(matrix, dtype=np.float64))


__all__ = [
    "ARCFACE_TEMPLATE_112",
    "ARCFACE_TEMPLATE_128",
    "TEMPLATES",
    "align_face",
    "arcface_128_template",
    "arcface_template",
    "estimate_norm",
    "five_points_from_68",
    "invert_affine",
    "resolve_template",
]
