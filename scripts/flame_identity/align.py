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


def arcface_template(size: int | Tuple[int, int] = 112) -> np.ndarray:
    """Return the 5-point template scaled to ``size``."""
    if isinstance(size, (tuple, list)):
        width, height = int(size[0]), int(size[1])
    else:
        width = height = int(size)
    if width < 16 or height < 16:
        raise ValueError("alignment size must be at least 16x16")
    return np.stack(
        [
            ARCFACE_TEMPLATE_112[:, 0] * width / 112.0,
            ARCFACE_TEMPLATE_112[:, 1] * height / 112.0,
        ],
        axis=1,
    )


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
) -> np.ndarray:
    """Similarity matrix mapping image keypoints onto the canonical template.

    Returns a ``2x3`` affine matrix.  Using the same least-squares similarity
    fit as the retargeting code keeps the result deterministic and avoids the
    occasionally unstable RANSAC path of ``cv2.estimateAffinePartial2D``.
    """
    source = np.asarray(kps, dtype=np.float64).reshape(-1, 2)
    if source.shape[0] < 5:
        raise ValueError("alignment needs five keypoints")
    target = arcface_template(size)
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
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop and align a face; returns ``(aligned_rgb, matrix)``.

    ``matrix`` maps original image coordinates to the aligned crop, so it can be
    inverted with :func:`invert_affine` for paste-back.
    """
    if kps is None:
        if points68 is None:
            raise ValueError("pass kps or points68")
        kps = five_points_from_68(points68)
    if isinstance(size, (tuple, list)):
        width, height = int(size[0]), int(size[1])
    else:
        width = height = int(size)
    matrix = estimate_norm(kps, (width, height))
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
    "align_face",
    "arcface_template",
    "estimate_norm",
    "five_points_from_68",
    "invert_affine",
]
