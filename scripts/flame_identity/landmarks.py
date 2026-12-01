"""68-landmark geometry: canonical template, shape measurement, normalisation.

Landmark layout is the standard iBUG / 68-point convention:

=====  =====================================
0-16   jaw contour, right temple -> chin -> left temple
17-21  right eyebrow (outer -> inner)
22-26  left eyebrow (inner -> outer)
27-30  nose bridge, nasion -> tip
31-35  nostrils
36-41  right eye
42-47  left eye
48-59  outer lips
60-67  inner lips
=====  =====================================

Coordinates are in image pixels with ``+x`` to the right and ``+y`` down.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .types import MODES, FaceShape

#: Frontal, symmetric reference face.  Only the *frame* matters: the template is
#: used to put a detection into a canonical pose (similarity transform), so a
#: perfectly anatomically accurate mesh is not required.
TEMPLATE_68 = np.array(
    [
        # jaw contour (0-16)
        (-0.95, -0.75), (-0.85, -0.45), (-0.80, -0.15), (-0.74, 0.12),
        (-0.62, 0.36), (-0.46, 0.56), (-0.28, 0.72), (-0.10, 0.80),
        (0.00, 0.82),
        (0.10, 0.80), (0.28, 0.72), (0.46, 0.56), (0.62, 0.36),
        (0.74, 0.12), (0.80, -0.15), (0.85, -0.45), (0.95, -0.75),
        # right eyebrow (17-21)
        (-0.78, -0.20), (-0.62, -0.28), (-0.44, -0.28), (-0.30, -0.22), (-0.20, -0.15),
        # left eyebrow (22-26)
        (0.20, -0.15), (0.30, -0.22), (0.44, -0.28), (0.62, -0.28), (0.78, -0.20),
        # nose bridge (27-30)
        (0.00, -0.25), (0.00, -0.10), (0.00, 0.05), (0.00, 0.22),
        # nostrils (31-35)
        (-0.14, 0.28), (-0.08, 0.33), (0.00, 0.34), (0.08, 0.33), (0.14, 0.28),
        # right eye (36-41)
        (-0.72, 0.02), (-0.62, -0.07), (-0.40, -0.08), (-0.28, 0.00),
        (-0.40, 0.08), (-0.62, 0.08),
        # left eye (42-47)
        (0.28, 0.00), (0.40, -0.08), (0.62, -0.07), (0.72, 0.02),
        (0.62, 0.08), (0.40, 0.08),
        # outer lips (48-59)
        (-0.32, 0.52), (-0.20, 0.48), (-0.08, 0.47), (0.00, 0.48),
        (0.08, 0.47), (0.20, 0.48), (0.32, 0.52), (0.20, 0.57),
        (0.08, 0.59), (0.00, 0.60), (-0.08, 0.59), (-0.20, 0.57),
        # inner lips (60-67)
        (-0.22, 0.52), (-0.10, 0.50), (0.00, 0.505), (0.10, 0.50),
        (0.22, 0.52), (0.10, 0.545), (0.00, 0.55), (-0.10, 0.545),
    ],
    dtype=np.float64,
)

RIGHT_EYE = tuple(range(36, 42))
LEFT_EYE = tuple(range(42, 48))
OUTER_LIPS = tuple(range(48, 60))
NOSE = tuple(range(27, 36))
_N_LANDMARKS = 68


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def validate_landmarks(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Return a ``(68, 2)`` float array or raise a helpful error."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape not in ((_N_LANDMARKS, 2), (_N_LANDMARKS, 3)):
        raise ValueError(
            f"expected 68 landmarks with 2 or 3 columns, got shape {pts.shape}"
        )
    if not np.all(np.isfinite(pts[:, :2])):
        raise ValueError("landmark coordinates contain NaN or inf")
    pts = pts[:, :2].copy()
    span = float(
        max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
    )
    if span < 1e-6:
        raise ValueError("landmarks are degenerate (all points coincide)")
    return pts


def measure_modes(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Measure the :data:`MODES` descriptor on 68 landmarks.

    Returns a ``(len(MODES),)`` array.  Every entry is dimensionless, so the
    result does not depend on image resolution or face size.
    """
    p = validate_landmarks(points)
    # Absolute (not relative) epsilon: denominators are sums of Euclidean
    # distances, so a "relative" epsilon would make the descriptor depend on the
    # scale it is measured at -- exactly what these ratios must not do.
    eps = 1e-12

    width = _dist(p[0], p[16])
    height = _dist(p[27], p[8])
    cheek = _dist(p[2], p[14])
    jaw = _dist(p[4], p[12])
    jaw_low = _dist(p[6], p[10])

    eye_right = p[list(RIGHT_EYE)].mean(axis=0)
    eye_left = p[list(LEFT_EYE)].mean(axis=0)
    interocular = _dist(eye_right, eye_left)
    eye_width = 0.5 * (_dist(p[36], p[39]) + _dist(p[42], p[45]))

    nose_width = _dist(p[31], p[35])
    mouth_width = _dist(p[48], p[54])
    mouth_center = p[list(OUTER_LIPS)].mean(axis=0)
    chin_length = _dist(p[8], mouth_center)

    eye_mid = 0.5 * (eye_right + eye_left)
    lower_face = _dist(eye_mid, p[8])

    return np.array(
        [
            width / (height + eps),
            cheek / (width + eps),
            jaw / (cheek + eps),
            jaw_low / (jaw + eps),
            chin_length / (height + eps),
            interocular / (width + eps),
            eye_width / (interocular + eps),
            nose_width / (width + eps),
            mouth_width / (width + eps),
            lower_face / (height + eps),
        ],
        dtype=np.float64,
    )


def shape_from_points(points: Sequence[Sequence[float]]) -> FaceShape:
    return FaceShape(tuple(measure_modes(points).tolist()))


def face_span(points: Sequence[Sequence[float]]) -> float:
    """Largest bbox side of the landmark set, in pixels.  Used for margins."""
    p = np.asarray(points, dtype=np.float64)[:, :2]
    return float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1])))


def mode_jacobian(points: np.ndarray, h: float = 1e-3) -> np.ndarray:
    """Numerical Jacobian ``d MODES / d landmarks`` with shape ``(M, 136)``.

    Central differences on a 68x2 point set are cheap and let us solve for the
    landmark displacement that realises a desired ratio change without any
    hand-written per-mode deformation rules.
    """
    p = np.asarray(points, dtype=np.float64)
    n = p.shape[0]
    jac = np.zeros((len(MODES), 2 * n), dtype=np.float64)
    for i in range(n):
        for axis in range(2):
            plus = p.copy()
            minus = p.copy()
            plus[i, axis] += h
            minus[i, axis] -= h
            jac[:, 2 * i + axis] = (
                measure_modes(plus) - measure_modes(minus)
            ) / (2.0 * h)
    return jac


# --------------------------------------------------------------------------- #
# Similarity transform (Umeyama, 2D, no reflection)
# --------------------------------------------------------------------------- #
def similarity_fit(
    src: np.ndarray, dst: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Least-squares ``dst ~= scale * R @ src + t``.

    Returns ``(scale, R, t)`` with ``R`` a proper rotation (det = +1).
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape:
        raise ValueError(f"shape mismatch: {src.shape} vs {dst.shape}")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    sc = src - mu_src
    dc = dst - mu_dst

    cov = dc.T @ sc / src.shape[0]
    u, s, vt = np.linalg.svd(cov)

    # Guard against a reflection: flip the smallest singular direction.
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        u = u.copy()
        u[:, -1] *= -1.0

    rot = u @ vt
    var_src = float(np.sum(sc**2) / src.shape[0])
    if var_src < 1e-12:
        raise ValueError("cannot fit a similarity transform to degenerate points")
    scale = float(np.sum(s) / var_src)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("degenerate similarity scale")
    t = mu_dst - scale * (rot @ mu_src)
    return scale, rot, t


def apply_similarity(
    points: np.ndarray, scale: float, rot: np.ndarray, t: np.ndarray
) -> np.ndarray:
    return scale * (np.asarray(points, dtype=np.float64) @ rot.T) + t


def invert_similarity(
    points: np.ndarray, scale: float, rot: np.ndarray, t: np.ndarray
) -> np.ndarray:
    """Inverse of :func:`apply_similarity` (``R`` is orthonormal)."""
    return ((np.asarray(points, dtype=np.float64) - t) / scale) @ rot


def normalize_landmarks(
    points: Sequence[Sequence[float]],
    template: np.ndarray = TEMPLATE_68,
) -> Tuple[np.ndarray, Tuple[float, np.ndarray, np.ndarray]]:
    """Map landmarks into the canonical face frame.

    Returns ``(canonical_points, (scale, R, t))`` where the transform maps the
    original points to the canonical ones.  In the canonical frame the
    inter-ocular distance is ~1, the face is upright and centred.
    """
    p = validate_landmarks(points)
    scale, rot, t = similarity_fit(p, template)
    canon = apply_similarity(p, scale, rot, t)
    return canon, (scale, rot, t)


def denormalize_landmarks(
    canonical_points: np.ndarray, transform: Tuple[float, np.ndarray, np.ndarray]
) -> np.ndarray:
    scale, rot, t = transform
    return invert_similarity(canonical_points, scale, rot, t)
