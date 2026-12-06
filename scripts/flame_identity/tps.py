"""Thin-plate spline warping primitives.

A TPS is the natural interpolant for landmark-driven face deformation: it is
exact at the control points, smooth in between, and needs no mesh topology.

A spline fitted on the 68 landmarks alone has nothing to hold it down outside the
face, so it extrapolates: the background beside the jaw bends and the hairline
stretches.  :func:`boundary_anchors` adds a ring of *fixed* points outside the
face which the spline passes through unchanged, so the deformation decays to zero
before it reaches the frame edge.
"""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np


def _kernel(r2: np.ndarray) -> np.ndarray:
    """TPS radial basis ``U(r) = r^2 * log(r)`` evaluated from squared radii."""
    return 0.5 * r2 * np.log(r2 + 1e-12)


def boundary_anchors(
    points: Sequence[Sequence[float]],
    scale: float = 1.35,
    count: int = 12,
) -> np.ndarray:
    """Elliptical ring around the face, used as *fixed* spline control points.

    The ring is the bounding ellipse of ``points`` scaled by ``scale`` (1.35 puts
    it just outside the jaw/forehead contour).  Mapping it to itself pins the
    spline there, which is what stops the warp from bending the background.

    ``scale <= 1`` would place the ring inside the face and flatten the very
    deformation we want, so it is rejected.
    """
    if count < 8:
        raise ValueError("a boundary ring needs at least 8 points")
    if scale <= 1.0:
        raise ValueError(f"anchor scale must be > 1, got {scale}")

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    centre = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    half = np.maximum(0.5 * (pts.max(axis=0) - pts.min(axis=0)), 1e-6)
    angles = np.linspace(0.0, 2.0 * np.pi, int(count), endpoint=False)
    offsets = np.stack([np.cos(angles), np.sin(angles)], axis=1) * half * scale
    return centre + offsets


class ThinPlateSpline:
    """Smooth 2D map interpolating ``src_points -> dst_points``.

    The mapping is *forward* (source to destination); to resample an image you
    fit it with ``(dst, src)`` so that every output pixel looks up where it came
    from.
    """

    def __init__(
        self,
        src_points: Sequence[Sequence[float]],
        dst_points: Sequence[Sequence[float]],
        smoothing: float = 1e-6,
    ) -> None:
        src = np.asarray(src_points, dtype=np.float64)
        dst = np.asarray(dst_points, dtype=np.float64)
        if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
            raise ValueError(
                f"control points must both be (N, 2), got {src.shape} and {dst.shape}"
            )
        if src.shape[0] < 4:
            raise ValueError("a 2D thin-plate spline needs at least 4 control points")

        n = src.shape[0]
        self.src = src
        r2 = ((src[:, None, :] - src[None, :, :]) ** 2).sum(axis=-1)
        kern = _kernel(r2)

        if smoothing > 0:
            diag = np.trace(kern) / n
            kern[np.diag_indices(n)] += smoothing * (diag if diag > 0 else 1.0)

        design = np.column_stack([np.ones(n), src])
        system = np.zeros((n + 3, n + 3), dtype=np.float64)
        system[:n, :n] = kern
        system[:n, n:] = design
        system[n:, :n] = design.T

        rhs = np.zeros((n + 3, 2), dtype=np.float64)
        rhs[:n] = dst

        try:
            solution = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            solution, *_ = np.linalg.lstsq(system, rhs, rcond=None)

        self.weights = solution[:n]
        self.affine = solution[n:]

    def transform(self, points: Sequence[Sequence[float]]) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        r2 = ((pts[:, None, :] - self.src[None, :, :]) ** 2).sum(axis=-1)
        design = np.column_stack([np.ones(len(pts)), pts])
        return _kernel(r2) @ self.weights + design @ self.affine


def _anchor_rings(points: np.ndarray, scale: float) -> np.ndarray:
    """Two concentric pin rings.

    One ring pins the spline at its own radius, but the polynomial term still
    extrapolates linearly beyond it.  A second, wider ring freezes that term too,
    so the background barely moves at 3-4x the face width instead of drifting
    with the face's scale change.
    """
    return np.vstack(
        [boundary_anchors(points, scale * ratio) for ratio in (1.0, 1.4)]
    )


def _spline(
    src_points: Sequence[Sequence[float]],
    dst_points: Sequence[Sequence[float]],
    anchor_scale: float,
    reference: Optional[Sequence[Sequence[float]]] = None,
) -> ThinPlateSpline:
    """Fit ``src -> dst`` with optional rings of pinned points.

    Image warps and point warps must use the *same* control set, otherwise the
    five keypoints used by inswapper would drift relative to the pixels.  The
    rings are therefore always derived from ``reference`` (the retargeted
    landmarks) and mapped to themselves.
    """
    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)
    if anchor_scale and anchor_scale > 1.0:
        rings = _anchor_rings(
            np.asarray(reference if reference is not None else dst, dtype=np.float64),
            anchor_scale,
        )
        src = np.vstack([src, rings])
        dst = np.vstack([dst, rings])
    return ThinPlateSpline(src, dst)


def warp_points(
    src_points: Sequence[Sequence[float]],
    dst_points: Sequence[Sequence[float]],
    points: Sequence[Sequence[float]],
    anchor_scale: float = 1.35,
) -> np.ndarray:
    """Forward-map ``points`` with the same deformation :func:`warp_image` applies.

    Use this for the 5 keypoints / bounding box of an already-detected face: the
    swapper needs them in the *warped* frame, and re-running the detector would
    cost a full SCRFD + ArcFace pass per frame.
    """
    spline = _spline(src_points, dst_points, anchor_scale)
    return spline.transform(points)


def warp_image(
    image: np.ndarray,
    src_points: Sequence[Sequence[float]],
    dst_points: Sequence[Sequence[float]],
    feather: float = 0.25,
    margin: float = 0.15,
    dilation: float = 0.02,
    interpolation: int = cv2.INTER_CUBIC,
    mask_points: Optional[Sequence[Sequence[float]]] = None,
    anchor_scale: float = 1.35,
) -> np.ndarray:
    """Move the region bounded by ``dst_points`` toward ``src_points``.

    ``image`` is ``uint8`` RGB (or grayscale).  The deformation is masked by the
    convex hull of the control points plus a dilation, and blended with a
    Gaussian-feathered edge, so nothing outside the face changes.

    ``feather`` and ``margin`` are fractions of the landmark span (face width),
    which keeps the look resolution independent.

    ``anchor_scale > 1`` fits the spline through two concentric rings of fixed
    points at 1x and 1.4x that distance (see :func:`boundary_anchors`), which
    keeps the background and hair rigid.  ``0`` disables the rings and restores
    the old free-extrapolation behaviour.
    """
    img = np.asarray(image)
    if img.ndim not in (2, 3):
        raise ValueError(f"expected HxW or HxWxC image, got shape {img.shape}")
    if img.dtype != np.uint8:
        raise ValueError(f"expected uint8 image, got {img.dtype}")

    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("src_points and dst_points must both be (N, 2)")

    height, width = img.shape[:2]
    span = float(max(np.ptp(dst[:, 0]), np.ptp(dst[:, 1])))
    if span < 4.0:
        raise ValueError("control points are too small to define a face region")

    pad = int(round(span * (margin + feather))) + 2
    x0 = max(0, int(np.floor(dst[:, 0].min())) - pad)
    x1 = min(width, int(np.ceil(dst[:, 0].max())) + pad)
    y0 = max(0, int(np.floor(dst[:, 1].min())) - pad)
    y1 = min(height, int(np.ceil(dst[:, 1].max())) + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        raise ValueError("face region falls outside the image")

    tps = _spline(dst, src, anchor_scale, reference=dst)

    # Evaluating the spline per output pixel dominates the cost (O(W*H*N) RBF
    # terms).  The map is very smooth, so compute it on a coarse grid and
    # upsample: a stride of 2-4 px changes sampled positions by well under a
    # tenth of a pixel while cutting the work by 4-16x.
    step = max(1, int(np.ceil(max(y1 - y0, x1 - x0) / 144.0)))
    x1 = x0 + step * int(np.ceil((x1 - x0) / step))
    y1 = y0 + step * int(np.ceil((y1 - y0) / step))
    x1 = min(x1, width)
    y1 = min(y1, height)

    xs = np.arange(x0, x1, step, dtype=np.float64)
    ys = np.arange(y0, y1, step, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    mapped = tps.transform(grid)

    small_x = (mapped[:, 0] - x0).reshape(grid_x.shape).astype(np.float32)
    small_y = (mapped[:, 1] - y0).reshape(grid_y.shape).astype(np.float32)
    target_size = (x1 - x0, y1 - y0)
    if step == 1:
        map_x, map_y = small_x, small_y
    else:
        # Resample the coarse map on an exact 1/step grid (cv2.resize would add a
        # half-pixel offset, shifting the whole warp by up to ~1 px).
        u = (np.arange(target_size[0], dtype=np.float32) / step)[None, :]
        v = (np.arange(target_size[1], dtype=np.float32) / step)[:, None]
        u = np.broadcast_to(u, target_size[::-1])
        v = np.broadcast_to(v, target_size[::-1])
        map_x = cv2.remap(small_x, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        map_y = cv2.remap(small_y, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    roi = img[y0:y1, x0:x1]
    warped = cv2.remap(
        roi,
        map_x,
        map_y,
        interpolation,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    hull_source = np.asarray(mask_points if mask_points is not None else dst)
    hull = cv2.convexHull(
        np.round(hull_source - np.array([x0, y0])).astype(np.int32)
    )
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)

    # Warp the *source* validity mask with the same spline and intersect.  Where
    # a destination pixel would sample from outside the original face, the TPS
    # extrapolates wildly and the blur would smear background/skin across the
    # boundary; multiplying by the warped validity mask makes alpha exactly zero
    # there instead of trusting the extrapolation.
    validity = np.zeros_like(mask)
    source_hull = cv2.convexHull(
        np.round(src - np.array([x0, y0])).astype(np.int32)
    )
    cv2.fillConvexPoly(validity, source_hull, 255)
    validity = cv2.erode(validity, np.ones((3, 3), dtype=np.uint8))
    valid_warped = cv2.remap(
        validity, map_x, map_y, cv2.INTER_LINEAR, borderValue=0
    )

    radius = max(1, int(round(dilation * span)))
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel)
    mask[valid_warped < 128] = 0

    # Feather *inwards*.  A symmetric blur would paint warped skin over the
    # background just outside the new silhouette -- the classic pale halo.
    # Eroding by the feather distance and blurring by ~40 % of it keeps alpha at
    # the contour close to zero while the transition stays smooth.
    feather_px = max(2, int(round(feather * span * 0.4)))
    mask = cv2.erode(mask, np.ones((2 * feather_px + 1,) * 2, dtype=np.uint8))
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, feather_px / 2.5))

    alpha = mask.astype(np.float32) / 255.0
    if img.ndim == 3:
        alpha = alpha[..., None]

    out = img.astype(np.float32).copy()
    blended = warped.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    out[y0:y1, x0:x1] = blended
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)
