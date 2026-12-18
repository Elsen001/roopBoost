"""Whole-head replacement ("baş dəyişmə") stage in front of the face swap.

The face swapper only repaints the inner face: its 68-point hull (plus the
synthetic forehead arc) stays inside the target's own head outline, so the
target's hair, temples, ears and skull shape survive a face swap.  This module
replaces that whole shell with the source person's head:

1. a whole-head polygon is built from the 68 landmarks (jaw + ears + temples +
   crown/hair; optionally the upper neck),
2. a similarity transform (scale + rotation + translation) measured on the 68
   landmarks moves the source head onto the target face, so the source head
   keeps its own proportions and roll,
3. the source image is warped into the target frame, colour-harmonised to the
   target's lighting, and composited through a feathered mask.

The complete source head is pasted by default, including its face.  The face
swapper then repaints the inner face on top of it using the *target's* own
landmarks, so the result stays one coherent face: no target face ring shows
through between the pasted head and the swapped face.
Pass ``include_face=False`` to cut the target's inner face out of the mask
(only useful when the target face is swapped separately without pasting the
source face first).

Model-free: numpy + OpenCV only.
"""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from .harmonize import face_mask_polygon, harmonize_colors


def _face_frame(points: Sequence[Sequence[float]]):
    """Local face frame: points, right axis, up axis, brow centre, chin, sizes."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    eye_right = pts[36:42].mean(axis=0)
    eye_left = pts[42:48].mean(axis=0)
    axis = eye_left - eye_right
    norm = float(np.linalg.norm(axis))
    axis = axis / norm if norm > 1e-6 else np.array([1.0, 0.0])
    up = np.array([axis[1], -axis[0]])  # image y points down
    brow_centre = pts[17:27].mean(axis=0)
    chin = pts[8]
    width = max(float(np.linalg.norm(pts[16] - pts[0])), 1.0)
    height = max(float(np.linalg.norm(chin - brow_centre)), 1.0)
    return pts, axis, up, brow_centre, chin, width, height


def head_polygon(
    points: Sequence[Sequence[float]],
    *,
    include_neck: bool = True,
    include_hair: bool = True,
    head_scale: float = 1.0,
) -> np.ndarray:
    """Whole-head outline (jaw, ears, temples, crown/hair) from 68 landmarks.

    ``head_scale`` grows or shrinks the extensions beyond the face contour
    (hair volume and hair height); ``1.0`` is a natural full head.  With
    ``include_hair=False`` the outline is the face only (jaw + forehead up to
    the hairline): no source hair, ears or side skin, so the target's own hair,
    ears and neck stay.  The result is a convex polygon in image coordinates.
    """
    pts, axis, up, brow_centre, chin, width, height = _face_frame(points)
    scale = max(float(head_scale), 0.1)
    if not include_hair:
        # Face skin only: 68-point contour + synthetic hairline arc.
        polygon = list(face_mask_polygon(pts))
        if include_neck:
            down = -up
            neck = 0.28 * height
            polygon.append(chin + down * neck - axis * (0.34 * width))
            polygon.append(chin + down * neck + axis * (0.34 * width))
        return np.asarray(polygon, dtype=np.float64)

    side_extra = 0.16 * width * scale
    crown = 0.62 * height * scale
    temple_rise = 0.12 * height
    exp_half = 0.5 * width + side_extra

    polygon = list(pts[0:17])  # jaw contour, right temple -> chin -> left temple
    # Ears: widest point of a real head sits at cheek height, outside the jaw.
    polygon.append(pts[3] - axis * side_extra * 0.9)
    polygon.append(pts[13] + axis * side_extra * 0.9)
    # Temples rising toward the hairline.
    polygon.append(pts[0] + up * temple_rise - axis * side_extra * 0.6)
    polygon.append(pts[16] + up * temple_rise + axis * side_extra * 0.6)
    # Crown / hair arc, slightly flatter at the sides like a skull.
    for t in np.linspace(-1.0, 1.0, 11):
        polygon.append(
            brow_centre
            + axis * (t * exp_half)
            + up * (crown * (1.0 - 0.28 * t * t))
        )
    if include_neck:
        down = -up
        neck = 0.28 * height
        polygon.append(chin + down * neck - axis * (0.34 * width))
        polygon.append(chin + down * neck + axis * (0.34 * width))
    return np.asarray(polygon, dtype=np.float64)


def head_similarity(
    source_points: Sequence[Sequence[float]],
    target_points: Sequence[Sequence[float]],
) -> np.ndarray:
    """Similarity transform (2x3) mapping source landmarks onto target ones."""
    src = np.asarray(source_points, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(target_points, dtype=np.float64).reshape(-1, 2)
    if src.shape != dst.shape or src.shape[0] < 4:
        raise ValueError("source and target landmarks must both be (N, 2), N >= 4")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    src_c = src - mu_s
    dst_c = dst - mu_d
    cov = dst_c.T @ src_c / src.shape[0]
    u, singular, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    correction = np.diag([1.0, d])
    rotation = u @ correction @ vt
    variance = float((src_c ** 2).sum() / src.shape[0])
    if variance < 1e-9:
        raise ValueError("source landmarks are degenerate")
    scale = float((singular * np.diag(correction)).sum() / variance)
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = mu_d - matrix[:, :2] @ mu_s
    return matrix


def _filled_polygon(points: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    height, width = int(shape[0]), int(shape[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    hull = cv2.convexHull(np.round(points).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def swap_head(
    source_rgb: np.ndarray,
    target_rgb: np.ndarray,
    source_points: Sequence[Sequence[float]],
    target_points: Sequence[Sequence[float]],
    *,
    strength: float = 1.0,
    include_neck: bool = True,
    include_face: bool = True,
    include_hair: bool = True,
    head_scale: float = 1.0,
    feather: float = 1.0,
    harmonize: bool = True,
    harmonize_strength: float = 0.6,
) -> np.ndarray:
    """Paste the source head shape/hair onto the target frame (RGB uint8).

    ``strength`` in ``[0, 1]`` scales the final alpha (0 returns the target
    unchanged).  ``include_face=True`` (default) pastes the whole source head
    including its face; ``False`` leaves the target's inner face (68-point hull
    + forehead) untouched for a separate face swapper.  ``include_hair=False``
    cuts the source hair out of the mask (the outline stops at the hairline),
    so the target's original hair stays.  ``feather`` scales the edge softness.
    """
    source = np.asarray(source_rgb)
    target = np.asarray(target_rgb)
    if source.dtype != np.uint8 or target.dtype != np.uint8:
        raise ValueError("expected uint8 images")
    if source.ndim != 3 or target.ndim != 3 or source.shape[2] != 3:
        raise ValueError("expected HxWx3 RGB images")
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return target.copy()

    src_pts = np.asarray(source_points, dtype=np.float64).reshape(-1, 2)
    dst_pts = np.asarray(target_points, dtype=np.float64).reshape(-1, 2)
    if src_pts.shape != dst_pts.shape or src_pts.shape[0] < 68:
        raise ValueError("head swap needs 68 source and 68 target landmarks")

    height, width = target.shape[:2]
    span = float(max(np.ptp(dst_pts[:, 0]), np.ptp(dst_pts[:, 1])))
    if span < 4.0:
        raise ValueError("target landmarks are too small to define a head")

    if src_pts.shape[0] == 68:
        # Eyes, nose bridge and jaw outline are stable under expression
        # changes.  Brows (17-26) and lips (48-67) move with the expression, so
        # fitting them too shifted the whole head off when the two faces smiled
        # differently.
        stable = np.concatenate([np.arange(0, 17), np.arange(27, 48)])
        matrix = head_similarity(src_pts[stable], dst_pts[stable])
    else:
        matrix = head_similarity(src_pts, dst_pts)

    # 1. Source head mask, then warp image, mask and validity into the target.
    src_head = _filled_polygon(
        head_polygon(
            src_pts,
            include_neck=include_neck,
            include_hair=include_hair,
            head_scale=head_scale,
        ),
        source.shape,
    )
    warped = cv2.warpAffine(
        source,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.warpAffine(
        src_head,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    validity = cv2.warpAffine(
        np.full(source.shape[:2], 255, dtype=np.uint8),
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_mask[validity < 255] = 0

    # 2. Keep the target's inner face for the face swapper (unless asked not to).
    if not include_face:
        inner = _filled_polygon(face_mask_polygon(dst_pts), (height, width))
        warped_mask[inner > 0] = 0

    # 3. Soft edge: the seam is a silhouette, so a small inset + blur is enough.
    edge = max(1, int(round(0.012 * span * max(feather, 0.0))))
    if edge > 0:
        warped_mask = cv2.erode(
            warped_mask, np.ones((2 * edge + 1,) * 2, dtype=np.uint8)
        )
    sigma = max(1.0, 0.02 * span * max(feather, 0.0))
    soft = cv2.GaussianBlur(warped_mask, (0, 0), sigma).astype(np.float32) / 255.0
    if float(soft.max()) < 0.01:
        return target.copy()

    # 4. Match the pasted *skin* (face contour ring, neck) to the target's
    # lighting (pre-swap reference).  Hair is left alone: harmonising the whole
    # head against the target's hair/background would recolour the source hair
    # toward the target's, which is exactly what a head swap must not do.
    if harmonize and harmonize_strength > 0:
        try:
            src_skin = _filled_polygon(face_mask_polygon(src_pts), source.shape)
            warped_skin = cv2.warpAffine(
                src_skin,
                matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            skin_alpha = soft * (warped_skin > 0)
            if float(skin_alpha.max()) >= 0.01:
                warped = harmonize_colors(
                    warped,
                    mask=(np.clip(skin_alpha, 0.0, 1.0) * 255.0).astype(np.uint8),
                    reference=target,
                    strength=float(np.clip(harmonize_strength, 0.0, 1.0)),
                    feather=0.0,
                    color_order="rgb",
                )
        except ValueError:
            pass

    # 5. Composite.
    alpha = (soft * strength)[..., None]
    blended = (
        warped.astype(np.float32) * alpha
        + target.astype(np.float32) * (1.0 - alpha)
    )
    return np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)


__all__ = ["head_polygon", "head_similarity", "swap_head"]
