"""Whole-head replacement ("baş dəyişmə") stage in front of the face swap.

The face swapper only repaints the inner face: its 68-point hull (plus the
synthetic forehead arc) stays inside the target's own head outline, so the
target's hair, temples, ears and skull shape survive a face swap.  This module
transfers that outer shell from the source person:

1. the source head silhouette (hair, ears, temples, head contour) is segmented
   from the source photo with GrabCut, seeded from a landmark-derived head
   prior and hard-clipped at the chin so the neck and clothes can never leak
   into the mask,
2. a similarity transform (scale + rotation + translation) measured on the
   expression-stable 68 landmarks (jaw outline, eyes, nose bridge) moves the
   source head onto the target face, so the source head keeps its own
   proportions and roll,
3. the target's own head shell is removed (filled from the target background
   only - never from the neck or clothes) so the old hair cannot stick out
   around the new head,
4. the source shell is warped into the target frame, colour-harmonised to the
   target's lighting, and composited through a feathered silhouette mask.

By default the target's inner face (68-point hull + forehead) is cut out of
the pasted shell: the face swapper still fills it with the target's own
landmarks and mouth expression, while the head shape, hair and ears come from
the source.  Pass ``include_face=True`` to paste the source face pixels too
(standalone use, no face swapper afterwards).

Model-free: numpy + OpenCV only.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .harmonize import face_mask_polygon, harmonize_colors

# iBUG-68 points that keep their position when the expression changes:
# jaw outline (0-16), nose bridge / nostrils and eyes (27-47).  Brows (17-26)
# and lips (48-67) move with the expression and are left out of the similarity
# fit, otherwise a smiling source against a neutral target shifts the head.
_STABLE_68 = np.concatenate([np.arange(0, 17), np.arange(27, 48)])

# Below the chin only this narrow column (upper neck) is ever considered part
# of the head, and only when ``include_neck=True``.  Everything else below the
# jaw line is throat, collar or clothes and must stay untouched.
_NECK_HALF_WIDTH = 0.40
_NECK_DEPTH = 0.32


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


def _odd(value: float, minimum: int = 3) -> int:
    size = max(int(round(float(value))), int(minimum))
    return size if size % 2 == 1 else size + 1


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(size), int(size)))


def head_polygon(
    points: Sequence[Sequence[float]],
    *,
    include_neck: bool = False,
    head_scale: float = 1.0,
) -> np.ndarray:
    """Whole-head outline (jaw, ears, temples, crown/hair) from 68 landmarks.

    ``head_scale`` grows or shrinks the extensions beyond the face contour
    (hair volume and hair height); ``1.0`` is a natural full head.  The result
    is a convex polygon in image coordinates.  This is a rough landmark-derived
    prior; :func:`swap_head` refines it to the real hair/head silhouette.
    """
    pts, axis, up, brow_centre, chin, width, height = _face_frame(points)
    scale = max(float(head_scale), 0.1)
    side_extra = 0.16 * width * scale
    crown = 0.62 * height * scale
    exp_half = 0.5 * width + side_extra

    polygon = list(pts[0:17])  # jaw contour, right temple -> chin -> left temple
    # Ears: widest point of a real head sits at cheek height, outside the jaw.
    polygon.append(pts[3] - axis * side_extra * 0.9)
    polygon.append(pts[13] + axis * side_extra * 0.9)
    # Temples rising into the hair.
    polygon.append(pts[0] + up * (0.12 * height) - axis * side_extra * 0.6)
    polygon.append(pts[16] + up * (0.12 * height) + axis * side_extra * 0.6)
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


def _ellipse_polygon(
    points: Sequence[Sequence[float]],
    *,
    lateral: float,
    top: float,
    bottom: float = 0.0,
    count: int = 96,
) -> np.ndarray:
    """Rounded head ellipse in the face frame.

    ``lateral`` is the half-width in face widths, ``top`` the distance above
    the brow centre in brow-to-chin heights, ``bottom`` the extra depth below
    the chin.  Used as a GrabCut prior and as the fallback silhouette.
    """
    _, axis, up, brow, _chin, width, height = _face_frame(points)
    v_top = float(top) * height
    v_bottom = -(1.0 + float(bottom)) * height
    centre_v = 0.5 * (v_top + v_bottom)
    semi_v = max(0.5 * (v_top - v_bottom), 1.0)
    t = np.linspace(0.0, 2.0 * np.pi, int(count), endpoint=False)
    return (
        brow[None]
        + axis[None] * (float(lateral) * width * np.cos(t))[:, None]
        + up[None] * (centre_v + semi_v * np.sin(t))[:, None]
    )


def _face_coordinates(
    points: Sequence[Sequence[float]],
    shape: Sequence[int],
    origin: tuple[int, int] = (0, 0),
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Per-pixel face-frame coordinates: up from chin, lateral from centre.

    ``origin`` is the ``(x, y)`` offset of the window described by ``shape``
    inside the full image, so callers can evaluate a ROI without allocating
    full-frame coordinate grids.
    """
    _, axis, up, _brow, chin, width, height = _face_frame(points)
    mask_h, mask_w = int(shape[0]), int(shape[1])
    ox, oy = int(origin[0]), int(origin[1])
    yy, xx = np.mgrid[0:mask_h, 0:mask_w].astype(np.float64)
    rel_x = (xx + ox) - chin[0]
    rel_y = (yy + oy) - chin[1]
    v_up = rel_x * up[0] + rel_y * up[1]  # positive above the chin
    lateral = rel_x * axis[0] + rel_y * axis[1]
    return v_up, lateral, width, height


def _exclusion_mask(
    points: Sequence[Sequence[float]],
    shape: Sequence[int],
    *,
    include_neck: bool = False,
    tolerance: float = 0.03,
    origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Pixels that can never belong to the transferred head shell.

    With ``include_neck=False`` everything below the chin line is excluded:
    throat, collar and shoulders/clothes are simply not part of the mask, no
    matter what GrabCut decides.  With ``include_neck=True`` only a narrow
    column under the chin (the upper neck) is allowed through.
    ``tolerance`` is how far below the chin (in face heights) is still
    tolerated; pass ``0.0`` for a strict above-the-chin cut.
    """
    v_up, lateral, width, height = _face_coordinates(points, shape, origin)
    below = v_up < -float(tolerance) * height
    if not include_neck:
        return below
    neck = (np.abs(lateral) <= _NECK_HALF_WIDTH * width) & (
        v_up >= -(1.0 + _NECK_DEPTH + 0.04) * height
    )
    return below & ~neck


def _component_attached_to(
    mask: np.ndarray, anchor: np.ndarray
) -> np.ndarray:
    """Keep the connected component that overlaps ``anchor`` the most."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return mask
    probe = cv2.dilate(anchor, _ellipse(5))
    overlap = [
        int(((labels == i) & (probe > 0)).sum()) for i in range(1, count)
    ]
    if max(overlap) > 0:
        best = 1 + int(np.argmax(overlap))
    else:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == best, 255, 0).astype(np.uint8)


def _color_centers(samples: np.ndarray, k: int, max_samples: int = 4000) -> np.ndarray:
    """Small deterministic k-means palette (Lab) of sampled colours."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1, 3)
    if samples.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)
    if samples.shape[0] > max_samples:
        rng = np.random.default_rng(7)
        idx = np.sort(rng.choice(samples.shape[0], size=max_samples, replace=False))
        samples = samples[idx]
    k = max(1, min(int(k), samples.shape[0]))
    if k == 1:
        return samples.mean(axis=0, keepdims=True)
    cv2.setRNGSeed(1234)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centers = cv2.kmeans(
        samples, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS
    )
    return centers.astype(np.float32)


def _min_color_distance(pixels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Distance from every pixel (N, 3) to its nearest colour centre (K, 3)."""
    pixels = np.asarray(pixels, dtype=np.float32)
    centers = np.asarray(centers, dtype=np.float32)
    out = np.empty(pixels.shape[0], dtype=np.float32)
    step = 65536
    for begin in range(0, pixels.shape[0], step):
        chunk = pixels[begin:begin + step]
        diff = chunk[:, None, :] - centers[None, :, :]
        out[begin:begin + step] = np.sqrt((diff * diff).sum(axis=2)).min(axis=1)
    return out


def _segment_head(
    image_rgb: np.ndarray,
    points: Sequence[Sequence[float]],
    *,
    include_neck: bool = False,
    head_scale: float = 1.0,
    refine: bool = True,
) -> np.ndarray:
    """Model-free silhouette of the head (face, hair, ears) via GrabCut.

    The 68 landmarks only describe the face.  A rounded landmark prior marks
    the probable head, a wider ellipse the search zone, and the inner face is
    sure foreground.  Pixels outside the search zone (and everything below the
    chin / in the neck column) are hard background, so GrabCut cannot leak
    into the throat, collar or clothes.  GrabCut's outer band is then re-checked
    against the sampled background palette (plain wall/backdrop colours are
    dropped even if they sit between a curl and the cheek), so no backdrop
    halo travels with the pasted hair.  The result is only accepted when its
    area is plausible for a head; otherwise the rounded prior is used (a
    head-shaped fallback, never a boxy convex hull).
    """
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected HxWx3 RGB image")
    height, width = image.shape[:2]
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] != 68:
        raise ValueError("head segmentation needs 68 landmarks")
    scale = float(np.clip(head_scale, 0.3, 3.0))

    factor = min(1.0, 512.0 / float(max(height, width)))
    sw = max(64, int(round(width * factor)))
    sh = max(64, int(round(height * factor)))
    if factor < 1.0:
        small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = image
        sw, sh = width, height
    sp = pts * np.array([sw / float(width), sh / float(height)], dtype=np.float64)
    shape = (sh, sw)
    span = float(
        max(
            float(np.ptp(sp[:, 0])),
            float(np.ptp(sp[:, 1])),
        )
    )

    cut = _exclusion_mask(
        sp, shape, include_neck=include_neck, tolerance=0.0
    )
    core = _filled_polygon(face_mask_polygon(sp), shape)
    # Probable head: max half-width 0.70 face widths (a real head with hair is
    # wider than the jaw at temple level, not at cheek level).  Search zone is
    # deliberately wider so loose curls / tall hair are inside the search area.
    prior = np.maximum(
        _filled_polygon(
            _ellipse_polygon(
                sp, lateral=0.50 + 0.20 * scale, top=0.62 * scale
            ),
            shape,
        ),
        core,
    )
    prior[cut] = 0
    search = np.maximum(
        prior,
        _filled_polygon(
            _ellipse_polygon(
                sp,
                lateral=0.50 + 0.52 * scale,
                top=1.02 * scale,
                bottom=0.06,
            ),
            shape,
        ),
    )
    search[cut] = 0

    mask = prior
    if refine and core.any() and search.any():
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
        # Backdrop palette is sampled from a safe ring away from the head:
        # loose curls / tall hair poking outside the search ellipse must not
        # teach the background model what hair looks like.
        far_bg = (
            cv2.dilate(search, _ellipse(_odd(0.10 * span))) == 0
        ) & (~cut)
        if int(far_bg.sum()) >= max(64, int(0.01 * search.size)):
            sure_bg = far_bg
        else:
            sure_bg = (search == 0) & (~cut)
        bg_centers = _color_centers(
            lab[sure_bg][:: max(1, int(sure_bg.sum() // 4000) + 1)], 6
        )
        gc = np.full(shape, cv2.GC_BGD, dtype=np.uint8)
        gc[search > 0] = cv2.GC_PR_BGD
        gc[prior > 0] = cv2.GC_PR_FGD
        gc[core > 0] = cv2.GC_FGD
        # Seed the probable head with everything inside the prior that is not
        # backdrop-coloured (hair, ears, temples).  Without these seeds the
        # background colour model can absorb dark hair when dark clothes below
        # the chin are part of the sure-background samples, and the silhouette
        # collapses onto the bare face hull.
        if bg_centers.shape[0]:
            ys_p, xs_p = np.nonzero(prior > 0)
            dist_bg_prior = _min_color_distance(lab[ys_p, xs_p], bg_centers)
            far = dist_bg_prior > 20.0
            gc[ys_p[far], xs_p[far]] = cv2.GC_FGD
        try:
            bgr_small = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
            cv2.grabCut(
                bgr_small,
                gc,
                None,
                np.zeros((1, 65), np.float64),
                np.zeros((1, 65), np.float64),
                8,
                cv2.GC_INIT_WITH_MASK,
            )
            fg = np.where(
                (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)
            fg[search == 0] = 0
            fg[cut] = 0
            fg[core > 0] = 255
            fg = _component_attached_to(fg, core)
            # Close tiny hair-strand pinholes only; wide enclosed backdrop
            # pockets must stay transparent.
            fg = cv2.morphologyEx(
                fg, cv2.MORPH_CLOSE, _ellipse(_odd(0.006 * span))
            )
            fg = cv2.morphologyEx(
                fg, cv2.MORPH_OPEN, _ellipse(_odd(0.010 * span))
            )
            fg = _component_attached_to(fg, core)
            fg[core > 0] = 255
            fg[cut] = 0

            # Outer-band palette check: a pixel that sits outside the inner
            # face and matches the backdrop palette much better than the head
            # palette is backdrop (gap between curls and cheek, thin rim of
            # yellow/grey around hair), not part of the silhouette.
            fg_centers = _color_centers(lab[fg > 0], 6)
            band = (fg > 0) & (core == 0)
            if bg_centers.shape[0] and fg_centers.shape[0] and band.any():
                ys, xs = np.nonzero(band)
                pixels = lab[ys, xs]
                dist_bg = _min_color_distance(pixels, bg_centers)
                dist_fg = _min_color_distance(pixels, fg_centers)
                drop = dist_bg < 0.85 * dist_fg
                if drop.any():
                    # Only drop pixels whose backdrop-coloured patch is
                    # connected to the exterior backdrop.  A light highlight
                    # enclosed inside the hair mass may resemble the wall, but
                    # it is hair and must not become a hole in the silhouette.
                    drop_mask = np.zeros(shape, dtype=np.uint8)
                    drop_mask[ys[drop], xs[drop]] = 255
                    candidate = ((fg == 0) | (drop_mask > 0)).astype(np.uint8)
                    _, labels = cv2.connectedComponents(candidate, connectivity=4)
                    exterior_labels = set(
                        np.unique(
                            np.concatenate(
                                [
                                    labels[0],
                                    labels[-1],
                                    labels[:, 0],
                                    labels[:, -1],
                                ]
                            )
                        ).tolist()
                    )
                    sure_labels = labels[sure_bg]
                    exterior_labels.update(
                        np.unique(sure_labels[sure_labels > 0]).tolist()
                    )
                    exterior = np.isin(labels, list(exterior_labels)) & (
                        drop_mask > 0
                    )
                    if exterior.any():
                        fg[exterior] = 0
                        fg[core > 0] = 255
                        fg[cut] = 0
                        fg = _component_attached_to(fg, core)
                        fg = cv2.morphologyEx(
                            fg, cv2.MORPH_CLOSE, _ellipse(_odd(0.006 * span))
                        )
                        fg = cv2.morphologyEx(
                            fg, cv2.MORPH_OPEN, _ellipse(_odd(0.010 * span))
                        )
                        fg = _component_attached_to(fg, core)
                        fg[core > 0] = 255
                        fg[cut] = 0

            prior_area = max(1.0, float((prior > 0).sum()))
            seg_area = float((fg > 0).sum())
            if 0.45 * prior_area <= seg_area <= 2.8 * prior_area:
                mask = fg
        except cv2.error:
            mask = prior

    # ``head_scale`` also nudges the final silhouette around the natural head
    # size; the neck / below-chin cut is applied again afterwards so growth can
    # never spill into the throat or clothes.
    grow = (scale - 1.0) * 0.06 * span
    if abs(grow) >= 1.0:
        kernel = _ellipse(_odd(2.0 * abs(grow) + 1.0))
        if grow > 0:
            mask = cv2.dilate(mask, kernel)
        else:
            mask = cv2.erode(mask, kernel)
    mask[cut] = 0

    # Round off GrabCut's ragged pixel edge: a real head silhouette is smooth.
    blur = cv2.GaussianBlur(mask, (0, 0), max(1.0, 0.014 * span))
    mask = np.where(blur >= 127, 255, 0).astype(np.uint8)
    mask[cut] = 0
    mask = _component_attached_to(mask, core)

    full = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.where(full >= 127, 255, 0).astype(np.uint8)


def _pyramid_fill(
    image: np.ndarray, valid: np.ndarray, levels: int = 7
) -> np.ndarray:
    """Smoothly extrapolate ``valid`` pixels over the invalid ones.

    Premultiplied colour moments and weights are both downsampled, so their
    ratio is a true normalised average: invalid pixels contribute nothing and
    no halo / brightness blow-up can leak from the removed area.
    """
    img = np.asarray(image, dtype=np.float32)
    weight = np.clip(np.asarray(valid, dtype=np.float32), 0.0, 1.0)
    moments = img * weight[..., None]
    pyramid = [(moments, weight.copy())]
    for _ in range(int(levels)):
        if min(weight.shape[:2]) <= 8:
            break
        moments = cv2.pyrDown(moments)
        weight = cv2.pyrDown(weight)
        pyramid.append((moments, weight.copy()))

    coarse_moments, coarse_weight = pyramid[-1]
    total = float(coarse_weight.sum())
    if total > 1e-6:
        fill = coarse_moments / np.maximum(coarse_weight[..., None], 1e-6)
    else:
        fill = np.zeros(coarse_moments.shape, dtype=np.float32)

    for level_moments, level_weight in reversed(pyramid[:-1]):
        up = cv2.pyrUp(
            fill, dstsize=(level_weight.shape[1], level_weight.shape[0])
        ).astype(np.float32)
        if up.shape[:2] != level_weight.shape[:2]:
            up = cv2.resize(
                fill,
                (level_weight.shape[1], level_weight.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        known = level_weight > 1e-4
        current = np.where(
            known[..., None],
            level_moments / np.maximum(level_weight[..., None], 1e-6),
            up,
        )
        confidence = np.clip(level_weight, 0.0, 1.0)[..., None]
        fill = (current * confidence + up * (1.0 - confidence)).astype(
            np.float32
        )
    return np.clip(fill, 0.0, 255.0)


def _clean_target_head(
    target_rgb: np.ndarray,
    points: np.ndarray,
    target_head: np.ndarray,
    *,
    keep: np.ndarray | None,
    include_neck: bool,
    span: float,
) -> np.ndarray:
    """Replace the target's own head shell with its surrounding background.

    The removed region is the target head silhouette (grown by a hairline
    margin) minus ``keep`` (the inner face the face swapper fills later) and
    minus everything below the chin / in the neck column, so the throat,
    collar and clothes are never touched.  The hole is filled by extrapolating
    only true background pixels (never the kept face, the neck, the clothes or
    leftover hair), so the fill matches the wall / backdrop colour instead of
    smearing skin or hair across it.
    """
    height, width = target_rgb.shape[:2]
    grow = max(1, int(round(0.012 * span)))
    region = cv2.dilate(target_head, _ellipse(_odd(2 * grow + 1)))
    if not region.any():
        return target_rgb
    rows = np.nonzero(region.any(axis=1))[0]
    cols = np.nonzero(region.any(axis=0))[0]
    pad = int(round(0.22 * span))
    y0 = max(0, int(rows.min()) - pad)
    y1 = min(height, int(rows.max()) + pad + 1)
    x0 = max(0, int(cols.min()) - pad)
    x1 = min(width, int(cols.max()) + pad + 1)
    roi = target_rgb[y0:y1, x0:x1]
    roi_h, roi_w = roi.shape[:2]
    roi_region = region[y0:y1, x0:x1].copy()
    # Strictly above the chin: the throat, jaw underside and collar must never
    # be cleaned, or a bright "cut" strip appears under the chin.
    roi_cut = _exclusion_mask(
        points,
        (roi_h, roi_w),
        include_neck=include_neck,
        tolerance=0.0,
        origin=(x0, y0),
    )
    roi_region[roi_cut] = 0
    if keep is not None:
        roi_region[keep[y0:y1, x0:x1] > 0] = 0
    if not roi_region.any():
        return target_rgb
    remove = np.where(roi_region > 0, 255, 0).astype(np.uint8)

    # Donor pixels: only true background around the head.  Exclude a safety
    # margin around the removed head (anti-aliased hair edge), the kept face
    # (skin), the neck / body column below the chin and the clothes.
    margin = _odd(0.025 * span)
    blocked = cv2.dilate(remove, _ellipse(margin)) > 0
    if keep is not None:
        roi_keep = keep[y0:y1, x0:x1]
        blocked |= cv2.dilate(roi_keep, _ellipse(_odd(0.03 * span))) > 0
    v_up, lateral, face_w, _face_h = _face_coordinates(
        points, (roi_h, roi_w), origin=(x0, y0)
    )
    body = (np.abs(lateral) <= 1.05 * face_w) & (v_up < 0.0)
    blocked |= body
    donors = (~blocked) & ~roi_cut
    if float(donors.sum()) < 0.015 * donors.size:
        # Tight crop with almost no background around the head: fall back to
        # "anything that is not being removed" and, failing that, leave the
        # frame alone rather than smearing skin or clothes over the old hair.
        donors = ~(remove > 0)
        if float(donors.sum()) < 0.015 * donors.size:
            return target_rgb

    fill = _pyramid_fill(roi, donors, levels=8)
    fill = cv2.GaussianBlur(fill, (0, 0), max(1.0, 0.010 * span))
    soft = cv2.GaussianBlur(
        (remove > 0).astype(np.float32), (0, 0), max(1.0, 0.014 * span)
    )
    soft = np.maximum(soft, (remove > 0).astype(np.float32))[..., None]
    out = target_rgb.astype(np.float32)
    out[y0:y1, x0:x1] = (
        roi.astype(np.float32) * (1.0 - soft)
        + fill.astype(np.float32) * soft
    )
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)



def swap_head(
    source_rgb: np.ndarray,
    target_rgb: np.ndarray,
    source_points: Sequence[Sequence[float]],
    target_points: Sequence[Sequence[float]],
    *,
    strength: float = 1.0,
    include_neck: bool = False,
    include_face: bool = False,
    head_scale: float = 1.0,
    feather: float = 1.0,
    harmonize: bool = True,
    harmonize_strength: float = 0.6,
) -> np.ndarray:
    """Transfer the source head shell (hair, ears, contour) onto the target.

    ``strength`` in ``[0, 1]`` scales the final alpha (0 returns the target
    unchanged).  ``include_face=False`` (default) leaves the target's inner
    face (68-point hull + forehead, slightly inset) untouched so the face
    swapper can repaint it in place with the target's own landmarks and
    expression; ``True`` pastes the source face pixels too (standalone use).
    The neck and clothes are excluded from both the source mask and the target
    cleanup unless ``include_neck=True``.  ``feather`` scales the edge
    softness.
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
        matrix = head_similarity(src_pts[_STABLE_68], dst_pts[_STABLE_68])
    else:
        matrix = head_similarity(src_pts, dst_pts)

    # 1. Source head silhouette (hair, ears, contour; never neck/clothes), then
    # warp image, mask and a border fade into the target frame.
    src_head = _segment_head(
        source,
        src_pts,
        include_neck=include_neck,
        head_scale=head_scale,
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
    # Fade the mask softly where the source head runs into the source photo
    # border instead of cutting it with a hard straight line.
    src_span = float(max(np.ptp(src_pts[:, 0]), np.ptp(src_pts[:, 1])))
    fade_px = max(2.0, 0.025 * src_span)
    inside = np.zeros(source.shape[:2], dtype=np.uint8)
    inside[1:-1, 1:-1] = 255
    border_distance = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    border_ramp = np.clip(border_distance / fade_px, 0.0, 1.0)
    warped_ramp = cv2.warpAffine(
        border_ramp.astype(np.float32),
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    warped_mask = np.clip(
        warped_mask.astype(np.float32) * warped_ramp, 0.0, 255.0
    ).astype(np.uint8)

    # 2. Keep the target's inner face for the face swapper (unless asked not
    # to): everything inside the target's own face hull + forehead stays
    # exactly as it is, including the mouth / expression.
    hole = None
    keep_clean = None
    if not include_face:
        full_face = _filled_polygon(
            face_mask_polygon(dst_pts), (height, width)
        )
        # The hole for the pasted shell is inset from the face hull: the source
        # ring then reaches under the face swapper's own soft mask, so the two
        # meet inside the swapper's overlap band instead of on a hard polygon
        # edge across the forehead and temples.
        margin = max(1, int(round(0.015 * span)))
        hole = cv2.erode(
            full_face,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)
            ),
        )
        # The target cleanup keeps the whole face hull plus a small rim: the
        # area under the hole must show the target's own skin, never backdrop
        # fill, otherwise a bright/dark rim glows around the face.
        grow_keep = max(1, int(round(0.010 * span)))
        keep_clean = cv2.dilate(
            full_face,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * grow_keep + 1, 2 * grow_keep + 1)
            ),
        )

    # 2b. Remove the target's own head shell (hair, ears, face if replaced)
    # from under the paste; otherwise the old hair sticks out around a smaller
    # pasted head and the result looks shifted sideways.  The region below the
    # chin (throat, collar, clothes) is never touched.
    target_head = _segment_head(
        target,
        dst_pts,
        include_neck=include_neck,
        head_scale=head_scale,
    )
    clean_target = _clean_target_head(
        target,
        dst_pts,
        target_head,
        keep=keep_clean,
        include_neck=include_neck,
        span=span,
    )

    # 3. Soft silhouette edge: inset slightly and blur so the background halo
    # around the source hair never shows and the seam follows the hair line.
    warped_mask = np.where(warped_mask >= 127, 255, 0).astype(np.uint8)
    edge = max(1, int(round(0.008 * span * max(feather, 0.0))))
    if edge > 0:
        warped_mask = cv2.erode(
            warped_mask,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * edge + 1, 2 * edge + 1)
            ),
        )
    sigma = max(0.8, 0.010 * span * max(feather, 0.0))
    soft = cv2.GaussianBlur(warped_mask, (0, 0), sigma).astype(np.float32) / 255.0
    if hole is not None:
        # Cut the inner-face hole *after* the edge blur: blurring the hole
        # edge would let the cleaned target backdrop bleed in as a rim around
        # the face.
        hole_soft = cv2.GaussianBlur(
            hole.astype(np.float32) / 255.0, (0, 0), max(0.8, 0.003 * span)
        )
        # Keep the hole itself strictly empty (target face pixels untouched);
        # only the ring just outside it gets a soft anti-aliased edge.
        hole_soft = np.where(hole > 0, 1.0, hole_soft)
        soft *= 1.0 - np.clip(hole_soft, 0.0, 1.0)
    # Hard guarantee: the blur above must never bleed the paste below the chin
    # (throat, jaw underside, collar, clothes stay bit-exact target pixels).
    soft[
        _exclusion_mask(
            dst_pts, (height, width), include_neck=include_neck, tolerance=0.0
        )
    ] = 0.0
    if float(soft.max()) < 0.01:
        return target.copy()

    # 4. Match the pasted *skin* (temples, ears, jaw ring) to the target's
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

    # 5. Composite onto the cleaned target (background fill where the old head
    # used to be); the colour reference stays the original target.
    alpha = (soft * strength)[..., None]
    blended = (
        warped.astype(np.float32) * alpha
        + clean_target.astype(np.float32) * (1.0 - alpha)
    )
    return np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)


__all__ = ["head_polygon", "head_similarity", "swap_head"]
