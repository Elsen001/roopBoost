"""Render a synthetic face, retarget it, and save a before/after pair.

Useful as a smoke test and as a visual check that needs no photo, no detector and
no model download::

    python -m scripts.flame_identity.demo --output-dir demo_out --strength 0.8

The synthetic portrait is drawn *from* the same 68 landmarks the retargeter
consumes, so what you see is exactly the geometry change the pipeline applies.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from .extractors import ArrayProvider
from .landmarks import TEMPLATE_68, face_span, shape_from_points
from .pipeline import retarget_identity_geometry

SKIN = (222, 186, 160)
SKIN_SHADOW = (196, 158, 134)
HAIR = (58, 44, 38)
LIP = (176, 98, 96)
LIP_INNER = (96, 48, 52)
BROW = (70, 52, 44)


def to_pixels(
    size: Tuple[int, int] = (512, 512),
    scale: float = 1.0,
    angle: float = 0.0,
) -> np.ndarray:
    """Fit the canonical template into an image of ``size``."""
    height, width = size
    pts = TEMPLATE_68 * (0.34 * min(width, height) * scale)
    theta = np.deg2rad(angle)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return pts @ rot.T + np.array([width * 0.5, height * 0.52])


def render_face(points: np.ndarray, size: Tuple[int, int] = (512, 512)) -> np.ndarray:
    """Draw a cartoon-ish but anatomically plausible portrait from landmarks."""
    height, width = size
    yy, xx = np.mgrid[0:height, 0:width]
    bg = np.stack(
        [
            40 + 60 * (xx / max(width - 1, 1)),
            46 + 40 * (yy / max(height - 1, 1)),
            58 + 50 * (xx / max(width - 1, 1)) * (yy / max(height - 1, 1)),
        ],
        axis=-1,
    ).astype(np.float32)
    canvas = np.clip(bg, 0, 255).astype(np.uint8)

    p = np.asarray(points, dtype=np.float64)
    left_temple, right_temple = p[0], p[16]
    forehead_y = p[19, 1] - 0.55 * (p[8, 1] - p[19, 1])
    centre_x = 0.5 * (left_temple[0] + right_temple[0])
    radius = 0.5 * (right_temple[0] - left_temple[0]) * 1.02

    arc = [
        (
            centre_x + np.cos(t) * radius,
            left_temple[1] + (forehead_y - left_temple[1]) * np.sin(t),
        )
        for t in np.linspace(np.pi, 0.0, 48)
    ]
    head = arc + [tuple(pt) for pt in p[15:0:-1]]
    cv2.fillPoly(canvas, [np.round(head).astype(np.int32)], SKIN)

    # Cheek shading: blur a *skin-only* layer.  Blurring the composited canvas
    # would mix background colours into the skin rim and produce a pale halo.
    face_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(face_mask, [np.round(head).astype(np.int32)], 255)
    skin_layer = np.full_like(canvas, SKIN)
    cv2.ellipse(
        skin_layer,
        (int(p[3, 0]), int(p[3, 1])),
        (int(0.20 * radius), int(0.16 * radius)),
        0, 0, 360, SKIN_SHADOW, -1,
    )
    cv2.ellipse(
        skin_layer,
        (int(p[13, 0]), int(p[13, 1])),
        (int(0.20 * radius), int(0.16 * radius)),
        0, 0, 360, SKIN_SHADOW, -1,
    )
    skin_layer = cv2.GaussianBlur(skin_layer, (0, 0), 12)
    # Hard-ish alpha (1.5 px) on purpose: a wide blur here would paint a light
    # rim *outside* the silhouette, which later looks like a warping artifact.
    alpha = cv2.GaussianBlur(face_mask, (0, 0), 1.5).astype(np.float32)[
        ..., None
    ] / 255.0
    canvas = np.clip(skin_layer * alpha + canvas * (1 - alpha), 0, 255).astype(np.uint8)

    # Hair as an arc above the forehead.
    cv2.ellipse(
        canvas,
        (int(centre_x), int(forehead_y + 0.18 * (p[8, 1] - forehead_y))),
        (int(radius * 1.12), int(0.42 * (p[8, 1] - forehead_y))),
        0, 180, 360, HAIR, -1,
    )

    for eye_slice, mirror in ((slice(36, 42), 1.0), (slice(42, 48), 1.0)):
        eye = p[eye_slice]
        centre = eye.mean(axis=0)
        axes = (
            max(4, int(0.55 * np.ptp(eye[:, 0]))),
            max(3, int(0.55 * np.ptp(eye[:, 1]) + 0.006 * face_span(points))),
        )
        cv2.ellipse(
            canvas, tuple(np.round(centre).astype(int)), axes, 0, 0, 360,
            (245, 245, 242), -1,
        )
        iris = tuple((centre + np.array([0.0, 0.0])).round().astype(int))
        cv2.circle(canvas, iris, max(2, int(axes[0] * 0.45)), (62, 48, 40), -1)
        cv2.circle(canvas, iris, max(1, int(axes[0] * 0.18)), (16, 14, 14), -1)

    thickness = max(2, int(0.012 * face_span(points)))
    for brow in (np.arange(17, 22), np.arange(22, 27)):
        cv2.polylines(
            canvas,
            [np.round(p[brow]).astype(np.int32)],
            False,
            BROW,
            thickness,
            lineType=cv2.LINE_AA,
        )

    cv2.polylines(
        canvas,
        [np.round(p[np.arange(27, 31)]).astype(np.int32)],
        False,
        SKIN_SHADOW,
        max(1, thickness // 2),
        lineType=cv2.LINE_AA,
    )
    cv2.polylines(
        canvas,
        [np.round(p[np.array([31, 30, 35])]).astype(np.int32)],
        False,
        SKIN_SHADOW,
        max(1, thickness // 2),
        lineType=cv2.LINE_AA,
    )

    cv2.fillPoly(
        canvas, [np.round(p[np.arange(48, 60)]).astype(np.int32)], LIP
    )
    cv2.fillPoly(
        canvas, [np.round(p[np.arange(60, 68)]).astype(np.int32)], LIP_INNER
    )

    return canvas


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.flame_identity.demo",
        description="Synthetic before/after demo of the identity retargeter.",
    )
    parser.add_argument("--output-dir", default="demo_out")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--strength", type=float, default=0.8)
    parser.add_argument("--angle", type=float, default=0.0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    size = (args.size, args.size)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_points = to_pixels(size, scale=1.0, angle=args.angle)
    target_shape = shape_from_points(target_points)

    # "Source identity": longer face, narrower cheekbones, squarer chin.
    source_points = target_points.copy()
    centre = target_points[8]
    for indices, factor in ((np.arange(1, 16), 0.86), (np.arange(5, 12), 0.92)):
        source_points[indices, 0] = centre[0] + (
            source_points[indices, 0] - centre[0]
        ) * factor
    source_points[np.arange(5, 12), 1] = centre[1] + (
        source_points[np.arange(5, 12), 1] - centre[1]
    ) * 0.88
    source_shape = shape_from_points(source_points)

    image = render_face(target_points, size)
    result = retarget_identity_geometry(
        image,
        source_shape,
        provider=ArrayProvider(target_points),
        strength=args.strength,
    )

    before = out_dir / "demo_before.png"
    after = out_dir / "demo_after.png"
    Image.fromarray(image).save(before)
    result.save(after)

    report = result.report
    print(f"wrote {before}")
    print(f"wrote {after}")
    print(
        "identity distance {:.4f} -> {:.4f} ({}% removed), displacement mean {:.1f}px"
        .format(
            report.distance_before,
            report.distance_after,
            round(100 * report.improvement, 1),
            report.mean_displacement_px,
        )
    )
    print("target shape:", {k: round(v, 4) for k, v in target_shape.as_dict().items()})
    print("wanted shape:", {k: round(v, 4) for k, v in source_shape.as_dict().items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
