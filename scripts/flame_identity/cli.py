"""Command line entry point.

Examples::

    # identity from a source photo, target from another photo (insightface needed)
    python -m scripts.flame_identity.cli --source face.jpg --target clip_frame.png -o out.png

    # identity from a fitted FLAME model instead of a photo
    python -m scripts.flame_identity.cli --source-face none --flame-fit fit.npz \\
        --target clip_frame.png --flame-model models/flame/flame2020.npz -o out.png

    # fully offline: both sides from 68-landmark JSON files
    python -m scripts.flame_identity.cli --source-landmarks s.json \\
        --target v.png --target-landmarks t.json -o out.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from PIL import Image

from .extractors import InsightFaceProvider
from .flame import FlameFit, FlameModel, shape_from_flame
from .pipeline import extract_source_shape, retarget_identity_geometry
from .types import FlameIdentityError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.flame_identity.cli",
        description="Retarget face geometry toward a source identity (FLAME/3DMM aware).",
    )
    parser.add_argument("--target", required=True, help="image whose face is modified")
    parser.add_argument("--source", help="source face image (default identity source)")
    parser.add_argument("--source-landmarks", help="68-point JSON for the source identity")
    parser.add_argument("--flame-fit", help=".npz/.json with FLAME shape coefficients")
    parser.add_argument("--target-landmarks", help="68-point JSON for the target face")
    parser.add_argument("--flame-model", default=None, help="FLAME .npz (or set ROOP_FLAME_MODEL)")
    parser.add_argument("-o", "--output", default="retargeted.png")
    parser.add_argument("--strength", type=float, default=0.6, help="0..1, default 0.6")
    parser.add_argument("--feather", type=float, default=0.25, help="edge softness, fraction of face width")
    parser.add_argument("--face-index", type=int, default=0, help="which detected face (left to right)")
    parser.add_argument("--report", help="write the report as JSON to this path")
    return parser


def _load_landmark_file(path: str):
    from .extractors import JsonProvider

    return JsonProvider(path).points


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        provider = None
        target_points = None
        if args.target_landmarks:
            target_points = _load_landmark_file(args.target_landmarks)
        else:
            provider = InsightFaceProvider(face_index=args.face_index)

        flame_model = FlameModel(args.flame_model) if args.flame_model else None

        if args.flame_fit:
            if flame_model is None:
                flame_model = FlameModel()  # env var / models/flame
            source_shape = shape_from_flame(flame_model, FlameFit.from_file(args.flame_fit))
        elif args.source_landmarks:
            source_shape = extract_source_shape(
                _load_landmark_file(args.source_landmarks)
            )
        elif args.source:
            source_shape = extract_source_shape(
                args.source,
                provider=provider or InsightFaceProvider(face_index=args.face_index),
            )
        else:
            print(
                "error: provide --source, --source-landmarks or --flame-fit",
                file=sys.stderr,
            )
            return 2

        image = Image.open(args.target).convert("RGB")
        result = retarget_identity_geometry(
            image,
            source_shape,
            target_landmarks=target_points,
            provider=provider,
            face_index=args.face_index,
            strength=args.strength,
            feather=args.feather,
        )
        output = result.save(args.output)

        report = result.report
        print(f"wrote {output}")
        print(
            "identity distance: {:.4f} -> {:.4f}  ({}% of the gap removed)".format(
                report.distance_before,
                report.distance_after,
                round(100 * report.improvement, 1),
            )
        )
        print(
            "landmark displacement: mean {:.1f}px, max {:.1f}px".format(
                report.mean_displacement_px, report.max_displacement_px
            )
        )
        for mode, delta in report.delta().items():
            print(f"  {mode:<12} {delta:+.4f}")

        if args.report:
            Path(args.report).write_text(
                json.dumps(report.to_dict(), indent=2), encoding="utf-8"
            )
        return 0

    except FlameIdentityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
