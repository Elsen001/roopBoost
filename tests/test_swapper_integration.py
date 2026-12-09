"""Integration tests for ``scripts.swapper.swap_face`` without any model.

``swap_face`` wires detection -> swapper -> refiners -> seam blender -> mouth
lock.  These tests drive it with a fake swapper and a fake detected face so the
compositing order and the seam mask can be checked on CPU.
"""

import os
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

import scripts.swapper as swapper
from scripts.flame_identity.blending import PyramidBlender


def _ring_points(count=68, center=(100.0, 100.0), radius=60.0) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return np.stack(
        [
            center[0] + radius * np.cos(angles),
            center[1] + radius * np.sin(angles),
        ],
        axis=1,
    ).astype(np.float32)


class _PaintSwapper:
    """Repaints a disc larger than the landmark hull, like a real swapper."""

    def __init__(self, color_bgr=(200, 170, 150), radius=70):
        self.color_bgr = color_bgr
        self.radius = radius
        self.calls = []

    def swap(self, image_bgr, source_face, target_face):
        self.calls.append((source_face, target_face))
        result = np.array(image_bgr, copy=True)
        cv2.circle(result, (100, 100), self.radius, self.color_bgr, -1)
        return result


def _run_swap(monkeypatch, seam_blender):
    """Run swap_face on a synthetic 200x200 frame and return (bgr, swapper)."""
    points = _ring_points()
    target_face = SimpleNamespace(
        landmark_3d_68=points,
        kps=points[:5],
        bbox=np.array([40.0, 40.0, 160.0, 160.0], dtype=np.float32),
    )

    def fake_convert(_image, **_kwargs):
        return False, tempfile.NamedTemporaryFile(delete=False, suffix=".png")

    monkeypatch.setattr(swapper, "convert_to_sd", fake_convert)
    monkeypatch.setattr(swapper, "get_face_single", lambda *a, **k: target_face)

    target_rgb = np.full((200, 200, 3), 20, dtype=np.uint8)
    target_pil = Image.fromarray(target_rgb)
    source_pil = Image.fromarray(target_rgb)

    fake = _PaintSwapper()
    result = swapper.swap_face(
        source_pil,
        target_pil,
        swapper=fake,
        source_face=object(),
        faces_index={0},
        seam_blender=seam_blender,
        preserve_mouth=False,
    )
    try:
        with Image.open(result.path) as image:
            rgb = np.array(image.convert("RGB"))
    finally:
        os.unlink(result.path)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), fake


def test_seam_blend_keeps_the_repainted_region_outside_the_landmark_hull(
    monkeypatch,
):
    """Regression: the seam blend used to restore the target over the outer swap.

    The fake swapper repaints a 70 px disc while the 68 landmarks describe a
    60 px hull.  A hull-only multiband mask copied the original background back
    over the ring between the two radii, which reverts the face swap.
    """
    output, fake = _run_swap(monkeypatch, PyramidBlender(levels=4))

    assert len(fake.calls) == 1  # the swapper was actually driven by swap_face
    # (100, 165) is inside the repainted disc but outside the landmark hull.
    far = output[165, 100]
    assert far.astype(int).sum() > 300, far  # skin tone, not the 20,20,20 target
    # Unchanged background stays bit-exact.
    np.testing.assert_array_equal(output[2:6, 2:6], np.full((4, 4, 3), 20))


def test_identity_transfer_score_compares_the_swapped_face_with_both_inputs(
    monkeypatch,
):
    """The no-op guard needs to know whose identity the result carries."""
    import scripts.swapper as swapper_module

    def make_face(vector):
        return SimpleNamespace(normed_embedding=np.asarray(vector, dtype=np.float32))

    source = make_face([1.0, 0.0, 0.0])
    target = make_face([0.0, 1.0, 0.0])
    swapped = make_face([0.9, 0.1, 0.0])
    faces = iter([swapped, target])
    monkeypatch.setattr(
        swapper_module, "get_face_single", lambda *args, **kwargs: next(faces)
    )
    monkeypatch.setattr(
        swapper_module,
        "_face_detection_array",
        lambda image: np.zeros((4, 4, 3), dtype=np.uint8),
    )

    score = swapper_module.identity_transfer_score(
        source, Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))
    )

    assert score is not None
    cos_source, cos_target = score
    assert cos_source >= 0.89
    assert abs(cos_target) < 0.2


def test_refiner_identity_guard_drops_a_stage_that_reverts_the_swap(monkeypatch):
    """A relight/repaint stage that restores the target face must not win.

    The guard measures the swapped identity before and after every refiner and
    keeps the previous frame when a stage drops it back to the target, so the
    "bütün xanaları seçdim, şəkil dəyişmədi" case still returns the swap.
    """
    from types import SimpleNamespace

    target_bgr = np.full((64, 64, 3), 20, dtype=np.uint8)
    result_bgr = np.full((64, 64, 3), 200, dtype=np.uint8)
    face = SimpleNamespace(
        landmark_3d_68=_ring_points(center=(32.0, 32.0), radius=20.0),
        kps=_ring_points(5, (32.0, 32.0), 10.0),
    )

    def make_face(vector):
        return SimpleNamespace(
            normed_embedding=np.asarray(vector, dtype=np.float32)
        )

    # First detection is the swapped face (matches the source), the second one
    # is the target's identity after the destructive refiner ran.
    detections = iter([make_face([1.0, 0.0]), make_face([0.0, 1.0])])
    monkeypatch.setattr(
        swapper, "get_face_single", lambda *args, **kwargs: next(detections)
    )
    monkeypatch.setattr(
        swapper,
        "_face_detection_array",
        lambda image: np.zeros((8, 8, 3), dtype=np.uint8),
    )

    class ReferencePaster:
        def __call__(self, image, mask_points=None, reference=None):
            return np.asarray(reference)  # copies the target frame back

    guarded = swapper._apply_face_refiner(
        result_bgr,
        target_bgr,
        [face],
        ReferencePaster(),
        identity_guard=np.array([1.0, 0.0], dtype=np.float32),
    )

    np.testing.assert_array_equal(guarded, result_bgr)
