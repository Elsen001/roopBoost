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


def test_refiner_geometry_guard_rejects_a_face_that_moved(monkeypatch):
    """A repaint that shifts the face must not feed stale landmarks downstream."""
    target_bgr = np.full((96, 96, 3), 20, dtype=np.uint8)
    result_bgr = np.full((96, 96, 3), 200, dtype=np.uint8)
    before = _ring_points(center=(48.0, 48.0), radius=24.0)
    moved = before + np.array([12.0, 0.0], dtype=np.float32)

    face = SimpleNamespace(landmark_3d_68=before)
    shifted_face = SimpleNamespace(landmark_3d_68=moved)
    monkeypatch.setattr(
        swapper, "get_face_single", lambda *args, **kwargs: shifted_face
    )

    class NoopShifter:
        def __call__(self, image, mask_points=None, reference=None):
            return np.asarray(image)

    guarded = swapper._apply_face_refiner(
        result_bgr,
        target_bgr,
        [face],
        NoopShifter(),
        face_indices=[0],
    )

    # 12 px on a 48 px span is 25 % drift: the stage is rejected and the
    # pre-refiner result (with its original landmarks) is kept.
    np.testing.assert_array_equal(guarded, result_bgr)
    np.testing.assert_array_equal(
        np.asarray(face.landmark_3d_68, dtype=np.float32), before
    )


def test_attach_landmarks_prefers_the_detectors_real_3d68_points():
    """A detector that already measured 68 points must not be second-guessed."""
    points = _ring_points()
    face = SimpleNamespace(landmark_3d_68=points, kps=points[:5])

    class ExplodingProvider:
        def predict(self, *args, **kwargs):
            raise AssertionError("provider must not run when landmark_3d_68 exists")

    swapper._attach_predicted_landmarks(
        face, ExplodingProvider(), np.zeros((200, 200, 3), dtype=np.uint8)
    )

    assert getattr(face, "_roopboost_landmark_68", None) is None
    np.testing.assert_allclose(swapper._face_points(face), points, atol=1e-6)


def test_identity_crop_is_a_square_source_face():
    image = Image.fromarray(np.full((200, 300, 3), 40, dtype=np.uint8))
    face = SimpleNamespace(
        bbox=np.array([100.0, 40.0, 160.0, 100.0], dtype=np.float32)
    )

    crop = swapper._identity_crop(image, face)

    assert crop.size == (512, 512)
    assert crop.mode == "RGB"


def test_apply_face_refiner_forwards_identity_to_flagged_stage():
    target_bgr = np.full((64, 64, 3), 20, dtype=np.uint8)
    result_bgr = np.full((64, 64, 3), 200, dtype=np.uint8)
    face = SimpleNamespace(
        landmark_3d_68=_ring_points(center=(32.0, 32.0), radius=20.0)
    )
    seen = {}

    class IdentityRefiner:
        needs_identity = True
        moves_geometry = False

        def __call__(self, image, *, mask_points=None, reference=None, identity=None):
            seen["identity"] = identity
            return np.asarray(image)

    payload = {"image": "face-crop", "embedding": np.ones(512, dtype=np.float32)}
    refined = swapper._apply_face_refiner(
        result_bgr,
        target_bgr,
        [face],
        IdentityRefiner(),
        identity=payload,
    )

    assert seen["identity"] is payload
    np.testing.assert_array_equal(refined, result_bgr)


def test_warp_target_for_mouth_keeps_the_target_open_mouth():
    """A swap rendered with closed lips must not close the target's open mouth."""
    from scripts.flame_identity.landmarks import TEMPLATE_68
    from scripts.flame_identity.mouth import mouth_openness

    points = (TEMPLATE_68 + 1.0) * 0.5 * 199.0
    closed = points.copy()
    opened = points.copy()
    opened[61:64, 1] -= 10.0
    opened[65:68, 1] += 10.0

    shift = np.array([3.0, 2.0])
    swapped_points = opened + shift
    # Only the mouth moved in the result: the swap drew closed lips.
    swapped_points[48:68] = closed[48:68] + shift

    image = np.zeros((200, 200, 3), dtype=np.uint8)
    targets, warped = swapper._warp_target_for_mouth(
        image, [opened], [swapped_points]
    )

    assert len(targets) == 1
    assert warped[0].shape == opened.shape
    # Pose moved by the shift, but the target's mouth stays open.
    assert abs(mouth_openness(warped[0]) - mouth_openness(opened)) < 0.02
    assert abs(float(warped[0][8, 0] - opened[8, 0]) - shift[0]) < 1.0
    assert abs(float(warped[0][8, 1] - opened[8, 1]) - shift[1]) < 1.0


def _swap_mouth_image(monkeypatch, *, include_lips):
    from scripts.flame_identity.landmarks import TEMPLATE_68
    from scripts.flame_identity.mouth import mouth_mask, mouth_seam_mask

    size = 200
    points = (TEMPLATE_68 + 1.0) * 0.5 * (size - 1)
    face = SimpleNamespace(
        landmark_3d_68=points,
        kps=points[:5],
        bbox=np.array(
            [points[:, 0].min(), points[:, 1].min(),
             points[:, 0].max(), points[:, 1].max()],
            dtype=np.float32,
        ),
    )
    target_color = np.array([30, 20, 10], dtype=np.uint8)  # BGR of the RGB fill
    target_fill_rgb = (10, 20, 30)
    swapped_lip = np.array([200, 180, 60], dtype=np.uint8)

    class ClosedMouthSwapper:
        def swap(self, image_bgr, source_face, target_face):
            out = np.array(image_bgr, copy=True)
            mask = mouth_mask(points, out.shape, feather=0.0) > 0
            out[mask] = swapped_lip
            return out

    def fake_convert(_image, **_kwargs):
        return False, tempfile.NamedTemporaryFile(delete=False, suffix=".png")

    monkeypatch.setattr(swapper, "convert_to_sd", fake_convert)
    monkeypatch.setattr(swapper, "get_face_single", lambda *a, **k: face)

    target = Image.fromarray(
        np.full((size, size, 3), target_fill_rgb, dtype=np.uint8)
    )
    result = swapper.swap_face(
        target,
        target,
        swapper=ClosedMouthSwapper(),
        source_face=object(),
        faces_index={0},
        include_lips=include_lips,
        preserve_mouth=True,
    )
    try:
        with Image.open(result.path) as image:
            rgb = np.array(image.convert("RGB"))
    finally:
        os.unlink(result.path)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    lips = mouth_mask(points, (size, size), lips_only=True, feather=0.0) > 0
    seam = mouth_seam_mask(points, (size, size), feather=0.0)
    dilated_seam = cv2.dilate(seam, np.ones((5, 5), dtype=np.uint8)) > 0
    core = lips & ~dilated_seam
    assert core.any()
    return bgr[core].mean(axis=0), target_color, swapped_lip


def test_swap_face_mouth_toggle_controls_closed_mouth_lips(monkeypatch):
    """`swap_mouth` off restores the target lips; on keeps the swapped lips."""
    kept, _, _ = _swap_mouth_image(monkeypatch, include_lips=False)
    on, target_color, swapped_lip = _swap_mouth_image(
        monkeypatch, include_lips=True
    )

    target_color = target_color.astype(np.float32)
    swapped_lip = swapped_lip.astype(np.float32)

    # With the toggle off the lip band moves towards the target colour; with it
    # on the swapped lip colour survives.
    assert np.abs(kept - target_color).mean() < np.abs(on - target_color).mean()
    assert np.abs(on - swapped_lip).mean() < np.abs(kept - swapped_lip).mean()
