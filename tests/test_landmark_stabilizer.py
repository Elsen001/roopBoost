"""Video landmark stabilisation (One Euro + swapper integration)."""

import os
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image

import scripts.swapper as swapper
from scripts.flame_identity.temporal import LandmarkSmoother
from scripts.swapper import _stabilize_face_landmarks

BASE = np.array(
    [
        [40.0, 50.0],
        [60.0, 50.0],
        [50.0, 65.0],
        [40.0, 80.0],
        [60.0, 80.0],
    ],
    dtype=np.float64,
)


def _jittered_sequence(frames=90, motion=0.0):
    raw = []
    for index in range(frames):
        shift = np.array([motion * index, 0.0])
        # Deterministic sub-pixel wobble, like a detector on a still face.
        wobble = np.array(
            [
                np.sin(index * 1.7 + point * 0.9)
                for point in range(5)
            ]
        )
        x = wobble * 1.6
        y = np.cos(index * 1.3 + np.arange(5) * 0.7) * 1.6
        raw.append(BASE + shift + np.stack([x, y], axis=1))
    return raw


def test_landmark_smoother_reduces_static_jitter():
    frames = _jittered_sequence(motion=0.0)
    smoother = LandmarkSmoother(fps=30.0)
    smoothed = [smoother.smooth(points) for points in frames]

    raw_tail = np.stack(frames[20:])
    smooth_tail = np.stack(smoothed[20:])
    raw_std = float(np.std(raw_tail[:, 0, 0]))
    smooth_std = float(np.std(smooth_tail[:, 0, 0]))
    assert smooth_std < raw_std * 0.75
    # The filter must not drift away from the true position.
    assert abs(float(np.mean(smooth_tail[:, :, 0])) - float(BASE[:, 0].mean())) < 1.0


def test_landmark_smoother_tracks_motion_without_large_lag():
    frames = _jittered_sequence(motion=2.0)
    smoother = LandmarkSmoother(fps=30.0)
    smoothed = [smoother.smooth(points) for points in frames]

    truth = np.stack(
        [BASE + np.array([2.0 * index, 0.0]) for index in range(len(frames))]
    )
    error = np.stack(smoothed[20:]) - truth[20:]
    # One Euro follows real motion; only a small residual lag is acceptable.
    assert float(np.mean(np.linalg.norm(error, axis=2))) < 2.5


def test_landmark_smoother_resets_on_a_scene_cut():
    smoother = LandmarkSmoother(fps=30.0)
    first = smoother.smooth(BASE)
    then = smoother.smooth(BASE + np.array([200.0, 0.0]))
    np.testing.assert_allclose(first, BASE)
    # The large jump must snap to the new face instead of averaging the two.
    np.testing.assert_allclose(then, BASE + np.array([200.0, 0.0]), atol=0.5)


class _ShiftSmoother:
    def smooth(self, points, *, key=0):
        return np.asarray(points, dtype=np.float64) + np.array([5.0, -3.0])


def test_stabilizer_applies_the_rigid_delta_to_68_points_and_bbox():
    native = np.zeros((68, 2), dtype=np.float64)
    native[:, 0] = np.linspace(20.0, 120.0, 68)
    native[:, 1] = np.linspace(30.0, 130.0, 68)
    face = SimpleNamespace(
        kps=BASE.copy(),
        _roopboost_landmark_68=native.copy(),
        bbox=np.array([10.0, 20.0, 110.0, 120.0], dtype=np.float32),
    )

    _stabilize_face_landmarks(face, _ShiftSmoother(), key=0)

    np.testing.assert_allclose(face.kps, BASE + np.array([5.0, -3.0]))
    np.testing.assert_allclose(
        face._roopboost_landmark_68, native + np.array([5.0, -3.0])
    )
    np.testing.assert_allclose(
        face.bbox, np.array([15.0, 17.0, 115.0, 117.0]), atol=1e-5
    )


def test_swap_face_passes_stabilized_keypoints_to_the_swapper(monkeypatch):
    captured = {}

    class FakeSwapper:
        def swap(self, image_bgr, _source_face, target_face):
            captured["kps"] = np.asarray(target_face.kps, dtype=np.float64).copy()
            return image_bgr

    face = SimpleNamespace(
        kps=BASE.copy(),
        bbox=np.array([10.0, 20.0, 110.0, 120.0], dtype=np.float32),
    )

    def fake_convert(_image, **_kwargs):
        return False, tempfile.NamedTemporaryFile(delete=False, suffix=".png")

    monkeypatch.setattr(swapper, "convert_to_sd", fake_convert)
    monkeypatch.setattr(swapper, "get_face_single", lambda *a, **k: face)

    image = Image.new("RGB", (160, 160))
    result = swapper.swap_face(
        image,
        image,
        swapper=FakeSwapper(),
        source_face=object(),
        faces_index={0},
        landmark_smoother=_ShiftSmoother(),
    )
    try:
        np.testing.assert_allclose(
            captured["kps"], BASE + np.array([5.0, -3.0])
        )
    finally:
        os.unlink(result.path)
