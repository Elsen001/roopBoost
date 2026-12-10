"""HRFFA high-angle landmark provider and swapper integration.

The real ONNX graph is not needed here: an injected session checks the crop,
normalization and crop->image mapping.  A second test makes sure an explicitly
selected high-angle provider actually overrides the detector's native 68 points
(that was the main integration hazard).
"""

from types import SimpleNamespace

import numpy as np

from scripts.flame_identity.extractors import HRFFA68LandmarkProvider, get_provider
from scripts.flame_identity.landmarks import TEMPLATE_68
from scripts.swapper import _attach_predicted_landmarks, _face_points


class _FakeHRFFASession:
    def __init__(self, points: np.ndarray, visibility: np.ndarray) -> None:
        self.points = points[None].astype(np.float32)
        self.visibility = visibility[None].astype(np.float32)
        self.seen_blobs = []

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 64, 64])]

    def run(self, _output_names, inputs):
        self.seen_blobs.append(np.array(inputs["images"], copy=True))
        return [self.points, self.visibility]


def test_hrffa_provider_maps_crop_points_back_to_the_image():
    out_size = 64
    # A non-degenerate face-like pattern in crop-relative coordinates.
    crop_points = 0.5 + TEMPLATE_68 * 0.1
    visibility = np.full((68, 3), -10.0, dtype=np.float32)
    visibility[:, 2] = 10.0  # class 2 = visible
    session = _FakeHRFFASession(crop_points, visibility)

    provider = HRFFA68LandmarkProvider(
        session=session,
        input_size=out_size,
        input_norm="center05",
        crop_pad=0.0,
        head_scale=2.0,
        head_lift=0.0,
        color_order="bgr",
    )

    image = np.full((200, 200, 3), 128, dtype=np.uint8)
    bbox = np.array([50.0, 50.0, 100.0, 110.0], dtype=np.float32)
    points = provider.predict(np.zeros((5, 2)), image=image, bbox=bbox)

    assert points.shape == (68, 2)
    assert np.all(np.isfinite(points))
    # face box: w=50, h=60 -> head side = max(50, 60) * 2 = 120, centre = (75, 80)
    expected = np.array([75.0, 80.0]) + TEMPLATE_68 * 0.1 * 120.0
    np.testing.assert_allclose(points, expected, atol=1e-4)

    assert len(session.seen_blobs) == 1
    blob = session.seen_blobs[0]
    assert blob.shape == (1, 3, out_size, out_size)
    assert blob.dtype == np.float32
    # center05: 128/255 -> (x - 0.5) / 0.5
    np.testing.assert_allclose(
        blob, np.full_like(blob, (128.0 / 255.0 - 0.5) / 0.5), atol=1e-5
    )
    np.testing.assert_array_equal(provider.last_visibility, np.full(68, 2))


def test_hrffa_factory_builds_the_provider():
    provider = get_provider(
        "hrffa",
        session=_FakeHRFFASession(
            np.full((68, 2), 0.5, dtype=np.float32),
            np.zeros((68, 3), dtype=np.float32),
        ),
        input_size=64,
    )
    assert isinstance(provider, HRFFA68LandmarkProvider)
    assert provider.prefer_over_native is True


def test_selected_high_angle_provider_overrides_native_68_points():
    native = np.zeros((68, 2), dtype=np.float32)
    native[:, 0] = np.linspace(10.0, 90.0, 68)
    native[:, 1] = np.linspace(20.0, 100.0, 68)
    expected = native + 5.0  # visibly different high-angle output

    class FakeHighAngleProvider:
        prefer_over_native = True
        calls = 0

        def predict(self, _points5, *, image=None, bbox=None):
            self.calls += 1
            return expected

    face = SimpleNamespace(
        landmark_3d_68=native.copy(),
        kps=np.zeros((5, 2), dtype=np.float32),
        bbox=np.array([10.0, 20.0, 90.0, 100.0], dtype=np.float32),
    )
    provider = FakeHighAngleProvider()

    _attach_predicted_landmarks(face, provider, np.zeros((120, 120, 3)))

    assert provider.calls == 1
    np.testing.assert_allclose(_face_points(face), expected)


def test_default_provider_keeps_the_native_68_points():
    native = np.zeros((68, 2), dtype=np.float32)
    native[:, 0] = np.linspace(10.0, 90.0, 68)
    native[:, 1] = np.linspace(20.0, 100.0, 68)

    class UnusedProvider:
        def predict(self, *_args, **_kwargs):  # pragma: no cover - must not run
            raise AssertionError("the default provider must not rerun")

    face = SimpleNamespace(
        landmark_3d_68=native.copy(),
        kps=np.zeros((5, 2), dtype=np.float32),
        bbox=np.array([10.0, 20.0, 90.0, 100.0], dtype=np.float32),
    )

    _attach_predicted_landmarks(face, UnusedProvider(), None)

    np.testing.assert_allclose(_face_points(face), native)
