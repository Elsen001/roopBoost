"""Tests for the advanced identity / occlusion / tracking / async modules.

Like the rest of the suite these run without insightface, torch, onnxruntime or
any model download: parsers and refiners are injected as small fakes.
"""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts.flame_identity import (
    AsyncPipeline,
    DiffusionRefiner,
    EmbeddingTracker,
    FaceCropRefiner,
    FaceObservation,
    FaceShape,
    OnnxFaceParser,
    build_swap_mask,
    composite_with_parsing,
    fuse_embeddings,
    fuse_shapes,
    identity_distance,
    plan_retarget,
    protect_occlusions,
    select_swapper_model,
    shape_from_points,
)
from scripts.flame_identity.landmarks import TEMPLATE_68
from scripts.flame_identity.parsing import (
    BACKGROUND,
    EYE_GLASSES,
    HAIR,
    L_BROW,
    L_EYE,
    L_LIP,
    R_BROW,
    R_EYE,
    SKIN,
    U_LIP,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_face(center=(160.0, 150.0), scale=90.0, x_stretch=1.0) -> np.ndarray:
    pts = TEMPLATE_68.copy()
    pts[:, 0] *= x_stretch
    return pts * scale + np.asarray(center, dtype=np.float64)


def synthetic_image(size=(320, 320), seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)


def unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / np.linalg.norm(vector)


# --------------------------------------------------------------------------- #
# multi-image identity fusion
# --------------------------------------------------------------------------- #
def test_embedding_fusion_is_unit_and_downweights_outlier():
    rng = np.random.default_rng(0)
    base = unit(rng.normal(size=64))
    near = unit(base + 0.02 * rng.normal(size=64))
    outlier = unit(rng.normal(size=64))

    fused = fuse_embeddings([base, near, outlier])

    assert fused.embedding.shape == (64,)
    assert np.linalg.norm(fused.embedding) == pytest.approx(1.0)
    assert fused.similarities[0] > 0.98
    assert fused.similarities[1] > 0.98
    assert fused.weights[-1] < fused.weights[0]
    assert fused.weights[-1] < 0.1
    assert fused.outliers == (2,)


def test_embedding_fusion_rejects_empty_or_mismatched_inputs():
    with pytest.raises(ValueError):
        fuse_embeddings([])
    with pytest.raises(ValueError):
        fuse_embeddings([np.ones(8), np.ones(9)])


def test_shape_fusion_improves_on_noisy_views():
    truth = shape_from_points(make_face(x_stretch=1.1))
    rng = np.random.default_rng(2)
    noisy = [
        FaceShape(tuple(truth.vector() + rng.normal(0.0, 0.004, size=len(truth))))
        for _ in range(4)
    ]
    fused = fuse_shapes(noisy)

    assert identity_distance(fused.shape, truth) < max(fused.distances)
    assert fused.spread >= 0.0
    assert len(fused) == 4


def test_shape_fusion_marks_a_bad_profile_as_outlier():
    truth = shape_from_points(make_face(x_stretch=1.0))
    profile = shape_from_points(make_face(x_stretch=1.0))
    bad = shape_from_points(make_face(x_stretch=1.9))
    fused = fuse_shapes([truth, profile, bad])

    assert fused.weights[-1] < fused.weights[0]
    assert 2 in fused.outliers


# --------------------------------------------------------------------------- #
# face parsing / occlusion protection
# --------------------------------------------------------------------------- #
def label_map() -> np.ndarray:
    labels = np.full((64, 64), BACKGROUND, dtype=np.int32)
    labels[16:52, 16:52] = SKIN
    labels[0:10, :] = HAIR
    labels[24:34, 8:20] = EYE_GLASSES
    labels[38:44, 24:40] = U_LIP
    labels[44:48, 24:40] = L_LIP
    labels[20:24, 22:30] = L_EYE
    labels[20:24, 34:42] = R_EYE
    labels[16:20, 22:30] = L_BROW
    labels[16:20, 34:42] = R_BROW
    return labels


def test_swap_mask_keeps_face_and_rejects_occluders():
    labels = label_map()
    mask = build_swap_mask(labels)

    assert mask[30, 30] == 255  # skin
    assert mask[22, 25] == 255  # eye
    assert mask[5, 30] == 0  # hair
    assert mask[28, 12] == 0  # glasses
    assert mask[40, 30] == 255  # lips are included by default

    no_lips = build_swap_mask(labels, include_lips=False)
    assert no_lips[40, 30] == 0
    assert no_lips[30, 30] == 255


def test_composite_keeps_protected_pixels_bit_exact():
    original = np.zeros((64, 64, 3), dtype=np.uint8)
    swapped = np.full((64, 64, 3), 255, dtype=np.uint8)
    labels = label_map()

    result = composite_with_parsing(
        swapped, original, labels=labels, feather=0.0
    )

    assert np.array_equal(result.image[5, 30], original[5, 30])  # hair
    assert np.array_equal(result.image[28, 12], original[28, 12])  # glasses
    assert np.array_equal(result.image[30, 30], swapped[30, 30])  # skin
    assert np.array_equal(result.image[0, 0], original[0, 0])  # background


def test_composite_uses_swapped_labels_for_the_face_region():
    """Parsing only the target reverts brows / lips that the swapped frame moved."""
    original = np.zeros((64, 64, 3), dtype=np.uint8)
    swapped = np.full((64, 64, 3), 255, dtype=np.uint8)
    original_labels = np.full((64, 64), BACKGROUND, dtype=np.int32)
    swapped_labels = original_labels.copy()
    swapped_labels[20:44, 20:44] = SKIN

    without = composite_with_parsing(
        swapped, original, labels=original_labels, feather=0.0
    )
    np.testing.assert_array_equal(without.image[32, 32], original[32, 32])

    result = composite_with_parsing(
        swapped,
        original,
        labels=original_labels,
        labels_swapped=swapped_labels,
        feather=0.0,
    )
    np.testing.assert_array_equal(result.image[32, 32], swapped[32, 32])
    np.testing.assert_array_equal(result.image[2, 2], original[2, 2])


def test_protect_occlusions_can_soften_an_existing_mask():
    labels = label_map()
    mask = np.full(labels.shape, 255, dtype=np.uint8)
    protected = protect_occlusions(mask, labels)

    assert protected[5, 30] == 0
    assert protected[30, 30] == 255
    soft = protect_occlusions(mask, labels, feather=0.05)
    assert soft.dtype == np.uint8
    assert soft[5, 30] < 255


class FakeParserSession:
    def __init__(self, size=32):
        self.size = size
        self.seen_shape = None

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=[1, 3, self.size, self.size])]

    def run(self, _outputs, feeds):
        blob = feeds["input"]
        self.seen_shape = blob.shape
        out = np.zeros((1, 19, self.size, self.size), dtype=np.float32)
        out[0, SKIN] = 10.0
        return [out]


def test_onnx_parser_injected_session_returns_original_resolution_labels():
    session = FakeParserSession()
    parser = OnnxFaceParser(session=session)
    image = np.zeros((64, 48, 3), dtype=np.uint8)

    labels = parser.parse(image)

    assert session.seen_shape == (1, 3, 32, 32)
    assert labels.shape == (64, 48)
    assert np.all(labels == SKIN)


def test_onnx_parser_accepts_nhwc_output():
    class NhwcSession(FakeParserSession):
        def run(self, _outputs, feeds):
            out = np.zeros((1, self.size, self.size, 19), dtype=np.float32)
            out[0, :, :, SKIN] = 10.0
            return [out]

    parser = OnnxFaceParser(session=NhwcSession())
    labels = parser.parse(np.zeros((20, 20, 3), dtype=np.uint8))
    assert labels.shape == (20, 20)
    assert np.all(labels == SKIN)


# --------------------------------------------------------------------------- #
# high-resolution refinement
# --------------------------------------------------------------------------- #
def test_face_crop_refiner_touches_the_face_not_the_corners():
    image = synthetic_image()
    points = make_face(center=(160.0, 150.0), scale=55.0)

    def invert(crop, **kwargs):
        return 255 - crop

    refiner = FaceCropRefiner(invert, crop_size=128, padding=0.25, feather=0.05)
    out = refiner(image, mask_points=points)

    assert out.shape == image.shape and out.dtype == np.uint8
    np.testing.assert_array_equal(out[:8, :8], image[:8, :8])
    diff = np.abs(out.astype(int) - image.astype(int)).mean(axis=2)
    assert diff[110:200, 100:230].mean() > 1.0


def test_face_crop_refiner_passes_a_reference_crop():
    image = synthetic_image()
    # A constant reference survives the crop resize; random noise would not.
    reference = np.full_like(image, 200)
    points = make_face()

    def return_reference(crop, *, reference, **kwargs):
        return reference

    refiner = FaceCropRefiner(
        return_reference, crop_size=96, padding=0.2, feather=0.05
    )
    out = refiner(image, mask_points=points, reference=reference)

    # Inside the face the result follows the reference; outside it does not.
    diff_ref = np.abs(out.astype(int) - reference.astype(int)).mean(axis=2)
    assert diff_ref[130:170, 130:190].mean() < 8.0
    np.testing.assert_array_equal(out[:5, :5], image[:5, :5])


def test_diffusion_refiner_adapter_calls_the_pipeline():
    seen = {}

    def pipeline(image, **kwargs):
        seen["size"] = image.size
        seen["steps"] = kwargs["num_inference_steps"]
        return SimpleNamespace(images=[image])

    refiner = DiffusionRefiner(pipeline, steps=3, strength=0.2, guidance=0.0)
    out = refiner(np.zeros((32, 32, 3), dtype=np.uint8))

    assert seen == {"size": (32, 32), "steps": 3}
    assert out.shape == (32, 32, 3)


def test_swapper_selection_prefers_a_higher_resolution_name():
    assert select_swapper_model(["a_128.onnx", "b_512.onnx"]).name == "b_512.onnx"
    assert select_swapper_model(["a_128.onnx", "b_256.onnx"], min_resolution=512).name == "b_256.onnx"


# --------------------------------------------------------------------------- #
# embedding tracker
# --------------------------------------------------------------------------- #
def test_tracker_keeps_ids_when_face_order_changes():
    rng = np.random.default_rng(5)
    identities = [unit(rng.normal(size=64)) for _ in range(3)]
    tracker = EmbeddingTracker(similarity_threshold=0.4, max_age=3)

    first = tracker.update(
        [
            FaceObservation([0, 0, 10, 10], embedding=identities[0]),
            FaceObservation([20, 0, 30, 10], embedding=identities[1]),
            FaceObservation([40, 0, 50, 10], embedding=identities[2]),
        ],
        frame_index=0,
    )
    ids = [match.track.track_id for match in first]
    assert len(set(ids)) == 3

    # Reverse the order and add noise; the track ids must follow identity.
    noisy = [unit(v + 0.01 * rng.normal(size=64)) for v in identities]
    second = tracker.update(
        [
            FaceObservation([40, 0, 50, 10], embedding=noisy[2]),
            FaceObservation([20, 0, 30, 10], embedding=noisy[1]),
            FaceObservation([0, 0, 10, 10], embedding=noisy[0]),
        ],
        frame_index=1,
    )
    assert second[0].track.track_id == ids[2]
    assert second[1].track.track_id == ids[1]
    assert second[2].track.track_id == ids[0]


def test_tracker_survives_short_occlusion_and_keeps_a_smoother_per_track():
    rng = np.random.default_rng(7)
    identity = unit(rng.normal(size=32))
    tracker = EmbeddingTracker(max_age=3)
    match = tracker.update([FaceObservation([0, 0, 10, 10], embedding=identity)])[0]
    track_id = match.track.track_id

    tracker.update([], frame_index=1)
    tracker.update([], frame_index=2)
    again = tracker.update(
        [FaceObservation([0, 0, 10, 10], embedding=identity)], frame_index=3
    )[0]

    assert again.track.track_id == track_id
    assert len(tracker) == 1
    assert all(track.smoother is not None for track in tracker.tracks)


def test_tracker_smoothing_is_per_identity():
    rng = np.random.default_rng(9)
    identities = [unit(rng.normal(size=32)) for _ in range(2)]
    tracker = EmbeddingTracker()
    matches = tracker.update(
        [
            FaceObservation([0, 0, 10, 10], embedding=identities[0]),
            FaceObservation([20, 0, 30, 10], embedding=identities[1]),
        ]
    )
    smoother_ids = {id(match.track.smoother) for match in matches}
    assert len(smoother_ids) == 2

    target = make_face()
    source = shape_from_points(make_face(x_stretch=1.2))
    plan = plan_retarget(target, source, strength=1.0)
    smoothed = tracker.smooth_plan(matches[0].track.track_id, plan)
    assert smoothed.landmarks.shape == plan.landmarks.shape


# --------------------------------------------------------------------------- #
# async pipeline
# --------------------------------------------------------------------------- #
def test_async_pipeline_preserves_sequence_and_value():
    pipeline = AsyncPipeline(lambda value: value * 2, max_pending=4)
    for value in (1, 2, 3):
        pipeline.submit(value)

    results = [pipeline.get(timeout=2.0) for _ in range(3)]
    pipeline.close()

    assert [item.sequence for item in results] == [0, 1, 2]
    assert [item.value for item in results] == [2, 4, 6]
    assert all(item.ok for item in results)


def test_async_pipeline_reports_worker_errors_without_dying():
    pipeline = AsyncPipeline(lambda value: 1 / value, max_pending=2)
    pipeline.submit(0)
    failed = pipeline.get(timeout=2.0)
    pipeline.submit(2)
    ok = pipeline.get(timeout=2.0)
    pipeline.close()

    assert not failed.ok
    assert isinstance(failed.error, ZeroDivisionError)
    with pytest.raises(ZeroDivisionError):
        failed.result()
    assert ok.result() == 0.5


def test_async_pipeline_drops_the_oldest_pending_frame():
    started = threading.Event()
    release = threading.Event()

    def process(value):
        started.set()
        release.wait(2.0)
        return value

    pipeline = AsyncPipeline(process, max_pending=2)
    pipeline.submit(1)  # worker picks this up and blocks
    assert started.wait(2.0)

    pipeline.submit(2)
    pipeline.submit(3)
    pipeline.submit(4)  # 2 is dropped because only two may wait

    release.set()
    pipeline.close(wait=True)
    values = [item.value for item in pipeline.drain()]

    assert 1 in values
    assert 2 not in values
    assert 3 in values and 4 in values
    assert pipeline.dropped == 1
