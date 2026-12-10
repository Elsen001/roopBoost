"""Tests for mouth/teeth, catchlight, frequency separation and adapters.

No model download, torch, onnxruntime or insightface is required: ONNX sessions
and LivePortrait pipelines are injected as tiny fakes.
"""

from types import SimpleNamespace

from PIL import Image

import cv2
import numpy as np
import pytest

from scripts.flame_identity import (
    AdaFaceEmbeddingProvider,
    EyeCatchlightTransfer,
    FaceFusion68LandmarkProvider,
    FaceShape,
    FlameFit,
    FlameModel,
    FrequencySeparationRefiner,
    HyperSwap256,
    LivePortraitAdapter,
    LivePortraitRefiner,
    MouthLock,
    OnnxEmbeddingProvider,
    SDXLTurboRefiner,
    build_swap_mask,
    catchlight_mask,
    composite_with_parsing,
    estimate_head_pose,
    expression_distance,
    expression_signature,
    find_catchlights,
    frequency_separation,
    identity_distance,
    inner_mouth_mask,
    lock_mouth,
    mouth_geometry,
    mouth_mask,
    mouth_openness,
    mouth_seam_mask,
    mouth_state,
    plan_retarget_from_flame,
    plan_retarget_to_landmarks,
    shape_from_points,
    teeth_mask_from_image,
    transfer_catchlight,
    transfer_lip_color,
)
from scripts.flame_identity.align import (
    align_face,
    arcface_128_template,
    arcface_template,
    five_points_from_68,
)
from scripts.flame_identity.landmarks import (
    TEMPLATE_68,
    apply_similarity,
    similarity_fit,
)
from scripts.flame_identity.parsing import (
    BACKGROUND,
    L_LIP,
    MOUTH,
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


def open_mouth(center=(160.0, 150.0), scale=90.0, amount=10.0) -> np.ndarray:
    pts = make_face(center=center, scale=scale)
    pts[61:64, 1] -= amount
    pts[65:68, 1] += amount
    return pts


def feed_face(size=320, color=(180, 140, 120)) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:] = color
    return image


def test_facefusion_landmark_provider_aligns_and_unwarps_five_points():
    points5 = np.array(
        [[30, 40], [70, 41], [50, 60], [35, 80], [66, 79]],
        dtype=np.float32,
    )

    expected = make_face(center=(50.0, 60.0), scale=20.0)
    matrix, _ = cv2.estimateAffinePartial2D(
        points5,
        FaceFusion68LandmarkProvider._FFHQ_TEMPLATE,
        method=cv2.RANSAC,
        ransacReprojThreshold=100,
    )

    class FakeSession:
        def run(self, _outputs, inputs):
            aligned = cv2.transform(expected[None], matrix)
            return [aligned]

    provider = FaceFusion68LandmarkProvider(session=FakeSession())
    points68 = provider.predict(points5)

    assert points68.shape == (68, 2)
    np.testing.assert_allclose(points68, expected, atol=1e-3)


def test_insightface_68_provider_runs_the_real_model_on_the_frame():
    """The real 68-point network needs the image and bbox, not just 5 points."""
    from scripts.flame_identity.extractors import (
        InsightFace68LandmarkProvider,
    )

    expected = make_face(center=(50.0, 60.0), scale=20.0)
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    bbox = np.array([20.0, 30.0, 80.0, 90.0], dtype=np.float32)

    class FakeModel:
        taskname = "landmark_3d_68"
        seen = {}

        def get(self, frame, face):
            self.seen["shape"] = frame.shape
            self.seen["bbox"] = np.asarray(face.bbox).copy()
            return np.concatenate([expected, np.zeros((68, 1))], axis=1)

    provider = InsightFace68LandmarkProvider(model_path="1k3d68.onnx")
    model = FakeModel()
    provider._model = model

    points68 = provider.predict(
        np.zeros((5, 2), dtype=np.float32), image=image, bbox=bbox
    )

    assert points68.shape == (68, 2)
    np.testing.assert_allclose(points68, expected, atol=1e-6)
    assert model.seen["shape"] == image.shape
    np.testing.assert_allclose(model.seen["bbox"], bbox, atol=1e-4)

    with pytest.raises(Exception):
        provider.predict(np.zeros((5, 2), dtype=np.float32))


# --------------------------------------------------------------------------- #
# mouth geometry / masks
# --------------------------------------------------------------------------- #
def test_mouth_geometry_classifies_open_mouth():
    closed = mouth_geometry(make_face())
    opened = mouth_geometry(open_mouth(amount=12.0))

    assert closed.state == "closed"
    assert opened.state in ("parted", "open")
    assert opened.openness > closed.openness
    assert opened.is_open


def test_mouth_masks_cover_lips_and_protect_inner_cavity():
    points = open_mouth()
    full = mouth_mask(points, (320, 320), include_inner=True)
    lips = mouth_mask(points, (320, 320), lips_only=True)
    inner = inner_mouth_mask(points, (320, 320))

    centre = np.round(points[62:67].mean(axis=0)).astype(int)
    assert inner[centre[1], centre[0]] > 200
    assert full[centre[1], centre[0]] > 128
    # Inner mouth is not part of the coloured lips.
    assert lips[centre[1], centre[0]] == 0
    # Background corner is untouched.
    assert full[0, 0] == 0


def test_lock_mouth_restores_teeth_and_keeps_background_exact():
    points = open_mouth()
    swapped = np.full((320, 320, 3), 25, dtype=np.uint8)
    reference = feed_face()
    teeth = inner_mouth_mask(points, (320, 320), feather=0.0) > 0
    reference[teeth] = (245, 245, 240)

    result = lock_mouth(
        swapped, reference, points, preserve_teeth=True, feather=0.2
    )

    centre = np.round(points[62:67].mean(axis=0)).astype(int)
    assert result[centre[1], centre[0]].mean() > 100
    np.testing.assert_array_equal(result[0, 0], swapped[0, 0])
    assert teeth_mask_from_image(reference, points)[centre[1], centre[0]] == 255


def test_mouth_lock_refiner_accepts_bgr_and_tracks_hysteresis():
    points = open_mouth()
    swapped = np.full((320, 320, 3), 20, dtype=np.uint8)
    reference = feed_face()
    lock = MouthLock(feather=0.2, color_order="bgr", hysteresis=0.5)

    first = lock(swapped, reference=reference, mask_points=points)
    second = lock(first, reference=reference, mask_points=points)

    assert first.shape == swapped.shape
    assert lock._openness is not None
    np.testing.assert_array_equal(second[0, 0], swapped[0, 0])


def test_lock_mouth_open_mouth_restores_outer_lips():
    """An open mouth must take its lips from the target, not stay swapped shut."""
    points = open_mouth()
    swapped = np.full((320, 320, 3), 25, dtype=np.uint8)
    reference = feed_face(color=(180, 140, 120))
    lips = mouth_mask(points, (320, 320), lips_only=True, feather=0.0) > 0
    reference[lips] = (210, 70, 70)

    result = lock_mouth(
        swapped, reference, points, feather=0.0, preserve_teeth=False
    )

    assert result[lips].mean() > 80
    np.testing.assert_array_equal(result[0, 0], swapped[0, 0])


def test_lock_mouth_protects_closed_mouth_seam():
    points = make_face()
    assert mouth_state(points) == "closed"
    swapped = np.full((320, 320, 3), 20, dtype=np.uint8)
    reference = feed_face()
    seam = mouth_seam_mask(points, (320, 320), feather=0.0) > 0
    assert int(seam.sum()) > 16
    reference[seam] = (215, 170, 165)

    result = lock_mouth(swapped, reference, points, feather=0.15)

    assert result[seam].mean() > swapped[seam].mean()
    np.testing.assert_array_equal(result[0, 0], swapped[0, 0])


def test_lock_mouth_honours_openness_override():
    points = make_face()
    # Make the inner-lip polygon truly degenerate so the "open" branch has no
    # cavity to restore; the seam branch is then the only one that copies.
    points[60:68, 1] = points[60, 1]
    swapped = np.full((320, 320, 3), 20, dtype=np.uint8)
    reference = feed_face()
    seam = mouth_seam_mask(points, (320, 320), feather=0.0) > 0
    reference[seam] = (215, 170, 165)

    closed = lock_mouth(
        swapped,
        reference,
        points,
        preserve_teeth=False,
        feather=0.0,
        openness=0.0,
    )
    open_ = lock_mouth(
        swapped,
        reference,
        points,
        preserve_teeth=False,
        feather=0.0,
        openness=1.0,
    )

    assert closed[seam].mean() > swapped[seam].mean()
    np.testing.assert_array_equal(open_, swapped)


def test_lip_colour_transfer_changes_lips_not_background():
    points = make_face()
    swapped = np.full((320, 320, 3), 40, dtype=np.uint8)
    reference = np.full((320, 320, 3), 200, dtype=np.uint8)
    reference[:] = (30, 30, 200)

    result = transfer_lip_color(swapped, reference, points, strength=1.0)
    lips = mouth_mask(points, (320, 320), lips_only=True) > 0

    assert result[lips].mean() != swapped[lips].mean()
    np.testing.assert_array_equal(result[0, 0], swapped[0, 0])


def test_parser_protects_inner_mouth_label():
    labels = np.full((64, 64), BACKGROUND, dtype=np.int32)
    labels[16:52, 16:52] = SKIN
    labels[38:42, 24:40] = MOUTH
    labels[34:38, 24:40] = U_LIP
    labels[42:46, 24:40] = L_LIP
    mask = build_swap_mask(labels, include_lips=True)
    assert mask[40, 30] == 0  # inner mouth protected
    assert mask[36, 30] == 255  # upper lip swapped
    assert mask[44, 30] == 255  # lower lip swapped

    original = np.zeros((64, 64, 3), dtype=np.uint8)
    swapped = np.full((64, 64, 3), 255, dtype=np.uint8)
    result = composite_with_parsing(
        swapped, original, labels=labels, feather=0.0
    )
    np.testing.assert_array_equal(result.image[40, 30], original[40, 30])
    np.testing.assert_array_equal(result.image[36, 30], swapped[36, 30])


# --------------------------------------------------------------------------- #
# catchlight
# --------------------------------------------------------------------------- #
def test_catchlight_detection_and_transfer():
    points = make_face()
    reference = np.full((320, 320, 3), 80, dtype=np.uint8)
    eye_centre = points[36:42].mean(axis=0)
    spot = np.round(eye_centre + np.array([2.0, -2.0])).astype(int)
    cv2.circle(reference, (int(spot[0]), int(spot[1])), 3, (250, 250, 250), -1)
    swapped = np.full((320, 320, 3), 35, dtype=np.uint8)

    catches = find_catchlights(reference, points)
    assert catches
    mask = catchlight_mask(reference, points, feather=0.0)
    assert mask[spot[1], spot[0]] == 255

    result = transfer_catchlight(
        swapped, reference, points, strength=1.0, feather=0.2
    )
    assert result[spot[1], spot[0]].mean() > swapped[spot[1], spot[0]].mean()
    np.testing.assert_array_equal(result[0, 0], swapped[0, 0])

    refiner = EyeCatchlightTransfer(feather=0.2)
    again = refiner(swapped, reference=reference, mask_points=points)
    assert again[spot[1], spot[0]].mean() > 40


# --------------------------------------------------------------------------- #
# frequency separation
# --------------------------------------------------------------------------- #
def test_frequency_separation_adds_target_texture_only_inside_mask():
    points = make_face()
    swapped = np.full((320, 320, 3), 128, dtype=np.uint8)
    rng = np.random.default_rng(2)
    reference = np.clip(
        128 + rng.normal(0.0, 25.0, size=swapped.shape), 0, 255
    ).astype(np.uint8)
    mask = mouth_mask(points, (320, 320), include_inner=True, feather=0.0)

    result = frequency_separation(
        swapped, reference, mask, sigma=2.0, strength=1.0
    )
    region = mask > 0
    assert result[region].std() > swapped[region].std()
    np.testing.assert_array_equal(result[0, 0], swapped[0, 0])

    refiner = FrequencySeparationRefiner(sigma=2.0, strength=1.0)
    again = refiner(swapped, reference=reference, mask_points=points)
    assert again.shape == swapped.shape


def test_frequency_refiner_protects_brow_and_lip_edges():
    """The target's brow / lip edges must not be mixed onto the swapped face."""
    from scripts.flame_identity.frequency import feature_region_mask

    points = make_face()
    features = feature_region_mask(points, (320, 320))
    assert features is not None

    brow = tuple(np.round(points[19]).astype(int))
    lip = tuple(np.round(points[51]).astype(int))
    cheek = tuple(np.round(points[4]).astype(int))

    assert features[brow[1], brow[0]] == 255
    assert features[lip[1], lip[0]] == 255
    assert features[cheek[1], cheek[0]] == 0


# --------------------------------------------------------------------------- #
# SDXL-Turbo preset
# --------------------------------------------------------------------------- #
def test_sdxl_turbo_refiner_uses_low_denoise_preset():
    seen = {}

    def pipeline(image, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(images=[image])

    refiner = SDXLTurboRefiner(pipeline)
    out = refiner(np.zeros((32, 32, 3), dtype=np.uint8))

    assert out.shape == (32, 32, 3)
    assert seen["num_inference_steps"] == 6
    assert seen["num_inference_steps"] * seen["strength"] >= 1
    assert seen["strength"] == pytest.approx(0.18)
    assert seen["guidance_scale"] == 0.0


def test_sdxl_refiner_forwards_the_source_face_to_ip_adapter():
    """SDXL without identity conditioning repainted a generic face; the source
    face crop must reach ``ip_adapter_image``."""
    seen = {}

    def pipeline(image, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(images=[image])

    refiner = SDXLTurboRefiner(pipeline, identity_key="ip_adapter_image")
    assert refiner.needs_identity is True

    identity = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
    refiner(
        np.zeros((32, 32, 3), dtype=np.uint8),
        identity={"image": identity},
    )

    assert isinstance(seen["ip_adapter_image"], Image.Image)
    assert seen["ip_adapter_image"].size == (64, 64)
    assert "identity" not in seen

    # Without identity conditioning the keyword must not leak to the pipeline.
    seen.clear()
    plain = SDXLTurboRefiner(pipeline)
    plain(np.zeros((32, 32, 3), dtype=np.uint8), identity={"image": identity})
    assert "ip_adapter_image" not in seen


def test_face_crop_refiner_proxies_identity_support():
    from scripts.flame_identity.refine import _identity_vector, FaceCropRefiner

    def pipeline(image, **kwargs):
        return SimpleNamespace(images=[image])

    inner = SDXLTurboRefiner(
        pipeline,
        identity_key="ip_adapter_image_embeds",
        identity_mode="embeds",
    )
    wrapped = FaceCropRefiner(inner, crop_size=96)
    assert wrapped.needs_identity is True

    vector = np.linspace(-1.0, 1.0, 512, dtype=np.float32)
    np.testing.assert_allclose(
        _identity_vector({"embedding": vector}), vector, atol=1e-6
    )
    assert _identity_vector({"embedding": np.zeros(10, dtype=np.float32)}) is None


# --------------------------------------------------------------------------- #
# AdaFace / generic ONNX embedding
# --------------------------------------------------------------------------- #
class FakeEmbeddingSession:
    def __init__(self):
        self.seen = None

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=[1, 3, 112, 112])]

    def run(self, _outputs, feeds):
        self.seen = feeds["input"]
        return [np.ones((1, 512), dtype=np.float32)]


def test_onnx_embedding_provider_aligns_and_normalises():
    session = FakeEmbeddingSession()
    kps = five_points_from_68(make_face(center=(64.0, 64.0), scale=30.0))
    provider = OnnxEmbeddingProvider(
        session=session,
        detector=lambda rgb: kps,
        input_size=(112, 112),
    )
    image = np.zeros((128, 128, 3), dtype=np.uint8)

    embedding = provider.embed(image)

    assert embedding.shape == (512,)
    assert np.linalg.norm(embedding) == pytest.approx(1.0)
    assert session.seen.shape == (1, 3, 112, 112)
    assert np.isfinite(session.seen).all()


def test_adaface_provider_shares_the_same_contract():
    session = FakeEmbeddingSession()
    kps = five_points_from_68(make_face(center=(64.0, 64.0), scale=30.0))
    provider = AdaFaceEmbeddingProvider(session=session, detector=lambda rgb: kps)
    embedding = provider.embed(np.zeros((128, 128, 3), dtype=np.uint8))
    assert embedding.shape == (512,)


# --------------------------------------------------------------------------- #
# HyperSwap-256 adapter
# --------------------------------------------------------------------------- #
def test_hyperswap_pastes_back_only_inside_the_face():
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    points = make_face(center=(64.0, 64.0), scale=32.0)
    target = SimpleNamespace(kps=five_points_from_68(points))
    embedding = np.ones(512, dtype=np.float32) / np.sqrt(512.0)
    source = SimpleNamespace(normed_embedding=embedding)

    swapper = HyperSwap256(
        runner=lambda crop, vector, source_crop: np.full_like(crop, 220),
        input_size=256,
        embedding_size=512,
    )
    output = swapper.swap(image, source, target)

    assert output.shape == image.shape
    assert output.dtype == np.uint8
    assert output[64, 64].mean() > 20          # face receives the crop
    np.testing.assert_array_equal(output[0, 0], image[0, 0])  # corner is intact


def test_arcface_128_template_matches_facefusion_not_112():
    """HyperSwap must use FaceFusion's normalised ``arcface_128`` crop."""
    expected = np.array(
        [
            [0.36167656, 0.40387734],
            [0.63696719, 0.40235469],
            [0.50019687, 0.56044219],
            [0.38710391, 0.72160547],
            [0.61507734, 0.72034453],
        ]
    ) * 256.0
    template = arcface_128_template(256)
    np.testing.assert_allclose(template, expected, atol=1e-6)

    # Scaling the 112px template is *not* equivalent: at 256px the left eye lands
    # >10px away, which is the misalignment that broke 256px swaps.
    wrong = arcface_template(256)
    assert np.linalg.norm(template[0] - wrong[0]) > 10.0


def test_align_face_arcface_128_maps_landmarks_onto_template():
    size = 256
    kps = arcface_128_template(size) * 1.4 + np.array([-80.0, -60.0])
    image = np.zeros((512, 512, 3), dtype=np.uint8)

    _, matrix = align_face(
        image, kps=kps, size=size, template="arcface_128"
    )
    mapped = cv2.transform(kps.reshape(1, -1, 2), matrix).reshape(-1, 2)
    np.testing.assert_allclose(mapped, arcface_128_template(size), atol=1e-6)


def test_hyperswap_pixel_boost_tiles_and_reassembles():
    """512 boost = 2x2 sub-pixel phase planes (even/odd rows and columns)."""
    boost = 512
    crop = np.zeros((boost, boost, 3), dtype=np.uint8)
    crop[0::2, 0::2] = 10
    crop[0::2, 1::2] = 20
    crop[1::2, 0::2] = 30
    crop[1::2, 1::2] = 40
    seen = []

    def runner(tile, _vector, _source_crop):
        value = int(round(float(tile.mean())))
        seen.append(value)
        return np.full_like(tile, value + 1)

    swapper = HyperSwap256(runner=runner, input_size=256, pixel_boost=512)
    output = swapper.run_pixel_boost(
        crop, np.ones(512, dtype=np.float32) / np.sqrt(512.0)
    )

    assert seen == [10, 20, 30, 40]
    assert output.shape == (512, 512, 3)
    # Reassembly must restore the same phase layout.
    assert int(output[0::2, 0::2].mean()) == 11
    assert int(output[0::2, 1::2].mean()) == 21
    assert int(output[1::2, 0::2].mean()) == 31
    assert int(output[1::2, 1::2].mean()) == 41


def test_hyperswap_pixel_boost_swap_pastes_back():
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    points = make_face(center=(64.0, 64.0), scale=32.0)
    target = SimpleNamespace(kps=five_points_from_68(points))
    source = SimpleNamespace(
        normed_embedding=np.ones(512, dtype=np.float32) / np.sqrt(512.0)
    )

    swapper = HyperSwap256(
        runner=lambda crop, _vector, _source_crop: np.full_like(crop, 220),
        input_size=256,
        pixel_boost=512,
    )
    output = swapper.swap(image, source, target)

    assert output.shape == image.shape
    assert output[64, 64].mean() > 20
    np.testing.assert_array_equal(output[0, 0], image[0, 0])


def test_hyperswap_pixel_boost_must_be_a_model_multiple():
    with pytest.raises(ValueError):
        HyperSwap256(runner=lambda *_: np.zeros((256, 256, 3)), pixel_boost=384)
    with pytest.raises(ValueError):
        HyperSwap256(runner=lambda *_: np.zeros((256, 256, 3)), pixel_boost=128)


def test_hyperswap_feeds_arcface_128_crop_to_model():
    """The crop handed to the ONNX model must be the 128 template crop."""
    size = 256
    kps = arcface_128_template(size) * 1.5 + np.array([60.0, 90.0])
    image = np.zeros((600, 600, 3), dtype=np.uint8)
    ex, ey = np.round(kps[0]).astype(int)
    image[ey - 3 : ey + 4, ex - 3 : ex + 4] = 255

    captured = {}

    def runner(crop, vector, source_crop):
        captured["crop"] = crop.copy()
        return np.zeros_like(crop)

    target = SimpleNamespace(kps=kps.astype(np.float32))
    source = SimpleNamespace(
        normed_embedding=np.ones(512, dtype=np.float32) / np.sqrt(512.0)
    )
    HyperSwap256(runner=runner, input_size=size).swap(image, source, target)

    crop = captured["crop"].astype(np.int32)
    ys, xs = np.where(crop.sum(axis=2) > 200 * 3)
    assert xs.size > 0
    tx, ty = arcface_128_template(size)[0]
    assert abs(float(xs.mean()) - tx) < 4.0
    assert abs(float(ys.mean()) - ty) < 4.0


# --------------------------------------------------------------------------- #
# LivePortrait adapter / pose
# --------------------------------------------------------------------------- #
def test_liveportrait_adapter_composites_inside_face_mask():
    points = make_face(center=(64.0, 64.0), scale=32.0)
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    driving = np.full((128, 128, 3), 190, dtype=np.uint8)

    def pipeline(source_image, driving_image):
        return SimpleNamespace(images=[driving_image])

    adapter = LivePortraitAdapter(pipeline)
    output = adapter.animate(image, driving=driving, mask_points=points)

    assert output[64, 64].mean() > 100
    np.testing.assert_array_equal(output[0, 0], image[0, 0])


def test_liveportrait_refiner_can_use_reference_as_driving():
    points = make_face(center=(64.0, 64.0), scale=32.0)
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    reference = np.full((128, 128, 3), 120, dtype=np.uint8)

    def pipeline(source_image, driving_image):
        return SimpleNamespace(images=[driving_image])

    refiner = LivePortraitRefiner(pipeline)
    output = refiner(image, reference=reference, mask_points=points)
    assert output[64, 64].mean() > 50
    np.testing.assert_array_equal(output[0, 0], image[0, 0])


def test_head_pose_and_expression_signature_are_finite():
    points = make_face()
    pose = estimate_head_pose(points)
    expr = expression_signature(points)

    assert abs(pose.roll) < 5.0
    assert abs(pose.yaw) < 20.0
    assert np.isfinite(expr.vector()).all()
    assert expression_distance(expr, expr) == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# FLAME / full-landmark retargeting
# --------------------------------------------------------------------------- #
def test_plan_retarget_to_landmarks_reduces_shape_distance():
    target = make_face()
    source = make_face(x_stretch=1.2)
    plan = plan_retarget_to_landmarks(target, source, strength=0.8)

    assert plan.retargeted.shape == (68, 2)
    assert plan.report.distance_after < plan.report.distance_before
    assert np.isfinite(plan.displacement).all()


def test_plan_retarget_from_flame_uses_mesh_landmarks(tmp_path):
    rng = np.random.default_rng(3)
    n_extra = 8
    verts = np.zeros((68 + n_extra, 3), dtype=np.float64)
    verts[:68, :2] = TEMPLATE_68
    verts[68:] = rng.normal(0.0, 0.4, size=(n_extra, 3))
    shapedirs = rng.normal(0.0, 0.01, size=(len(verts), 3, 2))
    embedding = np.zeros((len(verts), 68), dtype=np.float64)
    embedding[np.arange(68), np.arange(68)] = 1.0
    path = tmp_path / "flame_fake.npz"
    np.savez(
        path,
        v_template=verts,
        shapedirs=shapedirs,
        landmark_embedding=embedding,
    )

    model = FlameModel(path)
    fit = FlameFit(shape=np.array([0.5, -0.5]))
    plan = plan_retarget_from_flame(make_face(), model, fit, strength=0.5)

    assert plan.retargeted.shape == (68, 2)
    assert np.isfinite(plan.report.distance_after)
