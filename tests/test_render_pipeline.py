"""Tests for camera cloning, relighting, temporal flow, pyramid blending,
forehead mesh extension and gaze locking.

Like the rest of the suite these run without torch, mediapipe, IC-Light or any
model download: everything is driven by synthetic frames and fake pipelines.
"""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from scripts.flame_identity import (
    CameraMatcher,
    CameraProfile,
    CrossFrameRefiner,
    FlowEstimator,
    GazeLock,
    ICLightRelighter,
    MediaPipeFaceMesh,
    PyramidBlender,
    SphericalHarmonicsRelighter,
    TemporalAttentionWindow,
    apply_camera_profile,
    blink_score,
    blink_scores,
    collapse_laplacian,
    cover_changed_region,
    derive_forehead_points,
    estimate_flow,
    estimate_light,
    estimate_motion_blur,
    estimate_noise_sigma,
    estimate_sharpness,
    extend_forehead,
    eye_centres,
    eye_openness,
    eye_region_mask,
    face_normals,
    fit_sh,
    gaze_drift,
    gaze_offset,
    gaze_offsets,
    laplacian_pyramid,
    lock_eyes,
    match_camera_characteristics,
    measure_camera_profile,
    mesh_forehead_points,
    motion_blur_kernel,
    multiband_blend,
    plan_retarget,
    pyramid_blend,
    relight,
    sh_basis,
    shape_from_points,
    temporal_attention_refine,
    temporal_flicker,
    warp_image,
    warp_with_flow,
    warp_with_forehead,
    mask_from_points,
)
from scripts.flame_identity.landmarks import TEMPLATE_68
from scripts.flame_identity.forehead import ArrayMeshProvider


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_face(center=(160.0, 150.0), scale=90.0, x_stretch=1.0) -> np.ndarray:
    pts = TEMPLATE_68.copy()
    pts[:, 0] *= x_stretch
    return pts * scale + np.asarray(center, dtype=np.float64)


def scene(seed=0, size=320) -> np.ndarray:
    """Isotropic, slightly soft texture (a stand-in for a natural frame)."""
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 210, size=(size, size, 3), dtype=np.uint8)
    return cv2.GaussianBlur(base, (0, 0), 2.0)


def angle_difference(a, b) -> float:
    return abs((a - b + 90.0) % 180.0 - 90.0)


def closed_eyes(points: np.ndarray) -> np.ndarray:
    result = points.copy()
    for eye in (range(36, 42), range(42, 48)):
        ys = result[list(eye), 1]
        centre = ys.mean()
        result[list(eye), 1] = centre + (ys - centre) * 0.05
    return result


# --------------------------------------------------------------------------- #
# 1. camera characteristics
# --------------------------------------------------------------------------- #
def test_sharpness_and_noise_respond_to_degradation():
    image = scene(0)
    points = make_face()
    mask = mask_from_points(points, image.shape[:2], feather=0.0)

    blurred = cv2.GaussianBlur(image, (0, 0), 3.0)
    assert estimate_sharpness(blurred, mask=mask) < estimate_sharpness(image, mask=mask) * 0.6

    flat = np.full((160, 160, 3), 128, dtype=np.uint8)
    rng = np.random.default_rng(4)
    grain = rng.normal(0.0, 10.0, size=(160, 160, 1))
    noisy = np.clip(flat.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    sigma = estimate_noise_sigma(noisy, mask=np.full((160, 160), 255, np.uint8))
    assert sigma == pytest.approx(10.0, abs=2.5)


def test_camera_matcher_skips_motion_blur_when_the_swap_is_already_softer():
    """Regression: a spurious motion estimate smeared an already-soft swap.

    ``estimate_motion_blur`` can read glasses/hair edges as an 11 px motion
    trail on a perfectly sharp target.  Motion blur is a degradation, so it must
    only be applied when the source is sharper than the reference.
    """
    reference = scene(5)
    source = cv2.GaussianBlur(reference, (0, 0), 2.0)
    points = make_face()
    mask = mask_from_points(points, source.shape[:2], feather=0.0)
    profile = CameraProfile(
        sharpness=estimate_sharpness(reference, mask=mask),
        noise_sigma=0.0,
        motion_angle=0.0,
        motion_length=12.0,
        motion_strength=1.5,
        contrast=40.0,
    )
    before = estimate_sharpness(source, mask=mask)

    output = CameraMatcher(grain=False)(
        source, reference=reference, mask_points=points, profile=profile
    )

    after = estimate_sharpness(output, mask=mask)
    assert after >= before * 0.98


def test_motion_blur_direction_and_strength_are_recovered():
    image = scene(1)
    points = make_face()
    mask = mask_from_points(points, image.shape[:2], feather=0.0)

    for angle in (0.0, 45.0, 90.0):
        blurred = cv2.filter2D(
            image,
            cv2.CV_8U,
            motion_blur_kernel(15, angle),
            borderType=cv2.BORDER_REPLICATE,
        )
        estimate = estimate_motion_blur(blurred, mask=mask)
        assert angle_difference(estimate["angle"], angle) < 8.0
        assert estimate["length"] > 2.0
        assert estimate["elongation"] > 1.3


def test_isotropic_frame_reports_no_motion_length():
    image = scene(2)
    points = make_face()
    estimate = estimate_motion_blur(image, mask_points=points)
    assert estimate["length"] == 0.0


def test_camera_matching_clones_blur_and_is_bit_exact_outside():
    points = make_face()
    sharp_swap = scene(3)
    soft_target = cv2.GaussianBlur(scene(4), (0, 0), 3.0)
    hard_mask = mask_from_points(points, sharp_swap.shape[:2], feather=0.0)

    matched = match_camera_characteristics(
        sharp_swap, soft_target, mask_points=points, seed=0
    )

    before = estimate_sharpness(sharp_swap, mask=mask_from_points(points, sharp_swap.shape[:2]))
    after = estimate_sharpness(matched, mask=mask_from_points(points, sharp_swap.shape[:2]))
    target = estimate_sharpness(soft_target, mask=mask_from_points(points, sharp_swap.shape[:2]))
    assert after < before * 0.6
    assert after == pytest.approx(target, rel=0.8)

    np.testing.assert_array_equal(matched[hard_mask == 0], sharp_swap[hard_mask == 0])


def test_camera_matcher_is_deterministic_and_reports_a_profile():
    points = make_face()
    swap = scene(5)
    target = cv2.GaussianBlur(scene(6), (0, 0), 2.0)
    matcher = CameraMatcher(seed=7)

    first = matcher(swap, reference=target, mask_points=points)
    second = matcher(swap, reference=target, mask_points=points)

    np.testing.assert_array_equal(first, second)
    assert matcher.last_profile is not None
    assert matcher.last_profile.as_dict()["sharpness"] > 0.0


def test_measure_camera_profile_exposes_all_fields():
    profile = measure_camera_profile(scene(7), mask_points=make_face())
    assert set(profile.as_dict()) == {
        "sharpness",
        "noise_sigma",
        "motion_angle",
        "motion_length",
        "motion_strength",
        "contrast",
    }


def test_apply_camera_profile_blurs_inside_and_keeps_outside_exact():
    points = make_face()
    soft_reference = cv2.GaussianBlur(scene(16), (0, 0), 3.0)
    profile = measure_camera_profile(soft_reference, mask_points=points)
    sharp = scene(17)
    hard = mask_from_points(points, sharp.shape[:2], feather=0.0)

    result = apply_camera_profile(
        sharp, profile, mask_points=points, seed=3
    )

    assert estimate_sharpness(result, mask=mask_from_points(points, sharp.shape[:2])) < (
        estimate_sharpness(sharp, mask=mask_from_points(points, sharp.shape[:2])) * 0.6
    )
    np.testing.assert_array_equal(result[hard == 0], sharp[hard == 0])
    again = apply_camera_profile(sharp, profile, mask_points=points, seed=3)
    np.testing.assert_array_equal(result, again)


# --------------------------------------------------------------------------- #
# 2. spherical harmonics relighting
# --------------------------------------------------------------------------- #
def test_sh_basis_is_constant_in_its_first_component():
    rng = np.random.default_rng(0)
    normals = rng.normal(size=(50, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    basis = sh_basis(normals)

    assert basis.shape == (50, 9)
    assert np.allclose(basis[:, 0], 0.282095)
    # Constant illumination -> constant shading.
    shading = basis @ np.array([1.0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert np.allclose(shading, 0.282095)


def test_estimate_light_finds_the_bright_side():
    points = make_face()
    yy, xx = np.mgrid[0:320, 0:320]
    luminance = 0.5 + 0.38 * ((xx - 160.0) / 160.0)
    image = np.clip(
        np.stack([luminance * 255.0] * 3, axis=-1), 0, 255
    ).astype(np.uint8)

    estimate = estimate_light(image, points)

    assert abs(float(estimate.direction[0])) > 0.6
    assert estimate.intensity > 0.1
    assert estimate.confidence > 0.5


def test_relight_changes_inside_only_and_follows_the_light():
    points = make_face()
    yy, xx = np.mgrid[0:320, 0:320]
    luminance = 0.5 + 0.38 * ((xx - 160.0) / 160.0)
    reference = np.clip(
        np.stack([luminance * 255.0] * 3, axis=-1), 0, 255
    ).astype(np.uint8)
    light = estimate_light(reference, points)
    flat = np.full((320, 320, 3), 128, dtype=np.uint8)

    result = relight(flat, light, points, strength=1.0, feather=0.0)
    difference = result.astype(int) - flat.astype(int)
    hard = mask_from_points(points, (320, 320), feather=0.0)

    assert difference[hard > 127].mean() != pytest.approx(0.0, abs=0.5)
    np.testing.assert_array_equal(result[hard == 0], flat[hard == 0])


def test_sh_relighter_uses_reference_and_keeps_outside_exact():
    points = make_face()
    yy, xx = np.mgrid[0:320, 0:320]
    luminance = 0.5 + 0.38 * ((xx - 160.0) / 160.0)
    reference = np.clip(
        np.stack([luminance * 255.0] * 3, axis=-1), 0, 255
    ).astype(np.uint8)
    flat = np.full((320, 320, 3), 128, dtype=np.uint8)
    hard = mask_from_points(points, (320, 320), feather=0.0)

    relighter = SphericalHarmonicsRelighter(strength=1.0, feather=0.0)
    result = relighter(flat, reference=reference, mask_points=points)

    assert relighter.last_light is not None
    np.testing.assert_array_equal(result[hard == 0], flat[hard == 0])


def test_match_reference_lighting_pulls_output_towards_target_exposure():
    from scripts.flame_identity.iclight import match_reference_lighting

    output = Image.fromarray(np.full((64, 64, 3), 80, dtype=np.uint8))
    reference = Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8))

    matched = match_reference_lighting(
        output, reference, strength=1.0, max_gain=0.25
    )
    assert np.asarray(matched).mean() > 80 + 10

    unchanged = match_reference_lighting(output, reference, strength=0.0)
    np.testing.assert_array_equal(np.asarray(unchanged), np.asarray(output))


def test_iclight_adapter_forwards_the_reference_and_keywords():
    seen = {}

    def pipeline(image, **kwargs):
        seen["size"] = image.size
        seen.update(kwargs)
        return SimpleNamespace(images=[image])

    refiner = ICLightRelighter(
        pipeline, steps=3, strength=0.4, reference_key="lighting_reference"
    )
    reference = np.full((32, 32, 3), 180, dtype=np.uint8)
    result = refiner(np.zeros((32, 32, 3), dtype=np.uint8), reference=reference)

    assert seen["size"] == (32, 32)
    assert seen["num_inference_steps"] == 3
    assert seen["strength"] == 0.4
    assert isinstance(seen["lighting_reference"], Image.Image)
    assert result.shape == (32, 32, 3)


# --------------------------------------------------------------------------- #
# 3. optical flow / temporal refiner
# --------------------------------------------------------------------------- #
def test_flow_warp_reconstructs_a_translation():
    previous = scene(8)
    shift = 5
    current = np.roll(previous, shift, axis=1)

    flow = estimate_flow(previous, current, method="dis")
    warped = warp_with_flow(previous, flow)

    before = np.mean((previous.astype(float) - current.astype(float)) ** 2)
    after = np.mean((warped.astype(float) - current.astype(float)) ** 2)
    assert after < before * 0.1


def test_flow_estimator_validates_shapes_and_raft():
    with pytest.raises(ValueError):
        FlowEstimator(method="raft")
    with pytest.raises(ValueError):
        estimate_flow(scene(9), scene(9)[:100])


def test_cross_frame_refiner_reduces_texture_flicker():
    points = make_face()
    base = scene(10)
    hard = mask_from_points(points, base.shape[:2], feather=0.0)

    originals = []
    swapped = []
    for index in range(8):
        originals.append(base.copy())
        rng = np.random.default_rng(200 + index)
        noisy = np.clip(
            base.astype(float) + rng.normal(0.0, 9.0, base.shape), 0, 255
        ).astype(np.uint8)
        swapped.append(noisy)

    refiner = CrossFrameRefiner(weight=0.6)
    refined = [
        refiner(frame, reference=original, mask_points=points)
        for frame, original in zip(swapped, originals)
    ]

    assert temporal_flicker(refined, mask=hard) < temporal_flicker(swapped, mask=hard) * 0.85


def test_cross_frame_refiner_reset_starts_fresh():
    refiner = CrossFrameRefiner(weight=0.8)
    points = make_face()
    frame = scene(11)

    first = refiner(frame, reference=frame, mask_points=points)
    np.testing.assert_array_equal(first, frame)

    refiner.reset()
    again = refiner(frame, reference=frame, mask_points=points)
    np.testing.assert_array_equal(again, frame)
    assert refiner.frames_seen == 1


def test_temporal_attention_window_covers_every_frame_once():
    calls = []

    def pipeline(frames, **kwargs):
        calls.append(len(frames))
        return [
            np.clip(frame.astype(int) + 1, 0, 255).astype(np.uint8)
            for frame in frames
        ]

    frames = [np.full((8, 8, 3), value, dtype=np.uint8) for value in range(10)]
    output = temporal_attention_refine(frames, pipeline, window=4, overlap=1)

    assert len(output) == 10
    assert calls == [4, 4, 4]
    for index, result in enumerate(output):
        assert int(result[0, 0, 0]) == index + 1


def test_temporal_attention_window_rejects_bad_frame_counts():
    window = TemporalAttentionWindow(lambda frames: frames[:1], window=3)

    with pytest.raises(ValueError):
        window.process([np.zeros((4, 4, 3), np.uint8) for _ in range(3)])


# --------------------------------------------------------------------------- #
# 4. Laplacian pyramid blending
# --------------------------------------------------------------------------- #
def test_laplacian_pyramid_roundtrip():
    image = scene(12).astype(np.float32)
    reconstructed = collapse_laplacian(laplacian_pyramid(image, 5))
    assert float(np.max(np.abs(reconstructed - image))) <= 1.0


def test_multiband_blend_is_bit_exact_outside_the_mask():
    points = make_face()
    mask = mask_from_points(points, (320, 320), feather=0.0)
    foreground = np.full((320, 320, 3), 220, dtype=np.uint8)
    background = np.full((320, 320, 3), 30, dtype=np.uint8)

    blended = multiband_blend(foreground, background, mask, levels=5)

    np.testing.assert_array_equal(blended[mask == 0], background[mask == 0])
    assert int(blended[150, 160, 0]) > 180


def test_pyramid_blender_refiner_accepts_reference_and_mask_points():
    points = make_face()
    foreground = np.full((320, 320, 3), 210, dtype=np.uint8)
    background = np.full((320, 320, 3), 20, dtype=np.uint8)

    blender = PyramidBlender(levels=4, feather=0.05)
    output = blender(foreground, reference=background, mask_points=points)

    assert output.shape == foreground.shape and output.dtype == np.uint8
    assert np.array_equal(output[0:5, 0:5], background[0:5, 0:5])
    assert int(output[150, 160, 0]) > 150


def test_pyramid_blend_helper_builds_a_mask():
    foreground = np.full((200, 200, 3), 200, dtype=np.uint8)
    background = np.zeros((200, 200, 3), dtype=np.uint8)
    points = make_face(center=(100.0, 100.0), scale=55.0)

    output = pyramid_blend(foreground, background, mask_points=points, levels=4)

    assert output.shape == foreground.shape
    assert np.array_equal(output[0:4, 0:4], background[0:4, 0:4])


def test_cover_changed_region_keeps_the_swap_outside_the_landmark_hull():
    """Regression: a hull-only multiband mask reverted the outer swap to target.

    The swapper repaints jaw / cheeks / forehead, which lie outside the
    eye-nose-mouth hull.  The mask must follow the pixels that actually changed,
    otherwise ``multiband_blend`` copies the target face back over them.
    """
    background = np.full((240, 240, 3), 20, dtype=np.uint8)
    foreground = background.copy()
    cv2.circle(foreground, (120, 120), 70, (210, 170, 150), -1)

    hull = mask_from_points(
        make_face(center=(120.0, 120.0), scale=22.0), (240, 240), feather=0.0
    )
    far = (120, 172)  # inside the repainted disc, outside the small hull
    assert hull[far] == 0
    assert not np.array_equal(foreground[far], background[far])

    mask = cover_changed_region(foreground, background, base_mask=hull)
    assert mask[far] == 255

    blended = multiband_blend(foreground, background, mask, levels=4)
    assert np.abs(blended[far].astype(int) - foreground[far].astype(int)).max() <= 8
    np.testing.assert_array_equal(blended[5:10, 5:10], background[5:10, 5:10])


# --------------------------------------------------------------------------- #
# 5a. forehead / hairline extension
# --------------------------------------------------------------------------- #
def test_mask_from_points_covers_the_forehead_above_the_brows():
    """The 68-point hull stops at the brows; compositing needs the forehead."""
    points = make_face()
    mask = mask_from_points(points, (320, 320))

    brow_y = float(points[17:27, 1].min())
    chin_y = float(points[8, 1])
    face_height = chin_y - brow_y
    x = int(round(float(points[17:27, 0].mean())))

    forehead_y = int(round(brow_y - 0.15 * face_height))
    assert mask[forehead_y, x] == 255

    # ... but the mask must not creep into the hair either.
    hair_y = int(round(brow_y - 0.80 * face_height))
    assert mask[hair_y, x] == 0


def test_derive_forehead_points_sits_above_the_brows():
    points = make_face()
    forehead = derive_forehead_points(points, count=9)

    assert forehead.shape == (9, 2)
    assert forehead[:, 1].max() < np.mean(points[17:27, 1])
    assert forehead[:, 0].min() >= points[:, 0].min() - 1.0
    assert forehead[:, 0].max() <= points[:, 0].max() + 1.0


def test_extend_forehead_moves_new_points_and_preserves_the_68():
    points = make_face()
    narrower = shape_from_points(make_face(x_stretch=0.75))
    base = plan_retarget(points, narrower, strength=1.0)

    extended = extend_forehead(base)

    assert extended.landmarks.shape == (68 + 9, 2)
    assert extended.retargeted.shape == (68 + 9, 2)
    np.testing.assert_allclose(extended.landmarks[:68], base.landmarks)
    np.testing.assert_allclose(extended.retargeted[:68], base.retargeted)
    assert np.max(np.abs(extended.displacement[68:])) > 0.5


def test_mesh_forehead_points_uses_indices_and_falls_back():
    mesh = np.column_stack(
        [np.arange(25.0), np.arange(25.0)]
    )
    selected = mesh_forehead_points(mesh, indices=(0, 4, 8))
    np.testing.assert_allclose(selected, mesh[[0, 4, 8]])

    small = np.array([[10.0, 100.0], [20.0, 120.0], [30.0, 150.0]])
    fallback = mesh_forehead_points(small, points68=make_face(), indices=(0, 1, 2, 9))
    assert fallback.shape[1] == 2
    assert np.all(fallback[:, 1] < np.mean(make_face()[17:27, 1]))


def test_warp_with_forehead_changes_the_forehead_region():
    points = make_face()
    image = scene(13)
    narrower = shape_from_points(make_face(x_stretch=0.75))
    base = plan_retarget(points, narrower, strength=1.0)
    extended = extend_forehead(base)

    plain = warp_image(
        image,
        src_points=base.landmarks,
        dst_points=base.retargeted,
        mask_points=base.retargeted,
        feather=0.2,
    )
    with_forehead = warp_with_forehead(image, extended, feather=0.2)

    upper = slice(70, 120), slice(80, 240)
    assert np.abs(
        plain[upper].astype(int) - with_forehead[upper].astype(int)
    ).sum() > 0


def test_mediapipe_provider_is_optional_and_array_mesh_works():
    provider = MediaPipeFaceMesh()
    assert isinstance(provider.available, bool)

    array = ArrayMeshProvider(np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(
        array.detect(np.zeros((4, 4, 3), np.uint8)), np.array([[1.0, 2.0], [3.0, 4.0]])
    )


# --------------------------------------------------------------------------- #
# 5b. gaze lock
# --------------------------------------------------------------------------- #
def test_blink_scores_detect_closed_eyes():
    points = make_face()
    assert blink_score(points) < 0.1
    assert max(blink_scores(closed_eyes(points))) > 0.9
    assert min(eye_openness(points)) > min(eye_openness(closed_eyes(points)))


def test_gaze_offset_and_drift_track_the_iris():
    points = make_face()
    right, left = eye_centres(points)
    assert np.linalg.norm(gaze_offset(points[36:42], right)) < 0.2

    eye_box = points[36:42]
    half_width = 0.5 * (eye_box[:, 0].max() - eye_box[:, 0].min())
    shifted = right + np.array([0.6 * half_width, 0.0])
    offset = gaze_offset(eye_box, shifted)
    assert offset[0] > 0.4

    reference_iris = {"right": right, "left": left}
    shifted_iris = {"right": shifted, "left": left}
    assert gaze_drift(points, points, reference_iris, shifted_iris) > 0.3


def test_gaze_lock_open_eyes_is_a_noop():
    points = make_face()
    swapped = scene(14)
    reference = scene(15)
    lock = GazeLock()
    result = lock(swapped, reference=reference, mask_points=points)
    np.testing.assert_array_equal(result, swapped)


def test_gaze_lock_restores_closed_eyes_from_the_reference():
    points = closed_eyes(make_face())
    swapped = np.full((320, 320, 3), 255, dtype=np.uint8)
    reference = np.zeros((320, 320, 3), dtype=np.uint8)
    lock = GazeLock(feather=0.0)

    result = lock(swapped, reference=reference, mask_points=points)
    eye_mask = eye_region_mask(points, (320, 320), feather=0.0)

    assert np.all(result[eye_mask > 127] == 0)
    np.testing.assert_array_equal(result[eye_mask == 0], swapped[eye_mask == 0])


def test_gaze_lock_triggers_on_iris_drift():
    points = make_face()
    right, left = eye_centres(points)
    eye_box = points[36:42]
    half_width = 0.5 * (eye_box[:, 0].max() - eye_box[:, 0].min())
    shifted = right + np.array([0.7 * half_width, 0.0])
    swapped = np.full((320, 320, 3), 255, dtype=np.uint8)
    reference = np.zeros((320, 320, 3), dtype=np.uint8)

    lock = GazeLock(drift_threshold=0.2, feather=0.0)
    result = lock(
        swapped,
        reference=reference,
        mask_points=points,
        iris={"right": shifted, "left": left},
        reference_iris={"right": right, "left": left},
    )

    eye_mask = eye_region_mask(points, (320, 320), feather=0.0)
    assert np.any(result[eye_mask > 127] == 0)


def test_lock_eyes_helper_is_bit_exact_outside_eye_masks():
    points = make_face()
    swapped = np.full((320, 320, 3), 200, dtype=np.uint8)
    reference = np.full((320, 320, 3), 10, dtype=np.uint8)

    result = lock_eyes(swapped, reference, points, feather=0.0, sides=("right",))
    mask = eye_region_mask(points, (320, 320), feather=0.0, sides=("right",))

    np.testing.assert_array_equal(result[mask == 0], swapped[mask == 0])
    assert np.all(result[mask > 127] == 10)
