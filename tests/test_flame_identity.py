"""Tests for the FLAME / 3DMM identity retargeting prototype.

Everything here runs without insightface, torch or any model download: faces are
synthesised from the canonical 68-point template and a small fake FLAME ``.npz``.
"""

import json

import numpy as np
import pytest
from PIL import Image

from scripts.flame_identity import (
    ArrayProvider,
    ColorHarmonizer,
    FaceShape,
    FlameFit,
    FlameModel,
    RetargetResult,
    ThinPlateSpline,
    boundary_anchors,
    detect_landmarks,
    extract_source_shape,
    harmonize_colors,
    identity_distance,
    mask_from_points,
    measure_modes,
    normalize_landmarks,
    plan_retarget,
    retarget_identity_geometry,
    shape_from_flame,
    shape_from_points,
    smooth_plans,
    to_rgb_array,
    warp_image,
    warp_points,
)
from scripts.flame_identity.landmarks import (
    TEMPLATE_68,
    apply_similarity,
    denormalize_landmarks,
    face_span,
    mode_jacobian,
    similarity_fit,
)
from scripts.flame_identity.types import MODES, LandmarksUnavailable


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_face(
    center=(160.0, 150.0),
    scale=90.0,
    angle=0.0,
    x_stretch=1.0,
    y_stretch=1.0,
) -> np.ndarray:
    """Synthesise a plausible 68-point face with controlled proportions."""
    pts = TEMPLATE_68.copy()
    pts[:, 0] *= x_stretch
    pts[:, 1] *= y_stretch
    theta = np.deg2rad(angle)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return (pts @ rot.T) * scale + np.asarray(center, dtype=np.float64)


def synthetic_image(size=(320, 320), seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack(
        [
            (xx / max(w - 1, 1) * 255.0),
            (yy / max(h - 1, 1) * 255.0),
            np.full_like(xx, 128.0, dtype=np.float64),
        ],
        axis=-1,
    )
    base += rng.normal(0.0, 3.0, size=base.shape)
    return np.clip(base, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# landmarks / shape descriptor
# --------------------------------------------------------------------------- #
def test_template_has_valid_modes():
    modes = measure_modes(TEMPLATE_68)
    assert modes.shape == (len(MODES),)
    assert np.all(np.isfinite(modes))
    assert 1.0 < modes[0] < 3.0  # width / height
    shape = FaceShape(tuple(modes.tolist()))
    assert shape["width_height"] == pytest.approx(modes[0])
    assert len(shape.as_dict()) == len(MODES)


@pytest.mark.parametrize("factor", [0.25, 1.0, 7.5])
def test_modes_are_scale_invariant(factor):
    pts = make_face(scale=90.0 * factor)
    np.testing.assert_allclose(measure_modes(pts), measure_modes(make_face()), atol=1e-9)


@pytest.mark.parametrize("angle", [-40.0, 0.0, 17.0])
def test_modes_are_rotation_invariant(angle):
    pts = make_face(angle=angle)
    np.testing.assert_allclose(measure_modes(pts), measure_modes(make_face()), atol=1e-8)


def test_shape_from_points_roundtrip():
    shape = shape_from_points(make_face(x_stretch=1.1))
    np.testing.assert_allclose(shape.vector(), measure_modes(make_face(x_stretch=1.1)))


def test_wide_face_has_larger_width_ratio():
    narrow = shape_from_points(make_face(x_stretch=0.9))
    wide = shape_from_points(make_face(x_stretch=1.15))
    assert wide["width_height"] > narrow["width_height"] + 0.1
    assert wide["eye_spacing"] > narrow["eye_spacing"]


def test_landmark_validation_rejects_bad_input():
    with pytest.raises(ValueError):
        measure_modes(np.zeros((5, 2)))
    with pytest.raises(ValueError):
        measure_modes(np.full((68, 2), np.nan))


def test_identity_distance_is_metric_like():
    a = shape_from_points(make_face(x_stretch=0.95))
    b = shape_from_points(make_face(x_stretch=0.95, angle=12.0))
    c = shape_from_points(make_face(x_stretch=1.2))
    assert identity_distance(a, b) < 1e-6
    assert identity_distance(a, c) > 0.02
    assert identity_distance(a, c) == pytest.approx(identity_distance(c, a))


def test_similarity_fit_and_inverse():
    src = make_face(center=(10.0, 20.0), scale=30.0)
    dst = make_face(center=(200.0, 40.0), scale=95.0, angle=-23.0)
    scale, rot, t = similarity_fit(src, dst)
    np.testing.assert_allclose(apply_similarity(src, scale, rot, t), dst, atol=1e-6)


def test_normalisation_roundtrip():
    pts = make_face(center=(133.0, 77.0), scale=41.0, angle=31.0)
    canon, transform = normalize_landmarks(pts)
    np.testing.assert_allclose(denormalize_landmarks(canon, transform), pts, atol=1e-6)
    assert abs(np.linalg.det(transform[1]) - 1.0) < 1e-9


def test_jacobian_shapes_and_finiteness():
    jac = mode_jacobian(normalize_landmarks(make_face())[0])
    assert jac.shape == (len(MODES), 136)
    assert np.all(np.isfinite(jac))
    assert np.abs(jac).max() > 0.1


# --------------------------------------------------------------------------- #
# thin-plate spline
# --------------------------------------------------------------------------- #
def test_tps_interpolates_control_points():
    rng = np.random.default_rng(3)
    src = rng.normal(size=(20, 2))
    dst = src + 0.2 * rng.normal(size=(20, 2))
    tps = ThinPlateSpline(src, dst, smoothing=0.0)
    np.testing.assert_allclose(tps.transform(src), dst, atol=1e-8)


def test_tps_is_smooth_between_points():
    tps = ThinPlateSpline(TEMPLATE_68, TEMPLATE_68 * np.array([1.1, 1.0]))
    probe = np.linspace(-0.5, 0.5, 41).reshape(-1, 1) * np.array([1.0, 1.0])
    first = tps.transform(probe)
    second = tps.transform(probe + 1e-4)
    assert np.all(np.isfinite(first))
    assert np.abs(first - second).max() < 1e-2


def test_warp_image_identity_when_points_do_not_move():
    img = synthetic_image()
    pts = make_face()
    out = warp_image(img, pts, pts)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - img.astype(int)).mean() < 0.5


def test_warp_image_leaves_outside_untouched_but_warps_inside():
    img = synthetic_image()
    src = make_face()
    centre = src.mean(axis=0)
    dst = centre + (src - centre) * np.array([1.12, 1.0])

    out = warp_image(img, src, dst)

    assert out.shape == img.shape
    np.testing.assert_array_equal(out[:15, :15], img[:15, :15])
    diff = np.abs(out.astype(int) - img.astype(int)).mean(axis=2)
    assert diff[110:200, 100:230].mean() > 0.5


# --------------------------------------------------------------------------- #
# retargeting
# --------------------------------------------------------------------------- #
def test_strength_zero_returns_same_landmarks():
    target = make_face()
    source = shape_from_points(make_face(x_stretch=1.2))
    plan = plan_retarget(target, source, strength=0.0)
    np.testing.assert_allclose(plan.retargeted, target, atol=1e-9)
    assert plan.is_identity
    assert plan.report.improvement == pytest.approx(0.0, abs=1e-6)


def test_retarget_moves_target_toward_source_identity():
    target = make_face(x_stretch=1.0)
    source = shape_from_points(make_face(x_stretch=1.2))
    plan = plan_retarget(target, source, strength=1.0)

    assert not plan.is_identity
    assert plan.report.distance_after < plan.report.distance_before
    assert plan.report.improvement > 0.3
    assert plan.report.retargeted["width_height"] > plan.report.target["width_height"]
    assert plan.report.retargeted["eye_spacing"] < plan.report.target["eye_spacing"]
    assert plan.report.mean_displacement_px > 1.0


def test_retarget_is_monotonic_in_strength():
    target = make_face()
    source = shape_from_points(make_face(x_stretch=1.25))
    distances = [
        plan_retarget(target, source, strength=s).report.distance_after
        for s in (0.0, 0.35, 0.7, 1.0)
    ]
    assert distances == sorted(distances, reverse=True)


def test_retarget_respects_displacement_cap():
    target = make_face()
    extreme = shape_from_points(make_face(x_stretch=2.0, y_stretch=0.5))
    plan = plan_retarget(target, extreme, strength=1.0, max_displacement=0.05)
    moved = np.linalg.norm(plan.displacement, axis=1)
    canonical_scale = np.ptp(plan.landmarks[:, 0]) / 1.9
    assert moved.max() / canonical_scale <= 0.05 + 1e-6


def test_invalid_strength_rejected():
    with pytest.raises(ValueError):
        plan_retarget(make_face(), shape_from_points(make_face()), strength=1.5)
    with pytest.raises(ValueError):
        plan_retarget(make_face(), shape_from_points(make_face()), modes=("nope",))


def test_retarget_preserves_unrequested_modes_and_global_pose():
    """The solve must hit the requested ratios without moving/scaling the face."""
    target_pts = make_face()
    source_pts = make_face()
    centre = source_pts[8]
    moved = np.arange(1, 16)
    source_pts[moved, 0] = centre[0] + (source_pts[moved, 0] - centre[0]) * 0.82
    source = shape_from_points(source_pts)
    target = shape_from_points(target_pts)

    plan = plan_retarget(target_pts, source, strength=1.0)

    requested = [m for m in MODES if abs(source[m] - target[m]) > 1e-6]
    assert requested == ["cheek_ratio"]
    assert plan.report.retargeted["cheek_ratio"] == pytest.approx(
        source["cheek_ratio"], rel=2e-2
    )
    for mode in MODES:
        if mode not in requested:
            assert plan.report.retargeted[mode] == pytest.approx(
                target[mode], rel=1e-2
            ), f"{mode} drifted"

    scale, rot, translation = similarity_fit(plan.landmarks, plan.retargeted)
    assert scale == pytest.approx(1.0, abs=5e-3)
    assert abs(np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))) < 0.1
    assert np.linalg.norm(translation) < 0.01 * face_span(plan.landmarks)


def test_smooth_plans_damps_alternating_motion():
    target = make_face()
    a = shape_from_points(make_face(x_stretch=1.2))
    b = shape_from_points(make_face(x_stretch=0.85))
    plans = [
        plan_retarget(target, a if i % 2 == 0 else b, strength=1.0)
        for i in range(6)
    ]
    smoothed = smooth_plans(plans, alpha=0.8)
    raw_jitter = np.mean(
        [np.linalg.norm(plans[i].retargeted - plans[i - 1].retargeted) for i in range(1, 6)]
    )
    smooth_jitter = np.mean(
        [
            np.linalg.norm(smoothed[i].retargeted - smoothed[i - 1].retargeted)
            for i in range(1, 6)
        ]
    )
    assert smooth_jitter < raw_jitter


# --------------------------------------------------------------------------- #
# pipeline
# --------------------------------------------------------------------------- #
def test_pipeline_end_to_end_with_injected_landmarks():
    img = synthetic_image()
    target_pts = make_face()
    source_shape = shape_from_points(make_face(x_stretch=1.18))

    result = retarget_identity_geometry(
        img, source_shape, provider=ArrayProvider(target_pts), strength=0.8
    )

    assert isinstance(result.image, Image.Image)
    assert result.image.size == (img.shape[1], img.shape[0])
    assert result.report.improvement > 0.2
    np.testing.assert_array_equal(result.image.getpixel((3, 3)), tuple(img[3, 3]))


def test_pipeline_accepts_source_image_via_provider():
    img = synthetic_image()
    source_img = synthetic_image(seed=1)
    source_pts = make_face(x_stretch=1.15, center=(160.0, 150.0))

    result = retarget_identity_geometry(
        img,
        source_img,
        provider=ArrayProvider(source_pts),
        target_landmarks=make_face(),
        strength=0.5,
    )
    assert result.report.distance_before > 0.0
    assert result.report.improvement > 0.0


def test_pipeline_reports_when_identity_already_matches():
    img = synthetic_image()
    pts = make_face()
    result = retarget_identity_geometry(
        img, shape_from_points(pts), provider=ArrayProvider(pts)
    )
    assert result.report.distance_before < 1e-6
    np.testing.assert_array_equal(np.asarray(result.image), img)


def test_provider_without_face_raises():
    class Empty:
        def detect(self, image_rgb):
            raise LandmarksUnavailable("no face")

    with pytest.raises(LandmarksUnavailable):
        detect_landmarks(synthetic_image(), provider=Empty())


def test_to_rgb_array_handles_rgba_and_float():
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgb = to_rgb_array(rgba)
    assert rgb.shape == (4, 4, 3) and rgb[0, 0, 0] == 255

    floats = np.full((4, 4, 3), 0.5, dtype=np.float32)
    out = to_rgb_array(floats)
    assert out.dtype == np.uint8 and out.mean() == pytest.approx(127, abs=1)


def test_extract_source_shape_from_landmark_file(tmp_path):
    path = tmp_path / "landmarks.json"
    path.write_text(json.dumps({"points": make_face().tolist()}))
    shape = extract_source_shape(str(path))
    np.testing.assert_allclose(shape.vector(), measure_modes(make_face()))


def test_cli_offline_landmarks(tmp_path):
    from scripts.flame_identity.cli import main

    target = tmp_path / "target.png"
    Image.fromarray(synthetic_image()).save(target)
    source_json = tmp_path / "src.json"
    target_json = tmp_path / "tgt.json"
    source_json.write_text(json.dumps({"points": make_face(x_stretch=1.2).tolist()}))
    target_json.write_text(json.dumps({"points": make_face().tolist()}))
    out = tmp_path / "out.png"

    code = main(
        [
            "--target", str(target),
            "--source-landmarks", str(source_json),
            "--target-landmarks", str(target_json),
            "-o", str(out),
            "--strength", "0.8",
        ]
    )
    assert code == 0
    assert out.is_file()
    assert Image.open(out).size == (320, 320)


# --------------------------------------------------------------------------- #
# FLAME reader
# --------------------------------------------------------------------------- #
@pytest.fixture()
def fake_flame(tmp_path):
    rng = np.random.default_rng(7)
    n_extra = 24
    verts = np.zeros((68 + n_extra, 3), dtype=np.float64)
    verts[:68, :2] = TEMPLATE_68
    verts[68:, :] = rng.normal(0.0, 0.4, size=(n_extra, 3))

    n = len(verts)
    shapedirs = rng.normal(0.0, 0.01, size=(n, 3, 4))
    shapedirs[0, 0, 0] = 0.1  # make the first component change landmark 0
    expressiondirs = rng.normal(0.0, 0.01, size=(n, 3, 3))

    embedding = np.zeros((n, 68), dtype=np.float64)
    embedding[np.arange(68), np.arange(68)] = 1.0

    path = tmp_path / "flame_fake.npz"
    np.savez(
        path,
        v_template=verts,
        shapedirs=shapedirs,
        expressiondirs=expressiondirs,
        landmark_embedding=embedding,
    )
    return path


def test_flame_model_reads_blend_shapes(fake_flame):
    model = FlameModel(fake_flame)
    assert model.n_vertices == 92
    assert model.n_shape == 4
    assert model.n_expression == 3

    neutral = model.vertices()
    shaped = model.vertices(shape=[1.0, 0.0, 0.0, 0.0])
    assert neutral.shape == (92, 3)
    assert np.abs(shaped - neutral).max() > 0


def test_flame_landmark_indices_from_embedding(fake_flame):
    model = FlameModel(fake_flame)
    idx = model.landmark_indices()
    np.testing.assert_array_equal(idx, np.arange(68))
    pts = model.landmark_points()
    np.testing.assert_allclose(pts[:68, :2], TEMPLATE_68)


def test_flame_shape_matches_landmark_descriptor(fake_flame):
    model = FlameModel(fake_flame)
    fit = FlameFit(shape=np.zeros(4))
    shape = shape_from_flame(model, fit)
    assert isinstance(shape, FaceShape)
    np.testing.assert_allclose(shape.vector(), measure_modes(TEMPLATE_68), atol=1e-6)

    changed = FlameFit(shape=np.array([1.0, 0.0, 0.0, 0.0]))
    assert not np.allclose(
        shape_from_flame(model, changed).vector(), shape.vector()
    )


def test_flame_fit_from_mapping_and_file(tmp_path):
    fit = FlameFit.from_mapping({"betas": np.zeros(300), "exp": np.zeros(50)})
    assert fit.shape.shape == (300,)
    assert fit.expression.shape == (50,)

    path = tmp_path / "fit.json"
    path.write_text(json.dumps({"shape": [0.1] * 10}))
    loaded = FlameFit.from_file(path)
    assert loaded.shape.shape == (10,)

    npz = tmp_path / "fit.npz"
    np.savez(npz, shape=np.zeros(6), expression=np.zeros(2))
    np.testing.assert_allclose(FlameFit.from_file(npz).shape, np.zeros(6))


def test_flame_model_missing_file_raises(tmp_path):
    from scripts.flame_identity.types import ModelNotFound

    with pytest.raises(ModelNotFound):
        FlameModel(tmp_path / "does_not_exist.npz")


# --------------------------------------------------------------------------- #
# boundary anchors (background protection)
# --------------------------------------------------------------------------- #
def test_anchors_pin_the_ring_and_protect_the_background():
    src = make_face()
    centre = 0.5 * (src[:, 0].min() + src[:, 0].max())
    dst = src.copy()
    dst[:, 0] = centre + (src[:, 0] - centre) * 1.12  # widen the face

    # The ring itself is a control set, so it must be fixed to machine accuracy.
    ring = boundary_anchors(dst, scale=1.35)
    pinned = warp_points(src, dst, ring, anchor_scale=1.35)
    assert float(np.abs(pinned - ring).max()) < 1e-3

    # Just outside the composite boundary (hair / ears) the drift must collapse.
    band = boundary_anchors(dst, scale=1.6)
    anchored = warp_points(src, dst, band, anchor_scale=1.35)
    free = warp_points(src, dst, band, anchor_scale=0.0)

    drift_anchored = float(np.abs(anchored - band).max())
    drift_free = float(np.abs(free - band).max())

    assert drift_free > 5.0, "the free spline should leak into the background"
    assert drift_anchored < 0.2 * drift_free
    assert drift_anchored < 0.02 * face_span(dst)


def test_anchors_keep_the_landmarks_exact():
    src = make_face()
    dst = src.copy()
    dst[:, 1] += 5.0

    np.testing.assert_allclose(warp_points(src, dst, src), dst, atol=1e-6)


def test_warp_image_accepts_anchors_and_still_masks_the_face():
    img = synthetic_image()
    src = make_face()
    centre = 0.5 * (src[:, 0].min() + src[:, 0].max())
    dst = src.copy()
    dst[:, 0] = centre + (src[:, 0] - centre) * 1.1

    anchored = warp_image(img, src, dst, anchor_scale=1.35)
    free = warp_image(img, src, dst, anchor_scale=0.0)

    assert anchored.shape == img.shape
    assert not np.array_equal(anchored, free)
    np.testing.assert_array_equal(anchored[:10, :10], img[:10, :10])


# --------------------------------------------------------------------------- #
# temporal smoothing
# --------------------------------------------------------------------------- #
def test_temporal_smoother_does_not_lag_head_motion():
    base = make_face()
    source = shape_from_points(make_face(x_stretch=1.15))
    plans = [
        plan_retarget(base + np.array([4.0 * i, -3.0 * i]), source, strength=0.8)
        for i in range(6)
    ]

    smoothed = smooth_plans(plans, alpha=0.7, max_step=None)

    for raw, sm in zip(plans, smoothed):
        # Translation is camera motion, not identity: it must pass through 1:1.
        np.testing.assert_allclose(
            sm.retargeted - sm.landmarks,
            raw.retargeted - raw.landmarks,
            atol=1e-9,
        )


def test_temporal_smoother_caps_the_step_and_keeps_the_first_frame():
    target = make_face()
    a = shape_from_points(make_face(x_stretch=1.25))
    b = shape_from_points(make_face(x_stretch=0.8))
    plans = [
        plan_retarget(target, a, strength=1.0),
        plan_retarget(target, b, strength=1.0),
    ]

    free = smooth_plans(plans, alpha=0.8, max_step=None)
    capped = smooth_plans(plans, alpha=0.8, max_step=1e-3)

    change_free = float(np.linalg.norm(free[1].retargeted - free[0].retargeted))
    change_capped = float(np.linalg.norm(capped[1].retargeted - capped[0].retargeted))

    assert change_free > 10.0
    assert change_capped < 0.1 * change_free
    np.testing.assert_allclose(plans[0].retargeted, free[0].retargeted)


def test_smoothing_does_not_mutate_input_reports():
    target = make_face()
    a = shape_from_points(make_face(x_stretch=1.2))
    b = shape_from_points(make_face(x_stretch=0.85))
    plans = [plan_retarget(target, a if i % 2 else b, strength=1.0) for i in range(4)]

    before = [plan.report.distance_after for plan in plans]
    smoothed = smooth_plans(plans, alpha=0.5)

    assert [plan.report.distance_after for plan in plans] == before
    # Frame 0 is returned untouched on purpose; later frames get fresh reports.
    assert all(
        sm.report is not raw.report for sm, raw in zip(smoothed[1:], plans[1:])
    )


# --------------------------------------------------------------------------- #
# colour / lighting harmonisation
# --------------------------------------------------------------------------- #
def test_harmonize_matches_the_reference_frame():
    img = synthetic_image()
    pts = make_face()
    mask = mask_from_points(pts, img.shape)
    inner = mask > 127
    assert inner.sum() > 1000

    shifted = img.copy()
    shifted[inner] = np.clip(
        shifted[inner].astype(np.int16) + 40, 0, 255
    ).astype(np.uint8)

    out = harmonize_colors(shifted, pts, reference=img, strength=1.0)

    before = float(np.abs(shifted[inner].astype(int) - img[inner].astype(int)).mean())
    after = float(np.abs(out[inner].astype(int) - img[inner].astype(int)).mean())
    assert before > 20.0
    assert after < 0.4 * before
    # Nothing outside the mask may move.
    np.testing.assert_array_equal(out[mask == 0], shifted[mask == 0])


def test_harmonize_zero_strength_is_a_noop():
    img = synthetic_image()
    out = harmonize_colors(img, make_face(), reference=img, strength=0.0)
    np.testing.assert_array_equal(out, img)


def test_harmonize_rejects_a_mismatched_reference():
    img = synthetic_image()
    with pytest.raises(ValueError, match="same size"):
        harmonize_colors(img, make_face(), reference=img[:100, :100])


def test_harmonize_accepts_bgr_frames():
    rgb = synthetic_image()
    pts = make_face()
    inner = mask_from_points(pts, rgb.shape) > 127
    shifted = rgb.copy()
    shifted[inner] = np.clip(
        shifted[inner].astype(np.int16) + 40, 0, 255
    ).astype(np.uint8)

    expected = harmonize_colors(shifted, pts, reference=rgb, strength=1.0)

    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    bgr_shifted = np.ascontiguousarray(shifted[:, :, ::-1])
    got = harmonize_colors(
        bgr_shifted, pts, reference=bgr, strength=1.0, color_order="bgr"
    )

    np.testing.assert_allclose(got[:, :, ::-1], expected, atol=1)


def test_result_refine_only_touches_the_face():
    img = synthetic_image()
    target = make_face()
    source = shape_from_points(make_face(x_stretch=1.18))

    result = retarget_identity_geometry(
        img, source, provider=ArrayProvider(target), strength=0.8
    )
    refined = result.refine(ColorHarmonizer(strength=0.5), reference=img)

    assert isinstance(refined, RetargetResult)
    assert refined.report is result.report
    assert refined.image.size == result.image.size
    np.testing.assert_array_equal(
        np.asarray(refined.image)[:6, :6], result.as_array()[:6, :6]
    )


def test_auto_flame_fit_recovers_shape_coefficients(fake_flame):
    from scripts.flame_identity.flame_fit import fit_flame_identity, landmark_basis

    model = FlameModel(fake_flame)
    base, dirs = landmark_basis(model)
    true_beta = np.array([0.8, -0.4, 0.3, 0.1])
    # FLAME Y-oxunu yuxarı sayır, şəkil koordinatları aşağı — proyeksiya ilə eyni
    # konvensiyadan istifadə etmək lazımdır.
    points = ((base + dirs @ true_beta)[:, :2] * np.array([1.0, -1.0]))

    fitted = fit_flame_identity(
        model,
        points,
        pose=(0.0, 0.0, 0.0),
        regularization=1e-6,
        beta_limit=10.0,
    )
    assert fitted.fit.shape.shape == (model.n_shape,)
    assert np.allclose(fitted.fit.shape, true_beta, atol=0.2)
    assert np.isfinite(fitted.residual)


def test_head_pose_ranges_and_sign(fake_flame):
    from scripts.flame_identity.flame_fit import estimate_head_pose

    model = FlameModel(fake_flame)
    neutral = model.landmark_points()[:, :2]
    yaw, pitch, roll, residual = estimate_head_pose(neutral, model=model)
    assert abs(yaw) <= 80.0
    assert abs(pitch) <= 50.0
    assert abs(roll) <= 180.0
    assert np.isfinite(residual)
