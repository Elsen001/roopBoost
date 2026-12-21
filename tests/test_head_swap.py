"""Regression tests for the "baş dəyişmə" (head swap) stage.

The feature is meant to take the source's hair, ears and head contour while
keeping the target's own inner face / mimicry and never touching the target's
neck or clothes.  The old implementation pasted the complete source head (face
included), fitted the head on expression landmarks, let the mask leak into the
neck and clothes and skipped the target's mouth lock.  These tests lock down
the corrected behaviour without any model.
"""

import inspect
import os
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

import scripts.swapper as swapper
from scripts.flame_identity import head_swap
from scripts.flame_identity.harmonize import face_mask_polygon
from scripts.flame_identity.landmarks import TEMPLATE_68


def _landmarks(center=(200.0, 190.0), scale=90.0) -> np.ndarray:
    center = np.asarray(center, dtype=np.float64)
    return center[None] + TEMPLATE_68 * float(scale)


def _portrait(
    *,
    size=400,
    center=(200.0, 190.0),
    scale=90.0,
    background=(215, 220, 225),
    skin=(200, 150, 125),
    hair=(45, 30, 25),
    shirt=(40, 90, 160),
):
    """Synthetic portrait: backdrop, hair cap, skin face, neck and shirt."""
    points = _landmarks(center, scale)
    image = np.empty((size, size, 3), dtype=np.uint8)
    image[:] = np.asarray(background, dtype=np.uint8)
    cx, cy = center
    # Shoulders / shirt fill the lower part of the frame.
    chin_y = int(round(points[8, 1]))
    cv2.rectangle(
        image,
        (int(cx - 150), chin_y + int(0.55 * scale)),
        (int(cx + 150), size - 1),
        tuple(int(v) for v in shirt),
        -1,
    )
    # Neck column between the chin and the collar.
    cv2.rectangle(
        image,
        (int(cx - 0.30 * scale), chin_y - 4),
        (int(cx + 0.30 * scale), chin_y + int(0.60 * scale)),
        tuple(int(v) for v in skin),
        -1,
    )
    # Hair mass: a rounded cap sitting on top of the face.
    cv2.ellipse(
        image,
        (int(cx), int(cy - 0.42 * scale)),
        (int(1.04 * scale), int(0.46 * scale)),
        0,
        0,
        360,
        tuple(int(v) for v in hair),
        -1,
    )
    # Face hull on top of the hair.
    hull = cv2.convexHull(np.round(points).astype(np.int32))
    cv2.fillConvexPoly(
        image, hull, tuple(int(v) for v in skin), lineType=cv2.LINE_AA
    )
    # Eyes and brows as darker features so the face is not one flat blob.
    for idx in (36, 45):
        cv2.circle(
            image,
            (int(points[idx, 0]), int(points[idx, 1])),
            max(2, int(0.05 * scale)),
            (60, 45, 40),
            -1,
        )
    return image, points


def _face_metrics(points):
    """Reuse the module's face frame to address regions in tests."""
    frame = head_swap._face_frame(points)
    _pts, axis, up, brow, chin, width, height = frame
    return axis, up, brow, chin, width, height


def test_similarity_maps_source_landmarks_onto_the_target_frame():
    source = _landmarks(center=(120.0, 140.0), scale=80.0)
    angle = np.deg2rad(17.0)
    scale = 1.23
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    target = (source @ rotation.T) * scale + np.array([85.0, -31.0])

    matrix = head_swap.head_similarity(source, target)
    mapped = source @ matrix[:, :2].T + matrix[:, 2]

    np.testing.assert_allclose(mapped, target, atol=1e-6)
    assert np.linalg.det(matrix[:, :2]) > 0


def test_head_polygon_is_rounded_and_excludes_the_neck_by_default():
    points = _landmarks()
    _axis, up, _brow, chin, _width, height = _face_metrics(points)

    polygon = head_swap.head_polygon(points)
    above = (polygon - chin) @ up
    # Every outline point stays at or above the chin line.
    assert above.min() >= -1e-6
    assert polygon[:, 1].min() < points[19, 1] - 0.5 * height

    with_neck = head_swap.head_polygon(points, include_neck=True)
    below = (with_neck - chin) @ up
    assert below.min() < -0.15 * height


def test_head_swap_defaults_keep_target_face_and_exclude_neck():
    signature = inspect.signature(head_swap.swap_head)
    assert signature.parameters["include_neck"].default is False
    assert signature.parameters["include_face"].default is False

    swap_signature = inspect.signature(swapper.swap_face)
    assert swap_signature.parameters["head_include_neck"].default is False


def test_segment_head_stays_above_the_chin_and_out_of_clothes():
    image, points = _portrait()
    height, width = image.shape[:2]
    mask = head_swap._segment_head(image, points)
    assert mask.shape == (height, width)
    assert (mask > 0).mean() > 0.04

    axis, up, _brow, chin, _fw, fh = _face_metrics(points)
    yy, xx = np.mgrid[0:height, 0:width]
    v_up = (xx - chin[0]) * up[0] + (yy - chin[1]) * up[1]

    # Nothing at or below the chin (throat, collar, shirt) is in the mask.
    assert not np.any(mask[v_up < -1.0] > 0)
    # Hair above the forehead is included.
    assert np.any(mask[v_up > 0.95 * fh] > 0)

    # The silhouette is head-shaped, not a bounding box.
    ys, xs = np.nonzero(mask > 0)
    box_area = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
    assert float((mask > 0).sum()) / float(box_area) < 0.85
    # Top corners of the bounding box are empty (rounded crown).
    assert mask[int(ys.min()) + 1, int(xs.min()) + 1] == 0
    assert mask[int(ys.min()) + 1, int(xs.max()) - 1] == 0


def test_segment_head_never_captures_a_plain_backdrop_between_hair_and_cheek():
    """A backdrop-coloured pocket around the face must stay transparent."""
    image, points = _portrait()
    # Carve a backdrop bay open to the outside into the left side of the hair.
    bay_x = int(round(200.0 - 1.04 * 90.0 + 10.0))
    bay_y = int(round(190.0 - 0.42 * 90.0))
    cv2.circle(image, (bay_x, bay_y), 11, (215, 220, 225), -1)
    mask = head_swap._segment_head(image, points)
    assert mask[bay_y, bay_x] == 0
    # The hair right next to the bay is still part of the silhouette.
    assert mask[bay_y, bay_x + 26] > 0


def test_swap_head_default_transfers_hair_but_keeps_target_face_and_clothes():
    source, source_points = _portrait(
        background=(220, 200, 80),
        skin=(175, 115, 90),
        hair=(95, 60, 35),
    )
    target, target_points = _portrait(
        background=(150, 175, 190),
        skin=(230, 200, 180),
        hair=(170, 170, 175),
    )
    target_before = target.copy()

    result = head_swap.swap_head(
        source, target, source_points, target_points, harmonize=False
    )
    assert result.shape == target.shape

    # Inner target face (eyes, nose, mouth / mimicry) is untouched bit-exact:
    # the hole edge has a tiny anti-aliased feather, so probe the eroded core.
    span = float(
        max(np.ptp(target_points[:, 0]), np.ptp(target_points[:, 1]))
    )
    full_face = head_swap._filled_polygon(
        face_mask_polygon(target_points), target.shape[:2]
    )
    margin = max(1, int(round(0.015 * span)))
    inner = cv2.erode(full_face, head_swap._ellipse(2 * margin + 1))
    inner_core = cv2.erode(inner, head_swap._ellipse(head_swap._odd(0.010 * span)))
    assert (inner_core > 0).sum() > 1000
    # At most 1-level rounding at a handful of boundary pixels; the target's
    # face / expression is not repainted by the head stage.
    face_delta = np.abs(
        result[inner_core > 0].astype(np.int16)
        - target_before[inner_core > 0].astype(np.int16)
    )
    assert int(face_delta.max()) <= 1
    assert float((face_delta > 0).mean()) < 0.005

    # Neck and clothes below the chin are untouched bit-exact.
    axis, up, _brow, chin, fw, fh = _face_metrics(target_points)
    height, width = target.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    v_up = (xx - chin[0]) * up[0] + (yy - chin[1]) * up[1]
    lateral = (xx - chin[0]) * axis[0] + (yy - chin[1]) * axis[1]
    below_chin = v_up < -0.05 * fh
    assert below_chin.any()
    # Below the chin nothing is swapped or repainted (at most 1-level rounding
    # right at the cut line).
    chin_delta = np.abs(
        result[below_chin].astype(np.int16)
        - target_before[below_chin].astype(np.int16)
    )
    assert int(chin_delta.max()) <= 1
    assert float((chin_delta > 0).mean()) < 0.002
    # Explicitly the throat column and the shirt shoulder area.
    for dy in (0.35, 0.75, 1.15):
        probe = chin - up * (dy * fh)
        x, y = int(round(probe[0])), int(round(probe[1]))
        if 0 <= y < height:
            np.testing.assert_array_equal(result[y, x], target_before[y, x])

    # The source's dark hair replaces the target's light hair above the crown.
    changed = np.any(result != target_before, axis=2)
    band = (v_up > 0.35 * fh) & (np.abs(lateral) < 1.1 * fw) & (inner == 0)
    assert changed[band].mean() > 0.03
    # The pasted crown is much closer to the source hair colour than the
    # target's grey hair was.
    probe_y = int(round(chin[1] - 1.55 * fh))
    probe_x = int(round(chin[0]))
    assert 0 <= probe_y < height
    pasted = result[probe_y, probe_x].astype(int)
    assert np.abs(pasted - np.array([95, 60, 35])).max() <= 6
    assert np.abs(pasted - target_before[probe_y, probe_x].astype(int)).sum() > 60


def test_swap_head_strength_zero_is_a_noop():
    source, source_points = _portrait(background=(10, 20, 30))
    target, target_points = _portrait()
    result = head_swap.swap_head(
        source, target, source_points, target_points, strength=0.0
    )
    np.testing.assert_array_equal(result, target)


def test_apply_head_swap_uses_provider_landmarks_for_the_source(monkeypatch):
    source_rgb, source_points = _portrait()
    _target_rgb, target_points = _portrait(center=(205.0, 195.0), scale=88.0)
    source_bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
    target_bgr = cv2.cvtColor(_target_rgb, cv2.COLOR_RGB2BGR)
    provider_points = source_points + np.array([2.5, -1.5])

    seen = {}

    class Provider:
        prefer_over_native = True

        def predict(self, keypoints, image=None, bbox=None):
            seen["image_shape"] = None if image is None else image.shape
            seen["bbox"] = np.asarray(bbox, dtype=np.float64)
            return provider_points

    source_face = SimpleNamespace(
        landmark_3d_68=source_points.astype(np.float32),
        kps=source_points[:5].astype(np.float32),
        bbox=np.array([100.0, 100.0, 300.0, 300.0], dtype=np.float32),
    )

    def fake_swap_head(
        source_rgb_arg,
        target_rgb_arg,
        src_pts,
        dst_pts,
        **kwargs,
    ):
        seen["source_points"] = np.asarray(src_pts).copy()
        seen["target_points"] = np.asarray(dst_pts).copy()
        seen["kwargs"] = dict(kwargs)
        return target_rgb_arg

    monkeypatch.setattr(
        head_swap, "swap_head", fake_swap_head, raising=True
    )

    result = swapper._apply_head_swap(
        Image.fromarray(source_rgb),
        target_bgr,
        source_face,
        [target_points],
        landmark_provider=Provider(),
    )

    assert seen["bbox"].tolist() == [100.0, 100.0, 300.0, 300.0]
    assert seen["image_shape"] == source_bgr.shape
    np.testing.assert_allclose(seen["source_points"], provider_points)
    np.testing.assert_allclose(seen["target_points"], target_points)
    assert seen["kwargs"]["include_face"] is False
    assert seen["kwargs"]["include_neck"] is False
    np.testing.assert_array_equal(result, target_bgr)


def _run_swap_face_head(monkeypatch, *, include_head=True, **mouth_kwargs):
    """Drive swap_face with a fake swapper and an optional spy head stage."""
    from scripts.flame_identity.mouth import mouth_mask, mouth_seam_mask

    size = 240
    points = _landmarks(center=(120.0, 120.0), scale=62.0)
    face = SimpleNamespace(
        landmark_3d_68=points,
        kps=points[:5],
        bbox=np.array(
            [
                points[:, 0].min(),
                points[:, 1].min(),
                points[:, 0].max(),
                points[:, 1].max(),
            ],
            dtype=np.float32,
        ),
    )
    swapped_lip = np.array([200, 180, 60], dtype=np.uint8)  # BGR

    class LipSwapper:
        def swap(self, image_bgr, source_face, target_face):
            out = np.array(image_bgr, copy=True)
            mask = mouth_mask(points, out.shape, feather=0.0) > 0
            out[mask] = swapped_lip
            return out

    head_calls = []

    def fake_head_swap(
        source_image,
        target_bgr,
        source_face_arg,
        target_points,
        **kwargs,
    ):
        head_calls.append(
            {"provider": kwargs.get("landmark_provider"), "kwargs": kwargs}
        )
        return target_bgr

    def fake_convert(_image, **_kwargs):
        return False, tempfile.NamedTemporaryFile(delete=False, suffix=".png")

    monkeypatch.setattr(swapper, "convert_to_sd", fake_convert)
    monkeypatch.setattr(swapper, "get_face_single", lambda *a, **k: face)
    monkeypatch.setattr(swapper, "_apply_head_swap", fake_head_swap)

    target_rgb = np.full((size, size, 3), (10, 20, 30), dtype=np.uint8)
    target = Image.fromarray(target_rgb)
    result = swapper.swap_face(
        target,
        target,
        swapper=LipSwapper(),
        source_face=object(),
        faces_index={0},
        include_head=include_head,
        head_strength=1.0,
        landmark_provider=object(),
        head_backend="classic",
        **mouth_kwargs,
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
    return bgr[core].mean(axis=0), np.array([30, 20, 10]), swapped_lip, head_calls


def test_swap_face_keeps_mouth_toggles_when_head_swap_is_enabled(monkeypatch):
    """Head swap is outer-shell only, so the lip toggles must behave as usual.

    The old code forced ``include_lips=True`` and ``preserve_mouth=False``
    whenever the head stage was active, which silently disabled the target
    mouth lock and pasted the source lips over the target expression.
    """
    kept, target_lip, swapped_lip, head_calls = _run_swap_face_head(
        monkeypatch, include_lips=False, preserve_mouth=True
    )
    assert len(head_calls) == 1
    assert head_calls[0]["provider"] is not None
    assert head_calls[0]["kwargs"].get("include_face", False) is False
    assert head_calls[0]["kwargs"].get("include_neck", False) is False

    # The exact same toggles without the head stage must produce the lips.
    reference, _, _, plain_calls = _run_swap_face_head(
        monkeypatch,
        include_head=False,
        include_lips=False,
        preserve_mouth=True,
    )
    assert plain_calls == []
    np.testing.assert_allclose(kept, reference, atol=1e-6)

    shown, _, _, _ = _run_swap_face_head(
        monkeypatch, include_lips=True, preserve_mouth=False
    )
    target_lip = target_lip.astype(np.float32)
    swapped_lip = swapped_lip.astype(np.float32)
    # With include_lips=False the lips stay closer to the target than the
    # source lips painted by the swapper (the old code forced them through).
    assert np.abs(kept - target_lip).mean() < np.abs(shown - target_lip).mean()
    assert np.abs(kept - swapped_lip).mean() > np.abs(shown - swapped_lip).mean()


def test_swap_face_can_still_show_source_lips_when_requested_with_head_swap(
    monkeypatch,
):
    shown, target_lip, swapped_lip, _ = _run_swap_face_head(
        monkeypatch, include_lips=True, preserve_mouth=False
    )
    reference, _, _, _ = _run_swap_face_head(
        monkeypatch,
        include_head=False,
        include_lips=True,
        preserve_mouth=False,
    )
    np.testing.assert_allclose(shown, reference, atol=1e-6)

    target_lip = target_lip.astype(np.float32)
    swapped_lip = swapped_lip.astype(np.float32)
    assert np.abs(shown - swapped_lip).mean() < np.abs(shown - target_lip).mean()
