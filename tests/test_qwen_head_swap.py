"""Tests for the Qwen-Image-Edit-2511 + BFS head-swap backend.

No torch / diffusers / GPU is needed: the Qwen pipeline is replaced by a fake
callable and the loader / LoRA conversion are exercised on plain dicts.
"""

import io
import os
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

import scripts.swapper as swapper
from scripts.flame_identity import qwen_edit
from scripts.flame_identity.landmarks import TEMPLATE_68
from scripts.flame_identity.qwen_edit import (
    HEAD_DEFAULT_CFG,
    HEAD_DEFAULT_STEPS,
    HEAD_LORA_FILE,
    HEAD_LORA_REPO,
    HEAD_LORA_SCALE,
    HEAD_SWAP_PROMPT,
    QwenHeadSwap,
    _output_dimensions,
    comfy_lora_to_diffusers,
    head_crop_box,
)


def _landmarks(center=(150.0, 150.0), scale=42.0) -> np.ndarray:
    return np.asarray(center, dtype=np.float64)[None] + TEMPLATE_68 * float(scale)


class _FakePipeline:
    """Mimics ``QwenImageEditPlusPipeline.__call__``."""

    def __init__(self, output_size=None, color=(12, 190, 34)):
        self.calls = []
        self.output_size = output_size
        self.color = color

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        target_pil = kwargs["image"][0]
        w, h = target_pil.size
        if self.output_size is not None:
            w, h = self.output_size
        # Deliberately a different size: Qwen returns the requested ~1 MP size.
        out = Image.new("RGB", (max(2, w // 2), max(2, h // 2)), self.color)
        return SimpleNamespace(images=[out])


def test_comfy_lora_converts_to_diffusers_keys_and_drops_bias_deltas():
    raw = {
        "diffusion_model.img_in.lora_down.weight": np.ones((2, 4), np.float32),
        "diffusion_model.img_in.lora_up.weight": np.ones((4, 2), np.float32),
        "diffusion_model.img_in.alpha": np.array(4.0, np.float32),
        "diffusion_model.img_in.diff_b": np.zeros(4, np.float32),
        "diffusion_model.transformer_blocks.0.attn.to_q.lora_down.weight": np.ones(
            (4, 8), np.float16
        ),
        "diffusion_model.transformer_blocks.0.attn.to_q.lora_up.weight": np.ones(
            (8, 4), np.float16
        ),
        "diffusion_model.transformer_blocks.0.attn.to_q.alpha": np.array(8.0, np.float32),
        "diffusion_model.transformer_blocks.0.attn.to_q.diff": np.zeros(8, np.float16),
    }
    converted = comfy_lora_to_diffusers(raw)

    assert set(converted) == {
        "transformer.img_in.lora_A.weight",
        "transformer.img_in.lora_B.weight",
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
    }
    # alpha / rank is folded into lora_A: 4/2 = 2 and 8/4 = 2.
    np.testing.assert_allclose(
        converted["transformer.img_in.lora_A.weight"], np.full((2, 4), 2.0)
    )
    np.testing.assert_allclose(
        converted["transformer.transformer_blocks.0.attn.to_q.lora_A.weight"],
        np.full((4, 8), 2.0),
    )
    # lora_B stays untouched.
    np.testing.assert_allclose(
        converted["transformer.img_in.lora_B.weight"], np.ones((4, 2))
    )


def test_comfy_lora_accepts_already_prefixed_and_unprefixed_keys():
    raw = {
        "transformer.img_in.lora_down.weight": np.ones((2, 2), np.float32),
        "transformer.img_in.lora_up.weight": np.ones((2, 2), np.float32),
        "diffusion_model.txt_in.lora_down.weight": np.ones((2, 2), np.float32),
        "diffusion_model.txt_in.lora_up.weight": np.ones((2, 2), np.float32),
    }
    converted = comfy_lora_to_diffusers(raw)
    assert "transformer.img_in.lora_A.weight" in converted
    assert "transformer.txt_in.lora_A.weight" in converted
    assert all(k.startswith("transformer.") for k in converted)
    assert not any("transformer.transformer." in k for k in converted)


def test_bundled_lora_constants_point_to_the_v5_2511_files():
    assert HEAD_LORA_REPO == "Alissonerdx/BFS-Best-Face-Swap"
    assert "v5_2511" in HEAD_LORA_FILE
    assert "Picture 1" in HEAD_SWAP_PROMPT
    assert "Picture 2" in HEAD_SWAP_PROMPT
    assert "eye" in HEAD_SWAP_PROMPT.lower()
    assert "expression" in HEAD_SWAP_PROMPT.lower()
    # Official BFS V5 workflow baseline.
    assert HEAD_DEFAULT_STEPS == 20
    assert HEAD_DEFAULT_CFG == 2.5
    assert HEAD_LORA_SCALE == 1.1


def test_head_crop_box_is_square_inside_the_image_and_covers_the_head():
    points = _landmarks(center=(200.0, 180.0), scale=55.0)
    image = np.zeros((420, 480, 3), dtype=np.uint8)
    box = head_crop_box(points, image.shape)
    x0, y0, x1, y1 = box
    assert 0 <= x0 < x1 <= 480
    assert 0 <= y0 < y1 <= 420
    assert x1 - x0 == y1 - y0
    # The face (jaw + brows) lies inside the crop.
    assert x0 < points[:, 0].min() and points[:, 0].max() < x1
    assert y0 < points[17:27, 1].min() and points[8, 1] < y1
    # A tall head still gets room above the brows for the hair.
    assert y0 < points[17:27, 1].min() - 0.4 * (points[8, 1] - points[17:27, 1].min())

    # Missing / degenerate landmarks fall back to the whole frame.
    assert head_crop_box(None, image.shape) == (0, 0, 480, 420)
    assert head_crop_box(np.zeros((0, 2)), image.shape) == (0, 0, 480, 420)


def test_output_dimensions_keep_aspect_and_are_multiples_of_32():
    assert _output_dimensions((0, 0, 300, 300)) == (1024, 1024)
    width, height = _output_dimensions((10, 20, 310, 170))
    assert width % 32 == 0 and height % 32 == 0
    assert abs((width / height) - (300 / 150)) < 0.05
    area = width * height
    assert 0.8e6 < area < 1.3e6


def test_qwen_head_swap_crops_both_heads_and_blends_only_the_crop_back():
    target = np.full((260, 260, 3), (200, 60, 60), dtype=np.uint8)  # reddish
    source = np.full((260, 260, 3), (60, 60, 200), dtype=np.uint8)  # bluish
    target_points = _landmarks(center=(130.0, 120.0), scale=30.0)
    source_points = _landmarks(center=(140.0, 130.0), scale=38.0)
    before = target.copy()

    pipeline = _FakePipeline(output_size=(96, 96), color=(12, 190, 34))
    refiner = QwenHeadSwap(pipeline=pipeline)

    result = refiner.swap(
        source,
        target,
        source_points=source_points,
        target_points=target_points,
    )
    assert result.shape == target.shape
    assert len(pipeline.calls) == 1
    call = pipeline.calls[0]
    assert len(call["image"]) == 2
    target_pil, source_pil = call["image"]
    # Both inputs are square head crops.
    assert target_pil.size[0] == target_pil.size[1]
    assert source_pil.size[0] == source_pil.size[1]
    # BFS V5 order: Picture 1 = target (reddish), Picture 2 = source (bluish).
    np.testing.assert_array_equal(
        np.asarray(target_pil)[target_pil.size[1] // 2, target_pil.size[0] // 2],
        [200, 60, 60],
    )
    np.testing.assert_array_equal(
        np.asarray(source_pil)[source_pil.size[1] // 2, source_pil.size[0] // 2],
        [60, 60, 200],
    )
    assert call["prompt"] == HEAD_SWAP_PROMPT
    # Official BFS V5 baseline settings.
    assert call["num_inference_steps"] == HEAD_DEFAULT_STEPS
    assert call["true_cfg_scale"] == HEAD_DEFAULT_CFG
    assert call["guidance_scale"] == 1.0
    assert call["negative_prompt"] == qwen_edit.HEAD_SWAP_NEGATIVE_PROMPT
    assert call["num_images_per_prompt"] == 1
    # Output size is requested explicitly from the target crop aspect (~1 MP).
    assert call["width"] == call["height"] == 1024

    box = head_crop_box(target_points, target.shape)
    x0, y0, x1, y1 = box
    # Inside the crop: repainted with the pipeline colour.
    centre = result[(y0 + y1) // 2, (x0 + x1) // 2].astype(int)
    assert np.abs(centre - np.array([12, 190, 34])).max() <= 3
    # Outside the crop: bit-exact original target.
    outside = np.ones(target.shape[:2], dtype=bool)
    outside[y0:y1, x0:x1] = False
    np.testing.assert_array_equal(result[outside], before[outside])
    # Crop border is feather-blended (not a hard square edge).
    border = result[y0 + 1, (x0 + x1) // 2].astype(int)
    assert np.abs(border - np.array([12, 190, 34])).max() > 10

    # The original target array was not modified.
    np.testing.assert_array_equal(target, before)


def test_qwen_head_swap_whole_frame_fallback_without_target_landmarks():
    target = np.full((180, 320, 3), (200, 60, 60), dtype=np.uint8)
    source = np.full((200, 200, 3), (60, 60, 200), dtype=np.uint8)
    pipeline = _FakePipeline(color=(12, 190, 34))
    refiner = QwenHeadSwap(pipeline=pipeline)

    result = refiner.swap(source, target, target_points=None, source_points=None)
    assert result.shape == target.shape
    call = pipeline.calls[-1]
    # Target aspect is preserved at ~1 MP instead of following the last image.
    width, height = _output_dimensions((0, 0, 320, 180))
    assert call["width"] == width and call["height"] == height
    assert width > height
    centre = result[target.shape[0] // 2, target.shape[1] // 2].astype(int)
    assert np.abs(centre - np.array([12, 190, 34])).max() <= 3


def test_qwen_head_swap_cfg_and_strength_handling():
    target = np.full((200, 200, 3), (180, 80, 80), dtype=np.uint8)
    source = np.full((200, 200, 3), (80, 80, 180), dtype=np.uint8)
    points = _landmarks(center=(100.0, 95.0), scale=26.0)
    pipeline = _FakePipeline(color=(10, 220, 30))
    refiner = QwenHeadSwap(pipeline=pipeline, steps=20, true_cfg_scale=2.5)
    no_cfg = QwenHeadSwap(pipeline=pipeline, steps=8, true_cfg_scale=1.0)

    zero = refiner.swap(source, target, target_points=points, strength=0.0)
    np.testing.assert_array_equal(zero, target)
    assert pipeline.calls == []

    half = refiner.swap(source, target, target_points=points, strength=0.5)
    call = pipeline.calls[-1]
    assert call["negative_prompt"] == qwen_edit.HEAD_SWAP_NEGATIVE_PROMPT
    assert call["true_cfg_scale"] == 2.5
    x0, y0, x1, y1 = head_crop_box(points, target.shape)
    centre = half[(y0 + y1) // 2, (x0 + x1) // 2].astype(float)
    expected = 0.5 * np.array([10, 220, 30]) + 0.5 * np.array([180, 80, 80])
    np.testing.assert_allclose(centre, expected, atol=3.0)

    # CFG off (scale 1.0): no negative prompt is passed with the Lightning
    # schedule.
    no_cfg.swap(source, target, target_points=points)
    assert "negative_prompt" not in pipeline.calls[-1]
    assert pipeline.calls[-1]["num_inference_steps"] == 8


def test_qwen_head_swap_rejects_bad_configuration():
    with pytest.raises(TypeError):
        QwenHeadSwap(pipeline=None)
    with pytest.raises(ValueError):
        QwenHeadSwap(pipeline=_FakePipeline(), steps=0)
    with pytest.raises(ValueError):
        QwenHeadSwap(pipeline=_FakePipeline(), true_cfg_scale=0.5)
    with pytest.raises(ValueError):
        QwenHeadSwap(pipeline=_FakePipeline(), guidance_scale=-1.0)


def test_apply_qwen_head_swap_returns_bgr_and_forwards_landmarks(monkeypatch):
    target = np.full((120, 120, 3), (10, 20, 30), dtype=np.uint8)
    target_bgr = cv2.cvtColor(target, cv2.COLOR_RGB2BGR)
    source = np.full((120, 120, 3), (200, 150, 100), dtype=np.uint8)
    points = _landmarks(center=(60.0, 60.0), scale=20.0)

    seen = {}

    class SpyHeadSwap:
        def swap(self, source_rgb, target_rgb, **kwargs):
            seen["source"] = np.asarray(source_rgb).copy()
            seen["target"] = np.asarray(target_rgb).copy()
            seen.update(kwargs)
            out = np.asarray(target_rgb).copy()
            out[:, :, 0] = 240
            return out

    from scripts.flame_identity import qwen_edit as qwen_mod

    monkeypatch.setattr(qwen_mod, "is_available", lambda: True)
    monkeypatch.setattr(qwen_mod, "get_head_swap", lambda: SpyHeadSwap())

    source_face = SimpleNamespace(
        landmark_3d_68=points.astype(np.float32),
        kps=points[:5].astype(np.float32),
    )
    target_face = SimpleNamespace(landmark_3d_68=(points + 3.0).astype(np.float32))
    provider_points = points + np.array([1.0, -2.0])

    class Provider:
        prefer_over_native = True

        def predict(self, keypoints, image=None, bbox=None):
            seen["provider_image"] = None if image is None else image.shape
            return provider_points

    result = swapper._apply_qwen_head_swap(
        Image.fromarray(source),
        target_bgr,
        source_face,
        target_face,
        strength=0.8,
        landmark_provider=Provider(),
    )
    assert result is not None
    assert result.shape == target_bgr.shape
    # The fake returns target_rgb with red=240 -> in BGR the third channel is 240.
    np.testing.assert_array_equal(result[0, 0], [30, 20, 240])
    np.testing.assert_array_equal(seen["target"], target)
    np.testing.assert_array_equal(seen["source"], source)
    np.testing.assert_allclose(seen["source_points"], provider_points)
    np.testing.assert_allclose(seen["target_points"], points + 3.0)
    assert seen["strength"] == 0.8
    assert seen["provider_image"] == (120, 120, 3)


def test_apply_qwen_head_swap_returns_none_when_unavailable(monkeypatch):
    from scripts.flame_identity import qwen_edit as qwen_mod

    monkeypatch.setattr(qwen_mod, "is_available", lambda: False)
    result = swapper._apply_qwen_head_swap(
        Image.new("RGB", (64, 64)),
        np.zeros((64, 64, 3), dtype=np.uint8),
        SimpleNamespace(),
        None,
    )
    assert result is None

    monkeypatch.setattr(qwen_mod, "is_available", lambda: True)

    def boom():
        raise RuntimeError("OOM")

    monkeypatch.setattr(qwen_mod, "get_head_swap", boom)
    assert (
        swapper._apply_qwen_head_swap(
            Image.new("RGB", (64, 64)),
            np.zeros((64, 64, 3), dtype=np.uint8),
            SimpleNamespace(),
            None,
        )
        is None
    )


def _swap_face_with_fake_backend(monkeypatch, *, qwen_succeeds=True, backend="auto"):
    size = 160
    points = _landmarks(center=(80.0, 78.0), scale=28.0)

    def make_face(offset=0.0):
        return SimpleNamespace(
            landmark_3d_68=(points + offset).astype(np.float32),
            kps=(points[:5] + offset).astype(np.float32),
            bbox=np.array(
                [
                    points[:, 0].min() + offset,
                    points[:, 1].min() + offset,
                    points[:, 0].max() + offset,
                    points[:, 1].max() + offset,
                ],
                dtype=np.float32,
            ),
        )

    seen = {
        "detect_shapes": [],
        "detect_pixels": [],
        "head_calls": 0,
        "swapper_images": [],
        "swapper_faces": [],
    }

    def fake_get_face_single(image_bgr, face_index=0, det_size=(640, 640)):
        arr = np.asarray(image_bgr)
        seen["detect_shapes"].append(arr.shape)
        seen["detect_pixels"].append(int(arr[0, 0, 0]))
        # Edited frames are marked by a blue first pixel (BGR: blue=255).
        if int(arr[0, 0, 0]) == 255:
            return make_face(offset=4.0)
        return make_face(offset=0.0)

    class RecordingSwapper:
        def swap(self, image_bgr, source_face, target_face):
            seen["swapper_images"].append(np.asarray(image_bgr).copy())
            seen["swapper_faces"].append(target_face)
            return np.asarray(image_bgr).copy()

    def fake_classic_head(*args, **kwargs):
        seen["head_calls"] += 1
        return args[1]

    edited_rgb = np.zeros((size, size, 3), dtype=np.uint8)
    edited_rgb[0, 0] = (0, 0, 255)
    edited_bgr = cv2.cvtColor(edited_rgb, cv2.COLOR_RGB2BGR)

    from scripts.flame_identity import qwen_edit as qwen_mod

    class FakeHeadSwap:
        def swap(self, source_rgb, target_rgb, **kwargs):
            return edited_rgb

    if qwen_succeeds:
        monkeypatch.setattr(qwen_mod, "is_available", lambda: True)
        monkeypatch.setattr(qwen_mod, "get_head_swap", lambda: FakeHeadSwap())
    else:
        monkeypatch.setattr(qwen_mod, "is_available", lambda: True)

        def boom():
            raise RuntimeError("Qwen failed")

        monkeypatch.setattr(qwen_mod, "get_head_swap", boom)

    def fake_convert(_image, **_kwargs):
        return False, tempfile.NamedTemporaryFile(delete=False, suffix=".png")

    monkeypatch.setattr(swapper, "convert_to_sd", fake_convert)
    monkeypatch.setattr(swapper, "get_face_single", fake_get_face_single)
    monkeypatch.setattr(swapper, "_apply_head_swap", fake_classic_head)

    target_rgb = np.full((size, size, 3), (40, 50, 60), dtype=np.uint8)
    result = swapper.swap_face(
        Image.fromarray(target_rgb),
        Image.fromarray(target_rgb),
        swapper=RecordingSwapper(),
        source_face=SimpleNamespace(
            landmark_3d_68=points.astype(np.float32),
            kps=points[:5].astype(np.float32),
        ),
        faces_index={0},
        include_head=True,
        head_strength=1.0,
        preserve_mouth=False,
        include_lips=False,
        head_backend=backend,
    )
    try:
        with open(result.path, "rb") as handle:
            payload = handle.read()
    finally:
        try:
            os.unlink(result.path)
        except OSError:
            pass
    out_rgb = np.array(Image.open(io.BytesIO(payload)).convert("RGB"))
    return seen, edited_bgr, out_rgb


def test_swap_face_uses_qwen_edit_before_detecting_target_faces(monkeypatch):
    seen, edited_bgr, out_rgb = _swap_face_with_fake_backend(
        monkeypatch, qwen_succeeds=True, backend="auto"
    )
    # Qwen succeeded -> no classical shell paste.
    assert seen["head_calls"] == 0
    # Detection runs first on the original target, then on the Qwen-edited
    # frame (blue marker), so the swapper aligns to the edited geometry.
    assert len(seen["detect_pixels"]) >= 2
    assert seen["detect_pixels"][-1] == 255
    # The swapper received the Qwen-edited frame and the *edited* landmarks
    # (offset +4), not the pre-edit target geometry.
    assert len(seen["swapper_images"]) == 1
    np.testing.assert_array_equal(seen["swapper_images"][0], edited_bgr)
    swapper_points = np.asarray(seen["swapper_faces"][0].landmark_3d_68)
    np.testing.assert_allclose(swapper_points, _landmarks((84, 82), 28.0), atol=1e-4)
    np.testing.assert_array_equal(out_rgb[0, 0], [0, 0, 255])


def test_swap_face_falls_back_to_classic_head_shell_when_qwen_fails(monkeypatch):
    seen, _edited_bgr, _out = _swap_face_with_fake_backend(
        monkeypatch, qwen_succeeds=False, backend="auto"
    )
    assert seen["head_calls"] == 1
    # Only the original frame was ever seen by the detector / swapper.
    assert seen["detect_pixels"] == [60, 60]
    assert len(seen["swapper_faces"]) == 1
    swapper_points = np.asarray(seen["swapper_faces"][0].landmark_3d_68)
    np.testing.assert_allclose(swapper_points, _landmarks((80, 78), 28.0), atol=1e-4)


def test_swap_face_head_backend_classic_never_tries_qwen(monkeypatch):
    seen, _edited_bgr, _out = _swap_face_with_fake_backend(
        monkeypatch, qwen_succeeds=True, backend="classic"
    )
    assert seen["head_calls"] == 1
    assert seen["detect_pixels"] == [60]


def test_qwen_availability_is_false_without_torch_and_honours_env(monkeypatch):
    qwen_edit.reset_head_swap_cache()
    try:
        monkeypatch.setenv("ROOP_QWEN_HEAD", "0")
        assert qwen_edit.is_available() is False
        qwen_edit.reset_head_swap_cache()
        # This test environment has no CUDA torch/diffusers stack.
        monkeypatch.setenv("ROOP_QWEN_HEAD", "1")
        assert qwen_edit.is_available() is False
    finally:
        qwen_edit.reset_head_swap_cache()


def test_default_model_prefers_nf4_only_with_bitsandbytes_on_cuda(monkeypatch):
    monkeypatch.delenv("ROOP_QWEN_EDIT_MODEL", raising=False)
    monkeypatch.setattr(
        qwen_edit,
        "_has_module",
        lambda name: name == "bitsandbytes",
    )
    assert qwen_edit._default_model_id("cuda") == qwen_edit.QWEN_EDIT_NF4_MODEL
    assert qwen_edit._default_model_id("cpu") == qwen_edit.QWEN_EDIT_BASE_MODEL
    # A 40+ GB card uses the official bf16 weights, no quantization needed.
    assert qwen_edit._default_model_id("cuda", 48.0) == qwen_edit.QWEN_EDIT_BASE_MODEL
    assert qwen_edit._default_model_id("cuda", 24.0) == qwen_edit.QWEN_EDIT_NF4_MODEL
    monkeypatch.setattr(qwen_edit, "_has_module", lambda name: False)
    assert qwen_edit._default_model_id("cuda", 24.0) == qwen_edit.QWEN_EDIT_BASE_MODEL
    monkeypatch.setenv("ROOP_QWEN_EDIT_MODEL", "custom/model")
    assert qwen_edit._default_model_id("cuda") == "custom/model"


def test_lightning_lora_is_off_by_default(monkeypatch):
    monkeypatch.delenv("ROOP_QWEN_LIGHTNING", raising=False)
    assert qwen_edit._env_flag("ROOP_QWEN_LIGHTNING", False) is False
    monkeypatch.setenv("ROOP_QWEN_LIGHTNING", "1")
    assert qwen_edit._env_flag("ROOP_QWEN_LIGHTNING", False) is True
