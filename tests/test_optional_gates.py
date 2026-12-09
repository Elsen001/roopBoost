"""NSFW filtri və ağız/dodaq swapı — istəyə bağlı olmalıdır.

Regresiya: ``convert_to_sd`` həmişə ``ifnude`` detektorunu işə salırdı və
``swap_face`` işarələnmiş şəkli səssizcə dəyişmədən qaytarırdı.  UI-da bunu
söndürməyin yolu yox idi.  İndi hər ikisi açıq şəkildə seçilir.
"""

import os
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image

import scripts.swapper as swapper
from scripts import cimage


def test_convert_to_sd_does_not_run_the_detector_by_default(monkeypatch):
    calls = []

    def fake_detect(_img):
        calls.append(1)
        return [{"score": 0.99}]

    monkeypatch.setattr(cimage, "is_nsfw", fake_detect)

    flagged, handle = cimage.convert_to_sd(Image.new("RGB", (8, 8)))
    try:
        assert flagged is False
        assert calls == []
    finally:
        handle.close()
        os.unlink(handle.name)


def test_convert_to_sd_runs_the_detector_when_asked(monkeypatch):
    monkeypatch.setattr(cimage, "is_nsfw", lambda _img: True)

    flagged, handle = cimage.convert_to_sd(
        Image.new("RGB", (8, 8)), check_nsfw=True
    )
    try:
        assert flagged is True
    finally:
        handle.close()
        os.unlink(handle.name)


def test_swap_face_passes_the_nsfw_flag_down(monkeypatch):
    seen = {}

    def fake_convert(image, check_nsfw=False):
        seen["check_nsfw"] = check_nsfw
        return False, tempfile.NamedTemporaryFile(delete=False, suffix=".png")

    monkeypatch.setattr(swapper, "convert_to_sd", fake_convert)
    monkeypatch.setattr(swapper, "get_face_single", lambda *a, **k: None)

    result = swapper.swap_face(
        Image.new("RGB", (32, 32)),
        Image.new("RGB", (32, 32)),
        swapper=object(),
        nsfw_check=True,
    )
    try:
        assert seen["check_nsfw"] is True
    finally:
        os.unlink(result.path)


def test_flagged_image_skips_the_swap(monkeypatch):
    """Filtr açıqdırsa və şəkil işarələnibsə, swap baş verməməlidir."""
    called = []

    def fake_convert(_image, check_nsfw=False):
        return True, tempfile.NamedTemporaryFile(delete=False, suffix=".png")

    class SpySwapper:
        def swap(self, image_bgr, source_face, target_face):
            called.append(1)
            return image_bgr

    monkeypatch.setattr(swapper, "convert_to_sd", fake_convert)
    monkeypatch.setattr(
        swapper,
        "get_face_single",
        lambda *a, **k: SimpleNamespace(
            bbox=np.array([0, 0, 8, 8], dtype=np.float32)
        ),
    )

    result = swapper.swap_face(
        Image.new("RGB", (16, 16)),
        Image.new("RGB", (16, 16)),
        swapper=SpySwapper(),
        nsfw_check=True,
    )
    try:
        assert called == []
    finally:
        os.unlink(result.path)


def test_parser_pass_follows_preserve_mouth(monkeypatch):
    """``preserve_mouth=False`` ağız qorunmasını parser mərhələsində də söndürməlidir."""
    from scripts.flame_identity import parsing

    captured = {}

    class SpySwapper:
        def swap(self, image_bgr, source_face, target_face):
            return image_bgr

    class FakeParser:
        def parse(self, _rgb):
            return np.zeros((16, 16), dtype=np.uint8)

    def fake_composite(swapped, original, parser, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(image=swapped)

    def fake_convert(_image, check_nsfw=False):
        return False, tempfile.NamedTemporaryFile(delete=False, suffix=".png")

    face = SimpleNamespace(bbox=np.array([0.0, 0.0, 8.0, 8.0], dtype=np.float32))

    monkeypatch.setattr(swapper, "convert_to_sd", fake_convert)
    monkeypatch.setattr(swapper, "get_face_single", lambda *a, **k: face)
    monkeypatch.setattr(parsing, "composite_with_parsing", fake_composite)

    result = swapper.swap_face(
        Image.new("RGB", (16, 16)),
        Image.new("RGB", (16, 16)),
        swapper=SpySwapper(),
        face_parser=FakeParser(),
        include_lips=True,
        preserve_mouth=False,
    )
    try:
        assert captured["include_lips"] is True
        assert captured["protect_mouth"] is False
    finally:
        os.unlink(result.path)


def test_restore_target_mouth_puts_the_target_lips_back():
    """``include_lips=False`` üçün hədəfin dodaqları swapın üstünə qayıtmalıdır."""
    from scripts.flame_identity.landmarks import TEMPLATE_68

    height = width = 200
    points = (TEMPLATE_68 + 1.0) * 0.5 * (width - 1)
    face = SimpleNamespace(landmark_3d_68=points.astype(np.float32))

    swapped = np.full((height, width, 3), 240, dtype=np.uint8)  # "mənbə" ağzı
    target = np.full((height, width, 3), 30, dtype=np.uint8)  # hədəf ağzı

    restored = swapper._restore_target_mouth(swapped, target, [face])

    mouth_centre = tuple(np.round(points[62]).astype(int))
    assert restored[mouth_centre[1], mouth_centre[0]].astype(int).sum() < 200
    # Ağızdan uzaq bölgə dəyişməz qalır.
    np.testing.assert_array_equal(restored[:5, :5], swapped[:5, :5])

