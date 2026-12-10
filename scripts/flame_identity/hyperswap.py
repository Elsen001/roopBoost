"""HyperSwap-256 adapter (256px əsas swap mərhələsi).

``inswapper_128`` 128px-də işləyir; 256/512 modellər dəri, diş və göz
detallarını qoruyur.  HyperSwap ONNX modellərinin giriş/çıxış adları versiyadan
versiyaya dəyişdiyi üçün bu modul **model-agnostik** bir qat verir:

* 5 nöqtəli ArcFace hizalaması (256px kanonik kadr),
* mənbə embeddinginin (və ya mənbə şəklinin) modelə ötürülməsi,
* çıxışın tərs affin transformasiyası ilə orijinal kadra geri qaytarılması,
* yumşaq maska ilə yalnız üz bölgəsinin kompozit edilməsi,
* FaceFusion-style **pixel boost**: 256px modeli 512/768/1024 ölçülü daha böyük
  hizalı crop-un 256px sub-pixel phase plane-ləri üzərində işlədib birləşdirmə.

Model faylı və ya hazır ONNX sessiyası verilir; heç bir ağırlıq avtomatik
endirilmir.  Testlərdə ``runner=`` callable-ı ilə model əvəz edilə bilər::

    swapper = HyperSwap256("models/roop/hyperswap_256.onnx")
    result = swapper.swap(target_bgr, source_face, target_face)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .align import (
    align_face,
    arcface_128_template,
    arcface_template,
    five_points_from_68,
    invert_affine,
)
from .onnx_providers import resolve_providers as _default_providers

_ENV_VAR = "ROOP_HYPERSWAP_MODEL"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_hyperswap_model() -> Optional[Path]:
    """Look for a HyperSwap ONNX model in the environment or ``models/``."""
    env = os.environ.get(_ENV_VAR)
    if env:
        path = Path(env).expanduser()
        if path.is_file():
            return path
        raise FileNotFoundError(f"{_ENV_VAR} points to a missing file: {env}")

    for folder in (_repo_root() / "models" / "roop", _repo_root() / "models" / "hyperswap"):
        if not folder.is_dir():
            continue
        for pattern in ("*hyperswap*256*.onnx", "*hyperswap*.onnx", "*hyper*swap*.onnx"):
            for candidate in sorted(folder.glob(pattern)):
                return candidate
    return None


def _as_u8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"expected HxWx3 image, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[:, :, :3])


def _five_points(face: Any) -> np.ndarray:
    """Five alignment points from a face object, 68 array or 5 array."""
    if isinstance(face, np.ndarray) or isinstance(face, (list, tuple)):
        points = np.asarray(face, dtype=np.float64)
        if points.ndim == 2 and points.shape[0] == 5:
            return points[:, :2]
        if points.ndim == 2 and points.shape[0] == 68:
            return five_points_from_68(points)
    kps = getattr(face, "kps", None)
    if kps is not None:
        points = np.asarray(kps, dtype=np.float64).reshape(-1, 2)
        if points.shape[0] >= 5:
            return points[:5]
    for attribute in ("landmark_3d_68", "landmark_2d_68", "landmark_2d_106"):
        points = getattr(face, attribute, None)
        if points is not None:
            array = np.asarray(points, dtype=np.float64)
            if array.ndim == 2 and array.shape[0] == 68:
                return five_points_from_68(array)
    raise ValueError("could not obtain five alignment points from face")


def _embedding(source_face: Any) -> np.ndarray:
    if isinstance(source_face, np.ndarray):
        vector = source_face.reshape(-1)
    else:
        vector = getattr(source_face, "normed_embedding", None)
        if vector is None:
            vector = getattr(source_face, "embedding", None)
    if vector is None:
        raise ValueError("source face has no embedding")
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(array)) or array.size < 2:
        raise ValueError("source embedding is invalid")
    return array


@dataclass
class HyperSwap256:
    """Run a 256px HyperSwap-style ONNX swapper and paste it back.

    Parameters
    ----------
    model_path / session:
        Standard ONNX inputs.  ``session`` is injectable for tests.
    runner:
        Optional ``fn(aligned_crop_rgb, embedding, source_crop_or_none)`` that
        replaces the ONNX call entirely.
    input_names:
        Optional role mapping, e.g. ``{"target": "target", "source": "source"}``.
        Without it the inputs are inferred from their shapes.
    pixel_boost:
        Effective crop resolution.  ``256`` = one model run; ``512`` = 2x2
        sub-pixel phase planes, ``768`` = 3x3 and ``1024`` = 4x4.  The ONNX
        model stays the 256px graph; larger values trade speed for detail.
    """

    model_path: Optional[str | Path] = None
    session: Any = None
    runner: Optional[Callable[..., np.ndarray]] = None
    input_size: int = 256
    #: FaceFusion-style pixel boost: align the face to a larger crop and run the
    #: 256px model on its 256px sub-pixel phase planes.  512 = 2x2, 768 = 3x3,
    #: 1024 = 4x4.  ``256`` keeps the old single-crop path.
    pixel_boost: int = 256
    embedding_size: int = 512
    #: ``None`` -> :func:`scripts.flame_identity.onnx_providers.onnx_providers`
    #: (GPU varsa CUDA, yoxsa səbəbi loga yazılmaqla CPU).
    providers: Optional[Sequence[str]] = None
    input_layout: str = "auto"  # "auto" | "nchw" | "nhwc"
    color_order: str = "rgb"
    mean: Sequence[float] = (0.5, 0.5, 0.5)
    std: Sequence[float] = (0.5, 0.5, 0.5)
    source_input: str = "embedding"  # "embedding" | "image"
    input_names: Mapping[str, str] = field(default_factory=dict)
    output_name: Optional[str] = None
    #: Canonical crop the model expects.  FaceFusion's HyperSwap checkpoints use
    #: ``arcface_128``; using the 112 template misaligns the crop.
    alignment_template: str = "arcface_128"
    paste_back: bool = True
    mask_scale: float = 1.65
    blend_strength: float = 1.0

    def __post_init__(self) -> None:
        if self.input_size < 64:
            raise ValueError("input_size must be at least 64")
        if self.pixel_boost < self.input_size:
            raise ValueError("pixel_boost must be >= input_size")
        if self.pixel_boost % self.input_size != 0:
            raise ValueError("pixel_boost must be a multiple of input_size")
        if self.pixel_boost > 1024:
            raise ValueError("pixel_boost above 1024 is not supported")
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")
        if self.input_layout not in ("auto", "nchw", "nhwc"):
            raise ValueError("input_layout must be 'auto', 'nchw' or 'nhwc'")
        if self.source_input not in ("embedding", "image"):
            raise ValueError("source_input must be 'embedding' or 'image'")
        if self.alignment_template not in ("arcface_128", "facefusion", "arcface_112"):
            raise ValueError(
                "alignment_template must be 'arcface_128', 'facefusion' or "
                "'arcface_112'"
            )
        if not 0.0 <= self.blend_strength <= 1.0:
            raise ValueError("blend_strength must be in [0, 1]")
        if self.model_path is not None:
            self.model_path = Path(self.model_path).expanduser()

    @property
    def available(self) -> bool:
        return self.runner is not None or self.session is not None or (
            self.model_path is not None and self.model_path.is_file()
        )

    @property
    def pixel_boost_total(self) -> int:
        """Tiles per side: 1 for 256, 2 for 512, 3 for 768, 4 for 1024."""
        return int(self.pixel_boost) // int(self.input_size)

    def _ensure_session(self) -> Any:
        if self.session is not None:
            return self.session
        if self.model_path is None or not self.model_path.is_file():
            raise FileNotFoundError(
                f"HyperSwap model not found: {self.model_path or find_hyperswap_model()}"
            )
        try:
            import onnxruntime
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "onnxruntime is required for HyperSwap256; pass a session or runner"
            ) from exc
        self.session = onnxruntime.InferenceSession(
            str(self.model_path),
            providers=list(self.providers or _default_providers()),
        )
        return self.session

    # ------------------------------------------------------------------ #
    # tensor plumbing
    # ------------------------------------------------------------------ #
    def _input_specs(self) -> list:
        session = self._ensure_session()
        try:
            return list(session.get_inputs())
        except Exception:  # pragma: no cover - exotic fake sessions
            return []

    def _resolve_names(self) -> Tuple[str, Optional[str], Optional[Any], Optional[Any]]:
        specs = self._input_specs()
        target_name = self.input_names.get("target")
        source_name = self.input_names.get("source")
        target_spec = source_spec = None

        for spec in specs:
            name = getattr(spec, "name", None)
            if target_name is not None and name == target_name:
                target_spec = spec
            if source_name is not None and name == source_name:
                source_spec = spec
        if target_spec is None or source_spec is None:
            for spec in specs:
                shape = list(getattr(spec, "shape", []) or [])
                last = shape[-1] if shape else None
                rank = len(shape)
                image_like = rank == 4 and (
                    (
                        isinstance(shape[1], (int, np.integer))
                        and int(shape[1]) in (1, 3, 4)
                    )
                    or (
                        isinstance(shape[-1], (int, np.integer))
                        and int(shape[-1]) in (1, 3, 4)
                    )
                )
                if (
                    source_spec is None
                    and source_name is None
                    and not image_like
                    and isinstance(last, (int, np.integer))
                    and int(last) == int(self.embedding_size)
                ):
                    source_spec = spec
                elif target_spec is None and target_name is None and image_like:
                    target_spec = spec
        if target_name is None and target_spec is not None:
            target_name = getattr(target_spec, "name", "target")
        if source_name is None and source_spec is not None:
            source_name = getattr(source_spec, "name", "source")
        if target_name is None and specs:
            target_name = getattr(specs[0], "name", "target")
        if target_name is None:
            raise ValueError(
                "the swapper model exposes no inputs; pass input_names or a runner"
            )
        return str(target_name), source_name, target_spec, source_spec

    @staticmethod
    def _spec_layout(spec: Any) -> str:
        shape = list(getattr(spec, "shape", []) or [])
        if len(shape) == 4:
            if isinstance(shape[1], (int, np.integer)) and int(shape[1]) == 3:
                return "nchw"
            if isinstance(shape[-1], (int, np.integer)) and int(shape[-1]) == 3:
                return "nhwc"
        return "nchw"

    def _target_tensor(self, crop_rgb: np.ndarray, spec: Any = None) -> np.ndarray:
        crop = cv2.resize(
            _as_u8_rgb(crop_rgb),
            (int(self.input_size), int(self.input_size)),
            interpolation=cv2.INTER_CUBIC,
        )
        if self.color_order == "bgr":
            crop = crop[:, :, ::-1]
        blob = crop.astype(np.float32) / 255.0
        mean = np.asarray(self.mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray(self.std, dtype=np.float32).reshape(1, 1, 3)
        if std.size != 3 or mean.size != 3:
            raise ValueError("mean and std must have three values")
        blob = (blob - mean) / np.maximum(std, 1e-6)

        layout = self.input_layout
        if layout == "auto":
            layout = self._spec_layout(spec) if spec is not None else "nchw"
        if layout == "nhwc":
            tensor = blob[None]
        else:
            tensor = np.transpose(blob, (2, 0, 1))[None]
        return np.ascontiguousarray(tensor, dtype=np.float32)

    def _source_tensor(
        self, embedding: np.ndarray, spec: Any = None
    ) -> np.ndarray:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vector.size != int(self.embedding_size):
            # Do not silently truncate identity information.
            raise ValueError(
                f"expected a {self.embedding_size}-D embedding, got {vector.size}"
            )
        shape = list(getattr(spec, "shape", []) or []) if spec is not None else []
        if len(shape) == 4:
            if isinstance(shape[-1], (int, np.integer)) and int(shape[-1]) == vector.size:
                return np.ascontiguousarray(vector.reshape(1, 1, 1, -1))
            return np.ascontiguousarray(vector.reshape(1, -1, 1, 1))
        return np.ascontiguousarray(vector.reshape(1, -1))

    def _postprocess(self, output: Any) -> np.ndarray:
        arr = np.asarray(output)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        if arr.ndim == 3 and arr.shape[-1] >= 4:
            arr = arr[:, :, :3]
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"unsupported swapper output shape {arr.shape}")

        if arr.dtype == np.uint8:
            image = arr
        else:
            values = arr.astype(np.float32)
            if float(values.min(initial=0.0)) < -0.01:
                values = (values + 1.0) * 127.5
            elif float(values.max(initial=0.0)) <= 1.01:
                values = values * 255.0
            image = np.clip(values, 0.0, 255.0).astype(np.uint8)
        return cv2.resize(
            image,
            (int(self.input_size), int(self.input_size)),
            interpolation=cv2.INTER_CUBIC,
        )

    # ------------------------------------------------------------------ #
    # inference
    # ------------------------------------------------------------------ #
    def run_crop(
        self,
        crop_rgb: np.ndarray,
        embedding: np.ndarray,
        *,
        source_crop_rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run the model on an already-aligned crop; returns an RGB crop."""
        if self.runner is not None:
            output = self.runner(
                _as_u8_rgb(crop_rgb),
                np.asarray(embedding, dtype=np.float32).reshape(-1),
                None if source_crop_rgb is None else _as_u8_rgb(source_crop_rgb),
            )
            return self._postprocess(output)

        target_name, source_name, target_spec, source_spec = self._resolve_names()
        feeds = {target_name: self._target_tensor(crop_rgb, target_spec)}
        if self.source_input == "image":
            if source_crop_rgb is None:
                raise ValueError("model needs a source image crop")
            if source_name is None:
                raise ValueError(
                    "source_input='image' needs an explicit source input; pass "
                    "input_names={'source': '<model input name>'}"
                )
            feeds[str(source_name)] = self._target_tensor(
                source_crop_rgb, source_spec
            )
        elif source_name is not None:
            feeds[str(source_name)] = self._source_tensor(embedding, source_spec)

        session = self._ensure_session()
        try:
            outputs = session.run([self.output_name] if self.output_name else None, feeds)
        except TypeError:  # fake sessions in tests
            outputs = session.run(None, feeds)
        return self._postprocess(outputs[0])

    # ------------------------------------------------------------------ #
    # FaceFusion-style pixel boost: a larger aligned crop is split into
    # sub-pixel phase planes (512 = 2x2, 768 = 3x3, 1024 = 4x4).  Each plane
    # is a downsampled whole face, so the 256px model still sees a full face.
    # ------------------------------------------------------------------ #
    def _split_pixel_boost(self, crop_rgb: np.ndarray) -> list[np.ndarray]:
        crop = _as_u8_rgb(crop_rgb)
        if crop.shape[:2] != (int(self.pixel_boost), int(self.pixel_boost)):
            crop = cv2.resize(
                crop,
                (int(self.pixel_boost), int(self.pixel_boost)),
                interpolation=cv2.INTER_CUBIC,
            )
        total = self.pixel_boost_total
        model = int(self.input_size)
        # Same reshape as FaceFusion's implode_pixel_boost: phase planes
        # (even/even, even/odd, odd/even, odd/odd for a 2x2 boost), not
        # spatial quadrants.  The model always receives model-sized planes.
        tiles = crop.reshape(model, total, model, total, 3)
        tiles = tiles.transpose(1, 3, 0, 2, 4).reshape(
            total * total, model, model, 3
        )
        return [tiles[index] for index in range(total * total)]

    def _merge_pixel_boost(
        self, tiles: Sequence[np.ndarray]
    ) -> np.ndarray:
        total = self.pixel_boost_total
        model = int(self.input_size)
        if len(tiles) != total * total:
            raise ValueError(
                f"expected {total * total} pixel-boost tiles, got {len(tiles)}"
            )
        stacked = np.stack([_as_u8_rgb(tile) for tile in tiles]).reshape(
            total, total, model, model, 3
        )
        merged = stacked.transpose(2, 0, 3, 1, 4).reshape(
            int(self.pixel_boost), int(self.pixel_boost), 3
        )
        return np.ascontiguousarray(merged)

    def run_pixel_boost(
        self,
        crop_rgb: np.ndarray,
        embedding: np.ndarray,
        *,
        source_crop_rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run the 256px graph on every sub-pixel plane of a larger crop."""
        tiles = self._split_pixel_boost(crop_rgb)
        source_tiles = (
            None
            if source_crop_rgb is None
            else self._split_pixel_boost(source_crop_rgb)
        )
        outputs: list[np.ndarray] = []
        for index, tile in enumerate(tiles):
            source_tile = (
                None if source_tiles is None else source_tiles[index]
            )
            outputs.append(
                self.run_crop(
                    tile, embedding, source_crop_rgb=source_tile
                )
            )
        return self._merge_pixel_boost(outputs)

    def _alignment_points(self, size: Optional[int] = None) -> np.ndarray:
        """Template points for the crop / mask in *aligned* pixel space."""
        resolved = int(self.input_size if size is None else size)
        if self.alignment_template in ("arcface_128", "facefusion"):
            return arcface_128_template(resolved)
        return arcface_template(resolved)

    def _aligned_mask(self, size: Optional[int] = None) -> np.ndarray:
        size = int(self.pixel_boost if size is None else size)
        mask = np.zeros((size, size), dtype=np.uint8)
        template = self._alignment_points(size)
        centre = template.mean(axis=0)
        polygon = centre + (template - centre) * float(self.mask_scale)
        cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 255)
        cv2.ellipse(
            mask,
            (int(round(0.50 * size)), int(round(0.56 * size))),
            (int(round(0.36 * size)), int(round(0.44 * size))),
            0.0,
            0.0,
            360.0,
            255,
            -1,
        )
        return cv2.GaussianBlur(mask, (0, 0), max(1.0, size * 0.035))

    def _paste_back(
        self, base_rgb: np.ndarray, crop_rgb: np.ndarray, matrix: np.ndarray
    ) -> np.ndarray:
        height, width = base_rgb.shape[:2]
        inverse = invert_affine(matrix)
        warped = cv2.warpAffine(
            _as_u8_rgb(crop_rgb),
            inverse,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        mask = cv2.warpAffine(
            self._aligned_mask(self.pixel_boost),
            inverse,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        alpha = (mask.astype(np.float32) / 255.0) * float(self.blend_strength)
        alpha_3 = alpha[..., None]
        blended = (
            warped.astype(np.float32) * alpha_3
            + base_rgb.astype(np.float32) * (1.0 - alpha_3)
        )
        output = np.where(
            alpha_3 > 0.0, blended + 0.5, base_rgb.astype(np.float32)
        )
        return np.clip(output, 0.0, 255.0).astype(np.uint8)

    def swap(
        self,
        image_bgr: np.ndarray,
        source_face: Any,
        target_face: Any,
        *,
        source_image: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Drop-in swapper backend for ``scripts.swapper.swap_face``.

        ``image_bgr`` / return value follow OpenCV's BGR convention; the model
        itself sees RGB unless ``color_order='bgr'`` is requested.
        """
        base = _as_u8_rgb(cv2.cvtColor(np.asarray(image_bgr), cv2.COLOR_BGR2RGB))
        target_kps = _five_points(target_face)
        embedding = _embedding(source_face)
        crop, matrix = align_face(
            base,
            kps=target_kps,
            size=int(self.pixel_boost),
            template=self.alignment_template,
        )

        source_crop = None
        if self.source_input == "image":
            if source_image is None:
                raise ValueError("source_input='image' needs source_image")
            source_rgb = _as_u8_rgb(source_image)
            source_crop, _ = align_face(
                source_rgb,
                kps=_five_points(source_face),
                size=int(self.pixel_boost),
                template=self.alignment_template,
            )

        swapped_crop = self.run_pixel_boost(
            crop, embedding, source_crop_rgb=source_crop
        )
        if not self.paste_back:
            return cv2.cvtColor(swapped_crop, cv2.COLOR_RGB2BGR)
        output = self._paste_back(base, swapped_crop, matrix)
        return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

    __call__ = swap


def load_hyperswap_model(
    model_path: Optional[str | Path] = None, **kwargs: Any
) -> HyperSwap256:
    """Factory that resolves the usual model folders when no path is given."""
    resolved = Path(model_path).expanduser() if model_path else find_hyperswap_model()
    if resolved is None:
        raise FileNotFoundError(
            "no HyperSwap model found; set ROOP_HYPERSWAP_MODEL or place "
            "hyperswap_256.onnx in models/roop/"
        )
    return HyperSwap256(resolved, **kwargs)


__all__ = [
    "HyperSwap256",
    "find_hyperswap_model",
    "load_hyperswap_model",
]
