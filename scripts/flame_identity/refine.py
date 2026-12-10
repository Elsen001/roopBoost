"""Higher-resolution face refinement and swapper-model introspection.

``inswapper_128`` is a 128x128 texture model; a restorer such as GFPGAN can
sharpen its output but cannot invent pores or relight the skin.  There are two
practical escapes:

1. use a 256/512 ONNX swapper (the surrounding pipeline is resolution-agnostic),
2. run a cheap 2-4 step diffusion / GAN refiner on the *face crop* only.

This module implements the second path as a model-independent wrapper and adds
small helpers that read an ONNX model's input resolution, so the WebUI can warn
when a 128 model is used and recommend / select a higher-resolution one::

    refiner = FaceCropRefiner(CallableRefiner(my_restorer), crop_size=512, padding=0.35)
    fixed = refiner(swapped_rgb, mask_points=face_landmarks, reference=target_rgb)

The wrapper crops a square around the face, resizes it to 512, lets any
``Refiner`` operate there, and composites the result back with a feathered face
mask.  Nothing outside the crop is touched.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping as _MappingABC
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from .harmonize import Refiner, face_mask_polygon, mask_from_points

logger = logging.getLogger(__name__)


def _as_u8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _as_pil(image: Any):
    """RGB PIL image from a PIL image or numpy array."""
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(_as_u8_rgb(np.asarray(image)))


def _identity_image(identity: Any) -> Any:
    """The ``ip_adapter_image`` payload of an identity reference."""
    if isinstance(identity, _MappingABC):
        return identity.get("image")
    return identity


def _identity_vector(identity: Any) -> Optional[np.ndarray]:
    """512-d ArcFace vector used by IP-Adapter-FaceID."""
    vector = identity.get("embedding") if isinstance(identity, _MappingABC) else identity
    if vector is None:
        return None
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if array.size != 512 or not np.all(np.isfinite(array)):
        return None
    return np.ascontiguousarray(array)


def _faceid_image_embeds(
    pipeline: Any,
    identity: Any,
    guidance: Any = 0.0,
) -> Optional[list]:
    """``ip_adapter_image_embeds`` payload from an ArcFace vector.

    FaceID checkpoints condition on a 512-d insightface embedding instead of a
    CLIP image embedding.  ``torch`` is imported lazily so the rest of the
    package keeps working without it.
    """
    vector = _identity_vector(identity)
    if vector is None:
        return None
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is optional
        return None

    tensor = torch.from_numpy(vector).reshape(1, 1, -1)
    unet = getattr(pipeline, "unet", None)
    device = getattr(pipeline, "device", None)
    if device is None:
        device = getattr(unet, "device", None)
    if device is not None:
        tensor = tensor.to(device)
    dtype = getattr(unet, "dtype", None)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)

    try:
        if guidance is not None and float(guidance) > 0.0:
            tensor = torch.cat([torch.zeros_like(tensor), tensor], dim=0)
    except (TypeError, ValueError):  # pragma: no cover - unusual scalar type
        pass
    return [tensor]


def _square_box(
    points: Sequence[Sequence[float]],
    shape: Sequence[int],
    padding: float,
) -> Tuple[int, int, int, int]:
    """Square crop around ``points``, shifted inward when it hits the border.

    The returned box is *exactly* square in pixels.  Rounding each edge
    independently produced a 1 px taller crop, and ``cv2.resize`` then stretched
    the face anisotropically inside the diffusion refiner.
    """
    height, width = int(shape[0]), int(shape[1])
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 3:
        raise ValueError("at least three face points are needed for a crop")
    if padding < 0:
        raise ValueError("padding must be >= 0")

    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    centre_x = 0.5 * (x0 + x1)
    centre_y = 0.5 * (y0 + y1)
    side = max(float(x1 - x0), float(y1 - y0), 4.0) * (1.0 + padding)
    side = int(round(max(4.0, min(side, float(min(height, width))))))

    left = int(round(centre_x - 0.5 * side))
    top = int(round(centre_y - 0.5 * side))
    left = min(max(0, left), max(0, width - side))
    top = min(max(0, top), max(0, height - side))
    return left, top, left + side, top + side


@dataclass
class FaceCropRefiner:
    """Run any refiner on a padded, high-resolution face crop.

    Parameters
    ----------
    refiner:
        Anything implementing :class:`~scripts.flame_identity.harmonize.Refiner`
        (``fn(image, mask_points=..., **kwargs) -> image``).  A diffusion
        pipeline can be wrapped in :class:`DiffusionRefiner`.
    crop_size:
        Working resolution.  ``512`` is the sweet spot for a 4-step refiner:
        enough detail for pores, cheap enough for video.
    padding:
        Extra context around the face bounding box, as a fraction of its size.
    feather:
        Composite edge softness, as a fraction of the face span.
    """

    refiner: Refiner
    crop_size: Union[int, Tuple[int, int]] = 512
    padding: float = 0.35
    feather: float = 0.08
    interpolation: int = cv2.INTER_CUBIC
    color_order: str = "rgb"

    # The wrapped model repaints the crop, which can shift the face by a few
    # pixels (VAE round-trip / resampling).  The swapper must re-detect the
    # landmarks before any later stage (mouth lock, seam blend, occlusion).
    moves_geometry = True

    @property
    def needs_identity(self) -> bool:
        """True when the wrapped model can consume identity conditioning."""
        return bool(getattr(self.refiner, "needs_identity", False))

    def __post_init__(self) -> None:
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")
        if isinstance(self.crop_size, int):
            if self.crop_size < 64:
                raise ValueError("crop_size must be at least 64")
            self.crop_size = (self.crop_size, self.crop_size)
        else:
            width, height = (int(v) for v in self.crop_size)
            if min(width, height) < 64:
                raise ValueError("crop_size must be at least 64")
            self.crop_size = (width, height)

    def __call__(
        self,
        image: np.ndarray,
        *,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        reference: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        if mask_points is None:
            raise ValueError("mask_points (face landmarks or bbox corners) required")

        source = _as_u8_rgb(image)
        if self.color_order == "bgr":
            source = source[:, :, ::-1].copy()
        height, width = source.shape[:2]

        pts = np.asarray(mask_points, dtype=np.float64).reshape(-1, 2)
        # Size the box around the full mask polygon (including the synthetic
        # forehead), otherwise the crop cuts the hairline arc and the composite
        # leaves a hard seam across the forehead.
        box_points = face_mask_polygon(pts)
        left, top, right, bottom = _square_box(
            box_points, (height, width), self.padding
        )
        crop = source[top:bottom, left:right]
        crop_h, crop_w = crop.shape[:2]
        size_w, size_h = self.crop_size

        resized = cv2.resize(crop, (size_w, size_h), interpolation=self.interpolation)
        local_points = (pts - np.array([left, top], dtype=np.float64)) * np.array(
            [size_w / crop_w, size_h / crop_h], dtype=np.float64
        )

        call_kwargs = dict(kwargs)
        call_kwargs.pop("mask_points", None)
        if reference is not None:
            ref = _as_u8_rgb(reference)
            if ref.shape[:2] != (height, width):
                raise ValueError("reference must have the same size as image")
            if self.color_order == "bgr":
                ref = ref[:, :, ::-1].copy()
            ref_crop = ref[top:bottom, left:right]
            call_kwargs["reference"] = cv2.resize(
                ref_crop, (size_w, size_h), interpolation=self.interpolation
            )

        refined = self.refiner(
            resized, mask_points=local_points, **call_kwargs
        )
        refined = _as_u8_rgb(refined)
        if refined.shape[:2] != (size_h, size_w):
            refined = cv2.resize(
                refined, (size_w, size_h), interpolation=self.interpolation
            )
        refined_crop = cv2.resize(
            refined, (crop_w, crop_h), interpolation=self.interpolation
        )

        mask = mask_from_points(
            local_points,
            (size_h, size_w),
            feather=self.feather,
        )
        alpha = cv2.resize(mask, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
        alpha = (alpha.astype(np.float32) / 255.0)[..., None]

        original_crop = crop.astype(np.float32)
        blended = refined_crop.astype(np.float32) * alpha + original_crop * (1.0 - alpha)
        composited = np.where(alpha > 0.0, blended + 0.5, original_crop)
        composited = np.clip(composited, 0.0, 255.0).astype(np.uint8)

        output = source.copy()
        output[top:bottom, left:right] = composited
        if self.color_order == "bgr":
            output = output[:, :, ::-1].copy()
        return output


@dataclass
class DiffusionRefiner:
    """Adapter from a diffusers-style pipeline to the :class:`Refiner` protocol.

    A 2-4 step low-strength img2img pass over the face crop is enough to add
    pores and natural micro-contrast without changing identity.  The wrapper is
    deliberately generic: ``pipeline`` is any callable accepting
    ``image=``, ``prompt=``, ``num_inference_steps=``, ``strength=`` and
    ``guidance_scale=``.  A FaceID/IP-Adapter pipeline can be supplied via
    ``pipeline_kwargs`` (for example ``ip_adapter_image_embeds``).

    ``reference`` (the pre-swap frame) is accepted for API compatibility but is
    not forwarded: a diffusion refiner should not receive two images unless its
    own wrapper explicitly supports that.

    ``identity_key`` turns on identity conditioning.  Set it to
    ``"ip_adapter_image"`` for an image-prompt IP-Adapter and ``identity_mode``
    to ``"image"`` (the source face crop is forwarded), or to
    ``"ip_adapter_image_embeds"`` with ``identity_mode="embeds"`` for
    IP-Adapter-FaceID (the source ArcFace embedding is forwarded).  The swapper
    passes ``identity={"image": ..., "embedding": ...}`` to refiners that expose
    ``needs_identity``.
    """

    pipeline: Callable[..., Any]
    # img2img round-trips through the VAE; landmarks must be re-measured.
    moves_geometry = True
    identity_key: Optional[str] = None
    identity_mode: str = "image"
    prompt: str = (
        "high quality portrait photo, natural skin texture, detailed pores, "
        "realistic lighting"
    )
    negative_prompt: str = "blurry, plastic, smooth, cartoon, painting"
    steps: int = 4
    strength: float = 0.25
    guidance: float = 0.0
    pipeline_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not callable(self.pipeline):
            raise TypeError("DiffusionRefiner expects a callable pipeline")
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if not 0.0 < self.strength <= 1.0:
            raise ValueError("strength must be in (0, 1]")
        if self.identity_mode not in ("image", "embeds"):
            raise ValueError("identity_mode must be 'image' or 'embeds'")
        self.needs_identity = bool(self.identity_key)

    def __call__(
        self,
        image: np.ndarray,
        *,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        reference: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        from PIL import Image

        identity = kwargs.pop("identity", None)
        array = _as_u8_rgb(image)
        pil = Image.fromarray(array)

        call_kwargs = dict(self.pipeline_kwargs)
        call_kwargs.update(kwargs)
        call_kwargs.pop("mask_points", None)
        call_kwargs.pop("reference", None)
        call_kwargs.setdefault("prompt", self.prompt)
        call_kwargs.setdefault("negative_prompt", self.negative_prompt)
        call_kwargs.setdefault("num_inference_steps", self.steps)
        call_kwargs.setdefault("strength", self.strength)
        call_kwargs.setdefault("guidance_scale", self.guidance)

        if identity is not None and self.identity_key:
            if self.identity_mode == "embeds":
                embeds = _faceid_image_embeds(
                    self.pipeline,
                    identity,
                    call_kwargs.get("guidance_scale", self.guidance),
                )
                if embeds is not None:
                    call_kwargs[self.identity_key] = embeds
                else:
                    logger.warning(
                        "IP-Adapter-FaceID identity embedding unavailable; "
                        "running without identity conditioning"
                    )
            else:
                identity_pil = _identity_image(identity)
                if identity_pil is not None:
                    call_kwargs[self.identity_key] = _as_pil(identity_pil)

        result = self.pipeline(image=pil, **call_kwargs)
        images = getattr(result, "images", result)
        if isinstance(images, (list, tuple)):
            if not images:
                raise ValueError("diffusion pipeline returned no images")
            images = images[0]
        if hasattr(images, "convert"):
            images = images.convert("RGB")
        return _as_u8_rgb(np.asarray(images))


@dataclass
class SDXLTurboRefiner(DiffusionRefiner):
    """Low-denoise SDXL-Turbo pass tuned for face crops.

    ``strength=0.18`` and ``steps=6`` are the useful range for a 512px face
    crop: enough to rebuild pores and micro-contrast, low enough that identity
    and expression are not repainted.  The pipeline is injected exactly like
    :class:`DiffusionRefiner`; :meth:`from_pretrained` is a convenience for the
    usual ``stabilityai/sdxl-turbo`` checkpoint.
    """

    prompt: str = (
        "high quality close-up portrait photo, natural skin texture, visible "
        "pores, realistic lighting, sharp eyes"
    )
    negative_prompt: str = (
        "blurry, plastic, smooth, cartoon, painting, deformed mouth, bad teeth"
    )
    # diffusers img2img real denoise addımlarını int(steps * strength) kimi
    # hesablayır.  4 addım * 0.18 = 0 addım demək idi: boru xətti boş timesteps
    # ilə işləyir, VAE decode isə "cannot reshape tensor of 0 elements into
    # shape [0, -1, 1, 512]" xətası verirdi.  6 * 0.18 = 1 təmiz addım.
    steps: int = 6
    strength: float = 0.18
    guidance: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0.0 < self.strength <= 0.35:
            raise ValueError(
                "SDXLTurboRefiner strength should stay in (0, 0.35] to protect identity"
            )
        if self.steps * self.strength < 1.0:
            raise ValueError(
                "SDXLTurboRefiner needs steps * strength >= 1, otherwise the "
                "img2img pipeline runs zero denoise steps and its VAE decode "
                "fails with an empty latents tensor"
            )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "stabilityai/sdxl-turbo",
        *,
        device: str = "cuda",
        torch_dtype: Any = None,
        revision: Optional[str] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        ip_adapter_repo: Optional[str] = None,
        ip_adapter_subfolder: Optional[str] = "sdxl_models",
        ip_adapter_weight: Optional[str] = None,
        ip_adapter_scale: Optional[float] = None,
        ip_adapter_image_encoder_folder: Optional[str] = "image_encoder",
        identity_mode: str = "image",
        **kwargs: Any,
    ) -> "SDXLTurboRefiner":
        """Load an SDXL-Turbo img2img pipeline lazily (torch/diffusers needed).

        Pass ``ip_adapter_repo``/``ip_adapter_weight`` to attach identity
        conditioning.  For IP-Adapter image prompts use
        ``identity_mode="image"`` (e.g. ``ip-adapter-plus-face_sdxl_vit-h``);
        for IP-Adapter-FaceID use ``identity_mode="embeds"`` with
        ``ip_adapter_repo="h94/IP-Adapter-FaceID"``,
        ``ip_adapter_weight="ip-adapter-faceid_sdxl.bin"`` and
        ``ip_adapter_image_encoder_folder=None`` (FaceID consumes ArcFace
        embeddings, not a CLIP image encoder).

        If the adapter cannot be loaded the pipeline still runs unconditionally
        (with a warning) instead of failing the whole swap.
        """
        from .torch_utils import disable_hub_kernels, resolve_torch_dtype

        disable_hub_kernels()

        import torch
        from diffusers import AutoPipelineForImage2Image

        dtype = resolve_torch_dtype(device, torch_dtype)
        load_kwargs: dict = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
        if dtype != torch.float32:
            # 16-bit ağırlıq faylları yaddaşın yarısını tutur; CPU-da belə
            # yükləyib bfloat16-ya keçirmək fp32 yükləməkdən qat-qat yüngüldür.
            load_kwargs["variant"] = "fp16"
        if revision is not None:
            load_kwargs["revision"] = revision
        if cache_dir is not None:
            load_kwargs["cache_dir"] = str(cache_dir)
        pipeline = AutoPipelineForImage2Image.from_pretrained(
            model_id, **load_kwargs
        )
        pipeline.to(device)

        identity_key: Optional[str] = None
        if ip_adapter_repo is not None and ip_adapter_weight is not None:
            if identity_mode not in ("image", "embeds"):
                raise ValueError("identity_mode must be 'image' or 'embeds'")
            try:
                pipeline.load_ip_adapter(
                    ip_adapter_repo,
                    subfolder=ip_adapter_subfolder,
                    weight_name=ip_adapter_weight,
                    image_encoder_folder=ip_adapter_image_encoder_folder,
                )
                if ip_adapter_scale is not None:
                    pipeline.set_ip_adapter_scale(float(ip_adapter_scale))
                identity_key = (
                    "ip_adapter_image_embeds"
                    if identity_mode == "embeds"
                    else "ip_adapter_image"
                )
                logger.info(
                    "IP-Adapter loaded: %s/%s (scale %s, mode %s)",
                    ip_adapter_repo,
                    ip_adapter_weight,
                    ip_adapter_scale,
                    identity_mode,
                )
            except Exception as exc:  # pragma: no cover - depends on downloads
                logger.warning(
                    "Could not load IP-Adapter %s/%s: %s; SDXL runs without "
                    "identity conditioning",
                    ip_adapter_repo,
                    ip_adapter_weight,
                    exc,
                )
                identity_key = None
                identity_mode = "image"

        return cls(
            pipeline,
            identity_key=identity_key,
            identity_mode=identity_mode,
            **kwargs,
        )


# --------------------------------------------------------------------------- #
# ONNX swapper resolution introspection
# --------------------------------------------------------------------------- #
def onnx_model_input_size(
    model_path: Union[str, Path],
) -> Optional[Tuple[int, int]]:
    """Return the static ``(height, width)`` input of an ONNX model.

    Uses :mod:`onnx` if installed and returns ``None`` for dynamic shapes or a
    missing file.  This is only advisory; the swap itself is still performed by
    insightface and does not need the answer.
    """
    path = Path(model_path).expanduser()
    if not path.is_file():
        return None
    try:
        import onnx
    except ImportError:
        return None

    try:
        model = onnx.load(str(path), load_external_data=False)
        for value in model.graph.input:
            tensor = value.type.tensor_type
            dims = [dim.dim_value for dim in tensor.shape.dim]
            if len(dims) == 4:
                height, width = int(dims[2]), int(dims[3])
                if height > 0 and width > 0:
                    return height, width
    except Exception:
        return None
    return None


def is_low_resolution_model(
    model_path: Union[str, Path], threshold: int = 256
) -> bool:
    """True when the swapper's native input is below ``threshold``."""
    size = onnx_model_input_size(model_path)
    return bool(size is not None and min(size) < int(threshold))


def describe_swapper_model(model_path: Union[str, Path]) -> dict:
    """Small diagnostic dict for logs / WebUI notices."""
    path = Path(model_path).expanduser()
    size = onnx_model_input_size(path)
    low = bool(size is not None and min(size) < 256)
    return {
        "path": str(path),
        "input_size": list(size) if size else None,
        "is_low_resolution": low,
        "needs_refiner": low,
        "exists": path.is_file(),
    }


def select_swapper_model(
    model_paths: Sequence[Union[str, Path]],
    *,
    min_resolution: int = 256,
) -> Optional[Path]:
    """Pick the highest-resolution known model, preferring ``>= min_resolution``.

    Models whose ONNX metadata cannot be read are ranked by filename (``512``
    beats ``256`` beats ``128``) and kept as a fallback.
    """
    paths = [Path(p).expanduser() for p in model_paths]
    if not paths:
        return None

    scored = []
    for path in paths:
        size = onnx_model_input_size(path)
        if size is not None:
            score = min(size)
        else:
            name = path.name.lower()
            score = 512 if "512" in name else 256 if "256" in name else 128
        scored.append((score, path))
    scored.sort(key=lambda item: item[0], reverse=True)

    for score, path in scored:
        if score >= min_resolution:
            return path
    return scored[0][1]
