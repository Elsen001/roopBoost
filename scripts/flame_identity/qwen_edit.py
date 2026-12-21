"""Qwen-Image-Edit-2511 head swap ("baş dəyişmə") backend.

Drives the official ``Qwen/Qwen-Image-Edit-2511`` model together with the BFS
head-swap V5 LoRA (``Alissonerdx/BFS-Best-Face-Swap``).  The model *repaints*
the target's head as the source head, keeping the target photo's lighting,
background and body, and copies the target's eye direction, head rotation and
micro-expressions while preserving the source hair, eye colour and nose
structure.

Settings follow the official BFS "Head Swap 2511 - V5 Simple Workflow":

* base model ``Qwen/Qwen-Image-Edit-2511`` (bf16 on >= 40 GB VRAM, the NF4
  quantized mirror ``seochan99/Qwen-Image-Edit-2511-bnb-nf4`` on 24 GB cards),
* BFS head LoRA ``bfs_head_v5_2511_merged_version_rank_16_fp16.safetensors``
  at strength 1.1,
* no Lightning LoRA by default (the V5 workflow keeps it bypassed),
* 20 steps, CFG (``true_cfg_scale``) 2.5, ``guidance_scale`` 1.0, the model's
  own scheduler, the V5 "Picture 1 = target, Picture 2 = source" image order
  and trigger prompt,
* ~1 megapixel output (``1024x1024`` for a square crop), resized back and
  feather-blended into the original target.

The heavy imports (``torch``, ``diffusers``) are lazy: importing this module in
a CPU-only / test environment is free, and :func:`is_available` reports
whether the real pipeline can run.  :class:`QwenHeadSwap` accepts any callable
pipeline with the diffusers signature, so tests inject a fake one.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
from dataclasses import dataclass
from math import sqrt
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .torch_utils import disable_hub_kernels

logger = logging.getLogger(__name__)

#: Official base model (bf16, ~40 GB VRAM).
QWEN_EDIT_BASE_MODEL = "Qwen/Qwen-Image-Edit-2511"
#: 4-bit NF4 pre-quantized mirror (~17 GB VRAM, needs ``bitsandbytes``).
QWEN_EDIT_NF4_MODEL = "seochan99/Qwen-Image-Edit-2511-bnb-nf4"

#: BFS Best Face Swap -- head swap V5 LoRA for Qwen-Image-Edit-2511.  V5 uses
#: Picture 1 = target body, Picture 2 = reference face.
HEAD_LORA_REPO = "Alissonerdx/BFS-Best-Face-Swap"
HEAD_LORA_FILE = "bfs_head_v5_2511_merged_version_rank_16_fp16.safetensors"
#: Optional 4/8-step distillation LoRA (off by default: the official V5
#: workflow keeps it bypassed and its quality is better without it).
LIGHTNING_LORA_REPO = "Alissonerdx/CustomLightning"
LIGHTNING_LORA_FILE = (
    "custom_lightning_qwen_image_edit_2511_4or8steps_rank_4_fp32.safetensors"
)

#: Prompt from the BFS "Head Swap 2511 - V5" workflow (docs/qwen-image-edit.md).
HEAD_SWAP_PROMPT = (
    "head_swap: start with Picture 1 as the base image, keeping its lighting, "
    "environment, and background. remove the head from Picture 1 completely "
    "and replace it with the head from Picture 2, strictly preserving the "
    "hair, eye color, nose structure of Picture 2. copy the direction of the "
    "eye, head rotation, micro expressions from Picture 1, high quality, "
    "sharp details, 4k"
)
#: The workflow's negative prompt (used with CFG > 1).
HEAD_SWAP_NEGATIVE_PROMPT = (
    "bad quality, noise, blurry, worst quality, low resolution, blur, "
    "distortion, unnatural blending, cartoon, illustration, painting"
)

#: Official BFS V5 workflow baseline: euler + simple + 20 steps, no Lightning
#: LoRA, LoRA strength 1.1, CFG 2.5, Model Sampling 1.0, CFG Norm 1.0.
HEAD_LORA_SCALE = 1.1
HEAD_DEFAULT_STEPS = 20
HEAD_DEFAULT_CFG = 2.5
HEAD_GUIDANCE_SCALE = 1.0

#: Lightning scheduler settings (only used when the optional Lightning LoRA is
#: enabled explicitly with ``ROOP_QWEN_LIGHTNING=1``).
_LIGHTNING_SCHEDULER_CONFIG: Dict[str, Any] = {
    "base_image_seq_len": 256,
    "base_shift": float(np.log(3.0)),
    "max_image_seq_len": 8192,
    "max_shift": float(np.log(3.0)),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "invert_sigmas": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}


# --------------------------------------------------------------------------- #
# LoRA conversion (ComfyUI / ai-toolkit -> diffusers PEFT format)
# --------------------------------------------------------------------------- #
def _first_float(value: Any) -> float:
    if hasattr(value, "item"):
        try:
            return float(value.item())
        except Exception:  # pragma: no cover - defensive
            pass
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    return float(array[0]) if array.size else 1.0


def comfy_lora_to_diffusers(state_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert a ComfyUI/ai-toolkit Qwen LoRA dict to diffusers PEFT keys.

    The BFS V5 2511 file already uses diffusers module names under the
    ``diffusion_model.`` prefix (``diffusion_model.img_in.lora_down.weight``,
    ``diffusion_model.transformer_blocks.0.attn.to_q...``); ai-toolkit also
    stores zero training-bias deltas (``.diff`` / ``.diff_b``) that PEFT LoRA
    does not consume.  Diffusers expects ``transformer.<module>.lora_A.weight``
    / ``.lora_B.weight``; ``alpha`` (when present) is folded into ``lora_A`` so
    the ``alpha / rank`` scaling matches diffusers' own converter.
    """
    converted: Dict[str, Any] = {}
    alphas: Dict[str, float] = {}

    for raw_key, value in state_dict.items():
        key = str(raw_key)
        for prefix in ("diffusion_model.", "transformer.", "lora_unet_"):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        if key.endswith((".diff", ".diff_b")):
            continue
        if key.endswith(".alpha"):
            alphas[key[: -len(".alpha")]] = _first_float(value)
            continue
        if key.endswith(".lora_down.weight"):
            base = key[: -len(".lora_down.weight")]
            converted[base + ".lora_A.weight"] = value
        elif key.endswith(".lora_up.weight"):
            base = key[: -len(".lora_up.weight")]
            converted[base + ".lora_B.weight"] = value
        elif key.endswith((".lora_A.weight", ".lora_B.weight")):
            converted[key] = value
        # Anything else (e.g. training-only buffers) is ignored on purpose.

    for base, alpha in alphas.items():
        a_key = base + ".lora_A.weight"
        b_key = base + ".lora_B.weight"
        if a_key in converted and b_key in converted:
            shape = getattr(converted[a_key], "shape", ())
            rank = int(shape[0]) if len(shape) else 0
            if rank > 0:
                scale = alpha / float(rank)
                if scale != 1.0:
                    converted[a_key] = converted[a_key] * scale

    return {f"transformer.{key}": value for key, value in converted.items()}


def _load_lora_state(
    repo_id: str, filename: str, cache_dir: Optional[str] = None
) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir)
    return load_file(path)


# --------------------------------------------------------------------------- #
# Head crops / feather paste
# --------------------------------------------------------------------------- #
def head_crop_box(
    points: Optional[Sequence[Sequence[float]]],
    shape: Sequence[int],
    *,
    factor: float = 3.0,
) -> Tuple[int, int, int, int]:
    """Square head crop ``(x0, y0, x1, y1)`` inside an ``(H, W)`` image.

    The box is centred around the face (slightly high so tall hair fits) and
    is ``factor`` times the larger face dimension across.  Without usable 68
    landmarks it returns the whole image.
    """
    height, width = int(shape[0]), int(shape[1])
    full = (0, 0, width, height)
    if points is None:
        return full
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.ndim != 2 or pts.shape[0] < 5 or not np.all(np.isfinite(pts)):
        return full
    # iBUG-68: jaw 0..16, brows 17..26.  A 5-point map still gives x/y.
    jaw = pts[:17] if pts.shape[0] >= 68 else pts
    brow = pts[17:27] if pts.shape[0] >= 68 else pts
    chin = pts[8] if pts.shape[0] >= 68 else pts[int(np.argmax(pts[:, 1]))]
    x_min, x_max = float(jaw[:, 0].min()), float(jaw[:, 0].max())
    face_w = max(x_max - x_min, 1.0)
    brow_y = float(brow[:, 1].min())
    face_h = max(float(chin[1]) - brow_y, 1.0)
    side = int(round(max(64.0, float(factor) * max(face_w, face_h))))
    side = min(side, height, width)
    if side < 8:
        return full
    cx = 0.5 * (x_min + x_max)
    cy = brow_y + 0.42 * face_h
    x0 = int(round(cx - 0.5 * side))
    y0 = int(round(cy - 0.5 * side))
    x0 = min(max(0, x0), width - side)
    y0 = min(max(0, y0), height - side)
    return x0, y0, x0 + side, y0 + side


def _output_dimensions(box: Tuple[int, int, int, int], target_area: int = 1024 * 1024) -> Tuple[int, int]:
    """``(width, height)`` for the edited crop: same aspect, ~1 MP, /32."""
    x0, y0, x1, y1 = (int(v) for v in box)
    crop_w = max(1, x1 - x0)
    crop_h = max(1, y1 - y0)
    ratio = crop_w / float(crop_h)
    width = sqrt(target_area * ratio)
    height = width / ratio
    width = max(32, int(round(width / 32.0)) * 32)
    height = max(32, int(round(height / 32.0)) * 32)
    return width, height


def _paste_head_crop(
    target_rgb: np.ndarray,
    edited_crop_rgb: np.ndarray,
    box: Tuple[int, int, int, int],
    *,
    feather: float = 0.10,
) -> np.ndarray:
    """Resize ``edited_crop_rgb`` to ``box`` and feather-blend it back."""
    x0, y0, x1, y1 = (int(v) for v in box)
    height, width = target_rgb.shape[:2]
    if x0 <= 0 and y0 <= 0 and x1 >= width and y1 >= height:
        # Whole frame was edited: return it at the original resolution.
        if edited_crop_rgb.shape[:2] == (height, width):
            return edited_crop_rgb.astype(np.uint8, copy=True)
        return cv2.resize(
            edited_crop_rgb, (width, height), interpolation=cv2.INTER_LANCZOS4
        )
    crop_w, crop_h = max(1, x1 - x0), max(1, y1 - y0)
    edited = cv2.resize(
        edited_crop_rgb, (crop_w, crop_h), interpolation=cv2.INTER_LANCZOS4
    )
    yy, xx = np.mgrid[0:crop_h, 0:crop_w].astype(np.float32)
    edge = np.minimum(
        np.minimum(xx, crop_w - 1 - xx), np.minimum(yy, crop_h - 1 - yy)
    )
    ramp = max(1.0, float(feather) * float(min(crop_w, crop_h)))
    alpha = np.clip(edge / ramp, 0.0, 1.0)
    alpha = (alpha * alpha * (3.0 - 2.0 * alpha))[..., None]
    out = target_rgb.astype(np.float32).copy()
    region = target_rgb[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = region * (1.0 - alpha) + edited.astype(np.float32) * alpha
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Refiner
# --------------------------------------------------------------------------- #
@dataclass
class QwenHeadSwap:
    """Run a ``QwenImageEditPlusPipeline``-compatible callable as a head swap.

    ``pipeline(image=[target_pil, source_pil], prompt=..., ...)`` must return
    an object with ``.images`` (or a list / image), exactly like diffusers.
    The image order is the BFS V5 order: Picture 1 = target, Picture 2 =
    source.
    """

    pipeline: Any
    prompt: str = HEAD_SWAP_PROMPT
    negative_prompt: str = HEAD_SWAP_NEGATIVE_PROMPT
    steps: int = HEAD_DEFAULT_STEPS
    true_cfg_scale: float = HEAD_DEFAULT_CFG
    guidance_scale: float = HEAD_GUIDANCE_SCALE
    seed: int = 42
    crop_factor: float = 3.0
    paste_feather: float = 0.10

    def __post_init__(self) -> None:
        if not callable(self.pipeline):
            raise TypeError("QwenHeadSwap expects a callable pipeline")
        if int(self.steps) < 1:
            raise ValueError("steps must be >= 1")
        if float(self.true_cfg_scale) < 1.0:
            raise ValueError("true_cfg_scale must be >= 1.0")
        if float(self.guidance_scale) < 0.0:
            raise ValueError("guidance_scale must be >= 0")

    def _generator(self, seed: Optional[int] = None) -> Any:
        try:
            import torch
        except Exception:  # pragma: no cover - fake pipeline tests without torch
            return None
        return torch.Generator(device="cpu").manual_seed(
            int(self.seed if seed is None else seed)
        )

    def swap(
        self,
        source_rgb: np.ndarray,
        target_rgb: np.ndarray,
        *,
        source_points: Optional[Sequence[Sequence[float]]] = None,
        target_points: Optional[Sequence[Sequence[float]]] = None,
        strength: float = 1.0,
        seed: Optional[int] = None,
        **overrides: Any,
    ) -> np.ndarray:
        """Return the target frame with the source head painted onto it."""
        from PIL import Image

        source = np.asarray(source_rgb)
        target = np.asarray(target_rgb)
        if (
            source.ndim != 3
            or target.ndim != 3
            or source.shape[2] != 3
            or target.shape[2] != 3
        ):
            raise ValueError("expected HxWx3 RGB images")
        alpha_strength = float(np.clip(strength, 0.0, 1.0))
        if alpha_strength <= 0.0:
            return target.astype(np.uint8, copy=True)

        target_box = head_crop_box(
            target_points, target.shape[:2], factor=self.crop_factor
        )
        source_box = head_crop_box(
            source_points, source.shape[:2], factor=self.crop_factor
        )
        tx0, ty0, tx1, ty1 = target_box
        sx0, sy0, sx1, sy1 = source_box
        target_crop = target[ty0:ty1, tx0:tx1]
        source_crop = source[sy0:sy1, sx0:sx1]
        target_pil = Image.fromarray(np.ascontiguousarray(target_crop)).convert("RGB")
        source_pil = Image.fromarray(np.ascontiguousarray(source_crop)).convert("RGB")

        width, height = _output_dimensions(target_box)
        call_kwargs: Dict[str, Any] = {
            "image": [target_pil, source_pil],
            "prompt": self.prompt,
            "num_inference_steps": int(self.steps),
            "true_cfg_scale": float(self.true_cfg_scale),
            "guidance_scale": float(self.guidance_scale),
            "width": int(width),
            "height": int(height),
            "num_images_per_prompt": 1,
        }
        if float(self.true_cfg_scale) > 1.0:
            call_kwargs["negative_prompt"] = self.negative_prompt
        generator = self._generator(seed)
        if generator is not None:
            call_kwargs["generator"] = generator
        call_kwargs.update(overrides)

        result = self.pipeline(**call_kwargs)
        images = getattr(result, "images", result)
        if isinstance(images, (list, tuple)):
            if not images:
                raise ValueError("Qwen-Image-Edit pipeline returned no images")
            images = images[0]
        if hasattr(images, "convert"):
            images = images.convert("RGB")
        edited = np.ascontiguousarray(np.asarray(images))
        if edited.ndim != 3 or edited.shape[2] != 3:
            raise ValueError(f"unexpected edited image shape {edited.shape}")
        if edited.dtype != np.uint8:
            edited = np.clip(edited, 0.0, 255.0).astype(np.uint8)

        composited = _paste_head_crop(
            target.astype(np.uint8), edited, target_box, feather=self.paste_feather
        )
        if alpha_strength < 1.0:
            blended = (
                composited.astype(np.float32) * alpha_strength
                + target.astype(np.float32) * (1.0 - alpha_strength)
            )
            composited = np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)
        return composited

    __call__ = swap


# --------------------------------------------------------------------------- #
# Loading / availability
# --------------------------------------------------------------------------- #
_PIPELINE_LOCK = threading.RLock()
_HEAD_SWAP: Optional[QwenHeadSwap] = None
_AVAILABLE: Optional[bool] = None


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %s", name, raw, default)
        return default


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # pragma: no cover - broken installs
        return False


def _cuda_vram_gb() -> Optional[float]:
    """Total VRAM of the current CUDA device in GB, or ``None``."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return float(torch.cuda.get_device_properties(0).total_memory) / (1024.0**3)
    except Exception:
        return None


def _default_model_id(device: str, vram_gb: Optional[float] = None) -> str:
    override = os.environ.get("ROOP_QWEN_EDIT_MODEL")
    if override:
        return override
    if str(device).startswith("cuda"):
        # Official bf16 weights (~40 GB) when the card can hold them, otherwise
        # the NF4 quantized mirror (~17 GB) when bitsandbytes is installed.
        if vram_gb is not None and vram_gb >= 38.0:
            return QWEN_EDIT_BASE_MODEL
        if _has_module("bitsandbytes"):
            return QWEN_EDIT_NF4_MODEL
        if vram_gb is None:
            return QWEN_EDIT_NF4_MODEL
    return QWEN_EDIT_BASE_MODEL


def is_available() -> bool:
    """True when torch + diffusers + CUDA can run Qwen-Image-Edit-2511."""
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    available = False
    if _env_flag("ROOP_QWEN_HEAD", True):
        if (
            _has_module("torch")
            and _has_module("diffusers")
            and _has_module("transformers")
            and _has_module("peft")
        ):
            try:
                import torch

                if torch.cuda.is_available():
                    vram = _cuda_vram_gb()
                    can_load = (
                        _has_module("bitsandbytes")
                        or bool(os.environ.get("ROOP_QWEN_EDIT_MODEL"))
                        or (vram is not None and vram >= 38.0)
                    )
                    if can_load:
                        from diffusers import QwenImageEditPlusPipeline  # noqa: F401

                        available = True
            except Exception as exc:  # pragma: no cover - environment dependent
                logger.info("Qwen head swap unavailable: %s", exc)
    _AVAILABLE = available
    return available


def build_qwen_head_swap(
    model_id: Optional[str] = None,
    *,
    device: Optional[str] = None,
    use_lightning: Optional[bool] = None,
    steps: Optional[int] = None,
    true_cfg_scale: Optional[float] = None,
    cache_dir: Optional[str] = None,
) -> QwenHeadSwap:
    """Load Qwen-Image-Edit-2511 + BFS head LoRA (+ optional Lightning LoRA)."""
    disable_hub_kernels()
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vram = _cuda_vram_gb() if str(device).startswith("cuda") else None
    model_id = model_id or _default_model_id(device, vram)
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32

    # Lightning is optional and off by default: the official BFS V5 workflow
    # uses the model's own scheduler, 20 steps and CFG 2.5 without it.
    if use_lightning is None:
        lightning = _env_flag("ROOP_QWEN_LIGHTNING", False)
    else:
        lightning = bool(use_lightning)

    head_state = _load_lora_state(HEAD_LORA_REPO, HEAD_LORA_FILE, cache_dir)
    head_lora = comfy_lora_to_diffusers(head_state)
    if not head_lora:
        raise RuntimeError("BFS head swap LoRA contained no usable weights")
    del head_state

    speed_lora: Optional[Dict[str, Any]] = None
    if lightning:
        try:
            speed_state = _load_lora_state(
                LIGHTNING_LORA_REPO, LIGHTNING_LORA_FILE, cache_dir
            )
            speed_lora = comfy_lora_to_diffusers(speed_state)
            if not speed_lora:
                raise RuntimeError("lightning LoRA contained no usable weights")
            del speed_state
        except Exception as exc:
            logger.warning(
                "Qwen lightning LoRA could not be loaded; using the full-step "
                "schedule: %s",
                exc,
            )
            speed_lora = None
            lightning = False

    load_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "cache_dir": cache_dir,
    }
    if lightning:
        load_kwargs["scheduler"] = FlowMatchEulerDiscreteScheduler.from_config(
            dict(_LIGHTNING_SCHEDULER_CONFIG)
        )

    logger.info("Loading Qwen head swap model %s on %s", model_id, device)
    pipeline = QwenImageEditPlusPipeline.from_pretrained(model_id, **load_kwargs)

    if str(device).startswith("cuda"):
        if vram is not None and vram < 22.0:
            # A quantized 2511 needs ~17 GB of weights; offload the pipeline
            # components on 16 GB cards instead of dying with a CUDA OOM.
            logger.info(
                "Qwen head swap: %.1f GB VRAM detected, enabling CPU offload",
                vram,
            )
            try:
                pipeline.enable_model_cpu_offload()
            except Exception as exc:  # pragma: no cover - env dependent
                logger.warning("CPU offload could not be enabled: %s", exc)
                pipeline.to(device)
        else:
            pipeline.to(device)
    else:
        pipeline.to(device)

    pipeline.load_lora_weights(head_lora, adapter_name="bfs_head")
    adapters = ["bfs_head"]
    weights = [
        _env_float("ROOP_QWEN_LORA_SCALE", float(HEAD_LORA_SCALE))
    ]
    if lightning and speed_lora is not None:
        pipeline.load_lora_weights(speed_lora, adapter_name="lightning")
        adapters.append("lightning")
        weights.append(1.0)
    pipeline.set_adapters(adapters, adapter_weights=weights)

    if steps is None:
        steps = int(
            os.environ.get(
                "ROOP_QWEN_STEPS", "8" if lightning else str(HEAD_DEFAULT_STEPS)
            )
        )
    if true_cfg_scale is None:
        true_cfg_scale = _env_float(
            "ROOP_QWEN_CFG", 1.0 if lightning else float(HEAD_DEFAULT_CFG)
        )
    return QwenHeadSwap(
        pipeline=pipeline,
        steps=int(steps),
        true_cfg_scale=float(true_cfg_scale),
        guidance_scale=_env_float(
            "ROOP_QWEN_GUIDANCE", float(HEAD_GUIDANCE_SCALE)
        ),
        seed=int(os.environ.get("ROOP_QWEN_SEED", "42")),
        crop_factor=_env_float("ROOP_QWEN_CROP", 3.0),
    )


def get_head_swap() -> QwenHeadSwap:
    """Return the process-wide cached Qwen head swap refiner (lazy load)."""
    global _HEAD_SWAP
    with _PIPELINE_LOCK:
        if _HEAD_SWAP is None:
            _HEAD_SWAP = build_qwen_head_swap()
        return _HEAD_SWAP


def reset_head_swap_cache() -> None:
    """Forget the loaded model / availability probe (tests, env changes)."""
    global _HEAD_SWAP, _AVAILABLE
    with _PIPELINE_LOCK:
        _HEAD_SWAP = None
        _AVAILABLE = None


def prefetch_head_swap_models(
    model_id: Optional[str] = None, cache_dir: Optional[str] = None
) -> list:
    """Download the Qwen model + LoRA files into the HF cache (no torch)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    if not _env_flag("ROOP_QWEN_HEAD", True):
        return []
    resolved = model_id or _default_model_id("cuda")
    snapshot_download(repo_id=resolved, cache_dir=cache_dir)
    paths = [
        hf_hub_download(
            repo_id=HEAD_LORA_REPO,
            filename=HEAD_LORA_FILE,
            cache_dir=cache_dir,
        )
    ]
    if _env_flag("ROOP_QWEN_LIGHTNING", False):
        try:
            paths.append(
                hf_hub_download(
                    repo_id=LIGHTNING_LORA_REPO,
                    filename=LIGHTNING_LORA_FILE,
                    cache_dir=cache_dir,
                )
            )
        except Exception as exc:  # pragma: no cover - network dependent
            logger.warning("Could not prefetch lightning LoRA: %s", exc)
    return paths


__all__ = [
    "QWEN_EDIT_BASE_MODEL",
    "QWEN_EDIT_NF4_MODEL",
    "HEAD_LORA_REPO",
    "HEAD_LORA_FILE",
    "LIGHTNING_LORA_REPO",
    "LIGHTNING_LORA_FILE",
    "HEAD_SWAP_PROMPT",
    "HEAD_SWAP_NEGATIVE_PROMPT",
    "HEAD_LORA_SCALE",
    "HEAD_DEFAULT_STEPS",
    "HEAD_DEFAULT_CFG",
    "HEAD_GUIDANCE_SCALE",
    "QwenHeadSwap",
    "build_qwen_head_swap",
    "comfy_lora_to_diffusers",
    "get_head_swap",
    "head_crop_box",
    "is_available",
    "prefetch_head_swap_models",
    "reset_head_swap_cache",
]
