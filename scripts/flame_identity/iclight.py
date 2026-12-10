"""IC-Light relighting pipeline for the ``Refiner`` stack.

The official IC-Light checkpoints are *offset* weights for a Stable Diffusion
1.5 UNet whose ``conv_in`` has been widened from 4 to 8 channels.  The first
four channels receive the foreground latent, the next four receive a reference
latent that carries the target illumination.  This module assembles that model
from the public SD1.5 base and the ``iclight_sd15_*.safetensors`` offsets.

Only ``torch`` / ``diffusers`` / ``transformers`` are imported lazily, so the
rest of the package remains usable with numpy + OpenCV alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np

DEFAULT_PROMPT = "a portrait lit by the same light as the scene, natural shadows"
DEFAULT_NEGATIVE_PROMPT = "flat lighting, overexposed, plastic"


def _as_pil(image: Any):
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 image, got {array.shape}")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(np.ascontiguousarray(array), mode="RGB")


def _resize_center_crop(image, width: int, height: int):
    from PIL import Image

    source = image.convert("RGB")
    scale = max(width / source.width, height / source.height)
    resized = source.resize(
        (max(1, int(round(source.width * scale))), max(1, int(round(source.height * scale)))),
        Image.Resampling.LANCZOS,
    )
    left = max(0, (resized.width - width) // 2)
    top = max(0, (resized.height - height) // 2)
    return resized.crop((left, top, left + width, top + height))


def _to_tensor(images: Sequence[Any], device: Any, dtype: Any):
    import torch

    arrays = [
        np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        for image in images
    ]
    tensor = torch.from_numpy(np.stack(arrays, axis=0))
    return tensor.permute(0, 3, 1, 2).to(device=device, dtype=dtype)


def match_reference_lighting(
    output: Any,
    reference: Any,
    *,
    strength: float = 0.35,
    max_gain: float = 0.25,
) -> Any:
    """Pull the generated crop back to the *target* frame's exposure / colour.

    IC-Light's ``*_fc`` checkpoints condition only on the foreground latent and
    text; the reference image is not a UNet input.  That is fine for generating
    a relit face, but it means the result follows the model's own idea of the
    scene light rather than the target frame.  A low-frequency LAB transfer over
    the central face region makes the supplied reference actually influence the
    result (and stops a hot relight from drifting away from the frame).

    ``strength=0`` is a no-op.  Returns the same kind of object as ``output``
    (PIL image or numpy array).
    """
    if strength <= 0.0:
        return output
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")

    from PIL import Image

    out_pil = _as_pil(output)
    ref_pil = _as_pil(reference)
    if ref_pil.size != out_pil.size:
        ref_pil = ref_pil.resize(out_pil.size, Image.Resampling.LANCZOS)
    out = np.asarray(out_pil, dtype=np.uint8)
    ref = np.asarray(ref_pil, dtype=np.uint8)
    height, width = out.shape[:2]
    if min(height, width) < 8:
        return output

    # The face sits in the middle of the FaceCropRefiner crop; the border is
    # padding / background, so statistics there would only measure the scene.
    y0, y1 = int(height * 0.2), max(int(height * 0.8), int(height * 0.2) + 1)
    x0, x1 = int(width * 0.2), max(int(width * 0.8), int(width * 0.2) + 1)
    out_lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).astype(np.float32)

    out_region = out_lab[y0:y1, x0:x1].reshape(-1, 3)
    ref_region = ref_lab[y0:y1, x0:x1].reshape(-1, 3)
    out_mean = out_region.mean(axis=0)
    ref_mean = ref_region.mean(axis=0)
    out_std = np.maximum(out_region.std(axis=0), 1e-6)
    ref_std = np.maximum(ref_region.std(axis=0), 1e-6)
    gain = np.clip(
        ref_std / out_std, 1.0 - float(max_gain), 1.0 + float(max_gain)
    ).astype(np.float32)
    matched = (out_lab - out_mean) * gain + ref_mean
    mixed = out_lab * (1.0 - float(strength)) + matched * float(strength)
    corrected = cv2.cvtColor(
        np.clip(mixed, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2RGB
    )
    result = Image.fromarray(corrected)
    if isinstance(output, np.ndarray):
        return np.asarray(result)
    return result



# --------------------------------------------------------------------------- #
# Yaddaşa qənaət edən safetensors oxuyucusu
# --------------------------------------------------------------------------- #
_SAFETENSORS_NUMPY = {
    "F16": np.float16,
    "F32": np.float32,
    "F64": np.float64,
    "BF16": np.uint16,  # bit-üzündən bfloat16 kimi şərh olunur
    "I64": np.int64,
    "I32": np.int32,
    "U8": np.uint8,
}


def safetensors_index(path: str | Path):
    """``(header, data_offset)`` qaytar — tensor məlumatı oxunmur."""
    import json
    import struct

    with open(path, "rb") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_length))
    header.pop("__metadata__", None)
    return header, 8 + header_length


def read_safetensors_tensor(path: str | Path, offset: int, header, key: str) -> np.ndarray:
    """Tək tensoru fayldan oxu (mmap yoxdur — yaddaş bir tensor qədərdir)."""
    info = header[key]
    dtype = _SAFETENSORS_NUMPY[info["dtype"]]
    start, end = info["data_offsets"]
    count = (end - start) // np.dtype(dtype).itemsize
    array = np.fromfile(str(path), dtype=dtype, count=count, offset=offset + start)
    return array.reshape(info["shape"])


@dataclass
class ICLightPipeline:
    """Minimal diffusers pipeline implementing the IC-Light concat condition."""

    unet: Any
    vae: Any
    text_encoder: Any
    tokenizer: Any
    scheduler: Any
    device: Any
    dtype: Any
    prompt: str = DEFAULT_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    size: int = 512
    _t2i: Any = None
    _i2i: Any = None

    @classmethod
    def from_pretrained(
        cls,
        *,
        base_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
        base_revision: Optional[str] = None,
        iclight_weights: Optional[str | Path] = None,
        cache_dir: Optional[str | Path] = None,
        device: str = "cuda",
        torch_dtype: Optional[str] = None,
        variant: Optional[str] = "fp16",
        local_files_only: bool = False,
    ) -> "ICLightPipeline":
        from .torch_utils import disable_hub_kernels, resolve_torch_dtype

        disable_hub_kernels()

        import torch
        from diffusers import (
            AutoencoderKL,
            DPMSolverMultistepScheduler,
            StableDiffusionImg2ImgPipeline,
            StableDiffusionPipeline,
            UNet2DConditionModel,
        )
        from diffusers.models.attention_processor import AttnProcessor2_0
        from transformers import CLIPTextModel, CLIPTokenizer

        if iclight_weights is None:
            raise ValueError("pass the path to an iclight_sd15_*.safetensors file")
        weights_path = Path(iclight_weights).expanduser()
        if not weights_path.is_file():
            raise FileNotFoundError(f"IC-Light weights not found: {weights_path}")

        dtype = resolve_torch_dtype(device, torch_dtype)
        if dtype == torch.float32:
            # fp16 faylları yoxdur deyilsə, fp32 ağırlıqlar yüklənir.
            variant = None
        load_kwargs = {
            "revision": base_revision,
            "cache_dir": str(cache_dir) if cache_dir else None,
            "local_files_only": local_files_only,
            "low_cpu_mem_usage": True,
        }

        tokenizer = CLIPTokenizer.from_pretrained(
            base_model, subfolder="tokenizer", **load_kwargs
        )
        text_encoder = CLIPTextModel.from_pretrained(
            base_model,
            subfolder="text_encoder",
            torch_dtype=dtype,
            # 16-bit yükləmə: fp32 fayl 492 MB-dır və kiçik CPU-larda yaddaşı
            # partladır, fp16 fayl isə 246 MB-dır.
            **({"variant": variant} if variant else {}),
            **load_kwargs,
        )
        vae = AutoencoderKL.from_pretrained(
            base_model,
            subfolder="vae",
            torch_dtype=dtype,
            variant=variant,
            **load_kwargs,
        )
        unet = UNet2DConditionModel.from_pretrained(
            base_model,
            subfolder="unet",
            torch_dtype=dtype,
            variant=variant,
            **load_kwargs,
        )
        scheduler = DPMSolverMultistepScheduler.from_pretrained(
            base_model, subfolder="scheduler", **load_kwargs
        )

        with torch.no_grad():
            conv = unet.conv_in
            widened = torch.nn.Conv2d(
                conv.weight.shape[1] * 2,
                conv.weight.shape[0],
                kernel_size=conv.weight.shape[2:],
                stride=conv.stride,
                padding=conv.padding,
                bias=True,
            )
            widened.weight.data = torch.cat(
                [conv.weight.data, torch.zeros_like(conv.weight.data)], dim=1
            )
            widened.bias.data = conv.bias.data.clone()
            unet.conv_in = widened

        # Ağırlıqları yerində toplayırıq: əvvəlki versiya bütün UNet-in iki
        # əlavə nüsxəsini yaradırdı, mmap variantı isə 4 GB maşınlarda OOM
        # verirdi.  Hər tensor ayrıca oxunur, yəni pik yaddaş ~1 tensor.
        header, data_offset = safetensors_index(weights_path)
        origin = unet.state_dict()
        missing = [key for key in origin if key not in header]
        if missing:
            raise ValueError(
                "IC-Light weights do not match the SD1.5 UNet; missing keys: "
                + ", ".join(missing[:5])
            )
        with torch.no_grad():
            for key, target in origin.items():
                block = read_safetensors_tensor(
                    weights_path, data_offset, header, key
                )
                if block.dtype == np.uint16:  # bfloat16 bit-üzü
                    value = torch.from_numpy(block).view(torch.bfloat16)
                else:
                    value = torch.from_numpy(block)
                target.add_(value.to(dtype=target.dtype))
                del value, block
        unet.to(device=device, dtype=dtype)
        unet.eval()
        # VAE və text encoder də eyni cihaza köçürülməlidir.  Əvvəlki versiya
        # yalnız UNet-i köçürürdü; GPU-da input cuda-da, VAE ağırlıqları isə
        # CPU-da qalırdı və "Input type (torch.cuda.HalfTensor) and weight type
        # (torch.HalfTensor) should be the same" xətası çıxırdı.
        vae.to(device=device, dtype=dtype)
        text_encoder.to(device=device, dtype=dtype)
        unet.set_attn_processor(AttnProcessor2_0())
        vae.set_attn_processor(AttnProcessor2_0())

        original_forward = unet.forward

        def forward_with_condition(sample, timestep, encoder_hidden_states, **kwargs):
            cross = kwargs.get("cross_attention_kwargs") or {}
            concat_conds = cross.get("concat_conds")
            if concat_conds is not None:
                concat_conds = concat_conds.to(
                    device=sample.device, dtype=sample.dtype
                )
                if concat_conds.shape[0] != sample.shape[0]:
                    repeat = sample.shape[0] // concat_conds.shape[0]
                    if repeat > 1:
                        concat_conds = concat_conds.repeat(repeat, 1, 1, 1)
                sample = torch.cat([sample, concat_conds], dim=1)
            kwargs["cross_attention_kwargs"] = {}
            return original_forward(
                sample, timestep, encoder_hidden_states, **kwargs
            )

        unet.forward = forward_with_condition

        t2i = StableDiffusionPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        i2i = StableDiffusionImg2ImgPipeline(**t2i.components)
        t2i.set_progress_bar_config(disable=True)
        i2i.set_progress_bar_config(disable=True)

        return cls(
            unet=unet,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
            device=device,
            dtype=dtype,
            _t2i=t2i,
            _i2i=i2i,
        )

    def _encode(self, images: Sequence[Any]):
        import torch

        tensor = _to_tensor(images, self.device, self.dtype)
        with torch.no_grad():
            latent = self.vae.encode(tensor).latent_dist.mode()
        return latent * self.vae.config.scaling_factor

    def __call__(
        self,
        image: Any,
        *,
        reference_image: Optional[Any] = None,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        num_inference_steps: int = 4,
        strength: float = 0.2,
        guidance_scale: float = 0.0,
        reference_strength: float = 0.35,
        seed: Optional[int] = None,
        output_type: str = "pil",
        **_: Any,
    ):
        import torch

        if self._i2i is None:
            raise RuntimeError("IC-Light pipeline is not initialised")

        foreground = _resize_center_crop(_as_pil(image), self.size, self.size)
        reference = _resize_center_crop(
            _as_pil(reference_image) if reference_image is not None else foreground,
            self.size,
            self.size,
        )

        # iclight_sd15_fc yalnız **foreground** latentini şərt kimi gözləyir:
        # UNet-in conv_in-i 8 kanaldır (4 səs-küylü + 4 şərt).  Əvvəlki versiya
        # foreground + reference-u birləşdirib 12 kanal verirdi və UNet partlayırdı.
        concat_conds = self._encode([foreground])
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(int(seed))

        strength = float(np.clip(float(strength), 0.01, 1.0))
        # ``num_inference_steps`` is the checkpoint's schedule length (4 for the
        # IC-Light SD1.5 weights).  diffusers then runs
        # ``int(steps * strength)`` denoise steps.  The old code divided steps
        # by strength -- 4 / 0.35 -> 11 -- which forced ~3 full denoise steps
        # and repainted the face instead of relighting it.  Only raise the
        # schedule when it would otherwise run zero steps.
        total_steps = max(1, int(num_inference_steps))
        if total_steps * strength < 1.0:
            total_steps = max(total_steps, int(np.ceil(1.0 / strength)))

        result = self._i2i(
            prompt=prompt or self.prompt,
            negative_prompt=(
                self.negative_prompt if negative_prompt is None else negative_prompt
            ),
            image=foreground,
            strength=strength,
            num_inference_steps=total_steps,
            guidance_scale=float(guidance_scale),
            cross_attention_kwargs={"concat_conds": concat_conds},
            generator=generator,
            output_type="pil",
            width=self.size,
            height=self.size,
        )
        output = result.images[0]
        if reference_image is not None:
            output = match_reference_lighting(
                output, reference, strength=float(reference_strength)
            )
        if output_type == "np":
            return np.asarray(output.convert("RGB"))
        return output


__all__ = [
    "DEFAULT_NEGATIVE_PROMPT",
    "DEFAULT_PROMPT",
    "ICLightPipeline",
    "match_reference_lighting",
]
