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
        torch_dtype: str = "float16",
        variant: Optional[str] = "fp16",
        local_files_only: bool = False,
    ) -> "ICLightPipeline":
        import torch
        from diffusers import (
            AutoencoderKL,
            DPMSolverMultistepScheduler,
            StableDiffusionImg2ImgPipeline,
            StableDiffusionPipeline,
            UNet2DConditionModel,
        )
        from diffusers.models.attention_processor import AttnProcessor2_0
        from safetensors.torch import load_file
        from transformers import CLIPTextModel, CLIPTokenizer

        if iclight_weights is None:
            raise ValueError("pass the path to an iclight_sd15_*.safetensors file")
        weights_path = Path(iclight_weights).expanduser()
        if not weights_path.is_file():
            raise FileNotFoundError(f"IC-Light weights not found: {weights_path}")

        dtype = getattr(torch, torch_dtype)
        load_kwargs = {
            "revision": base_revision,
            "cache_dir": str(cache_dir) if cache_dir else None,
            "local_files_only": local_files_only,
        }

        tokenizer = CLIPTokenizer.from_pretrained(
            base_model, subfolder="tokenizer", **load_kwargs
        )
        text_encoder = CLIPTextModel.from_pretrained(
            base_model,
            subfolder="text_encoder",
            torch_dtype=dtype,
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

        offset = load_file(str(weights_path))
        origin = unet.state_dict()
        missing = [key for key in origin if key not in offset]
        if missing:
            raise ValueError(
                "IC-Light weights do not match the SD1.5 UNet; missing keys: "
                + ", ".join(missing[:5])
            )
        merged = {key: origin[key] + offset[key] for key in origin}
        unet.load_state_dict(merged, strict=True)
        unet.to(device=device, dtype=dtype)
        unet.eval()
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
        strength: float = 0.35,
        guidance_scale: float = 0.0,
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

        concat_conds = torch.cat(
            [self._encode([foreground]), self._encode([reference])], dim=1
        )
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(int(seed))

        strength = float(strength)
        effective_steps = max(
            1, int(round(int(num_inference_steps) / max(strength, 0.05)))
        )
        result = self._i2i(
            prompt=prompt or self.prompt,
            negative_prompt=(
                self.negative_prompt if negative_prompt is None else negative_prompt
            ),
            image=reference,
            strength=strength,
            num_inference_steps=effective_steps,
            guidance_scale=float(guidance_scale),
            cross_attention_kwargs={"concat_conds": concat_conds},
            generator=generator,
            output_type="pil",
            width=self.size,
            height=self.size,
        )
        output = result.images[0]
        if output_type == "np":
            return np.asarray(output.convert("RGB"))
        return output


__all__ = [
    "DEFAULT_NEGATIVE_PROMPT",
    "DEFAULT_PROMPT",
    "ICLightPipeline",
]
