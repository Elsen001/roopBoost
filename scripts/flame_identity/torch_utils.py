"""Balaca köməkçi: cihaza uyğun torch dtype seçimi.

GPU-da ``float16`` standartdır (yarı yaddaş, tensor nüvələri).  CPU-da isə
``float32`` həm daha sürətli (fp16 x86-da emulyasiya olunur), həm də daha
dəqiqdir.  ``ROOP_TORCH_DTYPE`` mühit dəyişəni ilə əl ilə də seçmək olar.
"""

from __future__ import annotations

import os
from typing import Any, Optional

__all__ = ["disable_hub_kernels", "resolve_torch_dtype"]


def resolve_torch_dtype(device: str, requested: Optional[Any] = None) -> Any:
    """``torch.dtype`` qaytarır: GPU -> float16, CPU -> float32."""
    import torch

    if requested is not None:
        return (
            getattr(torch, requested) if isinstance(requested, str) else requested
        )

    override = os.environ.get("ROOP_TORCH_DTYPE")
    if override:
        return getattr(torch, override)

    if str(device).startswith("cuda") and torch.cuda.is_available():
        return torch.float16
    return torch.float32


def disable_hub_kernels() -> None:
    """``transformers`` 5.x hub-kernel yolunu söndür.

    ``transformers`` 5.26 ``use_kernels``-u defolt olaraq aktiv sayır və
    ``kernels`` paketi olmayanda ``CLIPTextModel.from_pretrained`` partlayır:

        ValueError: Kernels are not available. Please install ...

    ``USE_HUB_KERNELS=0`` həmin yolu bağlayır; əlavə asılılıq lazım olmur.
    """
    import os

    os.environ.setdefault("USE_HUB_KERNELS", "0")
