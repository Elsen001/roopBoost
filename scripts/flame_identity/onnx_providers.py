"""ONNX Runtime provayder seçimi — bir yerdə, GPU əvvəlcə, heç vaxt səssiz yox.

Bu modul bütün ONNX modelləri (insightface detektoru, HyperSwap, BiSeNet parser,
AdaFace, FAN landmark) üçün **vahid** provayder mənbəyidir.

``onnx_runtime()`` ``(providers, ctx_id)`` qaytarır:

* CUDA — quraşdırılmış ``onnxruntime`` build-i onu təklif edirsə **və** kiçik bir
  probe sessiyası həqiqətən CUDA-da işləyirsə;
* əks halda CPU — lakin *səssiz* yox: səbəb (CPU-only ``onnxruntime`` paketi,
  çatışmayan ``libcudnn``/``libcuda``, uyğunsuz cuDNN versiyası və s.) WARNING
  kimi loga yazılır.

Əvvəllər ``except Exception: return False`` idi: CUDA provayderi yüklənməyəndə
proses heç bir izahat vermədən prosessorda qalırdı və istifadəçi bunu yalnız
"niyə bu qədər yavaşdır?" sualı ilə görürdü.  İndi həmin xəta loga düşür.

Əl ilə idarəetmə (mühit dəyişənləri)::

    ROOP_FORCE_CPU=1                     # həmişə CPU (GPU olsa belə)
    ROOP_ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider
    ROOP_ONNX_DEVICE_ID=1                # çoxlu GPU olduqda
"""

from __future__ import annotations

import logging
import os
import threading
from typing import List, Optional, Tuple

__all__ = [
    "cpu_only_reason",
    "cuda_available",
    "describe_onnx_runtime",
    "onnx_runtime",
    "reset_onnx_runtime",
    "resolve_providers",
]

logger = logging.getLogger("roop.onnx")

CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"

_LOCK = threading.RLock()
_RESOLVED: Optional[Tuple[List[str], int]] = None
_REASON = ""

_CPU_ONLY_WHEEL_HINT = (
    "get_available_providers() CUDAExecutionProvider təklif etmir — CPU-only "
    "'onnxruntime' paketi quraşdırılıb (GPU üçün 'onnxruntime-gpu' lazımdır)"
)

_CUDNN_HINT = (
    "CUDA provayderi sessiya yarada bilmədi. Ən çox rast gəlinən səbəb: "
    "onnxruntime-gpu ilə torch-un cuDNN/CUDA versiyaları uyğun deyil "
    "(məs. torch 2.4 cuDNN 9 gətirir, onnxruntime-gpu 1.18 isə cuDNN 8 tələb edir)"
)


def _env_flag(name: str) -> bool:
    value = os.environ.get(name, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _requested_providers() -> Optional[List[str]]:
    """``ROOP_ONNX_PROVIDERS`` verilibsə onu parse et (vergüllə ayrılmış)."""
    raw = os.environ.get("ROOP_ONNX_PROVIDERS", "").strip()
    if not raw:
        return None
    items = [item.strip() for item in raw.replace(";", ",").split(",")]
    providers = [item for item in items if item]
    return providers or None


def _device_id() -> int:
    try:
        return max(0, int(os.environ.get("ROOP_ONNX_DEVICE_ID", "0")))
    except (TypeError, ValueError):
        return 0


def _probe_model_bytes() -> Optional[bytes]:
    """CUDA provayderini yoxlamaq üçün minimal ``Identity`` ONNX qrafiki.

    ``onnx`` paketi yoxdursa ``None`` qaytarır: bu halda provayder siyahısına
    etibar edilir (sessiya yaradılarkən onnxruntime özü CPU-ya düşəcək).
    """
    try:
        from onnx import TensorProto, helper
    except Exception:  # pragma: no cover - onnx optionaldır
        return None
    try:
        graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "roop_cuda_probe",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 13)]
        )
        model.ir_version = 8
        return model.SerializeToString()
    except Exception:  # pragma: no cover - çox köhnə onnx
        return None


def _preload_cuda_libraries() -> None:
    """Torch-un CUDA/cuDNN kitabxanalarını prosesə yüklə.

    ``onnxruntime-gpu`` wheel-i ``libcublas``/``libcudnn``-ü özü ilə gətirmir; bu
    kitabxanalar ``torch`` wheel-inin içindədir.  Torch həmin prosesdə artıq
    yüklənibsə, ORT onları tapa bilir.  Əks halda ORT "libcudnn.so.9: cannot
    open shared object file" verir və biz yenə səssiz CPU-ya düşərdik.
    """
    try:
        import torch
    except Exception:  # torch quraşdırılmayıb — ORT özü cəhd edəcək
        return
    try:
        torch.cuda.is_available()
    except Exception:  # pragma: no cover - sınıq CUDA qurğusu
        return


def _cuda_probe() -> Tuple[bool, str]:
    """CUDA-nı həqiqətən işə salıb yoxla; ``(işləyir, səbəb)`` qaytarır."""
    _preload_cuda_libraries()
    try:
        import numpy as np
        import onnxruntime
    except Exception as exc:  # pragma: no cover - mühitdən asılıdır
        return False, f"onnxruntime import edilə bilmədi: {exc}"

    try:
        available = list(onnxruntime.get_available_providers())
    except Exception as exc:  # pragma: no cover - qəribə build
        return False, f"get_available_providers() uğursuz oldu: {exc}"

    if CUDA_PROVIDER not in available:
        return False, f"{_CPU_ONLY_WHEEL_HINT}: {available}"

    probe = _probe_model_bytes()
    if probe is None:  # onnx yoxdur — build-ə etibar et
        return True, "onnx paketi yoxdur; provayder siyahısına etibar edildi"

    try:
        session = onnxruntime.InferenceSession(probe, providers=[CUDA_PROVIDER])
        session.run(None, {"x": np.ones((1,), dtype=np.float32)})
        try:
            applied = list(session.get_providers())
        except Exception:  # pragma: no cover - qəribə sessiya
            applied = [CUDA_PROVIDER]
        if CUDA_PROVIDER not in applied:
            return False, f"probe sessiyası CUDA tətbiq etmədi: {applied}"
        return True, ""
    except Exception as exc:
        return False, f"{_CUDNN_HINT} [{type(exc).__name__}: {exc}]"


def _resolve() -> Tuple[List[str], int]:
    global _RESOLVED, _REASON
    if _RESOLVED is not None:
        return _RESOLVED

    requested = _requested_providers()
    if requested is not None:
        providers = list(requested)
        ctx_id = -1
        if CUDA_PROVIDER in providers:
            ok, reason = _cuda_probe()
            if ok:
                ctx_id = _device_id()
            else:
                logger.warning(
                    "ROOP_ONNX_PROVIDERS CUDA istəyir, amma işləmir — CPU-ya "
                    "keçilir. Səbəb: %s",
                    reason,
                )
                providers = [
                    item for item in providers if item != CUDA_PROVIDER
                ] or [CPU_PROVIDER]
                _REASON = reason
        _RESOLVED = (providers, ctx_id)
        logger.info(
            "[onnx] providers=%s ctx_id=%s (ROOP_ONNX_PROVIDERS)",
            _RESOLVED[0],
            _RESOLVED[1],
        )
        return _RESOLVED

    if _env_flag("ROOP_FORCE_CPU"):
        _RESOLVED = ([CPU_PROVIDER], -1)
        _REASON = "ROOP_FORCE_CPU=1"
        logger.info(
            "[onnx] providers=%s ctx_id=%s (ROOP_FORCE_CPU)",
            _RESOLVED[0],
            _RESOLVED[1],
        )
        return _RESOLVED

    ok, reason = _cuda_probe()
    if ok:
        _RESOLVED = ([CUDA_PROVIDER, CPU_PROVIDER], _device_id())
        if reason:  # etibara əsaslanan hal (onnx yoxdur)
            logger.info("[onnx] %s", reason)
        logger.info(
            "[onnx] GPU aktivdir: providers=%s ctx_id=%s",
            _RESOLVED[0],
            _RESOLVED[1],
        )
    else:
        _RESOLVED = ([CPU_PROVIDER], -1)
        _REASON = reason
        logger.warning(
            "[onnx] GPU istifadə olunmur, CPU seçildi. Səbəb: %s "
            "(ROOP_FORCE_CPU=1 ilə bu mesajı susdurmaq olar)",
            reason,
        )
    return _RESOLVED


def onnx_runtime() -> Tuple[List[str], int]:
    """``(providers, ctx_id)`` — tələb olunanda bir dəfə hesablanır.

    ``providers`` onnxruntime üçün siyahıdır, ``ctx_id`` isə insightface-in
    gözlədiyi konvensiyadır (``>= 0`` GPU, ``-1`` CPU).
    """
    with _LOCK:
        return _resolve()


def resolve_providers() -> List[str]:
    """Yalnız provayder siyahısı (``InferenceSession(providers=...)`` üçün)."""
    return list(onnx_runtime()[0])


def cuda_available() -> bool:
    """CUDA provayderi həqiqətən istifadə olunursa ``True``."""
    return CUDA_PROVIDER in onnx_runtime()[0]


def cpu_only_reason() -> str:
    """CPU seçilibsə səbəbi, GPU aktivdirsə boş sətir."""
    onnx_runtime()
    return "" if cuda_available() else _REASON


def describe_onnx_runtime() -> str:
    """İnsan üçün qısa status sətri (UI / log üçün)."""
    providers, ctx_id = onnx_runtime()
    if CUDA_PROVIDER in providers:
        return f"ONNX: GPU ({', '.join(providers)}, device {ctx_id})"
    reason = _REASON or "CUDA provayderi əlçatan deyil"
    return f"ONNX: CPU — {reason}"


def reset_onnx_runtime() -> None:
    """Keşi təmizlə (testlər və ya GPU sonradan əlçatan olanda)."""
    global _RESOLVED, _REASON
    with _LOCK:
        _RESOLVED = None
        _REASON = ""
