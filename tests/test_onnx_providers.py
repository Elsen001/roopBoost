"""ONNX provayder seçimi: GPU varsa CUDA, yoxsa *səbəbi ilə* CPU.

Bu fayl ``scripts.flame_identity.onnx_providers`` üçün regresiya testləridir.
Əsas qayda: heç vaxt səssiz eniş olmasın — CPU seçilirsə log-a səbəb yazılmalıdır.
"""

import logging
import sys
from types import SimpleNamespace

import pytest

from scripts.flame_identity import onnx_providers as providers_module


class _FakeSession:
    def __init__(self, model, providers=None, **_kwargs):
        self.requested = list(providers or [])
        self.applied = list(providers or [])

    def run(self, _outputs, _feeds):
        return [1.0]

    def get_providers(self):
        return list(self.applied)


class _BrokenCudaSession(_FakeSession):
    """CUDA build var, amma cuDNN kitabxanası yüklənmir."""

    def __init__(self, model, providers=None, **kwargs):
        if providers and "CUDAExecutionProvider" in providers:
            raise RuntimeError("libcudnn.so.8: cannot open shared object file")
        super().__init__(model, providers, **kwargs)


class _Captured(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def messages(self, level=logging.WARNING):
        return [r.getMessage() for r in self.records if r.levelno >= level]


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.delenv("ROOP_FORCE_CPU", raising=False)
    monkeypatch.delenv("ROOP_ONNX_PROVIDERS", raising=False)
    monkeypatch.delenv("ROOP_ONNX_DEVICE_ID", raising=False)
    providers_module.reset_onnx_runtime()
    yield
    providers_module.reset_onnx_runtime()


@pytest.fixture
def captured():
    handler = _Captured()
    logger = logging.getLogger("roop.onnx")
    logger.addHandler(handler)
    previous_level = logger.level
    logger.setLevel(logging.DEBUG)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


def _install_fake_onnxruntime(monkeypatch, available, session_cls=_FakeSession):
    module = SimpleNamespace(
        get_available_providers=lambda: list(available),
        InferenceSession=session_cls,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return module


def test_cuda_probe_is_used_when_it_really_runs(monkeypatch):
    _install_fake_onnxruntime(
        monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    providers, ctx_id = providers_module.onnx_runtime()

    assert providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert ctx_id == 0
    assert providers_module.cuda_available() is True
    assert providers_module.cpu_only_reason() == ""


def test_cpu_only_wheel_falls_back_and_says_why(monkeypatch, captured):
    _install_fake_onnxruntime(monkeypatch, ["CPUExecutionProvider"])

    providers, ctx_id = providers_module.onnx_runtime()

    assert providers == ["CPUExecutionProvider"]
    assert ctx_id == -1
    assert providers_module.cuda_available() is False
    warnings = " ".join(captured.messages())
    assert "CPU-only" in warnings
    assert "onnxruntime-gpu" in warnings
    assert providers_module.cpu_only_reason()


def test_broken_cudnn_falls_back_with_the_real_reason(monkeypatch, captured):
    """Əvvəl bu hal tamamilə səssiz idi: GPU paketi var, cuDNN yoxdur."""
    monkeypatch.setattr(providers_module, "_probe_model_bytes", lambda: b"probe")
    _install_fake_onnxruntime(
        monkeypatch,
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        session_cls=_BrokenCudaSession,
    )

    providers, ctx_id = providers_module.onnx_runtime()

    assert providers == ["CPUExecutionProvider"]
    assert ctx_id == -1
    warnings = " ".join(captured.messages())
    assert "cuDNN" in warnings
    assert "libcudnn.so.8" in warnings  # the underlying error is not swallowed
    assert "CPU" in warnings


def test_force_cpu_skips_the_probe(monkeypatch):
    fake = _install_fake_onnxruntime(
        monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    def _boom():
        raise AssertionError("probe must not run with ROOP_FORCE_CPU=1")

    fake.get_available_providers = _boom
    monkeypatch.setenv("ROOP_FORCE_CPU", "1")

    assert providers_module.onnx_runtime() == (["CPUExecutionProvider"], -1)
    assert providers_module.cpu_only_reason() == "ROOP_FORCE_CPU=1"


def test_explicit_provider_list_wins(monkeypatch):
    _install_fake_onnxruntime(monkeypatch, ["CPUExecutionProvider"])
    monkeypatch.setenv("ROOP_ONNX_PROVIDERS", "CPUExecutionProvider")

    assert providers_module.onnx_runtime() == (["CPUExecutionProvider"], -1)


def test_explicit_cuda_request_degrades_to_cpu_when_broken(monkeypatch, captured):
    monkeypatch.setattr(providers_module, "_probe_model_bytes", lambda: b"probe")
    _install_fake_onnxruntime(
        monkeypatch,
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        session_cls=_BrokenCudaSession,
    )
    monkeypatch.setenv(
        "ROOP_ONNX_PROVIDERS", "CUDAExecutionProvider,CPUExecutionProvider"
    )

    providers, ctx_id = providers_module.onnx_runtime()

    assert providers == ["CPUExecutionProvider"]
    assert ctx_id == -1
    assert captured.messages(), "an explicit CUDA request that fails must be loud"


def test_describe_reports_gpu_or_the_fallback_reason(monkeypatch):
    _install_fake_onnxruntime(monkeypatch, ["CPUExecutionProvider"])
    assert providers_module.describe_onnx_runtime().startswith("ONNX: CPU")

    providers_module.reset_onnx_runtime()
    _install_fake_onnxruntime(
        monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    assert "GPU" in providers_module.describe_onnx_runtime()


def test_device_id_is_honoured(monkeypatch):
    _install_fake_onnxruntime(
        monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    monkeypatch.setenv("ROOP_ONNX_DEVICE_ID", "1")

    providers, ctx_id = providers_module.onnx_runtime()

    assert providers[0] == "CUDAExecutionProvider"
    assert ctx_id == 1


def test_missing_onnx_package_still_uses_the_gpu_build(monkeypatch):
    """Probe qrafiki qurula bilmirsə, provayder siyahısına etibar edilir."""
    monkeypatch.setattr(providers_module, "_probe_model_bytes", lambda: None)
    _install_fake_onnxruntime(
        monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    providers, ctx_id = providers_module.onnx_runtime()

    assert providers[0] == "CUDAExecutionProvider"
    assert ctx_id == 0
