#!/usr/bin/env python3
"""Run the RoopBoost web UI on a plain GPU VM (GCP, RunPod, Lambda, ...).

``modal_app.py`` is written for Modal's cloud: it imports ``modal`` and wraps
the Gradio app with ``@app.function`` / ``@modal.asgi_app``.  This launcher
installs a tiny in-memory shim for the small part of the Modal API used at
import time, keeps the Gradio functions as plain Python callables, and serves
the exact same FastAPI + Gradio app with uvicorn.

It does **not** deploy anything to Modal and needs no Modal account/token.

Usage (from the repository root)::

    export ROOP_USERNAME=admin
    export ROOP_PASSWORD='strong-password'
    python vm_app.py --host 127.0.0.1 --port 7860

Models are downloaded on first use into ``./models`` (override with
``--model-root`` or ``ROOP_MODEL_ROOT``).  Run ``python vm_app.py --prefetch``
once to download every optional model ahead of time (several GB).
"""

from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def install_modal_shim() -> None:
    """Install a no-op ``modal`` module so ``modal_app`` can be imported.

    Always replaces any installed ``modal`` package: if the real package were
    imported, its decorators would wrap ``web_app`` for Modal's runtime and the
    local server would not be able to call it as a normal function.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    shim = types.ModuleType("modal")

    class _NoopChain:
        """Accepts any chained Image builder call and returns itself."""

        def __getattr__(self, name):
            def _method(*args, **kwargs):
                return self

            return _method

    class Image(_NoopChain):
        @classmethod
        def debian_slim(cls, *args, **kwargs):
            return cls()

    class Volume:
        @classmethod
        def from_name(cls, *args, **kwargs):
            return cls()

        def commit(self):
            return None

        def reload(self):
            return None

    class Secret:
        @classmethod
        def from_name(cls, *args, **kwargs):
            return cls()

    class App:
        def __init__(self, *args, **kwargs):
            pass

        def function(self, *args, **kwargs):
            def decorator(fn):
                return fn

            return decorator

    def asgi_app(*args, **kwargs):
        def decorator(fn):
            return fn

        return decorator

    shim.App = App
    shim.Image = Image
    shim.Volume = Volume
    shim.Secret = Secret
    shim.asgi_app = asgi_app
    sys.modules["modal"] = shim


def prepare_environment(model_root: Path) -> None:
    """Point Hugging Face / InsightFace caches at the VM's models directory."""
    model_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(model_root / "hf_cache"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(model_root / "hf_cache"))
    os.environ.setdefault("INSIGHTFACE_HOME", str(model_root / "insightface"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve the RoopBoost Gradio UI on a local GPU machine."
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("ROOP_HOST", "127.0.0.1"),
        help="bind address (default 127.0.0.1; use 0.0.0.0 for public access)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("ROOP_PORT", "7860")),
        help="TCP port (default 7860)",
    )
    parser.add_argument(
        "--model-root",
        default=os.environ.get("ROOP_MODEL_ROOT", str(ROOT / "models")),
        help="directory for model weights and caches (default ./models)",
    )
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="download every optional model into --model-root, then exit",
    )
    return parser


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    model_root = Path(args.model_root).expanduser().resolve()
    prepare_environment(model_root)
    install_modal_shim()

    # Imported only after the shim/environment are ready.
    import modal_app

    # modal_app reads MODEL_ROOT at call time (inside web_app / prefetch_assets).
    modal_app.MODEL_ROOT = str(model_root)

    if args.prefetch:
        print(modal_app.prefetch_assets(), flush=True)
        return 0

    missing = [
        name
        for name in ("ROOP_USERNAME", "ROOP_PASSWORD")
        if not os.environ.get(name)
    ]
    if missing:
        parser.error(
            "missing environment variable(s): "
            + ", ".join(missing)
            + " (used as the Gradio login; set strong credentials before exposing the UI)"
        )

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise SystemExit(
            "uvicorn is not installed; run: pip install -r requirements-vm.txt"
        ) from exc

    app = modal_app.web_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
