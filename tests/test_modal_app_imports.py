"""`modal_app.py`-nin öz modullarından import etdiyi hər ad mövcud olmalıdır.

Modal container-i yalnız deploy-dan sonra start olunanda bu tip səhv ortaya
çıxır (`ImportError: cannot import name 'onnx_providers' ...`), yəni səhv
istehsalatda görünür.  Bu test `modal_app.py`-ni icra etmədən (modal paketi
lazım deyil) AST ilə importları oxuyur və hər adı real modulda yoxlayır.
"""

import ast
import importlib
from pathlib import Path

MODAL_APP = Path(__file__).resolve().parents[1] / "modal_app.py"


def _tree():
    return ast.parse(MODAL_APP.read_text(encoding="utf-8"))


def _local_imports():
    for node in ast.walk(_tree()):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "scripts" or node.module.startswith("scripts."):
                for alias in node.names:
                    yield node.module, alias.name


def test_modal_app_only_imports_names_that_exist():
    missing = []
    for module_name, attribute in _local_imports():
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # pragma: no cover - environment dependent
            missing.append(f"{module_name} (import failed: {exc})")
            continue
        if not hasattr(module, attribute):
            missing.append(f"{module_name}.{attribute}")
    assert not missing, "modal_app.py imports names that do not exist: " + ", ".join(
        sorted(set(missing))
    )


def test_modal_app_imports_the_resolved_provider_helper():
    """Deploy-da sınıq qalan ad: `onnx_providers` əvəzinə `resolve_providers`."""
    from scripts.flame_identity import onnx_providers as providers_module

    assert hasattr(providers_module, "resolve_providers")

    imported = {
        alias.name
        for node in ast.walk(_tree())
        if isinstance(node, ast.ImportFrom)
        and node.module == "scripts.flame_identity.onnx_providers"
        for alias in node.names
    }
    assert imported == {"describe_onnx_runtime", "resolve_providers"}
