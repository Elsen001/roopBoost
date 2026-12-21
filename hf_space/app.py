"""RoopBoost -- Qwen-Image-Edit-2511 head swap (Hugging Face Space, Gradio SDK).

Only the head swap is exposed: the target's head is repainted as the source
head with the official ``Qwen/Qwen-Image-Edit-2511`` model plus the BFS
head-swap V5 LoRA (``Alissonerdx/BFS-Best-Face-Swap``).  The settings follow
the official BFS "Head Swap 2511 - V5 Simple Workflow": 20 steps, CFG 2.5,
LoRA strength 1.1, no Lightning LoRA, Picture 1 = target / Picture 2 = source.
No face-swap ONNX model, mouth lock or other stage is applied on top of the
Qwen result.

The Space repo carries only this file (plus requirements/packages/README);
``scripts/`` is pulled from the GitHub repository at startup and cached by
commit SHA:

* ``scripts/`` -- the head-swap backend, from ``ROOP_SOURCE_REPO`` /
  ``ROOP_SOURCE_REF`` (branch ``test`` by default; override with
  ``ROOP_SCRIPTS_URL``).

Model weights are downloaded on first use (lazily) into ``ROOP_MODEL_ROOT``:

* ``/data/roopboost-models`` when the Space has persistent storage,
* ``./models`` otherwise.

Run locally::

    pip install -r requirements.txt
    python app.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tarfile
import threading
import urllib.request
from pathlib import Path

# ZeroGPU: bu modul ``torch.cuda``-nı patch edir, ona görə torch/diffusers-dən
# ƏVVƏL import olunmalıdır (əks halda "CUDA has been initialized before
# importing the spaces package" xətası çıxır).
try:  # pragma: no cover - yalnız HF Space-də mövcuddur
    import spaces as _spaces
except Exception:  # pragma: no cover - lokal işə salma
    _spaces = None

import gradio as gr

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Storage: resolve the model root before any library reads HF_HOME.
# ---------------------------------------------------------------------------
if os.environ.get("ROOP_MODEL_ROOT"):
    MODEL_ROOT = Path(os.environ["ROOP_MODEL_ROOT"])
elif Path("/data").is_dir():
    MODEL_ROOT = Path("/data/roopboost-models")
else:
    MODEL_ROOT = ROOT / "models"
MODEL_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(MODEL_ROOT / "hf_cache"))
# transformers 5.x "kernels" paketini tələb edir; bu dəyişən həmin yolu bağlayır.
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("INSIGHTFACE_HOME", str(MODEL_ROOT / "insightface"))

# GitHub repository that holds the large core files (scripts/).
SOURCE_REPO = os.environ.get("ROOP_SOURCE_REPO", "Elsen001/roopBoost")
SOURCE_REF = os.environ.get("ROOP_SOURCE_REF", "test")


def _download(url: str, destination: Path) -> None:
    print(f"[roopboost] endirilir: {url}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=300) as response, open(
        destination, "wb"
    ) as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)


def _extract_tar(
    archive_path: Path,
    target: Path,
    keep_member=None,
    strip_first: bool = False,
) -> None:
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = []
        for member in archive.getmembers():
            parts = Path(member.name).parts
            if not parts or ".." in parts or Path(member.name).is_absolute():
                continue
            if keep_member is not None and not keep_member(member.name):
                continue
            if strip_first:
                if len(parts) <= 1:
                    continue
                member.name = str(Path(*parts[1:]))
            members.append(member)
        archive.extractall(target, members=members)


def _resolve_commit_sha(repo: str, ref: str) -> str | None:
    """Latest commit SHA of ``ref`` on GitHub, or ``None`` on any error."""
    import json

    try:
        request = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/commits/{ref}",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "roopboost"},
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.load(response)
        sha = payload.get("sha")
        return str(sha) if sha else None
    except Exception:
        return None


def _ensure_scripts_package() -> Path:
    """``scripts/`` paketinin mövcudluğunu təmin et (lokal və ya GitHub-dan)."""
    local = ROOT / "scripts" / "swapper.py"
    if local.is_file():
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        return ROOT

    target = MODEL_ROOT / "src"
    url = os.environ.get(
        "ROOP_SCRIPTS_URL",
        f"https://codeload.github.com/{SOURCE_REPO}/tar.gz/refs/heads/{SOURCE_REF}",
    )
    marker = target / ".source_url"
    cache_key = url
    cache_allowed = True
    if not os.environ.get("ROOP_SCRIPTS_URL") and os.environ.get(
        "ROOP_SCRIPTS_REFRESH", "1"
    ) not in ("0", "false", "False"):
        sha = _resolve_commit_sha(SOURCE_REPO, SOURCE_REF)
        if sha:
            url = f"https://codeload.github.com/{SOURCE_REPO}/tar.gz/{sha}"
            cache_key = sha
        else:
            cache_allowed = False

    def _find_candidate() -> Path | None:
        if not target.is_dir():
            return None
        for candidate in sorted(target.iterdir()):
            if candidate.is_dir() and (candidate / "scripts" / "swapper.py").is_file():
                return candidate
        return None

    try:
        cached_url = marker.read_text(encoding="utf-8").strip()
    except OSError:
        cached_url = ""
    candidate = _find_candidate()
    if candidate is not None and cache_allowed and cached_url == cache_key:
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        return candidate

    if target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    archive_path = target / "source.tar.gz"
    _download(url, archive_path)
    _extract_tar(
        archive_path,
        target,
        keep_member=lambda name: "/scripts/" in name or name.endswith("/scripts"),
    )
    archive_path.unlink(missing_ok=True)
    marker.write_text(cache_key, encoding="utf-8")

    candidate = _find_candidate()
    if candidate is None:
        raise RuntimeError(
            "scripts/ paketi endirilə bilmədi; ROOP_SCRIPTS_URL dəyişənini yoxlayın"
        )
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
    return candidate


_ensure_scripts_package()

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from scripts.swapper import (  # noqa: E402
    _face_detection_array,
    _native_landmarks_68,
    get_face_single,
)
from scripts.flame_identity import qwen_edit  # noqa: E402


# ---------------------------------------------------------------------------
# ZeroGPU: HF-in "zero-a10g" aparatı GPU-nu yalnız @spaces.GPU ilə işarələnmiş
# funksiya daxilində verir. Adi GPU-da (l4x1, t4-small) və lokalda dekorator
# heç nə etmir.
# ---------------------------------------------------------------------------
def gpu_call(duration: int = 300):
    if _spaces is None:
        return lambda fn: fn
    return _spaces.GPU(duration=duration)


def _prefetch_qwen_head_swap():
    """Download Qwen-Image-Edit-2511 + BFS V5 head LoRA before the first call."""
    if not qwen_edit._env_flag("ROOP_QWEN_HEAD", True):
        return
    if not qwen_edit._env_flag("ROOP_QWEN_PREFETCH", False):
        return
    try:
        paths = qwen_edit.prefetch_head_swap_models()
        print(
            f"[qwen-head] prefetched {len(paths)} files for the "
            "Qwen-Image-Edit-2511 head swap",
            flush=True,
        )
    except Exception as exc:  # network / storage errors must not block startup
        print(f"[qwen-head] prefetch skipped: {exc}", flush=True)


if _spaces is not None or qwen_edit._env_flag("ROOP_QWEN_PREFETCH", False):
    threading.Thread(
        target=_prefetch_qwen_head_swap,
        name="qwen-head-prefetch",
        daemon=True,
    ).start()


def _face_points_68(image: Image.Image):
    """68-point landmarks of the main face, or ``None`` when not found."""
    try:
        face = get_face_single(_face_detection_array(image))
    except Exception as exc:  # detector download / runtime errors
        print(f"[qwen-head] face detection failed: {exc}", flush=True)
        return None
    if face is None:
        return None
    points = _native_landmarks_68(face)
    if points is None:
        return None
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if points.shape[0] < 5 or not np.all(np.isfinite(points)):
        return None
    return points


@gpu_call(duration=300)
def head_swap_image(source, target, strength, seed, consent, progress=gr.Progress()):
    if not consent:
        raise gr.Error("Davam etmək üçün istifadə hüququnuz olduğunu təsdiqləyin.")
    if source is None or target is None:
        raise gr.Error("Mənbə və hədəf şəklini yükləyin.")
    if not qwen_edit.is_available():
        raise gr.Error(
            "Qwen-Image-Edit-2511 yalnız CUDA GPU ilə işləyir. "
            "Space-i GPU (l4x1 və ya güclü) aparatına keçirin və "
            "requirements.txt-dəki torch, diffusers, transformers, peft, "
            "bitsandbytes paketlərinin quraşdırıldığını yoxlayın."
        )

    source_image = source.convert("RGB")
    target_image = target.convert("RGB")
    progress(0.05, desc="Üz nöqtələri tapılır")
    source_points = _face_points_68(source_image)
    target_points = _face_points_68(target_image)

    progress(0.15, desc="Qwen-Image-Edit-2511 yüklənir")
    head_swap = qwen_edit.get_head_swap()

    progress(0.35, desc="Baş dəyişdirilir (20 addım)")
    edited = head_swap.swap(
        np.asarray(source_image),
        np.asarray(target_image),
        source_points=source_points,
        target_points=target_points,
        strength=float(strength),
        seed=int(seed),
    )
    progress(0.98, desc="Hazırdır")
    return Image.fromarray(np.clip(edited, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def build_demo():
    with gr.Blocks(title="RoopBoost — Qwen 2511 Baş Dəyişmə") as demo:
        gr.Markdown(
            "# RoopBoost — Baş dəyişmə (Qwen-Image-Edit-2511)\n"
            "Hədəf şəkildəki baş, **Qwen-Image-Edit-2511** modeli və "
            "**BFS Head Swap V5** LoRA-sı ilə mənbə şəxsin başı ilə əvəz olunur.\n\n"
            "• Saç, göz rəngi və burun quruluşu mənbədən götürülür.\n"
            "• İşıq, fon, bədən, baxış istiqaməti və mimika hədəfdə qalır.\n"
            "• Rəsmi BFS V5 iş axını: 20 addım, CFG 2.5, LoRA gücü 1.1, "
            "Picture 1 = hədəf, Picture 2 = mənbə.\n\n"
            "Yalnız istifadəsinə icazəniz olan şəxslərin şəkillərindən istifadə edin."
        )
        with gr.Row():
            source = gr.Image(
                type="pil", label="Mənbə şəxs (baş/üz şəkli)", height=420
            )
            target = gr.Image(type="pil", label="Hədəf şəkil", height=420)
        with gr.Accordion("Tənzimləmələr", open=False):
            strength = gr.Slider(
                0.0, 1.0, value=1.0, step=0.05, label="Baş dəyişmə gücü"
            )
            seed = gr.Number(value=42, precision=0, label="Seed")
        consent = gr.Checkbox(
            label="Bu şəkillərdən istifadə etməyə icazəm var", value=False
        )
        submit = gr.Button("Baş dəyişməsini et", variant="primary")
        output = gr.Image(type="pil", label="Nəticə", height=520)
        submit.click(
            head_swap_image,
            inputs=[source, target, strength, seed, consent],
            outputs=output,
        )
    return demo


print(f"[roopboost] Qwen-Image-Edit-2511 head swap; scripts from {SOURCE_REPO}@{SOURCE_REF}", flush=True)

demo = build_demo()
demo.queue(max_size=8)

if os.environ.get("ROOP_SKIP_LAUNCH") != "1":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        show_error=True,
    )
