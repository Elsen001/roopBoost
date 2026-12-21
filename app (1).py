"""RoopBoost -- Hugging Face Space front-end (Gradio SDK, no Dockerfile).

This is a port of ``modal_app.py``: the same swap pipeline, models and UI, but
without Modal, without hardcoded ``/root/...`` paths and without a Dockerfile.
Hugging Face runs ``python app.py`` inside a Gradio Space and installs
``requirements.txt`` / ``packages.txt`` for us.

Large core files are pulled from the GitHub repository at startup (and cached
under ``ROOP_MODEL_ROOT`` when the Space has persistent storage):

* ``scripts/`` -- the swap pipeline, from ``ROOP_SOURCE_REPO`` / ``ROOP_SOURCE_REF``
  (branch ``test`` by default; override with ``ROOP_SCRIPTS_URL``).
* the LivePortrait source tree, fetched only when LivePortrait is enabled.

Model weights are downloaded on first use (lazily) into ``ROOP_MODEL_ROOT``:

* ``/data/roopboost-models`` when the Space has persistent storage,
* ``./models`` otherwise.

Çətin bucaqlar: ``scripts.swapper.get_face_single`` profil üzləri aynalama və
fırlatma ilə tapır, FLAME mesh-i isə həmin üzün baş bucağı ilə proyeksiya
olunur (``scripts.flame_identity.flame_fit``).

Run locally::

    pip install -r requirements.txt
    python app.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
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

# GitHub repository that holds the large core files (scripts/ and LivePortrait).
SOURCE_REPO = os.environ.get("ROOP_SOURCE_REPO", "Elsen001/roopBoost")
SOURCE_REF = os.environ.get("ROOP_SOURCE_REF", "test")
LIVEPORTRAIT_REPO_URL = "https://github.com/KwaiVGI/LivePortrait"
LIVEPORTRAIT_COMMIT = "9b294b3d0536135442ea73cb01e6cb3ca7029dd3"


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
    """``scripts/`` paketinin mövcudluğunu təmin et.

    Əvvəl lokal ``scripts/`` qovluğuna baxılır. Space repo-sunda yalnız
    ``app.py`` varsa, skriptlər GitHub-dakı repodan (``ROOP_SOURCE_REF``
    budağından, defolt ``test``) endirilib ``MODEL_ROOT/src`` altında keşlənir.
    ``ROOP_SCRIPTS_URL`` ilə başqa arxiv mənbəsi də göstərmək olar.
    """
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
    # The branch URL never changes, so a cache keyed only by that URL kept the
    # Space on the scripts from its first start forever.  Resolve the branch
    # head commit and key the cache by it, so every push to the branch is picked
    # up on the next restart.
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


def _ensure_liveportrait_source() -> Path:
    """LivePortrait mənbə kodunu GitHub-dan endirib keşlə (yalnız tələb olunanda)."""
    target = MODEL_ROOT / "liveportrait_src"
    marker = target / ".commit"
    try:
        cached_commit = marker.read_text(encoding="utf-8").strip()
    except OSError:
        cached_commit = ""
    if (
        cached_commit == LIVEPORTRAIT_COMMIT
        and (target / "src" / "live_portrait_pipeline.py").is_file()
    ):
        return target

    if target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    url = f"https://codeload.github.com/KwaiVGI/LivePortrait/tar.gz/{LIVEPORTRAIT_COMMIT}"
    archive_path = target / "liveportrait.tar.gz"
    _download(url, archive_path)
    _extract_tar(archive_path, target, strip_first=True)
    archive_path.unlink(missing_ok=True)
    marker.write_text(LIVEPORTRAIT_COMMIT, encoding="utf-8")
    return target


_ensure_scripts_package()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from scripts.cimage import is_nsfw  # noqa: E402
from scripts.swapper import (  # noqa: E402
    _face_detection_array,
    _fuse_source_faces,
    get_face_single,
    swap_face,
)
from scripts.flame_identity.blending import PyramidBlender  # noqa: E402
from scripts.flame_identity.camera import CameraMatcher  # noqa: E402
from scripts.flame_identity.extractors import (  # noqa: E402
    AdaFaceEmbeddingProvider,
    FaceFusion68LandmarkProvider,
    HRFFA68LandmarkProvider,
    InsightFace68LandmarkProvider,
)
from scripts.flame_identity.flame import (  # noqa: E402
    FlameFit,
    FlameModel,
    convert_flame_pickle,
)
from scripts.flame_identity.flame_warp import retarget_image_to_flame  # noqa: E402
from scripts.flame_identity.frequency import (  # noqa: E402
    FrequencySeparationRefiner,
)
from scripts.flame_identity.hyperswap import HyperSwap256  # noqa: E402
from scripts.flame_identity.iclight import ICLightPipeline  # noqa: E402
from scripts.flame_identity.liveportrait import LivePortraitRefiner  # noqa: E402
from scripts.flame_identity.onnx_providers import (  # noqa: E402
    describe_onnx_runtime,
    resolve_providers,
)
from scripts.flame_identity.parsing import (  # noqa: E402
    FACEFUSION_BISENET_LABEL_MAP,
    OnnxFaceParser,
)
from scripts.flame_identity.refine import (  # noqa: E402
    FaceCropRefiner,
    SDXLTurboRefiner,
)
from scripts.flame_identity.relight import (  # noqa: E402
    ICLightRelighter,
    SphericalHarmonicsRelighter,
)
from scripts.flame_identity.temporal import (  # noqa: E402
    CrossFrameRefiner,
    LandmarkSmoother,
)

HYPERSWAP_REPO = "facefusion/models-3.3.0"
HYPERSWAP_REVISION = "6271ab1c4619ceb2e534d65e0ec973f22a9aec38"
HYPERSWAP_MODELS = (
    "hyperswap_1a_256",
    "hyperswap_1b_256",
    "hyperswap_1c_256",
)
# FaceFusion pixel boost: the 256px ONNX graph runs on the sub-pixel phase
# planes of a larger aligned crop.  512 = 2x2 (4 runs), 768 = 3x3, 1024 = 4x4.
HYPERSWAP_PIXEL_BOOSTS = (256, 512, 768, 1024)
LANDMARK_REPO = "facefusion/models-3.0.0"
LANDMARK_REVISION = "728b9659bd9691bf32cbf7f61af478d94b7ba81e"
LIVEPORTRAIT_REPO = "KlingTeam/LivePortrait"
LIVEPORTRAIT_REVISION = "82a4fa6735ca58432b6ce39301b4b9ee066dea47"
SDXL_REPO = "stabilityai/sdxl-turbo"
SDXL_REVISION = "71153311d3dbb46851df1931d3ca6e939de83304"
# Identity conditioning for the SDXL pass: IP-Adapter-FaceID consumes the same
# ArcFace embedding the swapper already computes.
FACEID_REPO = "h94/IP-Adapter-FaceID"
FACEID_WEIGHT = "ip-adapter-faceid_sdxl.bin"
FACEID_SCALE = 0.6
ADAFACE_REPO = "globalnebula/adaface-ir50-ms1mv2-onnx"
ADAFACE_REVISION = "8633420cb7cd705ea1c5b4ae2f7f9964363a8cd1"
ADAFACE_FILE = "adaface_ir50_ms1mv2.onnx"
BISENET_REPO = LANDMARK_REPO
BISENET_REVISION = LANDMARK_REVISION
BISENET_FILE = "bisenet_resnet_34.onnx"
FLAME_REPO = "camenduru/show"
FLAME_REVISION = "d95d9e7901b981d744390e052e05432499d3106c"
FLAME_MODEL_FILE = "models/models_MICA/FLAME2020/generic_model.pkl"
FLAME_LANDMARK_REPO = "lithiumice/models_hub"
FLAME_LANDMARK_REVISION = "5145ad8c84aa8200bd2bd4f2937077501f94b06e"
FLAME_LANDMARK_FILE = "10_FLAME2020/flame_static_embedding_68_v4.npz"
ICLIGHT_REPO = "lllyasviel/ic-light"
ICLIGHT_REVISION = "9cad1878695f546a7fb9eaca14e2a89131ba5ffe"
ICLIGHT_FILE = "iclight_sd15_fc.safetensors"
ICLIGHT_BASE_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
ICLIGHT_BASE_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"

# PINTO0309/HRFFA: high-angle robust 68-point face alignment.
HRFFA_RELEASE_URL = (
    "https://github.com/PINTO0309/High-Angle_Robust_Fast_FaceAlignment/"
    "releases/download/weights"
)
HRFFA_MODELS = {
    "hrffa_vitt_256": {
        "file": "hrffa_vitt_ibug68_1x3x256x256.onnx",
        "input_size": 256,
        "input_norm": "center05",
    },
    "hrffa_vitl_320": {
        "file": "hrffa_vitl_ibug68_1x3x320x320.onnx",
        "input_size": 320,
        "input_norm": "imagenet",
    },
    "hrffa_hg0_256": {
        "file": "hrffa_hg0_ibug68_1x3x256x256.onnx",
        "input_size": 256,
        "input_norm": "center05",
    },
    "hrffa_vitt_096": {
        "file": "hrffa_vitt_ibug68_1x3x96x96.onnx",
        "input_size": 96,
        "input_norm": "center05",
    },
}


def _hrffa_asset_path(root, model_key):
    info = HRFFA_MODELS[model_key]
    return Path(root) / "hrffa" / info["file"]


def _download_hrffa_asset(root, model_key):
    """Download one HRFFA ONNX file from the GitHub ``weights`` release."""
    target = _hrffa_asset_path(root, model_key)
    if target.is_file() and target.stat().st_size > 1_000_000:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    info = HRFFA_MODELS[model_key]
    url = f"{HRFFA_RELEASE_URL}/{info['file']}"
    temporary = target.with_name(target.name + ".part")
    temporary.unlink(missing_ok=True)
    print(f"[hrffa] downloading {url}", flush=True)
    subprocess.run(
        [
            "curl",
            "-L",
            "--fail",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "30",
            "-o",
            str(temporary),
            url,
        ],
        check=True,
    )
    temporary.replace(target)
    print(
        f"[hrffa] cached {target} ({target.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )
    return target


# ---------------------------------------------------------------------------
# Hardware: what this Space actually has.
# ---------------------------------------------------------------------------
try:  # optional: only the diffusion refiners need torch
    import diffusers as _diffusers  # noqa: F401
    import torch as _torch

    TORCH_STAGES = True
except Exception:  # pragma: no cover - CPU-only Space
    TORCH_STAGES = False


def _torch_device() -> str:
    """Resolve the torch device at call time (ZeroGPU exposes CUDA per call)."""
    if not TORCH_STAGES:
        return "cpu"
    return "cuda" if _torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# ZeroGPU: HF-in "zero-a10g" aparatı GPU-nu yalnız @spaces.GPU ilə işarələnmiş
# funksiya daxilində verir. Adi GPU-da (t4-small) və lokalda dekorator heç nə
# etmir.
# ---------------------------------------------------------------------------
def gpu_call(duration: int = 120):
    if _spaces is None:
        return lambda fn: fn
    return _spaces.GPU(duration=duration)


# ---------------------------------------------------------------------------
# Lazily loaded models (one instance per process).
# ---------------------------------------------------------------------------
model_load_lock = threading.RLock()
# (model_name, pixel_boost) -> lightweight adapter
hyperswap_models = {}
# model_name -> shared ONNX session
hyperswap_sessions = {}
landmark_providers = {}
liveportrait_refiner = None
sdxl_refiner = None
adaface_provider = None
face_parser = None
flame_model = None
iclight_refiner = None


def extra_views(*views):
    return [view for view in views if view is not None]


def _require_torch(stage):
    if not TORCH_STAGES:
        raise gr.Error(
            f"{stage} üçün torch və diffusers lazımdır. "
            "requirements.txt faylına əlavə edib Space-i yenidən başladın."
        )


def _prefetch_qwen_head_swap():
    """Download Qwen-Image-Edit-2511 + BFS head LoRA before the first call."""
    if os.environ.get("ROOP_QWEN_HEAD", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return
    if os.environ.get("ROOP_QWEN_PREFETCH", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return
    try:
        from scripts.flame_identity.qwen_edit import prefetch_head_swap_models

        paths = prefetch_head_swap_models()
        print(
            f"[qwen-head] prefetched {len(paths)} files for the "
            "Qwen-Image-Edit-2511 head swap",
            flush=True,
        )
    except Exception as exc:  # network / storage errors must not block startup
        print(f"[qwen-head] prefetch skipped: {exc}", flush=True)


if _spaces is not None or os.environ.get(
    "ROOP_QWEN_PREFETCH", ""
).strip().lower() in ("1", "true", "yes", "on"):
    threading.Thread(
        target=_prefetch_qwen_head_swap,
        name="qwen-head-prefetch",
        daemon=True,
    ).start()


def get_hyperswap(model_name, pixel_boost=256):
    if model_name not in HYPERSWAP_MODELS:
        raise ValueError(f"Unsupported HyperSwap model: {model_name}")
    pixel_boost = int(pixel_boost)
    if pixel_boost not in HYPERSWAP_PIXEL_BOOSTS:
        raise ValueError(f"Unsupported pixel boost: {pixel_boost}")
    key = (model_name, pixel_boost)
    with model_load_lock:
        if key in hyperswap_models:
            return hyperswap_models[key]
        if model_name not in hyperswap_sessions:
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(
                repo_id=HYPERSWAP_REPO,
                filename=f"{model_name}.onnx",
                revision=HYPERSWAP_REVISION,
                local_dir=str(MODEL_ROOT / "hyperswap"),
            )
            base = HyperSwap256(
                model_path=model_path,
                providers=resolve_providers(),
            )
            # Load once and share the ONNX session across pixel-boost choices.
            hyperswap_sessions[model_name] = base._ensure_session()
        hyperswap_models[key] = HyperSwap256(
            session=hyperswap_sessions[model_name],
            pixel_boost=pixel_boost,
        )
        if pixel_boost > 256:
            print(
                f"[hyperswap] {model_name} pixel_boost={pixel_boost} "
                f"({(pixel_boost // 256) ** 2} phase-plane runs)",
                flush=True,
            )
        return hyperswap_models[key]


def get_landmark_provider(backend="auto"):
    """Return the selected 68-point detector (cached per backend)."""
    backend = str(backend or "auto")
    with model_load_lock:
        if backend in landmark_providers:
            return landmark_providers[backend]

        if backend in HRFFA_MODELS:
            path = _download_hrffa_asset(MODEL_ROOT, backend)
            info = HRFFA_MODELS[backend]
            landmark_providers[backend] = HRFFA68LandmarkProvider(
                model_path=path,
                providers=resolve_providers(),
                input_size=int(info["input_size"]),
                input_norm=str(info["input_norm"]),
            )
            print(
                f"[landmarks] using {backend} ({path.name}) for 68 points",
                flush=True,
            )
            return landmark_providers[backend]

        if backend != "auto":
            print(
                f"[landmarks] unknown backend {backend!r}; using auto",
                flush=True,
            )
            backend = "auto"
            if backend in landmark_providers:
                return landmark_providers[backend]

        from insightface.utils import ensure_available

        root = os.environ.get("INSIGHTFACE_HOME") or "~/.insightface"
        model_dir = Path(ensure_available("models", "buffalo_l", root=root))
        model_path = model_dir / "1k3d68.onnx"
        if model_path.is_file():
            landmark_providers["auto"] = InsightFace68LandmarkProvider(
                model_path=model_path,
                providers=resolve_providers(),
            )
        else:
            from huggingface_hub import hf_hub_download

            fan_path = hf_hub_download(
                repo_id=LANDMARK_REPO,
                filename="fan_68_5.onnx",
                revision=LANDMARK_REVISION,
                local_dir=str(MODEL_ROOT / "landmarks"),
            )
            print(
                "[landmarks] 1k3d68.onnx missing from buffalo_l; "
                "falling back to the five-point FAN regressor",
                flush=True,
            )
            landmark_providers["auto"] = FaceFusion68LandmarkProvider(
                model_path=fan_path,
                providers=resolve_providers(),
            )
        return landmark_providers["auto"]


def landmark_68(face, image_bgr, backend="auto"):
    """Real 68-point landmarks for one detected face."""
    backend = str(backend or "auto")
    if backend not in HRFFA_MODELS:
        native = getattr(face, "landmark_3d_68", None)
        if native is not None:
            array = np.asarray(native)
            if array.ndim == 2 and array.shape[0] == 68:
                return array[:, :2]
    provider = get_landmark_provider(backend)
    try:
        return provider.predict(
            face.kps,
            image=image_bgr,
            bbox=getattr(face, "bbox", None),
        )
    except TypeError:
        return provider.predict(face.kps)


def get_liveportrait_refiner():
    global liveportrait_refiner
    _require_torch("LivePortrait")
    with model_load_lock:
        if liveportrait_refiner is None:
            from huggingface_hub import snapshot_download

            weights_root = MODEL_ROOT / "liveportrait_weights"
            snapshot_download(
                repo_id=LIVEPORTRAIT_REPO,
                revision=LIVEPORTRAIT_REVISION,
                local_dir=str(weights_root),
                allow_patterns=[
                    "insightface/models/buffalo_l/*.onnx",
                    "liveportrait/base_models/*.pth",
                    "liveportrait/landmark.onnx",
                    "liveportrait/retargeting_models/*.pth",
                ],
            )
            source_root = _ensure_liveportrait_source()
            if str(source_root) not in sys.path:
                sys.path.insert(0, str(source_root))
            from src.config.argument_config import ArgumentConfig
            from src.config.crop_config import CropConfig
            from src.config.inference_config import InferenceConfig
            from src.live_portrait_pipeline import LivePortraitPipeline

            device = _torch_device()
            use_cuda = device == "cuda"
            liveportrait_weights = weights_root / "liveportrait"
            insightface_weights = weights_root / "insightface"
            inference_config = InferenceConfig(
                checkpoint_F=str(
                    liveportrait_weights
                    / "base_models/appearance_feature_extractor.pth"
                ),
                checkpoint_M=str(
                    liveportrait_weights / "base_models/motion_extractor.pth"
                ),
                checkpoint_G=str(
                    liveportrait_weights / "base_models/spade_generator.pth"
                ),
                checkpoint_W=str(
                    liveportrait_weights / "base_models/warping_module.pth"
                ),
                checkpoint_S=str(
                    liveportrait_weights
                    / "retargeting_models/stitching_retargeting_module.pth"
                ),
                flag_use_half_precision=use_cuda,
                flag_force_cpu=not use_cuda,
                flag_do_torch_compile=False,
            )
            crop_config = CropConfig(
                insightface_root=str(insightface_weights),
                landmark_ckpt_path=str(liveportrait_weights / "landmark.onnx"),
                flag_force_cpu=not use_cuda,
            )
            pipeline = LivePortraitPipeline(
                inference_cfg=inference_config,
                crop_cfg=crop_config,
            )
            pipeline_lock = threading.Lock()

            class LivePortraitPairPipeline:
                def __call__(self, *, source_image, driving_image):
                    with pipeline_lock:
                        with tempfile.TemporaryDirectory(
                            prefix="liveportrait-"
                        ) as work_dir:
                            source_path = os.path.join(work_dir, "source.png")
                            driving_path = os.path.join(work_dir, "driving.png")
                            output_dir = os.path.join(work_dir, "output")
                            source_image.save(source_path)
                            driving_image.save(driving_path)
                            args = ArgumentConfig(
                                source=source_path,
                                driving=driving_path,
                                output_dir=output_dir,
                                flag_use_half_precision=use_cuda,
                                flag_force_cpu=not use_cuda,
                                flag_do_torch_compile=False,
                                flag_crop_driving_video=True,
                            )
                            output_path, _ = pipeline.execute(args)
                            if not os.path.isfile(output_path):
                                raise FileNotFoundError(
                                    "LivePortrait did not produce an output image"
                                )
                            with Image.open(output_path) as result:
                                return result.convert("RGB").copy()

            liveportrait_refiner = LivePortraitRefiner(
                pipeline=LivePortraitPairPipeline(),
                source_key="source_image",
                driving_key="driving_image",
                use_reference_as_driving=True,
            )
        return liveportrait_refiner


def get_sdxl_refiner():
    global sdxl_refiner
    _require_torch("SDXL-Turbo")
    with model_load_lock:
        if sdxl_refiner is None:
            sdxl_refiner = FaceCropRefiner(
                SDXLTurboRefiner.from_pretrained(
                    model_id=SDXL_REPO,
                    revision=SDXL_REVISION,
                    cache_dir=str(MODEL_ROOT / "hf_cache"),
                    device=_torch_device(),
                    ip_adapter_repo=FACEID_REPO,
                    ip_adapter_subfolder=None,
                    ip_adapter_weight=FACEID_WEIGHT,
                    ip_adapter_scale=FACEID_SCALE,
                    ip_adapter_image_encoder_folder=None,
                    identity_mode="embeds",
                ),
                crop_size=512,
            )
        return sdxl_refiner


def get_adaface_provider():
    global adaface_provider
    with model_load_lock:
        if adaface_provider is None:
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(
                repo_id=ADAFACE_REPO,
                filename=ADAFACE_FILE,
                revision=ADAFACE_REVISION,
                local_dir=str(MODEL_ROOT / "adaface"),
            )
            adaface_provider = AdaFaceEmbeddingProvider(
                model_path=model_path,
                providers=resolve_providers(),
            )
        return adaface_provider


def get_face_parser():
    global face_parser
    with model_load_lock:
        if face_parser is None:
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(
                repo_id=BISENET_REPO,
                filename=BISENET_FILE,
                revision=BISENET_REVISION,
                local_dir=str(MODEL_ROOT / "face_parser"),
            )
            face_parser = OnnxFaceParser(
                model_path=model_path,
                input_size=(512, 512),
                color_order="rgb",
                num_labels=19,
                label_map=FACEFUSION_BISENET_LABEL_MAP,
                providers=resolve_providers(),
            )
        return face_parser


def get_flame_model():
    global flame_model
    with model_load_lock:
        if flame_model is None:
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(
                repo_id=FLAME_REPO,
                filename=FLAME_MODEL_FILE,
                revision=FLAME_REVISION,
                local_dir=str(MODEL_ROOT / "flame_source"),
            )
            landmark_path = hf_hub_download(
                repo_id=FLAME_LANDMARK_REPO,
                filename=FLAME_LANDMARK_FILE,
                revision=FLAME_LANDMARK_REVISION,
                local_dir=str(MODEL_ROOT / "flame_landmarks"),
            )
            converted = MODEL_ROOT / "flame" / "flame2020.npz"
            if not converted.is_file():
                converted.parent.mkdir(parents=True, exist_ok=True)
                convert_flame_pickle(
                    model_path,
                    converted,
                    landmark_embedding_path=landmark_path,
                )
            flame_model = FlameModel(converted)
        return flame_model


def get_iclight_refiner():
    global iclight_refiner
    _require_torch("IC-Light")
    with model_load_lock:
        if iclight_refiner is None:
            from huggingface_hub import hf_hub_download

            weights_path = hf_hub_download(
                repo_id=ICLIGHT_REPO,
                filename=ICLIGHT_FILE,
                revision=ICLIGHT_REVISION,
                local_dir=str(MODEL_ROOT / "iclight"),
            )
            pipeline = ICLightPipeline.from_pretrained(
                base_model=ICLIGHT_BASE_REPO,
                base_revision=ICLIGHT_BASE_REVISION,
                iclight_weights=weights_path,
                cache_dir=MODEL_ROOT / "hf_cache",
                device=_torch_device(),
            )
            iclight_refiner = FaceCropRefiner(
                ICLightRelighter(
                    pipeline=pipeline,
                    steps=4,
                    strength=0.35,
                ),
                crop_size=512,
            )
        return iclight_refiner


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------
def processing_options(
    camera_match,
    relight,
    blend_seams,
    frequency_separation=False,
    liveportrait=False,
    sdxl=False,
    iclight=False,
    temporal_stability=False,
):
    # Only one generative repaint per frame.  LivePortrait, IC-Light and SDXL
    # each repaint the face; stacking them makes the last stage render over the
    # previous stage's result.  Keep the first requested stage.
    generative = [
        name
        for name, enabled in (
            ("LivePortrait", liveportrait),
            ("IC-Light", iclight),
            ("SDXL-Turbo", sdxl),
        )
        if enabled
    ]
    if len(generative) > 1:
        keep = generative[0]
        print(
            "[pipeline] "
            + " + ".join(generative)
            + f" requested; keeping only {keep} (one generative repaint per frame)",
            flush=True,
        )
        liveportrait = liveportrait and keep == "LivePortrait"
        iclight = iclight and keep == "IC-Light"
        sdxl = sdxl and keep == "SDXL-Turbo"

    refiners = []
    if liveportrait:
        refiners.append(get_liveportrait_refiner())
    if iclight:
        refiners.append(get_iclight_refiner())
    if sdxl:
        refiners.append(get_sdxl_refiner())
    if relight:
        refiners.append(SphericalHarmonicsRelighter())
    if frequency_separation:
        refiners.append(FrequencySeparationRefiner())
    if camera_match:
        refiners.append(CameraMatcher())
    if temporal_stability:
        refiners.append(CrossFrameRefiner())
    seam_blender = PyramidBlender() if blend_seams else None
    return refiners or None, seam_blender


def prepare_source_face(source, additional_sources, adaface_check=False):
    faces = []
    images = []
    for view in [source, *additional_sources]:
        face = get_face_single(_face_detection_array(view))
        if face is not None:
            faces.append(face)
            images.append(np.asarray(view.convert("RGB")))
    if not faces:
        raise gr.Error("Mənbə şəkillərində üz tapılmadı.")
    if adaface_check and len(faces) > 1:
        provider = get_adaface_provider()
        embeddings = np.stack([provider.embed(image) for image in images])
        embeddings = embeddings / np.maximum(
            np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-9
        )
        keep = (embeddings @ embeddings[0]) >= 0.25
        if np.any(keep):
            faces = [face for face, kept in zip(faces, keep) if kept]
    return _fuse_source_faces(faces) if len(faces) > 1 else faces[0]


# ---------------------------------------------------------------------------
# Image swap
# ---------------------------------------------------------------------------
@gpu_call(duration=120)
def swap(
    model_name,
    pixel_boost,
    source,
    target,
    source_2,
    source_3,
    source_4,
    face_index,
    landmark_backend,
    camera_match,
    relight,
    blend_seams,
    frequency_separation,
    liveportrait,
    sdxl,
    iclight,
    adaface,
    occlusion,
    flame_geometry,
    flame_fit,
    geometry_strength,
    swap_mouth,
    nsfw_filter,
    consent,
    head_swap,
    head_strength,
):
    if not consent:
        raise gr.Error("Davam etmək üçün istifadə hüququnuz olduğunu təsdiqləyin.")
    if source is None or target is None:
        raise gr.Error("Hər iki şəkli yükləyin.")

    if flame_geometry and flame_fit is not None:
        fit_path = getattr(flame_fit, "name", flame_fit)
        fit = FlameFit.from_file(fit_path)
        target_face = get_face_single(
            _face_detection_array(target), int(face_index)
        )
        if target_face is None:
            raise gr.Error("FLAME həndəsəsi üçün hədəf üz tapılmadı.")
        target_points = landmark_68(
            target_face,
            _face_detection_array(target),
            backend=landmark_backend,
        )
        warped_rgb, _ = retarget_image_to_flame(
            np.asarray(target.convert("RGB")),
            target_points,
            get_flame_model(),
            fit,
            strength=float(geometry_strength),
        )
        target = Image.fromarray(warped_rgb)

    additional_sources = extra_views(source_2, source_3, source_4)
    source_face = prepare_source_face(source, additional_sources, adaface)
    refiners, seam_blender = processing_options(
        camera_match,
        relight,
        blend_seams,
        frequency_separation,
        liveportrait,
        sdxl,
        iclight,
    )
    result = swap_face(
        source,
        target,
        model=None,
        swapper=get_hyperswap(model_name, pixel_boost),
        faces_index={int(face_index)},
        source_face=source_face,
        face_parser=get_face_parser() if occlusion else None,
        refiner=refiners,
        seam_blender=seam_blender,
        landmark_provider=get_landmark_provider(landmark_backend),
        include_lips=bool(swap_mouth),
        # Mouth *expression* is always protected (open lips + teeth come
        # from the target).  ``swap_mouth`` only decides whether the lips
        # themselves stay swapped when the target mouth is closed.
        preserve_mouth=True,
        nsfw_check=bool(nsfw_filter),
        include_head=bool(head_swap),
        head_strength=float(head_strength),
    )
    if result.path is None:
        raise gr.Error("Şəkil emal edilə bilmədi.")

    try:
        with Image.open(result.path) as output:
            return output.copy()
    finally:
        os.unlink(result.path)


# ---------------------------------------------------------------------------
# Video swap
# ---------------------------------------------------------------------------
@gpu_call(duration=120)
def swap_video(
    model_name,
    pixel_boost,
    source,
    target_video,
    source_2,
    source_3,
    source_4,
    face_index,
    landmark_backend,
    camera_match,
    relight,
    blend_seams,
    frequency_separation,
    liveportrait,
    sdxl,
    iclight,
    adaface,
    occlusion,
    flame_geometry,
    flame_fit,
    geometry_strength,
    temporal_stability,
    stabilize_landmarks,
    swap_mouth,
    nsfw_filter,
    consent,
    head_swap,
    head_strength,
    progress=gr.Progress(),
):
    if not consent:
        raise gr.Error("Davam etmək üçün istifadə hüququnuz olduğunu təsdiqləyin.")
    if source is None or target_video is None:
        raise gr.Error("Üz şəklini və hədəf videonu yükləyin.")

    capture = cv2.VideoCapture(target_video)
    if not capture.isOpened():
        capture.release()
        raise gr.Error("Video açıla bilmədi.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise gr.Error("Videonun texniki məlumatlarını oxumaq mümkün olmadı.")
    # Video uzunluğuna limit yoxdur: bütün kadrlar emal olunur.

    output_path = None
    output_ready = False
    writer = None
    try:
        additional_sources = extra_views(source_2, source_3, source_4)
        source_face = prepare_source_face(source, additional_sources, adaface)
        refiners, seam_blender = processing_options(
            camera_match,
            relight,
            blend_seams,
            frequency_separation,
            liveportrait,
            sdxl,
            iclight,
            temporal_stability,
        )
        swapper = get_hyperswap(model_name, pixel_boost)
        landmark_provider = get_landmark_provider(landmark_backend)
        landmark_smoother = (
            LandmarkSmoother(fps=float(fps)) if stabilize_landmarks else None
        )
        parser = get_face_parser() if occlusion else None
        flame = None
        fit = None
        if flame_geometry and flame_fit is not None:
            fit_path = getattr(flame_fit, "name", flame_fit)
            fit = FlameFit.from_file(fit_path)
            flame = get_flame_model()

        with tempfile.TemporaryDirectory() as work_dir:
            silent_video = os.path.join(work_dir, "silent.mp4")
            writer = cv2.VideoWriter(
                silent_video,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                raise gr.Error("Video çıxışını yaratmaq mümkün olmadı.")

            try:
                for index in range(frame_count):
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if index == 0 and nsfw_filter:
                        # One check for the whole clip.
                        if is_nsfw(
                            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        ):
                            raise gr.Error(
                                "NSFW filtri videonu işarələdi. Filtri "
                                "söndürüb yenidən cəhd edin."
                            )
                    if fit is not None:
                        target_face = get_face_single(frame, int(face_index))
                        if target_face is not None:
                            target_points = landmark_68(
                                target_face, frame, backend=landmark_backend
                            )
                            warped_rgb, _ = retarget_image_to_flame(
                                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                target_points,
                                flame,
                                fit,
                                strength=float(geometry_strength),
                            )
                            frame = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2BGR)
                    frame_image = Image.fromarray(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    )
                    result = swap_face(
                        source,
                        frame_image,
                        model=None,
                        swapper=swapper,
                        faces_index={int(face_index)},
                        source_face=source_face,
                        face_parser=parser,
                        refiner=refiners,
                        seam_blender=seam_blender,
                        landmark_provider=landmark_provider,
                        landmark_smoother=landmark_smoother,
                        include_lips=bool(swap_mouth),
                        preserve_mouth=True,
                        # The clip is checked once (first frame) above.
                        nsfw_check=False,
                        include_head=bool(head_swap),
                        head_strength=float(head_strength),
                    )
                    if result.path is not None:
                        try:
                            with Image.open(result.path) as swapped:
                                frame = cv2.cvtColor(
                                    np.array(swapped.convert("RGB")),
                                    cv2.COLOR_RGB2BGR,
                                )
                        finally:
                            os.unlink(result.path)
                    writer.write(frame)
                    progress(
                        (index + 1) / frame_count,
                        desc=f"Video emal olunur: {index + 1}/{frame_count}",
                    )
            finally:
                capture.release()
                writer.release()
                writer = None

            with tempfile.NamedTemporaryFile(
                suffix=".mp4", delete=False
            ) as output_file:
                output_path = output_file.name

            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    silent_video,
                    "-i",
                    target_video,
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "23",
                    "-c:a",
                    "aac",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    output_path,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        output_ready = True
        return output_path
    except subprocess.CalledProcessError as exc:
        raise gr.Error("Video faylını yekunlaşdırmaq mümkün olmadı.") from exc
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not output_ready and output_path and os.path.exists(output_path):
            os.unlink(output_path)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def build_demo():
    with gr.Blocks(title="RoopBoost") as demo:
        gr.Markdown(
            "# RoopBoost\n"
            "Yalnız istifadəsinə icazəniz olan şəxslərdən istifadə edin. "
            "Video uzunluğuna limit qoyulmayıb. "
            "HyperSwap, FAN, AdaFace, BiSeNet, FLAME, IC-Light və SDXL-Turbo "
            "çəkiləri ilk istifadədə endirilir; LivePortrait ayrıca yüklənir."
        )
        if not TORCH_STAGES:
            gr.Markdown(
                "> **Qeyd:** SDXL-Turbo və IC-Light söndürülüb. Onları aktiv "
                "etmək üçün `requirements.txt` faylına `torch`, `diffusers`, "
                "`transformers` və `accelerate` əlavə edin (GPU tövsiyə olunur)."
            )
        with gr.Row():
            model_name = gr.Dropdown(
                choices=list(HYPERSWAP_MODELS),
                value="hyperswap_1a_256",
                label="Əsas face-swap modeli",
            )
            pixel_boost = gr.Dropdown(
                choices=[
                    ("256 × 256 — 1 phase (sürətli)", 256),
                    ("512 × 512 — 2×2 phase (tövsiyə)", 512),
                    ("768 × 768 — 3×3 phase (ağır)", 768),
                    ("1024 × 1024 — 4×4 phase (ən ağır)", 1024),
                ],
                value=256,
                label="HyperSwap pixel boost",
            )
        gr.Markdown(
            "**Pixel boost:** 512+ daha detallıdır, lakin video üçün 256 daha "
            "sabitdir. Titrəmə görsəniz 256 seçin; video tabında "
            "«Landmark titrəməsini azalt» və «Kadrlar arası sabitlik» "
            "seçimlərini aktiv saxlayın."
        )
        source = gr.Image(type="pil", label="Mənbə üz şəkli")
        with gr.Accordion("Əlavə mənbə baxışları (eyni şəxs)", open=False):
            with gr.Row():
                source_2 = gr.Image(type="pil", label="Mənbə 2")
                source_3 = gr.Image(type="pil", label="Mənbə 3")
                source_4 = gr.Image(type="pil", label="Mənbə 4")
        with gr.Row():
            camera_match = gr.Checkbox(
                label="Kamera bulanıqlığını və dənələnməni uyğunlaşdır"
            )
            relight = gr.Checkbox(label="İşıqlandırmanı uyğunlaşdır")
            blend_seams = gr.Checkbox(label="Kənarları çoxzolaqlı qarışdır")
            frequency_separation = gr.Checkbox(
                label="Dəri teksturasını frequency separation ilə uyğunlaşdır"
            )
            swap_mouth = gr.Checkbox(
                label=(
                    "Ağız və dodaqları da swap et (açıq ağız hərəkəti həmişə "
                    "hədəfdən götürülür)"
                ),
                value=False,
            )
            head_swap = gr.Checkbox(
                label=(
                    "Baş dəyişmə: saç, qulaq və baş konturu mənbədən "
                    "götürülsün (üz mimikası hədəfdə qalır)"
                ),
                value=False,
            )
            head_strength = gr.Slider(
                0.0, 1.0, value=1.0, step=0.05, label="Baş dəyişmə gücü"
            )
        with gr.Accordion("68 nöqtəli landmark / kəskin bucaqlar", open=False):
            landmark_backend = gr.Dropdown(
                choices=[
                    (
                        "Avtomatik — InsightFace 1k3d68 / FaceFusion FAN",
                        "auto",
                    ),
                    (
                        "HRFFA ViT-T 256 — kəskin bucaqlar (34 MB, tövsiyə)",
                        "hrffa_vitt_256",
                    ),
                    (
                        "HRFFA ViT-L 320 — maksimum dəqiqlik (1.2 GB)",
                        "hrffa_vitl_320",
                    ),
                    (
                        "HRFFA HGNetV2 256 — sürətli (6.6 MB)",
                        "hrffa_hg0_256",
                    ),
                    (
                        "HRFFA ViT-T 96 — ən sürətli (34 MB)",
                        "hrffa_vitt_096",
                    ),
                ],
                value="auto",
                label="68 nöqtəli üz landmark modeli",
            )
        with gr.Accordion("Əlavə GPU modelləri (ilk istifadədə yüklənir)", open=False):
            with gr.Row():
                liveportrait = gr.Checkbox(
                    label="LivePortrait: hədəfin mimika və baş hərəkəti",
                    interactive=TORCH_STAGES,
                )
                sdxl = gr.Checkbox(
                    label="SDXL-Turbo: üz crop keyfiyyət refiner-i",
                    interactive=TORCH_STAGES,
                )
                iclight = gr.Checkbox(
                    label="IC-Light: neyral işıqlandırma",
                    interactive=TORCH_STAGES,
                )
            with gr.Row():
                adaface = gr.Checkbox(
                    label="AdaFace: çoxmənbə uyğunluğunu yoxla"
                )
                occlusion = gr.Checkbox(
                    label="BiSeNet: saç / eynək / papaq oklüziyasını qoru"
                )
        with gr.Accordion("FLAME həndəsə (isteğe bağlı)", open=False):
            with gr.Row():
                flame_geometry = gr.Checkbox(
                    label="FLAME fit ilə hədəf həndəsəsini uyğunlaşdır"
                )
                geometry_strength = gr.Slider(
                    0.0,
                    1.0,
                    value=0.35,
                    step=0.05,
                    label="Həndəsə gücü",
                )
            flame_fit = gr.File(
                label="FLAME fit (.npz / .json)",
                file_types=[".npz", ".json"],
            )
        consent = gr.Checkbox(
            label="Bu şəkil və videodan istifadə etməyə icazəm var",
            value=False,
        )
        nsfw_filter = gr.Checkbox(
            label="NSFW filtri (eksplicit məzmunu blokla) — istəyə bağlı",
            value=False,
        )
        with gr.Tabs():
            with gr.Tab("Şəkil"):
                target = gr.Image(type="pil", label="Hədəf şəkil")
                face_index = gr.Slider(
                    0, 10, value=0, step=1, label="Hədəfdəki üz indeksi"
                )
                submit = gr.Button("Şəkli emal et", variant="primary")
                output = gr.Image(type="pil", label="Nəticə")
                submit.click(
                    swap,
                    inputs=[
                        model_name,
                        pixel_boost,
                        source,
                        target,
                        source_2,
                        source_3,
                        source_4,
                        face_index,
                        landmark_backend,
                        camera_match,
                        relight,
                        blend_seams,
                        frequency_separation,
                        liveportrait,
                        sdxl,
                        iclight,
                        adaface,
                        occlusion,
                        flame_geometry,
                        flame_fit,
                        geometry_strength,
                        swap_mouth,
                        nsfw_filter,
                        consent,
                        head_swap,
                        head_strength,
                    ],
                    outputs=output,
                )
            with gr.Tab("Video"):
                target_video = gr.Video(sources=["upload"], label="Hədəf video")
                video_face_index = gr.Slider(
                    0, 10, value=0, step=1, label="Videodakı üz indeksi"
                )
                video_submit = gr.Button("Videonu emal et", variant="primary")
                video_output = gr.Video(label="Nəticə video")
                with gr.Row():
                    temporal_stability = gr.Checkbox(
                        label="Kadrlar arası sabitlik (optik axın)"
                    )
                    stabilize_landmarks = gr.Checkbox(
                        label="Landmark titrəməsini azalt (video, tövsiyə)",
                        value=True,
                    )
                video_submit.click(
                    swap_video,
                    inputs=[
                        model_name,
                        pixel_boost,
                        source,
                        target_video,
                        source_2,
                        source_3,
                        source_4,
                        video_face_index,
                        landmark_backend,
                        camera_match,
                        relight,
                        blend_seams,
                        frequency_separation,
                        liveportrait,
                        sdxl,
                        iclight,
                        adaface,
                        occlusion,
                        flame_geometry,
                        flame_fit,
                        geometry_strength,
                        temporal_stability,
                        stabilize_landmarks,
                        swap_mouth,
                        nsfw_filter,
                        consent,
                        head_swap,
                        head_strength,
                    ],
                    outputs=video_output,
                )
    return demo


print(f"[roopboost] {describe_onnx_runtime()}", flush=True)

demo = build_demo()
demo.queue(max_size=8)

if os.environ.get("ROOP_SKIP_LAUNCH") != "1":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        show_error=True,
    )
