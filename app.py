"""RoopBoost -- Hugging Face Space front-end (Gradio SDK, no Dockerfile).

This is a port of ``modal_app.py``: the same swap pipeline, models and UI, but
without Modal, without hardcoded ``/root/...`` paths and without a Dockerfile.
Hugging Face runs ``python app.py`` inside a Gradio Space and installs
``requirements.txt`` / ``packages.txt`` for us.

Models are downloaded on first use (lazily) into ``ROOP_MODEL_ROOT``:

* ``/data/roopboost-models`` when the Space has persistent storage,
* ``./models`` otherwise.

The torch-based stages (SDXL-Turbo, IC-Light) run when ``torch`` and
``diffusers`` are installed -- ``requirements.txt`` pins them.

Çətin bucaqlar: ``scripts.swapper.get_face_single`` profil üzləri aynalama və
fırlatma ilə tapır, FLAME mesh-i isə həmin üzün baş bucağı ilə proyeksiya
olunur (``scripts.flame_identity.flame_fit``).

Run locally::

    pip install -r requirements.txt
    python app.py
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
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



def _ensure_scripts_package() -> Path:
    """``scripts/`` paketinin mövcudluğunu təmin et.

    Hugging Face Space repo-sunda bəzən yalnız ``app.py`` olur (``scripts/``
    qovluğu unudulur) və import ``ModuleNotFoundError`` verir. Bu halda
    skriptlər GitHub-dakı ``hf-space`` budağından bir dəfə endirilib müvəqqəti
    qovluğa açılır. ``ROOP_SCRIPTS_URL`` ilə başqa mənbə də göstərmək olar.
    """
    import sys
    import tarfile
    import urllib.request

    local = ROOT / "scripts" / "swapper.py"
    if local.is_file():
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        return ROOT

    target = Path(tempfile.gettempdir()) / "roopboost-src"
    if (target / "scripts" / "swapper.py").is_file():
        sys.path.insert(0, str(target))
        return target

    url = os.environ.get(
        "ROOP_SCRIPTS_URL",
        "https://codeload.github.com/Elsen001/roopBoost/tar.gz/refs/heads/hf-space",
    )
    print(f"[roopboost] scripts/ tapılmadı — endirilir: {url}", flush=True)
    target.mkdir(parents=True, exist_ok=True)
    archive_path = target / "source.tar.gz"
    with urllib.request.urlopen(url, timeout=300) as response, open(
        archive_path, "wb"
    ) as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = []
        for member in archive.getmembers():
            if ".." in Path(member.name).parts:
                continue
            if "/scripts" in member.name:
                members.append(member)
        archive.extractall(target, members=members)
    archive_path.unlink(missing_ok=True)

    for candidate in sorted(target.iterdir()):
        if (candidate / "scripts" / "swapper.py").is_file():
            sys.path.insert(0, str(candidate))
            return candidate
    raise RuntimeError(
        "scripts/ paketi endirilə bilmədi; ROOP_SCRIPTS_URL dəyişənini yoxlayın"
    )


_ensure_scripts_package()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from scripts.swapper import (  # noqa: E402
    _face_detection_array,
    _fuse_source_faces,
    get_face_single,
    identity_transfer_score,
    swap_face,
)

MAX_VIDEO_SECONDS = int(os.environ.get("ROOP_MAX_VIDEO_SECONDS", "15"))

HYPERSWAP_REPO = "facefusion/models-3.3.0"
HYPERSWAP_REVISION = "6271ab1c4619ceb2e534d65e0ec973f22a9aec38"
HYPERSWAP_MODELS = (
    "hyperswap_1a_256",
    "hyperswap_1b_256",
    "hyperswap_1c_256",
)
LANDMARK_REPO = "facefusion/models-3.0.0"
LANDMARK_REVISION = "728b9659bd9691bf32cbf7f61af478d94b7ba81e"
SDXL_REPO = "stabilityai/sdxl-turbo"
SDXL_REVISION = "71153311d3dbb46851df1931d3ca6e939de83304"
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


# ---------------------------------------------------------------------------
# Hardware: what this Space actually has.
# ---------------------------------------------------------------------------
def _onnx_providers():
    try:
        import onnxruntime

        available = onnxruntime.get_available_providers()
    except Exception:
        return ("CPUExecutionProvider",)
    if "CUDAExecutionProvider" in available:
        return ("CUDAExecutionProvider", "CPUExecutionProvider")
    return ("CPUExecutionProvider",)


PROVIDERS = _onnx_providers()

try:  # optional: only the diffusion refiners need torch
    import diffusers  # noqa: F401
    import torch

    TORCH_STAGES = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:  # pragma: no cover - CPU-only Space
    TORCH_STAGES = False
    DEVICE = "cpu"

# ---------------------------------------------------------------------------
# ZeroGPU: HF-in "zero-a10g" aparatı GPU-nu yalnız @spaces.GPU ilə işarələnmiş
# funksiya daxilində verir. Dekorator mütləq Gradio-nun qeydiyyata aldığı
# handler-in üstündə olmalıdır (ZeroGPU yoxlaması yalnız həmin funksiyalara
# baxır). Adi GPU-da (t4-small) və lokalda dekorator heç nə etmir.
def gpu_call(duration: int = 120):
    if _spaces is None:
        return lambda fn: fn
    return _spaces.GPU(duration=duration)


# ---------------------------------------------------------------------------
# Lazily loaded models (one instance per process).
# ---------------------------------------------------------------------------
model_load_lock = threading.RLock()
hyperswap_models = {}
landmark_provider = None
adaface_provider = None
face_parser = None
flame_model = None
sdxl_refiner = None
iclight_refiner = None


def extra_views(*views):
    return [view for view in views if view is not None]


def _require_torch(stage):
    if not TORCH_STAGES:
        raise gr.Error(
            f"{stage} üçün torch və diffusers lazımdır. "
            "requirements.txt faylına əlavə edib Space-i yenidən başladın."
        )


def get_hyperswap(model_name):
    if model_name not in HYPERSWAP_MODELS:
        raise ValueError(f"Unsupported HyperSwap model: {model_name}")
    with model_load_lock:
        if model_name not in hyperswap_models:
            from huggingface_hub import hf_hub_download
            from scripts.flame_identity.hyperswap import HyperSwap256

            model_path = hf_hub_download(
                repo_id=HYPERSWAP_REPO,
                filename=f"{model_name}.onnx",
                revision=HYPERSWAP_REVISION,
                local_dir=str(MODEL_ROOT / "hyperswap"),
            )
            hyperswap_models[model_name] = HyperSwap256(
                model_path=model_path,
                providers=PROVIDERS,
            )
        return hyperswap_models[model_name]


def get_landmark_provider():
    global landmark_provider
    with model_load_lock:
        if landmark_provider is None:
            from huggingface_hub import hf_hub_download
            from scripts.flame_identity.extractors import (
                FaceFusion68LandmarkProvider,
            )

            model_path = hf_hub_download(
                repo_id=LANDMARK_REPO,
                filename="fan_68_5.onnx",
                revision=LANDMARK_REVISION,
                local_dir=str(MODEL_ROOT / "landmarks"),
            )
            landmark_provider = FaceFusion68LandmarkProvider(
                model_path=model_path,
                providers=PROVIDERS,
            )
        return landmark_provider


def get_adaface_provider():
    global adaface_provider
    with model_load_lock:
        if adaface_provider is None:
            from huggingface_hub import hf_hub_download
            from scripts.flame_identity.extractors import AdaFaceEmbeddingProvider

            model_path = hf_hub_download(
                repo_id=ADAFACE_REPO,
                filename=ADAFACE_FILE,
                revision=ADAFACE_REVISION,
                local_dir=str(MODEL_ROOT / "adaface"),
            )
            adaface_provider = AdaFaceEmbeddingProvider(
                model_path=model_path,
                providers=PROVIDERS,
            )
        return adaface_provider


def get_face_parser():
    global face_parser
    with model_load_lock:
        if face_parser is None:
            from huggingface_hub import hf_hub_download
            from scripts.flame_identity.parsing import (
                FACEFUSION_BISENET_LABEL_MAP,
                OnnxFaceParser,
            )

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
                providers=PROVIDERS,
            )
        return face_parser


def apply_flame_geometry(rgb, points68, fit_path=None, strength=0.35):
    """Hədəf üzünü FLAME mesh-inə görə düzəlt (həndəsə + baş bucağı).

    ``fit_path`` verilməzsə β əmsalları və baş bucağı şəkildən avtomatik
    hesablanır — istifadəçinin əvvəlcədən fit faylı hazırlaması lazım deyil.
    """
    from scripts.flame_identity.flame import FlameFit
    from scripts.flame_identity.flame_fit import estimate_head_pose, fit_flame_identity
    from scripts.flame_identity.flame_warp import retarget_image_to_flame

    model = get_flame_model()
    if fit_path:
        fit = FlameFit.from_file(fit_path)
        yaw, pitch, roll, _ = estimate_head_pose(points68, model=model)
    else:
        fitted = fit_flame_identity(model, points68)
        fit = fitted.fit
        yaw, pitch, roll = fitted.yaw, fitted.pitch, fitted.roll
    warped, _ = retarget_image_to_flame(
        rgb,
        points68,
        model,
        fit,
        strength=float(strength),
        yaw=float(yaw),
        pitch=float(pitch),
        roll=float(roll),
    )
    return warped


def get_flame_model():
    global flame_model
    with model_load_lock:
        if flame_model is None:
            from huggingface_hub import hf_hub_download
            from scripts.flame_identity.flame import (
                FlameModel,
                convert_flame_pickle,
            )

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


def get_sdxl_refiner():
    global sdxl_refiner
    _require_torch("SDXL-Turbo")
    with model_load_lock:
        if sdxl_refiner is None:
            from scripts.flame_identity.refine import (
                FaceCropRefiner,
                SDXLTurboRefiner,
            )

            sdxl_refiner = FaceCropRefiner(
                SDXLTurboRefiner.from_pretrained(
                    model_id=SDXL_REPO,
                    revision=SDXL_REVISION,
                    cache_dir=str(MODEL_ROOT / "hf_cache"),
                    device=DEVICE,
                ),
                crop_size=512,
            )
        return sdxl_refiner


def get_iclight_refiner():
    global iclight_refiner
    _require_torch("IC-Light")
    with model_load_lock:
        if iclight_refiner is None:
            from huggingface_hub import hf_hub_download
            from scripts.flame_identity.iclight import ICLightPipeline
            from scripts.flame_identity.refine import FaceCropRefiner
            from scripts.flame_identity.relight import ICLightRelighter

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
                device=DEVICE,
            )
            iclight_refiner = FaceCropRefiner(
                ICLightRelighter(pipeline=pipeline, steps=4, strength=0.35),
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
    sdxl=False,
    iclight=False,
    temporal_stability=False,
):
    from scripts.flame_identity.blending import PyramidBlender
    from scripts.flame_identity.camera import CameraMatcher
    from scripts.flame_identity.frequency import FrequencySeparationRefiner
    from scripts.flame_identity.relight import SphericalHarmonicsRelighter
    from scripts.flame_identity.temporal import CrossFrameRefiner

    refiners = []
    if camera_match:
        refiners.append(CameraMatcher())
    if relight:
        refiners.append(SphericalHarmonicsRelighter())
    if iclight:
        refiners.append(get_iclight_refiner())
    if frequency_separation:
        refiners.append(FrequencySeparationRefiner())
    if temporal_stability:
        refiners.append(CrossFrameRefiner())
    if sdxl:
        refiners.append(get_sdxl_refiner())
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
    source,
    target,
    source_2,
    source_3,
    source_4,
    face_index,
    camera_match,
    relight,
    blend_seams,
    frequency_separation,
    sdxl,
    iclight,
    adaface,
    occlusion,
    flame_geometry,
    flame_fit,
    geometry_strength,
    consent,
):
    if not consent:
        raise gr.Error("Davam etmək üçün istifadə hüququnuz olduğunu təsdiqləyin.")
    if source is None or target is None:
        raise gr.Error("Hər iki şəkli yükləyin.")

    if flame_geometry:
        target_face = get_face_single(
            _face_detection_array(target), int(face_index)
        )
        if target_face is None:
            raise gr.Error("FLAME həndəsəsi üçün hədəf üz tapılmadı.")
        target_points = get_landmark_provider().predict(target_face.kps)
        fit_path = (
            None if flame_fit is None else getattr(flame_fit, "name", flame_fit)
        )
        target = Image.fromarray(
            apply_flame_geometry(
                np.asarray(target.convert("RGB")),
                target_points,
                fit_path,
                float(geometry_strength),
            )
        )

    additional_sources = extra_views(source_2, source_3, source_4)
    source_face = prepare_source_face(source, additional_sources, adaface)
    refiners, seam_blender = processing_options(
        camera_match,
        relight,
        blend_seams,
        frequency_separation,
        sdxl,
        iclight,
    )
    result = swap_face(
        source,
        target,
        model=None,
        swapper=get_hyperswap(model_name),
        faces_index={int(face_index)},
        source_face=source_face,
        face_parser=get_face_parser() if occlusion else None,
        refiner=refiners,
        seam_blender=seam_blender,
        landmark_provider=get_landmark_provider(),
    )
    if result.path is None:
        raise gr.Error("Şəkil emal edilə bilmədi.")

    with Image.open(result.path) as output:
        swapped = output.copy()
    os.unlink(result.path)

    # Səssiz "heç nə dəyişmədi" halını izah et: 256 modelləri istifadəsiz
    # mənbə embedding-ində hədəf üzü olduğu kimi qaytarır.
    score = identity_transfer_score(source_face, swapped, target)
    print(
        "[swap-check] identity=" + (str(score) if score else "n/a")
        + f" sdxl={bool(sdxl)} iclight={bool(iclight)} adaface={bool(adaface)}"
        + f" occlusion={bool(occlusion)} flame={bool(flame_geometry)}",
        flush=True,
    )
    if score is not None:
        cos_source, cos_target = score
        if cos_source < 0.35 and cos_target - cos_source > 0.15:
            raise gr.Error(
                "Nəticə hədəf şəkildəki üzdən fərqlənmədi (mənbə üzü ilə "
                f"oxşarlıq {cos_source:.2f}, hədəf üzü ilə {cos_target:.2f}). "
                "Səbəb adətən profil bucaqlı mənbə şəklidir: 90° profildə üzün "
                "identiklik vektoru zəif oxunur və model hədəf üzü olduğu kimi "
                "qaytarır. Frontal (kameraya baxan) mənbə şəkli yükləyin və ya "
                "«Əlavə mənbə baxışları» bölməsinə bir frontal şəkil əlavə edin."
            )

    return swapped


# ---------------------------------------------------------------------------
# Video swap
# ---------------------------------------------------------------------------
@gpu_call(duration=120)
def swap_video(
    model_name,
    source,
    target_video,
    source_2,
    source_3,
    source_4,
    face_index,
    camera_match,
    relight,
    blend_seams,
    frequency_separation,
    sdxl,
    iclight,
    adaface,
    occlusion,
    flame_geometry,
    flame_fit,
    geometry_strength,
    temporal_stability,
    consent,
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
    if frame_count / fps > MAX_VIDEO_SECONDS:
        capture.release()
        raise gr.Error(f"Video ən çox {MAX_VIDEO_SECONDS} saniyə ola bilər.")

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
            sdxl,
            iclight,
            temporal_stability,
        )
        swapper = get_hyperswap(model_name)
        landmark_provider = get_landmark_provider()
        parser = get_face_parser() if occlusion else None
        fit_path = None
        if flame_geometry:
            fit_path = (
                None
                if flame_fit is None
                else getattr(flame_fit, "name", flame_fit)
            )
            get_flame_model()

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
                    if flame_geometry:
                        target_face = get_face_single(frame, int(face_index))
                        if target_face is not None:
                            target_points = landmark_provider.predict(
                                target_face.kps
                            )
                            warped_rgb = apply_flame_geometry(
                                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                target_points,
                                fit_path,
                                float(geometry_strength),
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
            f"Video limiti: {MAX_VIDEO_SECONDS} saniyə. "
                            "HyperSwap, FAN, AdaFace, BiSeNet, FLAME, IC-Light və SDXL-Turbo "
            "çəkiləri ilk istifadədə endirilir. Modellər yalnız ilk istifadədə "
            "yükləndiyi üçün ilk əməliyyat daha uzun çəkə bilər."
        )
        if not TORCH_STAGES:
            gr.Markdown(
                "> **Qeyd:** SDXL-Turbo və IC-Light söndürülüb. Onları aktiv "
                "etmək üçün `requirements.txt` faylına `torch`, `diffusers`, "
                "`transformers` və `accelerate` əlavə edin (GPU tövsiyə olunur)."
            )
        model_name = gr.Dropdown(
            choices=list(HYPERSWAP_MODELS),
            value="hyperswap_1a_256",
            label="Əsas face-swap modeli",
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
        with gr.Accordion("Əlavə GPU modelləri (ilk istifadədə yüklənir)", open=False):
            with gr.Row():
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
        with gr.Accordion(
            "FLAME həndəsə (isteğe bağlı) — çətin bucaqlar üçün 3D mesh",
            open=False,
        ):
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
                label=(
                    "FLAME fit (.npz / .json) — boş buraxsanız β və baş bucağı "
                    "şəkildən avtomatik hesablanır"
                ),
                file_types=[".npz", ".json"],
            )
        consent = gr.Checkbox(
            label="Bu şəkil və videodan istifadə etməyə icazəm var",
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
                        source,
                        target,
                        source_2,
                        source_3,
                        source_4,
                        face_index,
                        camera_match,
                        relight,
                        blend_seams,
                        frequency_separation,
                        sdxl,
                        iclight,
                        adaface,
                        occlusion,
                        flame_geometry,
                        flame_fit,
                        geometry_strength,
                        consent,
                    ],
                    outputs=output,
                )
            with gr.Tab("Video"):
                target_video = gr.Video(
                    sources=["upload"], label="Hədəf video"
                )
                video_face_index = gr.Slider(
                    0, 10, value=0, step=1, label="Videodakı üz indeksi"
                )
                video_submit = gr.Button("Videonu emal et", variant="primary")
                video_output = gr.Video(label="Nəticə video")
                temporal_stability = gr.Checkbox(
                    label="Kadrlar arası sabitlik (optik axın)"
                )
                video_submit.click(
                    swap_video,
                    inputs=[
                        model_name,
                        source,
                        target_video,
                        source_2,
                        source_3,
                        source_4,
                        video_face_index,
                        camera_match,
                        relight,
                        blend_seams,
                        frequency_separation,
                        sdxl,
                        iclight,
                        adaface,
                        occlusion,
                        flame_geometry,
                        flame_fit,
                        geometry_strength,
                        temporal_stability,
                        consent,
                    ],
                    outputs=video_output,
                )
    return demo


demo = build_demo()
demo.queue(max_size=8)

if os.environ.get("ROOP_SKIP_LAUNCH") != "1":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        show_error=True,
    )
