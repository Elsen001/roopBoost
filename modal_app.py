import os
import subprocess
import tempfile
import threading
from pathlib import Path

import modal


MODEL_ROOT = "/root/roopboost/models"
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
# ArcFace embedding the swapper already computes, so the repaint cannot quietly
# drift to the target identity (or to a generic face).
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

# PINTO0309/HRFFA: high-angle robust 68-point face alignment.  The models are
# trained on whole-head crops (360° roll, ±90° yaw, extreme pitch) and are a
# drop-in replacement for the detector's frontal 68-point regressor.
# Code: MIT.  Weights: see the repository's weights release / licence notes.
HRFFA_RELEASE_URL = (
    "https://github.com/PINTO0309/High-Angle_Robust_Fast_FaceAlignment/"
    "releases/download/weights"
)
HRFFA_MODELS = {
    # Best student accuracy (WFLW pose NME 5.64) at 12.4 ms CPU / 34 MB.
    "hrffa_vitt_256": {
        "file": "hrffa_vitt_ibug68_1x3x256x256.onnx",
        "input_size": 256,
        "input_norm": "center05",
    },
    # Teacher: highest accuracy (pose NME 2.54) but 1.17 GB / 520 ms CPU.
    "hrffa_vitl_320": {
        "file": "hrffa_vitl_ibug68_1x3x320x320.onnx",
        "input_size": 320,
        "input_norm": "imagenet",
    },
    # Light CNN student: 6.6 MB / 5.2 ms CPU, lower accuracy.
    "hrffa_hg0_256": {
        "file": "hrffa_hg0_ibug68_1x3x256x256.onnx",
        "input_size": 256,
        "input_norm": "center05",
    },
    # 96px ViT student: 4.6 ms CPU, noticeably weaker on motion blur.
    "hrffa_vitt_096": {
        "file": "hrffa_vitt_ibug68_1x3x96x96.onnx",
        "input_size": 96,
        "input_norm": "center05",
    },
}
# Keep the first-use/cold-start download small; the 1.17 GB teacher is fetched
# only when the user explicitly selects it.
HRFFA_PREFETCH = ("hrffa_vitt_256", "hrffa_hg0_256", "hrffa_vitt_096")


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
    print(f"[hrffa] cached {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True)
    return target

app = modal.App("roopboost-private")
model_volume = modal.Volume.from_name(
    "roopboost-models", create_if_missing=True
)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "build-essential",
        "curl",
        "ffmpeg",
        "git",
        "libgl1",
        "libglib2.0-0",
    )
    .pip_install(
        "numpy==1.26.4",
        "huggingface_hub<1.0",
        "pydantic<2.11",
        "fastapi==0.115.5",
        "starlette==0.41.3",
        "cython",
        "onnx==1.16.1",
        "onnxruntime-gpu==1.19.2",
        "opencv-python==4.10.0.84",
        "insightface==0.7.3",
        "ifnude",
        "gradio==4.44.1",
        "torch==2.4.0",
        "torchvision==0.19.0",
        "diffusers>=0.37,<1.0",
        "transformers>=4.49,<5",
        "accelerate>=0.33,<1.0",
        "safetensors",
        "sentencepiece",
        "peft>=0.15",
        "bitsandbytes>=0.46",
        "pyyaml==6.0.1",
        "scipy==1.13.1",
        "imageio==2.34.2",
        "lmdb==1.4.1",
        "tqdm==4.66.4",
        "rich==13.7.1",
        "ffmpeg-python==0.2.0",
        "scikit-image==0.24.0",
        "albumentations==1.4.10",
        "albucore==0.0.16",
        "matplotlib==3.9.0",
        "tyro==0.8.5",
        "pykalman==0.9.7",
        "pillow>=10.2.0",
    )
    .run_commands(
        "git init /opt/LivePortrait",
        "git -C /opt/LivePortrait remote add origin https://github.com/KwaiVGI/LivePortrait.git",
        "git -C /opt/LivePortrait fetch --depth 1 origin 9b294b3d0536135442ea73cb01e6cb3ca7029dd3",
        "git -C /opt/LivePortrait checkout FETCH_HEAD",
    )
    .env(
        {
            "PYTHONPATH": "/root/roopboost:/opt/LivePortrait",
            "HF_HOME": f"{MODEL_ROOT}/hf_cache",
            "TRANSFORMERS_CACHE": f"{MODEL_ROOT}/hf_cache",
            "INSIGHTFACE_HOME": f"{MODEL_ROOT}/insightface",
        }
    )
    .add_local_dir("scripts", remote_path="/root/roopboost/scripts")
)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    # Uzun videolar üçün: 15 saniyə limiti götürüldü, ona görə 30 dəqiqəlik
    # icra müddəti kifayət etməzdi.
    timeout=14400,
    scaledown_window=300,
    max_containers=1,
    volumes={MODEL_ROOT: model_volume},
    secrets=[modal.Secret.from_name("roopboost-ui-auth")],
)
@modal.asgi_app()
def web_app():
    import sys

    sys.path.insert(0, "/root/roopboost")

    import gradio as gr
    import cv2
    import numpy as np
    from fastapi import FastAPI
    from PIL import Image
    from scripts.swapper import (
        _face_detection_array,
        _fuse_source_faces,
        get_face_single,
        swap_face,
    )
    from scripts.cimage import is_nsfw
    from scripts.flame_identity.blending import PyramidBlender
    from scripts.flame_identity.camera import CameraMatcher
    from scripts.flame_identity.frequency import FrequencySeparationRefiner
    from scripts.flame_identity.extractors import (
        AdaFaceEmbeddingProvider,
        FaceFusion68LandmarkProvider,
        HRFFA68LandmarkProvider,
        InsightFace68LandmarkProvider,
    )
    from scripts.flame_identity.flame import (
        FlameFit,
        FlameModel,
        convert_flame_pickle,
    )
    from scripts.flame_identity.flame_warp import retarget_image_to_flame
    from scripts.flame_identity.hyperswap import HyperSwap256
    from scripts.flame_identity.iclight import ICLightPipeline
    from scripts.flame_identity.liveportrait import LivePortraitRefiner
    from scripts.flame_identity.onnx_providers import (
        describe_onnx_runtime,
        resolve_providers,
    )
    from scripts.flame_identity.parsing import (
        FACEFUSION_BISENET_LABEL_MAP,
        OnnxFaceParser,
    )
    from scripts.flame_identity.refine import FaceCropRefiner, SDXLTurboRefiner
    from scripts.flame_identity.relight import (
        ICLightRelighter,
        SphericalHarmonicsRelighter,
    )
    from scripts.flame_identity.temporal import CrossFrameRefiner, LandmarkSmoother

    auth = (os.environ["ROOP_USERNAME"], os.environ["ROOP_PASSWORD"])
    model_root = Path(MODEL_ROOT)
    model_root.mkdir(parents=True, exist_ok=True)
    model_load_lock = threading.RLock()
    # (model_name, pixel_boost) -> lightweight adapter
    hyperswap_models = {}
    # model_name -> shared ONNX session (a 400 MB model must not be reloaded
    # for every pixel-boost choice)
    hyperswap_sessions = {}
    landmark_providers = {}
    liveportrait_refiner = None
    sdxl_refiner = None
    adaface_provider = None
    face_parser = None
    flame_model = None
    iclight_refiner = None

    # Resolve the ONNX providers once, at container start, and say out loud
    # whether the GPU is really being used.  The old code accepted a silent
    # drop to CPU (an onnxruntime/cuDNN mismatch is enough), which looks exactly
    # like "the app works, but every model is 20x slower".
    print(f"[roopboost] {describe_onnx_runtime()}", flush=True)

    def extra_views(*views):
        return [view for view in views if view is not None]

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
                    local_dir=str(model_root / "hyperswap"),
                )
                model_volume.commit()
                base = HyperSwap256(
                    model_path=model_path,
                    providers=resolve_providers(),
                )
                # Load once and share the ONNX session across pixel-boost
                # choices; creating one session per boost would duplicate the
                # ~400 MB model in memory.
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
        """Return the selected 68-point detector (cached per backend).

        ``auto`` keeps the existing InsightFace 1k3d68 / FaceFusion FAN path.
        Every ``hrffa_*`` value downloads the matching HRFFA ONNX graph into the
        persistent volume on first use and returns a provider that replaces the
        detector's frontal landmarks for high-angle faces.
        """
        backend = str(backend or "auto")
        with model_load_lock:
            if backend in landmark_providers:
                return landmark_providers[backend]

            if backend in HRFFA_MODELS:
                path = _download_hrffa_asset(model_root, backend)
                model_volume.commit()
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
            # Download (and cache on the volume) the standard insightface
            # pack, then use its real ``landmark_3d_68`` network.  The old
            # ``fan_68_5`` model only *regresses* 68 points from five
            # keypoints, which left a systematic offset in every mask and
            # in the mouth lock.
            model_dir = Path(ensure_available("models", "buffalo_l", root=root))
            model_volume.commit()
            model_path = model_dir / "1k3d68.onnx"
            if model_path.is_file():
                landmark_providers["auto"] = InsightFace68LandmarkProvider(
                    model_path=model_path,
                    providers=resolve_providers(),
                )
            else:
                # Extremely old packs may lack the 3D landmark model; keep
                # the five-point regressor so the pipeline still runs.
                from huggingface_hub import hf_hub_download

                fan_path = hf_hub_download(
                    repo_id=LANDMARK_REPO,
                    filename="fan_68_5.onnx",
                    revision=LANDMARK_REVISION,
                    local_dir=str(model_root / "landmarks"),
                )
                model_volume.commit()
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
        """Real 68-point landmarks for one detected face.

        Prefer the detector's own ``landmark_3d_68`` unless the selected
        provider explicitly overrides it (HRFFA).  This keeps the default path
        fast and makes the high-angle choice effective.
        """
        backend = str(backend or "auto")
        # Avoid loading/downloading the auto provider when the detector already
        # has native 68 points.  HRFFA is the only backend that deliberately
        # overrides them, so it must always run.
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
        nonlocal liveportrait_refiner
        with model_load_lock:
            if liveportrait_refiner is None:
                from huggingface_hub import snapshot_download

                weights_root = model_root / "liveportrait_weights"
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
                model_volume.commit()

                sys.path.insert(0, "/opt/LivePortrait")
                from src.config.argument_config import ArgumentConfig
                from src.config.crop_config import CropConfig
                from src.config.inference_config import InferenceConfig
                from src.live_portrait_pipeline import LivePortraitPipeline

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
                    flag_use_half_precision=True,
                    flag_force_cpu=False,
                    flag_do_torch_compile=False,
                )
                crop_config = CropConfig(
                    insightface_root=str(insightface_weights),
                    landmark_ckpt_path=str(
                        liveportrait_weights / "landmark.onnx"
                    ),
                    flag_force_cpu=False,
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
                                source_path = os.path.join(
                                    work_dir, "source.png"
                                )
                                driving_path = os.path.join(
                                    work_dir, "driving.png"
                                )
                                output_dir = os.path.join(work_dir, "output")
                                source_image.save(source_path)
                                driving_image.save(driving_path)
                                args = ArgumentConfig(
                                    source=source_path,
                                    driving=driving_path,
                                    output_dir=output_dir,
                                    flag_use_half_precision=True,
                                    flag_force_cpu=False,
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
        nonlocal sdxl_refiner
        with model_load_lock:
            if sdxl_refiner is None:
                sdxl_refiner = FaceCropRefiner(
                    SDXLTurboRefiner.from_pretrained(
                        model_id=SDXL_REPO,
                        revision=SDXL_REVISION,
                        cache_dir=str(model_root / "hf_cache"),
                        device="cuda",
                        ip_adapter_repo=FACEID_REPO,
                        ip_adapter_subfolder=None,
                        ip_adapter_weight=FACEID_WEIGHT,
                        ip_adapter_scale=FACEID_SCALE,
                        ip_adapter_image_encoder_folder=None,
                        identity_mode="embeds",
                    ),
                    crop_size=512,
                )
                model_volume.commit()
            return sdxl_refiner

    def get_adaface_provider():
        nonlocal adaface_provider
        with model_load_lock:
            if adaface_provider is None:
                from huggingface_hub import hf_hub_download

                model_path = hf_hub_download(
                    repo_id=ADAFACE_REPO,
                    filename=ADAFACE_FILE,
                    revision=ADAFACE_REVISION,
                    local_dir=str(model_root / "adaface"),
                )
                model_volume.commit()
                adaface_provider = AdaFaceEmbeddingProvider(
                    model_path=model_path,
                    providers=resolve_providers(),
                )
            return adaface_provider

    def get_face_parser():
        nonlocal face_parser
        with model_load_lock:
            if face_parser is None:
                from huggingface_hub import hf_hub_download

                model_path = hf_hub_download(
                    repo_id=BISENET_REPO,
                    filename=BISENET_FILE,
                    revision=BISENET_REVISION,
                    local_dir=str(model_root / "face_parser"),
                )
                model_volume.commit()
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
        nonlocal flame_model
        with model_load_lock:
            if flame_model is None:
                from huggingface_hub import hf_hub_download

                model_path = hf_hub_download(
                    repo_id=FLAME_REPO,
                    filename=FLAME_MODEL_FILE,
                    revision=FLAME_REVISION,
                    local_dir=str(model_root / "flame_source"),
                )
                landmark_path = hf_hub_download(
                    repo_id=FLAME_LANDMARK_REPO,
                    filename=FLAME_LANDMARK_FILE,
                    revision=FLAME_LANDMARK_REVISION,
                    local_dir=str(model_root / "flame_landmarks"),
                )
                converted = model_root / "flame" / "flame2020.npz"
                if not converted.is_file():
                    convert_flame_pickle(
                        model_path,
                        converted,
                        landmark_embedding_path=landmark_path,
                    )
                model_volume.commit()
                flame_model = FlameModel(converted)
            return flame_model

    def get_iclight_refiner():
        nonlocal iclight_refiner
        with model_load_lock:
            if iclight_refiner is None:
                from huggingface_hub import hf_hub_download

                weights_path = hf_hub_download(
                    repo_id=ICLIGHT_REPO,
                    filename=ICLIGHT_FILE,
                    revision=ICLIGHT_REVISION,
                    local_dir=str(model_root / "iclight"),
                )
                model_volume.commit()
                pipeline = ICLightPipeline.from_pretrained(
                    base_model=ICLIGHT_BASE_REPO,
                    base_revision=ICLIGHT_BASE_REVISION,
                    iclight_weights=weights_path,
                    cache_dir=model_root / "hf_cache",
                    device="cuda",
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
        # Only one generative repaint per frame.  LivePortrait, IC-Light and
        # SDXL each repaint the face; stacking them (LivePortrait -> relight ->
        # SDXL) makes the last stage render over the previous stage's result,
        # which is the main source of double brows / drifting mouths.  Keep the
        # first requested stage and say what was skipped.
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
                "[pipeline] " + " + ".join(generative)
                + f" requested; keeping only {keep} (one generative repaint per frame)",
                flush=True,
            )
            liveportrait = liveportrait and keep == "LivePortrait"
            iclight = iclight and keep == "IC-Light"
            sdxl = sdxl and keep == "SDXL-Turbo"

        refiners = []
        # Generative stages first: each one repaints the face, so anything that
        # only tunes texture / grain must run *after* them or its work is erased.
        if liveportrait:
            refiners.append(get_liveportrait_refiner())
        if iclight:
            refiners.append(get_iclight_refiner())
        if sdxl:
            refiners.append(get_sdxl_refiner())
        # Non-generative finishing passes (they do not move the face).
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
                LandmarkSmoother(fps=float(fps))
                if stabilize_landmarks
                else None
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
                            # One check for the whole clip: running the detector
                            # on every frame would be far slower than the swap.
                            if is_nsfw(
                                Image.fromarray(
                                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                )
                            ):
                                raise gr.Error(
                                    "NSFW filtri videonu işarələdi. Filtri "
                                    "söndürüb yenidən cəhd edin."
                                )
                        if fit is not None:
                            target_face = get_face_single(
                                frame, int(face_index)
                            )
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
                                frame = cv2.cvtColor(
                                    warped_rgb, cv2.COLOR_RGB2BGR
                                )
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
                            # The clip is checked once (first frame) above;
                            # running the detector per frame would dominate the
                            # runtime.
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

    with gr.Blocks(title="RoopBoost") as demo:
        gr.Markdown(
            "# RoopBoost\n"
            "Yalnız istifadəsinə icazəniz olan şəxslərdən istifadə edin. "
            "Video uzunluğuna limit qoyulmayıb. "
            "HyperSwap, FAN, AdaFace, BiSeNet, FLAME, IC-Light və SDXL-Turbo "
            "çəkiləri ilk istifadədə endirilir; LivePortrait ayrıca yüklənir."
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
                    label="LivePortrait: hədəfin mimika və baş hərəkəti"
                )
                sdxl = gr.Checkbox(
                    label="SDXL-Turbo: üz crop keyfiyyət refiner-i"
                )
                iclight = gr.Checkbox(
                    label="IC-Light: neyral işıqlandırma"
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
                target_video = gr.Video(
                    sources=["upload"], label="Hədəf video"
                )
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

    server = FastAPI()
    return gr.mount_gradio_app(
        server, demo, path="/", auth=auth, max_file_size="1024mb"
    )


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={MODEL_ROOT: model_volume},
)
def prefetch_assets():
    """Download every optional model into the persistent volume.

    Run once with ``modal run modal_app.py::prefetch_assets`` before exposing
    the UI if you want cold starts to avoid first-use downloads.
    """
    import sys

    sys.path.insert(0, "/root/roopboost")

    from huggingface_hub import hf_hub_download, snapshot_download
    from scripts.flame_identity.flame import convert_flame_pickle

    root = Path(MODEL_ROOT)
    root.mkdir(parents=True, exist_ok=True)

    for repo_id, filename, revision, folder in (
        (ADAFACE_REPO, ADAFACE_FILE, ADAFACE_REVISION, "adaface"),
        (BISENET_REPO, BISENET_FILE, BISENET_REVISION, "face_parser"),
        (LANDMARK_REPO, "fan_68_5.onnx", LANDMARK_REVISION, "landmarks"),
        (FLAME_REPO, FLAME_MODEL_FILE, FLAME_REVISION, "flame_source"),
        (
            FLAME_LANDMARK_REPO,
            FLAME_LANDMARK_FILE,
            FLAME_LANDMARK_REVISION,
            "flame_landmarks",
        ),
        (ICLIGHT_REPO, ICLIGHT_FILE, ICLIGHT_REVISION, "iclight"),
    ):
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_dir=str(root / folder),
        )

    for model_name in HYPERSWAP_MODELS:
        hf_hub_download(
            repo_id=HYPERSWAP_REPO,
            filename=f"{model_name}.onnx",
            revision=HYPERSWAP_REVISION,
            local_dir=str(root / "hyperswap"),
        )

    snapshot_download(
        repo_id=LIVEPORTRAIT_REPO,
        revision=LIVEPORTRAIT_REVISION,
        local_dir=str(root / "liveportrait_weights"),
        allow_patterns=[
            "insightface/models/buffalo_l/*.onnx",
            "liveportrait/base_models/*.pth",
            "liveportrait/landmark.onnx",
            "liveportrait/retargeting_models/*.pth",
        ],
    )
    snapshot_download(
        repo_id=SDXL_REPO,
        revision=SDXL_REVISION,
        cache_dir=str(root / "hf_cache"),
        allow_patterns=["**/*.json", "**/*.txt", "**/*.safetensors"],
    )
    snapshot_download(
        repo_id=ICLIGHT_BASE_REPO,
        revision=ICLIGHT_BASE_REVISION,
        cache_dir=str(root / "hf_cache"),
        allow_patterns=["**/*.json", "**/*.txt", "**/*.safetensors"],
    )

    convert_flame_pickle(
        root / "flame_source" / FLAME_MODEL_FILE,
        root / "flame" / "flame2020.npz",
        landmark_embedding_path=root / "flame_landmarks" / FLAME_LANDMARK_FILE,
    )

    for model_key in HRFFA_PREFETCH:
        _download_hrffa_asset(root, model_key)

    from insightface.app import FaceAnalysis

    FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"]).prepare(
        ctx_id=-1
    )
    model_volume.commit()
    return "all model assets are available"
