## This project has been archived

**When I originally built this project, I approached it primarily as a technical experiment in generative media. Not long after releasing it, my view of the broader second-order effects around software in this category changed.**

**Because of that, I chose to stop development and archive the repository.**

Update: This repository has been archived to prevent pull requests.

# roop for StableDiffusion

This is an extension for StableDiffusion's [AUTOMATIC1111 web-ui](https://github.com/AUTOMATIC1111/stable-diffusion-webui/) that allows face-replacement in images. It is based on [roop](https://github.com/s0md3v/roop) but will be developed seperately.

![example](example/example.png)

### Disclaimer

This software is meant to be a productive contribution to the rapidly growing AI-generated media industry. It will help artists with tasks such as animating a custom character or using the character as a model for clothing etc.

The developers of this software are aware of its possible unethical applicaitons and are committed to take preventative measures against them. It has a built-in check which prevents the program from working on inappropriate media. We will continue to develop this project in the positive direction while adhering to law and ethics. This project may be shut down or include watermarks on the output if requested by law.

Users of this software are expected to use this software responsibly while abiding the local law. If face of a real person is being used, users are suggested to get consent from the concerned person and clearly mention that it is a deepfake when posting content online. Developers of this software will not be responsible for actions of end-users.

## Installation
First of all, if you can't install it for some reason, don't open an issue here. Google your errors.

> On Windows, download and install [Visual Studio](https://visualstudio.microsoft.com/downloads/). During the install, make sure to include the Python and C++ packages.

+ Run this command: `pip install insightface==0.7.3`
+ In web-ui, go to the "Extensions" tab and use this URL `https://github.com/s0md3v/sd-webui-roop` in the "install from URL" tab.
+ Close webui and run it again
+ If you encounter `'NoneType' object has no attribute 'get'` error, download the [inswapper_128.onnx](https://huggingface.co/henryruhs/roop/resolve/main/inswapper_128.onnx) model and put it inside `<webui_dir>/models/roop/` directory.

For rest of the errors, use google. Good luck.

## Usage

1. Under "roop" drop-down menu, import an image containing a face.
2. Turn on the "Enable" checkbox
3. That's it, now the generated result will have the face you selected

## Tips
#### Getting good quality results
First of all, make sure the "Restore Face" option is enabled. You can also try the "Upscaler" option or for more finer control, use an upscaler from the "Extras" tab.

For even better quality, use img2img with denoise set to `0.1` and gradually increase it until you get a balance of quality and resembelance.

#### Replacing specific faces
If there are multiple faces in an image, select the face numbers you wish to swap using the "Comma separated face number(s)" option.

#### The face didn't get swapped?
Did you click "Enable"?

If you did and your console doesn't show any errors, it means roop detected that your image is either NSFW or wasn't able to detect a face at all.

## Experimental: 3D-aware identity retargeting

`scripts/flame_identity/` adds a geometry stage *in front of* the swap: it measures
ten scale-free face proportions (jaw / cheekbone / chin / face-length ratios) from the
source identity and deforms the target's own landmarks toward them with a thin-plate
spline, so the selected swapper receives a face whose bone structure already
matches. Identity can come from a photo, 68 landmarks, or FLAME shape
coefficients.

It is independent of the webui (numpy + OpenCV only) and is documented in
[`scripts/flame_identity/README.md`](scripts/flame_identity/README.md).

The same package now also contains the production-oriented pieces:

- **Multi-image identity fusion** — `fuse_source_embeddings` / `fuse_source_shapes`
  average 2-4 views (front + half-profiles) with robust outlier rejection.
- **Occlusion protection** — `OnnxFaceParser` (face_parser / BiSeNet) and
  `composite_with_parsing` keep hair, glasses and hands from the target frame.
- **High-resolution refinement** — `FaceCropRefiner` + `DiffusionRefiner` run a
  2-4 step refiner on a 512px face crop; `describe_swapper_model` reports whether
  a 256/512 ONNX swapper is available.
- **Embedding tracking + async video** — `EmbeddingTracker` follows a concrete
  person by ArcFace similarity (each track owns its `TemporalSmoother`), and
  `AsyncPipeline` overlaps processing with capture using drop-oldest backpressure.
- **Camera cloning** — `CameraMatcher` measures the target's Laplacian sharpness,
  motion-blur direction and sensor grain, then applies an equivalent amount to the
  swap instead of an absolute blur.
- **Physical relighting** — `estimate_light` / `relight` fit nine spherical-harmonic
  coefficients on a landmark-derived normal map; `ICLightRelighter` adapts a
  diffusion pipeline when one is available.
- **Flow-based temporal stability** — `CrossFrameRefiner` warps the previous result
  with DIS/Farneback/RAFT flow and blends it in, cutting texture flicker while
  leaving head motion intact. `temporal_attention_refine` windows a 4-8 frame model.
- **Multiband seam blending** — `PyramidBlender` / `multiband_blend` blend low
  frequencies wide and keep high frequencies sharp, with bit-exact background.
- **Forehead + gaze protection** — `plan_retarget_with_forehead` adds 468-mesh or
  synthetic hairline control points; `GazeLock` restores blinking or drifting eyes.
- **Mouth / teeth fix** — `MouthLock` / `lock_mouth` always restore the target's
  inner mouth and teeth while the outer lips keep the swapped identity; optional
  LAB lip-colour transfer and open/closed hysteresis remove the classic
  "source teeth in a closed mouth" artefact. `composite_with_parsing` protects the
  parser's `MOUTH` class by default.
- **AdaFace / generic ONNX recognition** — `AdaFaceEmbeddingProvider` and
  `OnnxEmbeddingProvider` align 112px crops and plug into the same robust
  multi-source fusion as ArcFace.
- **Full FLAME landmark warp** — `plan_retarget_from_flame` projects all 68 FLAME
  landmarks (with yaw/pitch/roll) instead of only the ten shape ratios.
- **HyperSwap-256 backend** — `HyperSwap256` runs any 256px ONNX swapper with
  ArcFace alignment and affine paste-back; `swap_face(..., swapper=...)` accepts it.
- **LivePortrait adapter** — `LivePortraitRefiner(driving=target_frame)` transfers
  target expression and head pose onto the swapped face after the swap.
- **Eye catchlight + frequency separation** — `EyeCatchlightTransfer` copies the
  target eye highlights; `FrequencySeparationRefiner` transplants target skin
  micro-texture while keeping swapped colour and lighting.
- **SDXL-Turbo preset** — `SDXLTurboRefiner` wraps a 4-step, `strength=0.18`
  img2img pass for 512px face crops.
- **Baş dəyişmə (head swap)** — `swap_face(..., include_head=True)` runs a head
  stage before the face swap. On a GPU runtime with the updated requirements it
  uses **Qwen-Image-Edit-2511** (`QwenImageEditPlusPipeline`, NF4 base
  `seochan99/Qwen-Image-Edit-2511-bnb-nf4` by default) with the **BFS head-swap
  V5 LoRA** and the Lightning step-distillation LoRA
  (`scripts/flame_identity/qwen_edit.py`): a square crop around the target head
  is repainted as the source head (hair, eye colour, nose structure) while the
  target photo's lighting, background, body, eye direction, head rotation and
  micro-expressions are copied from Picture 1, then feather-blended back at
  full resolution. The edited frame is the new target for face detection, so
  the swapper repaints the inner face with the source identity and the target
  landmarks and the target mouth lock stays active. When torch/diffusers/CUDA
  (or the NF4 backend) is unavailable — or with `head_backend="classic"` —
  the model-free `swap_head` shell transfer is used instead (numpy + OpenCV:
  GrabCut silhouette above the chin, stable-landmark similarity, target
  cleanup filled from the background only, feathered composite).
  `head_strength` scales the head edit, `head_scale` / `head_include_neck`
  tune the model-free mask, and `include_face=True` pastes the source face too
  in standalone `swap_head` use.
- **High-angle 68-point landmarks** — `HRFFA68LandmarkProvider` runs
  PINTO0309's HRFFA whole-head aligner (yaw ±90°, pitch beyond ±85°, full 360°
  roll) and replaces the detector's frontal 68-point map when selected.

`swap_face(..., source_images=[left, right], face_parser=parser, refiner=refiner)`
wires the first batch into the existing swap path without changing old callers.
`refiner` also accepts a list and `seam_blender=` runs `PyramidBlender` once over
the union of all faces:

```python
result = swap_face(
    source, target, model,
    refiner=[CameraMatcher(), SphericalHarmonicsRelighter(), GazeLock()],
    seam_blender=PyramidBlender(),
    face_parser=parser,
)
```

```bash
python -m scripts.flame_identity.demo --output-dir demo_out --strength 0.8
python -m pytest tests -q
```

## High-angle landmarks: HRFFA (optional)

The detector's own 68-point regressor is frontal-face oriented, so it drifts on
profile views, looking-up / looking-down shots and rolled heads. `HRFFA` is a
whole-head aligner trained for exactly those poses. It is exposed as a
**landmark backend** in the UI ("68 nöqtəli landmark / kəskin bucaqlar") and as
`HRFFA68LandmarkProvider` in the library:

```python
from scripts.flame_identity.extractors import HRFFA68LandmarkProvider

provider = HRFFA68LandmarkProvider(
    "models/hrffa/hrffa_vitt_ibug68_1x3x256x256.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
result = swap_face(
    source, target,
    swapper=my_swapper,
    landmark_provider=provider,   # overrides the detector's native 68 points
)
```

The selected provider is used by the mouth lock, parser masks, FLAME geometry
and every refiner that needs 68 points. Its `prefer_over_native = True` flag is
what makes the swap override `landmark_3d_68`; the default InsightFace /
FaceFusion providers keep the fast native path.

| UI value | Model | Size | WFLW pose NME ↓ | CPU ms ↓ |
|---|---|---:|---:|---:|
| `hrffa_vitt_256` (recommended) | ViT-T @256 | 34 MB | 5.64 | 12.4 |
| `hrffa_vitl_320` (max quality) | ViT-L @320 teacher | 1.17 GB | 2.54 | 520 |
| `hrffa_hg0_256` (fast) | HGNetV2-B0 @256 | 6.6 MB | 9.53 | 5.2 |
| `hrffa_vitt_096` (fastest) | ViT-T @96 | 34 MB | 8.65 | 4.6 |

`vitt-256` is the best quality/speed trade-off and is the default choice when
the option is enabled. `vitl-320` is downloaded only when explicitly selected.
Weights come from the
[`weights` release](https://github.com/PINTO0309/High-Angle_Robust_Fast_FaceAlignment/releases/tag/weights)
and are cached under `models/hrffa/` on the Modal volume. The repository code is
MIT; the derived weights follow the upstream DINOv3 / DEIMv2 terms.

The provider receives the detected **face** box and expands it to an
approximate whole-head square (training uses a head crop with a 5% margin). If
a dedicated head detector is available, pass `head_bbox=` to `predict()` for the
exact training geometry. Face detection still uses the existing hard-angle
mirror/rotation fallback; HRFFA improves the landmarks, not the initial box.
The A1111 REST endpoint `/roop/image` also accepts
`landmark_model=<absolute path or file under models/roop>`.

## Private Modal demo

The optional `modal_app.py` serves a small Gradio interface for images and
videos of any length (including source audio). Its Modal URL prompts for a
username and password. Create a Modal Secret with your own strong credentials,
then deploy:

```bash
modal secret create roopboost-ui-auth ROOP_USERNAME=your-username ROOP_PASSWORD=your-strong-password
# optional: download every model into the persistent volume first
modal run modal_app.py::prefetch_assets
modal deploy modal_app.py
```

The app uses HyperSwap-256 (`1a`, `1b`, or `1c`) as its identity-swap model; it
does not use `inswapper_128`. The selected HyperSwap weight (about 403 MB) and
the FaceFusion 68-point landmark model are downloaded on first use and cached
in a persistent Modal Volume. HyperSwap weights are marked ResearchRAIL by
their source repository; review the model terms before use.

**HyperSwap is a 256px graph; there is no separate public 512 ONNX in the
FaceFusion 3.3.0 model set.** The UI's **HyperSwap pixel boost** selector
(256/512/768/1024) uses FaceFusion's sub-pixel phase-plane method: 512 splits
the larger aligned crop into 2x2 phase planes (4 model runs), 768 into 3x3 and
1024 into 4x4. 512 is the recommended detail/speed balance; 768 and 1024 are
much heavier and can show phase-boundary artefacts. For **video**, 256 is the
safer default: higher boost also amplifies per-frame detector/landmark noise.
The video tab now enables `LandmarkSmoother` (One Euro filter on the five
alignment points) by default; it can be disabled independently of the optical
flow stabilizer. Programmatically:

```python
from scripts.flame_identity import HyperSwap256, LandmarkSmoother

swapper = HyperSwap256("models/hyperswap/hyperswap_1a_256.onnx", pixel_boost=512)
smoother = LandmarkSmoother(fps=30.0)
result = swap_face(..., swapper=swapper, landmark_smoother=smoother)
```

LivePortrait, SDXL-Turbo, IC-Light and FLAME are optional stages, not face-swap
backends, and download their model files only when selected (or ahead of time
via `prefetch_assets`). AdaFace adds an optional multi-view source-consistency
check, and FaceFusion's BiSeNet parser adds hair / glasses / hat occlusion
protection; its yakhyo label order is remapped to the repository's
CelebAMask-HQ constants. Uploaded images are processed in memory and are not
intentionally persisted by the app. The UI also exposes the repository's
ArcFace multi-view source fusion, camera matching, spherical-harmonics
relighting, Laplacian-pyramid blending, and optical-flow video stabilization.
HyperSwap's 68-point landmark provider also enables mouth preservation and
landmark-based refiners with the Modal `buffalo_l` detector, which otherwise
reports 106 points.

Two UI switches are opt-in and off by default:

- **NSFW filtri** — the optional `ifnude` gate. With the box unchecked the
  detector is never run, so explicit target images/videos are not blocked.
  When checked, images are checked per image and videos once on the first
  frame (checking every frame would cost more than the swap itself).
- **Ağız və dodaqları da swap et** — unchecked keeps the target's lips and
  inner mouth (`include_lips=False`, `preserve_mouth=True`); checked lets the
  source lips/mouth through (`include_lips=True`, `preserve_mouth=False`).
- **Baş dəyişmə** — unchecked is the normal face-only swap. Checked runs the
  Qwen-Image-Edit-2511 + BFS head-swap LoRA head stage before the face swap
  (`include_head=True`, `head_strength` slider 0..1): the source's hair, eyes
  and head replace the target's head while the target's lighting, background,
  body, gaze direction, head rotation and micro-expressions are kept, and the
  face swapper + mouth lock then run on the edited target. On CPU-only
  runtimes it falls back to the model-free shell transfer. It works in both the
  image and video tabs.

## Running on a GPU VM (GCP Compute Engine, etc.)

`modal_app.py` itself targets Modal, but `vm_app.py` serves the same Gradio UI
as a normal FastAPI/uvicorn app on any CUDA VM. Use a GPU instance (L4, T4,
A100, ...) with a CUDA 12.x driver and at least ~50 GB free disk for the
optional models.

```bash
git clone https://github.com/Elsen001/roopBoost.git
cd roopBoost
bash deploy_gcp_vm.sh          # apt deps, uv, .venv, LivePortrait source
export ROOP_USERNAME=admin
export ROOP_PASSWORD='strong-password'
.venv/bin/python vm_app.py --host 127.0.0.1 --port 7860
```

Models are downloaded on first use into `./models` (or `--model-root`); run
`.venv/bin/python vm_app.py --prefetch` once to download everything ahead of
time. Prefer keeping the server on `127.0.0.1` and reaching it through a tunnel:

```bash
gcloud compute ssh INSTANCE_NAME --zone=ZONE -- -L 7860:127.0.0.1:7860
# then open http://127.0.0.1:7860
```

For public access, bind `0.0.0.0`, open only the needed firewall port (or put
Caddy/Nginx with HTTPS in front), and always keep the Gradio login enabled.
