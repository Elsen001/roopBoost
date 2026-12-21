import copy
import math
import os
import tempfile
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Union, Dict, Set, Tuple

import cv2
import numpy as np
from PIL import Image

from scripts.cimage import convert_to_sd

from scripts.roop_logging import logger

# Provayder seçimi ``scripts.flame_identity.onnx_providers``-dədir: əvvəlcə CUDA,
# CPU isə yalnız səbəbi loga yazılmaqla (səssiz eniş yox).  İdxal tənbəl saxlanılır:
# bu modul A1111 tərəfindən başlanğıcda yüklənir, ağır paketi ora dartmırıq.
def onnx_runtime() -> Tuple[List[str], int]:
    """``(providers, ctx_id)`` — bir dəfə hesablanır, tələb olunanda.

    Vacibdir: Hugging Face ZeroGPU-da real CUDA yalnız ``@spaces.GPU`` funksiyası
    daxilində olur.  Yoxlama import zamanı aparılsaydı, həmişə CPU seçilərdi və
    üz dəyişdirmə modeli GPU-da olsa da prosessorda işləyərdi.
    """
    from scripts.flame_identity.onnx_providers import onnx_runtime as _resolve

    return _resolve()


def onnx_provider_summary() -> str:
    """Log / UI üçün: GPU aktivdir, yoxsa CPU və niyə."""
    from scripts.flame_identity.onnx_providers import describe_onnx_runtime

    return describe_onnx_runtime()


@dataclass
class UpscaleOptions:
    scale: int = 1
    upscaler: Any = None
    upscale_visibility: float = 0.5
    face_restorer: Any = None
    restorer_visibility: float = 0.5

FS_MODEL = None
CURRENT_FS_MODEL_PATH = None
FACE_ANALYSER = None


def getFaceSwapModel(model_path: str):
    global FS_MODEL
    global CURRENT_FS_MODEL_PATH
    if CURRENT_FS_MODEL_PATH is None or CURRENT_FS_MODEL_PATH != model_path:
        import insightface

        CURRENT_FS_MODEL_PATH = model_path
        FS_MODEL = insightface.model_zoo.get_model(
            model_path, providers=onnx_runtime()[0]
        )

    return FS_MODEL


def _get_face_analyser():
    global FACE_ANALYSER
    if FACE_ANALYSER is None:
        import insightface

        # insightface does not read ``INSIGHTFACE_HOME`` itself; hand it over as
        # the download root so the detector models sit next to the other models
        # (persistent storage on the Space) instead of ``~/.insightface``.
        root = os.environ.get("INSIGHTFACE_HOME") or "~/.insightface"
        # Ask for the real 68-point network explicitly.  buffalo_l ships
        # ``1k3d68.onnx``; with the default (load everything) it usually runs
        # anyway, but pinning the module list guarantees the masks, mouth lock
        # and parser do not silently fall back to five-point guesses.
        FACE_ANALYSER = insightface.app.FaceAnalysis(
            name="buffalo_l",
            root=root,
            providers=onnx_runtime()[0],
            allowed_modules=[
                "detection",
                "landmark_3d_68",
                "landmark_2d_106",
                "recognition",
            ],
        )
    return FACE_ANALYSER


def upscale_image(image: Image, upscale_options: UpscaleOptions):
    result_image = image
    if upscale_options.upscaler is not None and upscale_options.upscaler.name != "None":
        original_image = result_image.copy()
        logger.info(
            "Upscale with %s scale = %s",
            upscale_options.upscaler.name,
            upscale_options.scale,
        )
        result_image = upscale_options.upscaler.scaler.upscale(
            image, upscale_options.scale, upscale_options.upscaler.data_path
        )
        if upscale_options.scale == 1:
            result_image = Image.blend(
                original_image, result_image, upscale_options.upscale_visibility
            )

    if upscale_options.face_restorer is not None:
        original_image = result_image.copy()
        logger.info("Restore face with %s", upscale_options.face_restorer.name())
        numpy_image = np.array(result_image)
        numpy_image = upscale_options.face_restorer.restore(numpy_image)
        restored_image = Image.fromarray(numpy_image)
        result_image = Image.blend(
            original_image, restored_image, upscale_options.restorer_visibility
        )

    return result_image


# --------------------------------------------------------------------------- #
# Üz aşkarlanması — o cümlədən çətin bucaqlar (profil, baş yana əyik)
# --------------------------------------------------------------------------- #
# Detektor frontal üzlərə köklənib; profil üzdə sıfır nəticə qaytarır.
# Aşağıdakı addımlar şəkli əvvəl aynalayır, sonra kiçik bucaqlarla fırladır və
# tapılan üzü orijinal koordinatlara geri çevirir.  Bu, «üzü çətin bucaqlarda
# tapmaq» üçün ən ucuz və ən etibarlı yoldur: əlavə model endirilmir.
_HARD_ANGLE_STEPS = (25, -25, 40, -40, 55, -55, 75, -75)


def _detect_faces(img_data: np.ndarray, det_size=(640, 640)):
    face_analyser = _get_face_analyser()
    face_analyser.prepare(ctx_id=onnx_runtime()[1], det_size=det_size)
    return face_analyser.get(img_data)


def _face_by_index(faces, face_index: int):
    try:
        return sorted(faces, key=lambda x: x.bbox[0])[face_index]
    except IndexError:
        return None


def _rotate_with_matrix(img_data: np.ndarray, angle: float):
    height, width = img_data.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = int(round(height * sin + width * cos))
    new_height = int(round(height * cos + width * sin))
    matrix[0, 2] += new_width / 2.0 - center[0]
    matrix[1, 2] += new_height / 2.0 - center[1]
    rotated = cv2.warpAffine(
        img_data,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, matrix


def _clone_face(face):
    """``insightface`` Face obyektinin dayaz kopyası.

    ``copy.copy`` işləmir: Face ``__setstate__``-i olmayan dict törəməsidir.
    """
    try:
        return type(face)(**dict(face))
    except Exception:  # pragma: no cover - dict olmayan üz obyektləri
        return face


def _map_face(face, transform, *, mirrored_width=None, note=None):
    """Üzü (bbox, kps) verilmiş afin çevirmə ilə geri qaytar.

    Aynalama zamanı insightface-in 5 nöqtəsi də sol-sağ dəyişir
    (``[sol göz, sağ göz, burun, sol ağız, sağ ağız]``), ona görə sıra
    düzəldilir — əks halda swap üzü aynalanmış şəkildə yapışdırır.
    106/68 nöqtəli əlavə modellər köhnə koordinatda qalmasın deyə silinir;
    təchiz olunmuş real 68 nöqtəli model (və ya ``landmark_3d_68``) onları
    kadr üzərində yenidən ölçür.
    """
    mapped = _clone_face(face)

    bbox = np.asarray(face.bbox, dtype=np.float64).reshape(-1)
    corners = np.array(
        [
            [bbox[0], bbox[1]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
            [bbox[0], bbox[3]],
        ],
        dtype=np.float64,
    )
    corners = _apply_transform(corners, transform, mirrored_width)
    mapped.bbox = np.array(
        [
            corners[:, 0].min(),
            corners[:, 1].min(),
            corners[:, 0].max(),
            corners[:, 1].max(),
        ],
        dtype=np.float32,
    )

    kps = getattr(face, "kps", None)
    if kps is not None:
        points = np.asarray(kps, dtype=np.float64).reshape(-1, 2)
        if mirrored_width is not None and points.shape[0] == 5:
            points = points[[1, 0, 2, 4, 3]]
        mapped.kps = _apply_transform(points, transform, mirrored_width).astype(
            np.float32
        )

    for name in ("landmark_2d_106", "landmark_3d_68", "_roopboost_landmark_68"):
        if isinstance(mapped, dict):
            mapped.pop(name, None)
        elif hasattr(mapped, name):
            setattr(mapped, name, None)

    if note is not None:
        try:
            setattr(mapped, "_roopboost_detection", note)
        except Exception:  # pragma: no cover - exotic face objects
            pass
    return mapped


def _apply_transform(points: np.ndarray, transform, mirrored_width=None):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if transform is not None:
        return cv2.transform(
            points.reshape(-1, 1, 2), transform
        ).reshape(-1, 2)
    if mirrored_width is not None:
        mirrored = points.copy()
        mirrored[:, 0] = (mirrored_width - 1) - mirrored[:, 0]
        return mirrored
    return points


def _get_face_hard_angle(img_data: np.ndarray, face_index=0, det_size=(640, 640)):
    """Profil / əyik baş üçün ehtiyat aşkarlama zənciri."""
    height, width = img_data.shape[:2]
    if min(height, width) < 64:
        return None

    flipped = cv2.flip(img_data, 1)
    face = _face_by_index(_detect_faces(flipped, det_size), face_index)
    if face is not None:
        return _map_face(
            face, None, mirrored_width=width, note="mirrored"
        )

    for angle in _HARD_ANGLE_STEPS:
        rotated, matrix = _rotate_with_matrix(img_data, float(angle))
        face = _face_by_index(_detect_faces(rotated, det_size), face_index)
        if face is None:
            continue
        inverse = cv2.invertAffineTransform(matrix)
        return _map_face(face, inverse, note=f"rotated {angle:+.0f}°")
    return None


def get_face_single(img_data: np.ndarray, face_index=0, det_size=(640, 640)):
    face_analyser = _get_face_analyser()
    face_analyser.prepare(ctx_id=onnx_runtime()[1], det_size=det_size)
    faces = face_analyser.get(img_data)

    if len(faces) == 0 and det_size[0] > 320 and det_size[1] > 320:
        det_size_half = (det_size[0] // 2, det_size[1] // 2)
        return get_face_single(img_data, face_index=face_index, det_size=det_size_half)

    if len(faces) == 0:
        return _get_face_hard_angle(img_data, face_index=face_index, det_size=det_size)

    return _face_by_index(faces, face_index)


@dataclass
class ImageResult:
    path: Union[str, None] = None
    similarity: Union[Dict[int, float], None] = None  # face, 0..1

    def image(self) -> Union[Image.Image, None]:
        if self.path:
            return Image.open(self.path)
        return None


def _as_pil_image(image: Any) -> Image.Image:
    """Accept PIL, numpy arrays and base64/data-URL strings."""
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, str):
        import base64, io

        if "base64," in image:
            image = image.split("base64,")[-1]
        return Image.open(io.BytesIO(base64.b64decode(image)))
    return Image.fromarray(np.asarray(image))


def _face_detection_array(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def _identity_crop(image: Any, face: Any, size: int = 512) -> Image.Image:
    """Square source-face crop used as IP-Adapter identity conditioning."""
    pil = _as_pil_image(image).convert("RGB")
    array = np.asarray(pil)
    height, width = array.shape[:2]

    bbox = getattr(face, "bbox", None)
    if bbox is None and hasattr(face, "get"):
        bbox = face.get("bbox")
    if bbox is not None:
        values = np.asarray(bbox, dtype=np.float64).reshape(-1)
        if values.size >= 4:
            x0, y0, x1, y1 = (float(v) for v in values[:4])
            side = max(x1 - x0, y1 - y0) * 1.5
            if side >= 4.0:
                side = min(side, float(min(height, width)))
                centre_x = 0.5 * (x0 + x1)
                centre_y = 0.5 * (y0 + y1)
                left = int(round(centre_x - 0.5 * side))
                top = int(round(centre_y - 0.5 * side))
                left = min(max(0, left), max(0, width - 1))
                top = min(max(0, top), max(0, height - 1))
                right = min(width, left + int(round(side)))
                bottom = min(height, top + int(round(side)))
                if right - left >= 4 and bottom - top >= 4:
                    array = array[top:bottom, left:right]

    crop = Image.fromarray(np.ascontiguousarray(array))
    resampling = getattr(Image, "Resampling", Image)
    return crop.resize((size, size), resampling.LANCZOS)


def _fuse_source_faces(source_faces: Sequence[Any]) -> Any:
    """Attach the average ArcFace embedding to the first source face.

    inswapper only reads ``source_face.normed_embedding``; the rest of the source
    face object is irrelevant.  Averaging 2-4 views therefore needs no model
    surgery at all.
    """
    from scripts.flame_identity.identity_fusion import fuse_embeddings

    embeddings = []
    for face in source_faces:
        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            embedding = getattr(face, "embedding", None)
        if embedding is not None:
            embeddings.append(embedding)

    base = source_faces[0]
    if len(embeddings) < 2:
        return base

    fused = fuse_embeddings(embeddings)
    vector = fused.embedding.astype(np.float32)
    for attribute in ("normed_embedding", "embedding"):
        try:
            setattr(base, attribute, vector)
        except Exception:
            try:
                base[attribute] = vector
            except Exception:
                logger.warning("Could not attach fused embedding to source face")
    return base


def _face_points(face: Any) -> np.ndarray:
    """Best available landmark set for a detected insightface face.

    An explicitly attached provider output wins, then a detector-native 68
    point map, then the remaining fallbacks.  Selection order matters: a
    high-angle provider (HRFFA) is attached even when ``landmark_3d_68`` exists,
    so its points must feed the mouth lock and masks.  ``buffalo_l`` ships a
    ``landmark_2d_106`` map, not 68; returning it as if it were 68 made every
    ``requires_68`` refiner and the mouth lock silently skip.
    """
    # An explicitly selected provider (e.g. HRFFA for high-angle faces) must win
    # over the detector's native 68-point map; otherwise the whole-head points
    # would be attached but never used by the mouth lock / masks.
    points = getattr(face, "_roopboost_landmark_68", None)
    if points is None and hasattr(face, "get"):
        points = face.get("_roopboost_landmark_68")
    if points is not None:
        array = np.asarray(points, dtype=np.float64)
        if array.shape == (68, 2):
            return array

    # A detector-native 68-point map is the next best signal when present.
    for attribute in ("landmark_3d_68", "landmark_2d_68"):
        points = getattr(face, attribute, None)
        if points is not None:
            array = np.asarray(points, dtype=np.float64)
            if array.ndim == 2 and array.shape[0] >= 3 and array.shape[1] >= 2:
                return array[:, :2]

    points = getattr(face, "landmark_2d_106", None)
    if points is not None:
        array = np.asarray(points, dtype=np.float64)
        if array.ndim == 2 and array.shape[0] >= 3 and array.shape[1] >= 2:
            return array[:, :2]

    keypoints = getattr(face, "kps", None)
    if keypoints is not None:
        array = np.asarray(keypoints, dtype=np.float64)
        if array.ndim == 2 and array.shape[1] >= 2:
            return array[:, :2]

    bbox = np.asarray(face.bbox, dtype=np.float64)
    return np.array(
        [
            [bbox[0], bbox[1]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
            [bbox[0], bbox[3]],
        ]
    )


def _native_landmarks_68(face: Any) -> Optional[np.ndarray]:
    """Real 68-point landmarks already attached by the detector, if any."""
    for attribute in ("landmark_3d_68", "landmark_2d_68"):
        points = getattr(face, attribute, None)
        if points is None and hasattr(face, "get"):
            points = face.get(attribute)
        if points is None:
            continue
        array = np.asarray(points, dtype=np.float64)
        if array.ndim == 2 and array.shape[0] == 68 and array.shape[1] >= 2:
            return array[:, :2]
    return None


def _attach_predicted_landmarks(
    face: Any,
    landmark_provider: Any,
    image_bgr: Optional[np.ndarray] = None,
) -> Any:
    """Attach real 68 iBUG points to ``face`` in place.

    A detector that ships ``landmark_3d_68`` (insightface buffalo_l's
    ``1k3d68.onnx``) already measured the points from pixels, so the default
    providers are not run at all.  A provider with ``prefer_over_native=True``
    (HRFFA) deliberately runs anyway and replaces them.  Providers that need
    the frame receive ``image_bgr`` and the face bbox.
    """
    if face is None:
        return face
    if landmark_provider is None:
        return face
    # The default providers only fill a missing map.  A provider that explicitly
    # asks to replace the detector output (HRFFA's high-angle model) must run
    # even when ``landmark_3d_68`` is already present.
    if (
        _native_landmarks_68(face) is not None
        and not getattr(landmark_provider, "prefer_over_native", False)
    ):
        return face

    keypoints = getattr(face, "kps", None)
    if keypoints is None and hasattr(face, "get"):
        keypoints = face.get("kps")
    if keypoints is None:
        return face
    bbox = getattr(face, "bbox", None)
    if bbox is None and hasattr(face, "get"):
        bbox = face.get("bbox")
    try:
        try:
            points68 = landmark_provider.predict(
                keypoints, image=image_bgr, bbox=bbox
            )
        except TypeError:
            # The five-point regressor provider only takes the keypoints.
            points68 = landmark_provider.predict(keypoints)
    except Exception as exc:  # pragma: no cover - provider-specific failures
        logger.warning("68-point landmark prediction failed: %s", exc)
        return face
    if isinstance(face, dict):
        face["_roopboost_landmark_68"] = points68
    else:
        try:
            setattr(face, "_roopboost_landmark_68", points68)
        except Exception:  # pragma: no cover - exotic face objects
            pass
    return face


def _stabilize_face_landmarks(
    face: Any, smoother: Any, *, key: object = 0
) -> Any:
    """Apply a video landmark smoother to one detected face in place.

    The five alignment points are filtered by the caller's smoother.  Their
    rigid delta is then applied to the 68-point map (and bbox), so the mouth
    lock and parser masks follow the stabilised pose instead of the raw
    frame-to-frame detector noise.
    """
    if face is None or smoother is None:
        return face
    if not hasattr(smoother, "smooth"):
        raise TypeError("landmark_smoother must expose smooth(points, key=...)")
    keypoints = getattr(face, "kps", None)
    if keypoints is None and hasattr(face, "get"):
        keypoints = face.get("kps")
    if keypoints is None:
        return face
    original = np.asarray(keypoints, dtype=np.float64).reshape(-1, 2)
    if original.shape[0] < 5 or not np.all(np.isfinite(original)):
        return face

    smoothed = np.asarray(
        smoother.smooth(original[:5], key=key), dtype=np.float64
    ).reshape(-1, 2)
    if smoothed.shape != (5, 2) or not np.all(np.isfinite(smoothed)):
        return face

    from scripts.flame_identity.landmarks import apply_similarity, similarity_fit

    try:
        scale, rotation, translation = similarity_fit(original[:5], smoothed)
    except ValueError:
        return face

    def _move(points: Any) -> Optional[np.ndarray]:
        array = np.asarray(points, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] < 3 or array.shape[1] < 2:
            return None
        moved = apply_similarity(array[:, :2], scale, rotation, translation)
        if array.shape[1] >= 3:
            moved = np.concatenate([moved, array[:, 2:]], axis=1)
        return moved.astype(np.float32)

    moved_keypoints = _move(original)
    if moved_keypoints is not None:
        try:
            setattr(face, "kps", moved_keypoints)
        except Exception:  # pragma: no cover - exotic face objects
            pass

    for attribute in (
        "_roopboost_landmark_68",
        "landmark_3d_68",
        "landmark_2d_68",
        "landmark_2d_106",
    ):
        points = getattr(face, attribute, None)
        if points is None and hasattr(face, "get"):
            points = face.get(attribute)
        if points is None:
            continue
        moved = _move(points)
        if moved is None:
            continue
        if isinstance(face, dict):
            face[attribute] = moved
        else:
            try:
                setattr(face, attribute, moved)
            except Exception:  # pragma: no cover
                pass

    bbox = getattr(face, "bbox", None)
    if bbox is not None:
        box = np.asarray(bbox, dtype=np.float64).reshape(-1)
        if box.size >= 4:
            corners = np.array(
                [
                    [box[0], box[1]],
                    [box[2], box[1]],
                    [box[2], box[3]],
                    [box[0], box[3]],
                ],
                dtype=np.float64,
            )
            corners = apply_similarity(corners, scale, rotation, translation)
            moved_bbox = np.array(
                [
                    corners[:, 0].min(),
                    corners[:, 1].min(),
                    corners[:, 0].max(),
                    corners[:, 1].max(),
                ],
                dtype=np.float32,
            )
            try:
                setattr(face, "bbox", moved_bbox)
            except Exception:  # pragma: no cover
                pass
    return face


def _refresh_target_faces(
    image_bgr: np.ndarray,
    face_indices: Sequence[int],
    landmark_provider: Any = None,
) -> List[Any]:
    """Re-detect every requested face on ``image_bgr`` with fresh landmarks.

    Refiners such as LivePortrait and the diffusion crop repaint the face at a
    slightly different position.  Reusing the pre-refiner coordinates for the
    next stage (and for the final mouth lock) stamps features into the wrong
    place, which is the second half of the "two eyebrows / crooked mouth" bug.
    """
    refreshed: List[Any] = []
    for face_num in face_indices:
        face = get_face_single(image_bgr, face_index=int(face_num))
        if face is None:
            continue
        refreshed.append(
            _attach_predicted_landmarks(face, landmark_provider, image_bgr)
        )
    return refreshed


def _landmark_drift(before: np.ndarray, after: np.ndarray) -> Optional[float]:
    """Median rigid displacement between two landmark sets, as a fraction of span.

    Expression-sensitive points (brows / lips) are excluded so a smile from
    LivePortrait is not mistaken for a broken render.  Returns ``None`` when the
    two sets are not comparable.
    """
    a = np.asarray(before, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(after, dtype=np.float64).reshape(-1, 2)
    if a.shape != b.shape or a.shape[0] < 3:
        return None
    if a.shape[0] == 68:
        # iBUG: jaw + nose bridge / eyes.  Brows and lips move with expression.
        stable = np.concatenate([np.arange(0, 17), np.arange(27, 48)])
    else:
        stable = np.arange(a.shape[0])
    span = float(max(np.ptp(a[:, 0]), np.ptp(a[:, 1])))
    if span < 4.0:
        return None
    displacement = np.linalg.norm(b[stable] - a[stable], axis=1)
    return float(np.median(displacement) / span)


def _refiner_sequence(refiner: Any) -> List[Any]:
    """Normalise ``refiner`` (single, list or tuple) into a flat list."""
    if refiner is None:
        return []
    if isinstance(refiner, (list, tuple)):
        return [item for item in refiner if item is not None]
    return [refiner]


def _refiner_needs_identity(refiner: Any) -> bool:
    """True when any stage consumes IP-Adapter/FaceID identity conditioning."""
    return any(
        getattr(item, "needs_identity", False)
        for item in _refiner_sequence(refiner)
    )


def _source_embedding(source_face: Any) -> Optional[np.ndarray]:
    """Normalised ArcFace embedding of the source face, if it has one."""
    embedding = getattr(source_face, "normed_embedding", None)
    if embedding is None:
        return None
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        return None
    return vector / norm


def _face_identity_cosine(
    image_bgr: np.ndarray,
    embedding: Optional[np.ndarray],
    face_index: int = 0,
) -> Optional[float]:
    """Cosine similarity between the largest face in ``image_bgr`` and ``embedding``."""
    if embedding is None:
        return None
    image = Image.fromarray(cv2.cvtColor(np.asarray(image_bgr), cv2.COLOR_BGR2RGB))
    face = get_face_single(_face_detection_array(image), int(face_index))
    if face is None:
        return None
    vector = np.asarray(face.normed_embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        return None
    return float((vector / norm) @ embedding)


def _apply_face_refiner(
    result_bgr: np.ndarray,
    original_bgr: np.ndarray,
    target_faces: List[Any],
    refiner: Any,
    *,
    identity_guard: Optional[np.ndarray] = None,
    guard_floor: float = 0.25,
    guard_drop: float = 0.20,
    face_indices: Optional[Sequence[int]] = None,
    landmark_provider: Any = None,
    geometry_guard: float = 0.06,
    identity: Any = None,
) -> np.ndarray:
    refiners = _refiner_sequence(refiner)
    if not refiners:
        return result_bgr

    original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    result = result_bgr
    guard = None
    if identity_guard is not None:
        guard = np.asarray(identity_guard, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(guard))
        guard = guard / norm if norm > 0.0 else None
    current_score = _face_identity_cosine(result, guard) if guard is not None else None
    for face_index, face in enumerate(target_faces):
        points = _face_points(face)
        for item in refiners:
            if getattr(item, "requires_68", False) and points.shape[0] != 68:
                logger.warning(
                    "%s needs 68 iBUG landmarks, detector returned %d; skipping",
                    type(item).__name__,
                    points.shape[0],
                )
                continue
            rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
            call_kwargs: dict = {"mask_points": points}
            if identity is not None and getattr(item, "needs_identity", False):
                call_kwargs["identity"] = identity
            try:
                refined = item(rgb, reference=original_rgb, **call_kwargs)
            except TypeError:
                # Simpler refiners may not accept a reference frame (or identity).
                try:
                    refined = item(rgb, **call_kwargs)
                except TypeError:
                    call_kwargs.pop("identity", None)
                    refined = item(rgb, mask_points=points)
            candidate = cv2.cvtColor(
                np.clip(np.asarray(refined), 0, 255).astype(np.uint8),
                cv2.COLOR_RGB2BGR,
            )
            score = None
            if guard is not None:
                score = _face_identity_cosine(candidate, guard)
                if (
                    score is not None
                    and current_score is not None
                    and score < guard_floor
                    and score < current_score - guard_drop
                ):
                    # A repaint/relight stage reverted the face to the target's
                    # identity: keep the previous frame instead of losing the
                    # swap, and say which stage did it.
                    logger.warning(
                        "%s reverted the swapped identity (cos_source %.2f -> "
                        "%.2f); keeping the pre-refiner face",
                        type(item).__name__,
                        current_score,
                        score,
                    )
                    print(
                        f"[refiner-guard] skipped {type(item).__name__} "
                        f"cos_source {current_score:.2f} -> {score:.2f}",
                        flush=True,
                    )
                    continue

            # Geometry guard + landmark refresh.  A stage that re-renders the
            # face (LivePortrait, SDXL, IC-Light) moves it a little; the next
            # stage must measure the *new* position, otherwise the mouth lock
            # and the occlusion pass work on stale coordinates.
            if (
                face_indices is not None
                and face_index < len(face_indices)
                and getattr(item, "moves_geometry", True)
            ):
                # Re-detect only this face: mapping a batch of refreshes back by
                # position breaks when one requested index was not found.
                refreshed = _refresh_target_faces(
                    candidate, [face_indices[face_index]], landmark_provider
                )
                if len(refreshed) == 1:
                    new_face = refreshed[0]
                    new_points = _face_points(new_face)
                    drift = _landmark_drift(points, new_points)
                    if drift is not None and drift > float(geometry_guard):
                        logger.warning(
                            "%s shifted the face by %.1f%% of its span (> %.1f%%); "
                            "keeping the pre-refiner face",
                            type(item).__name__,
                            100.0 * drift,
                            100.0 * float(geometry_guard),
                        )
                        print(
                            f"[refiner-guard] skipped {type(item).__name__} "
                            f"geometry drift {100.0 * drift:.1f}%",
                            flush=True,
                        )
                        continue
                    target_faces[face_index] = new_face
                    face = new_face
                    points = new_points

            if guard is not None and score is not None:
                print(
                    f"[refiner] {type(item).__name__} cos_source "
                    f"{current_score if current_score is None else round(current_score, 3)}"
                    f" -> {round(score, 3)}",
                    flush=True,
                )
                current_score = score
            result = candidate
    return result


def _warp_target_for_mouth(
    target_bgr: np.ndarray,
    old_points: Sequence[np.ndarray],
    new_points: Sequence[np.ndarray],
) -> tuple[List[np.ndarray], List[np.ndarray]]:
    """Move target mouth pixels onto the *result* face pose.

    Refiners (and sometimes the swapper itself) move the face by a few pixels,
    so the target mouth has to be sampled where it ended up.  Only the rigid
    pose is estimated, and only from nose/eye landmarks (iBUG 27-47): using the
    lips would fit the closed expression of the swapped face and squeeze the
    target's open mouth shut -- which is exactly how "the mouth never opens"
    happened.

    Returns ``(target_images, target_points)`` with one entry per face:
    ``target_images[i]`` is the target frame warped by face *i*'s pose and
    ``target_points[i]`` are the target's own (open/closed) landmarks in the
    same coordinates.  Mouth masks must use the latter, never the swapped
    face's landmarks.
    """
    targets: List[np.ndarray] = []
    points_out: List[np.ndarray] = []
    for before, after in zip(old_points, new_points):
        a = np.asarray(before, dtype=np.float64).reshape(-1, 2)
        b = np.asarray(after, dtype=np.float64).reshape(-1, 2)
        warped_target = target_bgr
        warped_points = a.copy()
        if a.shape == b.shape and a.shape[0] >= 5:
            if a.shape[0] == 68:
                # Nose bridge / nostrils / eyes: stable while the mouth opens.
                stable = np.arange(27, 48)
            else:
                stable = np.arange(a.shape[0])
            displacement = np.linalg.norm(b[stable] - a[stable], axis=1)
            if float(np.median(displacement)) >= 1.0:
                matrix, _ = cv2.estimateAffinePartial2D(
                    a[stable].astype(np.float32),
                    b[stable].astype(np.float32),
                    method=cv2.LMEDS,
                )
                if matrix is not None:
                    warped_target = cv2.warpAffine(
                        target_bgr,
                        matrix,
                        (target_bgr.shape[1], target_bgr.shape[0]),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    warped_points = cv2.transform(
                        a.astype(np.float64)[None], matrix
                    )[0]
        targets.append(warped_target)
        points_out.append(warped_points)
    return targets, points_out


def _restore_target_mouth_at(
    result_bgr: np.ndarray,
    target_bgr: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """Composite one target mouth (lips + cavity) onto the swap."""
    from scripts.flame_identity.mouth import mouth_mask

    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if points.shape[0] != 68:
        return result_bgr
    mask = mouth_mask(
        points,
        result_bgr.shape,
        include_inner=True,
        feather=0.10,
        padding=0.03,
    )
    if int(mask.max()) == 0:
        return result_bgr
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    blended = (
        result_bgr.astype(np.float32) * (1.0 - alpha)
        + target_bgr.astype(np.float32) * alpha
    )
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _restore_target_mouth(
    result_bgr: np.ndarray,
    target_bgr: np.ndarray,
    target_faces: Sequence[Any],
) -> np.ndarray:
    """Copy the target's lips and inner mouth back over the swap.

    Used when the caller asked for ``include_lips=False``: without a face
    parser the swap would otherwise repaint the lips from the source.  Only
    faces with 68 iBUG landmarks can be masked; others are left alone.
    """
    result = result_bgr
    for face in target_faces:
        result = _restore_target_mouth_at(
            result, target_bgr, _face_points(face)
        )
    return result


def _union_face_mask(
    target_faces: Sequence[Any], shape: Sequence[int], feather: float = 0.08
) -> np.ndarray:
    """Union of every face mask, so one whole-frame blend keeps all swaps."""
    from scripts.flame_identity.harmonize import mask_from_points

    mask = np.zeros(tuple(shape[:2]), dtype=np.uint8)
    for face in target_faces:
        points = _face_points(face)
        if points.shape[0] < 3:
            continue
        part = mask_from_points(points, shape, feather=feather)
        mask = np.maximum(mask, part)
    return mask


def _apply_seam_blend(
    result_bgr: np.ndarray,
    original_bgr: np.ndarray,
    target_faces: Sequence[Any],
    blender: Any,
    feather: float = 0.0,
) -> np.ndarray:
    """Run one multiband / compositing pass over the union of all faces.

    Blending per face would let the second face's ``background`` overwrite the
    first swap, so this pass is done once with a union mask.  The union mask is
    kept hard (``feather=0``) here: ``multiband_blend`` smooths every frequency
    band itself, while a pre-feathered mask made the coarsest band mix the
    target's lighting deep inside the swapped face and undo the refiner work.
    """
    from scripts.flame_identity.blending import cover_changed_region, multiband_blend

    mask = _union_face_mask(target_faces, result_bgr.shape, feather=feather)
    # The landmark hull is smaller than the region the swapper repainted; without
    # the actually-changed pixels the background (target face) wins over the
    # outer swap and the identity reverts.  See cover_changed_region().
    mask = cover_changed_region(
        result_bgr, original_bgr, base_mask=mask, threshold=6, grow=0.02
    )
    if int(mask.max()) == 0:
        return result_bgr

    foreground = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
    background = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    try:
        blended = blender(foreground, reference=background, mask=mask)
    except TypeError:
        blended = multiband_blend(foreground, background, mask)
    return cv2.cvtColor(
        np.clip(np.asarray(blended), 0, 255).astype(np.uint8),
        cv2.COLOR_RGB2BGR,
    )


def identity_transfer_score(
    source_face: Any,
    result_img: Image.Image,
    target_img: Image.Image,
    face_index: int = 0,
):
    """Measure how much of the *source* identity survived the swap.

    Returns ``(cos_source, cos_target)`` -- cosine similarity between the swapped
    face embedding and the two input identities -- or ``None`` when no face can
    be measured.  The 256 swappers fall back to the target face when the source
    embedding is unusable (a near-profile source photo is the usual reason), so
    callers can explain that instead of returning an unchanged image.
    """
    if source_face is None:
        return None
    source_embedding = getattr(source_face, "normed_embedding", None)
    if source_embedding is None:
        return None
    result_face = get_face_single(_face_detection_array(result_img), face_index)
    target_face = get_face_single(_face_detection_array(target_img), face_index)
    if result_face is None or target_face is None:
        return None
    swapped = np.asarray(result_face.normed_embedding, dtype=np.float32)
    source_vector = np.asarray(source_embedding, dtype=np.float32)
    target_vector = np.asarray(target_face.normed_embedding, dtype=np.float32)
    return (
        float(swapped @ source_vector),
        float(swapped @ target_vector),
    )


def _apply_head_swap(
    source_image: Any,
    target_bgr: np.ndarray,
    source_face: Any,
    target_points: Sequence[np.ndarray],
    *,
    strength: float = 1.0,
    include_neck: bool = False,
    include_face: bool = False,
    head_scale: float = 1.0,
    landmark_provider: Any = None,
) -> np.ndarray:
    """Transfer the source head shell (hair, ears, contour) onto the target.

    Runs before the face swapper.  Only the outer head shell is pasted, on the
    target landmarks measured on the *original* frame; the target's inner face
    is left in place so the swapper repaints it with the target's own
    landmarks and mouth expression.  The source face gets the same 68-point
    landmark provider as the target: mixing a provider (HRFFA) on the target
    with the detector's native 68 points on the source shifted and rescaled the
    pasted head.  Returns the frame unchanged when the source has no 68-point
    map.
    """
    from scripts.flame_identity.head_swap import swap_head

    if landmark_provider is not None:
        source_bgr = _face_detection_array(_as_pil_image(source_image))
        _attach_predicted_landmarks(source_face, landmark_provider, source_bgr)

    try:
        source_points = _face_points(source_face)
    except Exception:
        source_points = np.empty((0, 2))
    if source_points.shape[0] != 68:
        logger.info("Head swap skipped: no 68-point landmarks on the source face")
        return target_bgr

    source_rgb = np.asarray(_as_pil_image(source_image).convert("RGB"))
    result = target_bgr
    for points in target_points:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if points.shape != (68, 2):
            continue
        target_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        try:
            swapped_rgb = swap_head(
                source_rgb,
                target_rgb,
                source_points,
                points,
                strength=float(strength),
                include_neck=bool(include_neck),
                include_face=bool(include_face),
                head_scale=float(head_scale),
            )
        except Exception as exc:  # pragma: no cover - guard for odd detections
            logger.warning("Head swap failed: %s", exc)
            continue
        result = cv2.cvtColor(swapped_rgb, cv2.COLOR_RGB2BGR)
    return result


def _apply_qwen_head_swap(
    source_image: Any,
    target_bgr: np.ndarray,
    source_face: Any,
    target_face: Any,
    *,
    strength: float = 1.0,
    landmark_provider: Any = None,
) -> Optional[np.ndarray]:
    """Paint the source head onto the target with Qwen-Image-Edit-2511.

    The Qwen-Image-Edit-2511 + BFS head-swap LoRA stage (see
    :mod:`scripts.flame_identity.qwen_edit`) repaints the target's head as the
    source's head while keeping the target photo's lighting, background and
    body, and copies the target's eye direction, head rotation and
    micro-expressions.  Returns the edited frame in BGR, or ``None`` when the
    Qwen backend is unavailable or fails: the caller then falls back to the
    model-free shell transfer in :func:`_apply_head_swap`.
    """
    from scripts.flame_identity import qwen_edit

    if not qwen_edit.is_available():
        return None
    try:
        source_rgb = np.asarray(_as_pil_image(source_image).convert("RGB"))
        if landmark_provider is not None:
            _attach_predicted_landmarks(
                source_face,
                landmark_provider,
                cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR),
            )
        try:
            source_points = _face_points(source_face)
        except Exception:
            source_points = None
        if source_points is not None and source_points.shape[0] < 5:
            source_points = None
        try:
            target_points = (
                _face_points(target_face) if target_face is not None else None
            )
        except Exception:
            target_points = None
        if target_points is not None and target_points.shape[0] < 5:
            target_points = None
        head_swap = qwen_edit.get_head_swap()
        target_rgb = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2RGB)
        edited_rgb = head_swap.swap(
            source_rgb,
            target_rgb,
            source_points=source_points,
            target_points=target_points,
            strength=float(strength),
        )
    except Exception as exc:
        logger.warning(
            "Qwen head swap unavailable (%s); falling back to the model-free "
            "head shell",
            exc,
        )
        return None
    return cv2.cvtColor(np.asarray(edited_rgb), cv2.COLOR_RGB2BGR)


def swap_face(
    source_img: Image.Image,
    target_img: Image.Image,
    model: Union[str, None] = None,
    faces_index: Set[int] = {0},
    upscale_options: Union[UpscaleOptions, None] = None,
    *,
    source_images: Optional[Sequence[Image.Image]] = None,
    face_parser: Any = None,
    refiner: Any = None,
    seam_blender: Any = None,
    include_lips: bool = True,
    include_neck: bool = False,
    swapper: Any = None,
    source_face: Any = None,
    preserve_mouth: bool = True,
    mouth_strength: float = 1.0,
    lip_color: float = 0.0,
    landmark_provider: Any = None,
    landmark_smoother: Any = None,
    nsfw_check: bool = False,
    include_head: bool = False,
    head_strength: float = 1.0,
    head_include_neck: bool = False,
    head_scale: float = 1.0,
    head_backend: str = "auto",
) -> ImageResult:
    """Swap faces, optionally fusing several source views and protecting occluders.

    ``source_images`` adds 2-4 extra views of the *same* person; their ArcFace
    embeddings are averaged before the swap.  ``face_parser`` is an
    ``OnnxFaceParser`` (or any ``parse(rgb) -> labels`` object): once the swap
    is done, hair / glasses / hats are copied back from the target frame.
    ``refiner`` is a ``Refiner`` or a *list* of them (e.g.
    ``[CameraMatcher(), SphericalHarmonicsRelighter(), GazeLock()]``) and runs
    per face in the given order, before the parser composite.  ``seam_blender``
    is an optional whole-frame compositor (``PyramidBlender`` or
    ``multiband_blend``-compatible callable) applied once to the union of all
    faces, after the refiners and before the parser.

    ``swapper`` replaces the insightface model with any object exposing
    ``swap(image_bgr, source_face, target_face)`` -- e.g.
    :class:`scripts.flame_identity.hyperswap.HyperSwap256`.  ``preserve_mouth``
    (default on) keeps the target's *mouth expression*: an open mouth takes its
    lips and cavity from the target (otherwise a swap with closed lips kept the
    mouth shut), while a closed mouth keeps the swapped lips and only protects
    the lip seam.  ``lip_color`` optionally matches the target lip tone.  Both
    are model-free and work even when no face parser is installed.  Set
    ``preserve_mouth=False`` with ``include_lips=True`` to let the source
    lips/mouth through untouched; ``include_lips=False`` always keeps the
    target's lips.

    ``landmark_smoother`` is a stateful video helper (usually
    :class:`scripts.flame_identity.temporal.LandmarkSmoother`).  It filters the
    five alignment points across frames and applies the same rigid delta to the
    68-point map, cutting the frame-to-frame "face tremble" that becomes more
    visible with high-resolution pixel boost.

    ``nsfw_check`` is off by default.  Pass ``True`` to run the optional
    ``ifnude`` gate and skip the swap on confidently explicit images.

    ``include_head`` (default off) adds the head-swap stage before the face
    swap.  With the Qwen-Image-Edit-2511 + BFS head-swap LoRA backend
    (``head_backend="auto"``, used when torch/diffusers/CUDA are available) the
    target's head is repainted as the source's head (hair, eye colour, nose
    structure) while the target photo's lighting, background, body, eye
    direction, head rotation and micro-expressions are kept; the face swapper
    then swaps the inner face identity with the target landmarks and the mouth
    lock stays active.  ``head_backend="classic"`` forces the model-free shell
    transfer (source hair/ears/contour pasted around the untouched target
    inner face), which is also the automatic fallback when the Qwen backend is
    unavailable.  ``head_strength`` scales the head edit (0..1) and blends the
    Qwen result back over the target; ``head_scale`` grows/shrinks the
    model-free mask; ``head_include_neck`` (default off) is only used by the
    model-free shell.
    """
    result_image = target_img
    try:
        converted = convert_to_sd(target_img, check_nsfw=nsfw_check)
    except TypeError:  # a monkeypatched / older convert_to_sd(image) signature
        converted = convert_to_sd(target_img)
    scale, fn = converted[0], converted[1]
    if scale:
        logger.warning(
            "NSFW filtri hədəf şəkli işarələdi; swap atlandı. "
            "Filtri söndürmək üçün UI-da «NSFW filtri» seçimini bağlayın."
        )
    # Head swap only transfers the outer head shell (hair, ears, contour); the
    # target's inner face, expression and lips stay in place, so the mouth
    # lock / lip selection keep their normal meaning with or without it.
    effective_preserve_mouth = bool(preserve_mouth)
    effective_include_lips = bool(include_lips)
    if (model is not None or swapper is not None) and not scale:
        # ``source_img`` may itself be a list; keep the old single-image API.
        if isinstance(source_img, (list, tuple)):
            if source_images is None:
                source_images = list(source_img[1:])
            source_img = source_img[0]

        source_views = [_as_pil_image(source_img)]
        source_views.extend(_as_pil_image(item) for item in (source_images or []))

        if source_face is None:
            source_faces = []
            for view in source_views:
                face = get_face_single(_face_detection_array(view), face_index=0)
                if face is not None:
                    source_faces.append(face)
            if source_faces:
                source_face = (
                    _fuse_source_faces(source_faces)
                    if len(source_faces) > 1
                    else source_faces[0]
                )

        if source_face is not None:
            original_target_bgr = cv2.cvtColor(
                np.array(target_img), cv2.COLOR_RGB2BGR
            )
            target_bgr = original_target_bgr
            model_path = (
                os.path.join(os.path.abspath(os.path.dirname(__file__)), model)
                if model is not None
                else None
            )
            face_swapper = (
                None if swapper is not None else getFaceSwapModel(model_path)
            )

            if model_path is not None:
                try:
                    from scripts.flame_identity.refine import describe_swapper_model

                    model_info = describe_swapper_model(model_path)
                    if model_info.get("is_low_resolution") and refiner is None:
                        logger.info(
                            "Swapper input is %s px; a 256/512 model or a "
                            "FaceCropRefiner will add pore-level detail.",
                            model_info.get("input_size"),
                        )
                except Exception:
                    pass

            target_face_indices = list(faces_index)
            head_active = bool(include_head and head_strength > 0)
            backend = str(head_backend or "auto").strip().lower()
            base_target_bgr = original_target_bgr
            qwen_head_applied = False
            if head_active and backend != "classic":
                # Qwen-Image-Edit-2511 head stage: repaint the head on the
                # target *before* the target faces are measured, so every later
                # stage (swapper, refiners, mouth lock) works in the edited
                # geometry.
                probe_face = None
                for face_num in target_face_indices:
                    probe_face = get_face_single(
                        base_target_bgr, face_index=face_num
                    )
                    if probe_face is not None:
                        break
                if probe_face is not None:
                    _attach_predicted_landmarks(
                        probe_face, landmark_provider, base_target_bgr
                    )
                    edited_bgr = _apply_qwen_head_swap(
                        source_views[0],
                        base_target_bgr,
                        source_face,
                        probe_face,
                        strength=float(head_strength),
                        landmark_provider=landmark_provider,
                    )
                    if edited_bgr is not None:
                        original_target_bgr = edited_bgr
                        target_bgr = edited_bgr
                        qwen_head_applied = True

            def _detect_target_faces(image_bgr: np.ndarray):
                faces = []
                indices = []
                for face_num in target_face_indices:
                    target_face = get_face_single(
                        image_bgr, face_index=face_num
                    )
                    if target_face is None:
                        logger.info(f"No target face found for {face_num}")
                        continue
                    _attach_predicted_landmarks(
                        target_face, landmark_provider, image_bgr
                    )
                    _stabilize_face_landmarks(
                        target_face, landmark_smoother, key=int(face_num)
                    )
                    faces.append(target_face)
                    indices.append(int(face_num))
                return faces, indices

            # Detect the target faces once on the *original* frame (or on the
            # Qwen head-swap frame when that stage ran).  The face swapper must
            # align with the target's own landmarks, not with landmarks
            # re-measured on a pasted head (that made the swapped face slide
            # against the head).
            target_faces, detected_face_indices = _detect_target_faces(
                original_target_bgr
            )
            if not target_faces and qwen_head_applied:
                logger.warning(
                    "No face detected on the Qwen head-swap result; reverting "
                    "to the original target for the face swap"
                )
                original_target_bgr = base_target_bgr
                target_bgr = base_target_bgr
                qwen_head_applied = False
                target_faces, detected_face_indices = _detect_target_faces(
                    original_target_bgr
                )
            # Remember where the face was *before* the generative stages.  The
            # target mouth must later be warped from this geometry to wherever
            # the refiner put the face.
            initial_target_points = [_face_points(face) for face in target_faces]

            if head_active and target_faces and not qwen_head_applied:
                # Model-free shell transfer (force with head_backend="classic"
                # or automatic fallback when Qwen is unavailable / failed).
                target_bgr = _apply_head_swap(
                    source_views[0],
                    original_target_bgr,
                    source_face,
                    initial_target_points,
                    strength=head_strength,
                    include_neck=head_include_neck,
                    head_scale=head_scale,
                    landmark_provider=landmark_provider,
                )

            result = target_bgr
            for target_face in target_faces:
                if swapper is not None:
                    result = swapper.swap(result, source_face, target_face)
                else:
                    result = face_swapper.get(result, target_face, source_face)

            # IP-Adapter / FaceID identity reference: the source face crop for
            # image-prompt adapters and the normalised ArcFace vector for
            # IP-Adapter-FaceID.  Building it once per frame keeps the refiner
            # from drifting away from the source identity.
            identity_reference = (
                {
                    "image": _identity_crop(source_views[0], source_face),
                    "embedding": _source_embedding(source_face),
                }
                if _refiner_needs_identity(refiner)
                else None
            )

            if refiner is not None and target_faces:
                result = _apply_face_refiner(
                    result,
                    target_bgr,
                    target_faces,
                    refiner,
                    identity_guard=_source_embedding(source_face),
                    face_indices=detected_face_indices,
                    landmark_provider=landmark_provider,
                    identity=identity_reference,
                )

            mask_faces = target_faces
            if (seam_blender is not None or face_parser is not None) and target_faces:
                # Seam blending / parsing run after the generative stages; make
                # sure their masks describe the face as it is *now*, not where
                # the swapper left it.  Keep target_faces untouched: the mouth
                # step needs the *target's* expression landmarks, not the
                # (possibly closed) mouth measured on the swapped image.
                refreshed = _refresh_target_faces(
                    result, detected_face_indices, landmark_provider
                )
                if len(refreshed) == len(target_faces):
                    mask_faces = refreshed

            if seam_blender is not None and mask_faces:
                blended = _apply_seam_blend(
                    result, target_bgr, mask_faces, seam_blender
                )
                guard = _source_embedding(source_face)
                before = _face_identity_cosine(result, guard)
                after = _face_identity_cosine(blended, guard)
                if (
                    before is not None
                    and after is not None
                    and after < 0.25
                    and after < before - 0.20
                ):
                    logger.warning(
                        "Seam blending reverted the swapped identity "
                        "(cos_source %.2f -> %.2f); keeping the unblended swap",
                        before,
                        after,
                    )
                    print(
                        "[refiner-guard] skipped seam blend "
                        f"cos_source {before:.2f} -> {after:.2f}",
                        flush=True,
                    )
                else:
                    result = blended

            if face_parser is not None:
                from scripts.flame_identity.parsing import composite_with_parsing

                original_rgb = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2RGB)
                swapped_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
                parsed = composite_with_parsing(
                    swapped_rgb,
                    original_rgb,
                    face_parser,
                    include_lips=effective_include_lips,
                    include_neck=include_neck,
                    protect_mouth=effective_preserve_mouth,
                    parse_swapped=True,
                )
                result = cv2.cvtColor(parsed.image, cv2.COLOR_RGB2BGR)

            if target_faces and (
                not effective_include_lips or effective_preserve_mouth
            ):
                # Use the target's own mouth landmarks, moved only by the rigid
                # face pose measured on nose/eye points.  Re-detecting the mouth
                # on the swapped image would measure the *swapped* expression;
                # that closed an open target mouth and squeezed the chin.
                current_points = [_face_points(face) for face in mask_faces]
                mouth_targets, mouth_points = _warp_target_for_mouth(
                    original_target_bgr, initial_target_points, current_points
                )
            else:
                mouth_targets, mouth_points = [], []

            if not effective_include_lips:
                # "Ağız/dodaq swapı" seçimi bağlıdır: parser olsa da olmasa da
                # hədəfin dodaqları və ağız boşluğu qalsın.
                for target_image, points in zip(mouth_targets, mouth_points):
                    result = _restore_target_mouth_at(
                        result, target_image, points
                    )

            if effective_preserve_mouth:
                # Run last: seam blending and the parser pass may both touch the
                # mouth, and the target's mouth must win in every case.  An open
                # target mouth is an expression, so its lips + cavity are taken
                # from the target (see lock_mouth); a closed mouth keeps the
                # swapped lips and only protects the seam.
                from scripts.flame_identity.mouth import lock_mouth

                for target_image, points in zip(mouth_targets, mouth_points):
                    if points.shape[0] != 68:
                        continue
                    result = lock_mouth(
                        result,
                        target_image,
                        points,
                        strength=mouth_strength,
                        lip_color=lip_color,
                        color_order="bgr",
                    )

            result_image = Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
            if upscale_options is not None:
                result_image = upscale_image(result_image, upscale_options)
        else:
            logger.info("No source face found")
    result_image.save(fn.name)
    return ImageResult(path=fn.name)
