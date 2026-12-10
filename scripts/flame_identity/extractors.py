"""Pluggable sources of 68-point landmarks.

The retargeting core only needs a ``(68, 2)`` array, so every detector can be
plugged in: insightface, dlib, mediapipe, EMOCA's projected mesh or a JSON dump.
Keeping this behind a tiny protocol is what lets the prototype run (and be
tested) without insightface installed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Protocol, Sequence, runtime_checkable

import cv2
import numpy as np

from .align import align_face, five_points_from_68
from .landmarks import validate_landmarks
from .onnx_providers import onnx_runtime, resolve_providers
from .types import LandmarksUnavailable


def _ctx_id_for(providers: Sequence[str]) -> int:
    """insightface ``ctx_id``: CUDA siyahıda varsa 0, əks halda -1."""
    return 0 if "CUDAExecutionProvider" in providers else -1


@runtime_checkable
class LandmarkProvider(Protocol):
    """Anything that can return 68 iBUG landmarks for an RGB image."""

    def detect(self, image_rgb: np.ndarray) -> np.ndarray:  # pragma: no cover
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Anything that can return a face-recognition embedding for an RGB image."""

    def embed(self, image_rgb: np.ndarray) -> np.ndarray:  # pragma: no cover
        ...


class ArrayProvider:
    """Static landmarks, useful for tests, batches and pre-annotated datasets."""

    def __init__(self, points: Sequence[Sequence[float]]) -> None:
        self.points = validate_landmarks(points)

    def detect(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.points.copy()


class JsonProvider:
    """Load landmarks from ``{"points": [[x, y], ...]}`` (or a bare list)."""

    def __init__(self, path: str | Path, key: str = "points") -> None:
        self.path = Path(path).expanduser()
        if not self.path.is_file():
            raise LandmarksUnavailable(f"landmark file not found: {self.path}")
        with open(self.path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            if key not in data:
                raise LandmarksUnavailable(
                    f"{self.path} has no '{key}' entry (keys: {sorted(data)})"
                )
            data = data[key]
        self.points = validate_landmarks(data)

    def detect(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.points.copy()


class CallableProvider:
    """Wrap ``fn(image_rgb) -> (68, 2)``, e.g. a dlib or mediapipe adapter."""

    def __init__(self, fn: Callable[[np.ndarray], Sequence[Sequence[float]]]) -> None:
        if not callable(fn):
            raise TypeError("CallableProvider expects a callable")
        self.fn = fn

    def detect(self, image_rgb: np.ndarray) -> np.ndarray:
        return validate_landmarks(self.fn(image_rgb))


class InsightFaceProvider:
    """insightface ``FaceAnalysis`` provider.

    Requires a pack that exposes ``landmark_3d_68`` (the ``buffalo_l`` bundle
    ships ``landmark_2d_106`` instead).  Rather than guessing a 106 -> 68
    mapping -- which silently degrades jaw measurements -- we raise a clear
    error and let the caller supply another provider.
    """

    def __init__(
        self,
        face_index: int = 0,
        det_size: Sequence[int] = (640, 640),
        providers: Optional[Sequence[str]] = None,
        name: str = "buffalo_l",
    ) -> None:
        self.face_index = int(face_index)
        self.det_size = tuple(int(v) for v in det_size)
        self.providers = list(providers) if providers else None
        self.name = name
        self._analyser: Any = None

    def _ensure(self) -> Any:
        if self._analyser is None:
            try:
                import insightface
            except ImportError as exc:  # pragma: no cover - depends on env
                raise LandmarksUnavailable(
                    "insightface is not installed; install it or pass another "
                    "landmark provider"
                ) from exc

            providers, ctx_id = onnx_runtime()
            self._analyser = insightface.app.FaceAnalysis(
                name=self.name, providers=self.providers or providers
            )
            # ``ctx_id`` must match the provider list: insightface switches the
            # detector back to CPU when it gets -1, even with CUDA available.
            self._analyser.prepare(
                ctx_id=ctx_id if self.providers is None else _ctx_id_for(self.providers),
                det_size=self.det_size,
            )
        return self._analyser

    def detect(self, image_rgb: np.ndarray) -> np.ndarray:
        import cv2

        analyser = self._ensure()
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        faces = analyser.get(bgr)
        if not faces:
            raise LandmarksUnavailable("no face detected in the image")

        faces = sorted(faces, key=lambda face: float(face.bbox[0]))
        if not -len(faces) <= self.face_index < len(faces):
            raise LandmarksUnavailable(
                f"face index {self.face_index} out of range ({len(faces)} faces)"
            )
        face = faces[self.face_index]

        points = getattr(face, "landmark_3d_68", None)
        if points is None:
            raise LandmarksUnavailable(
                "the loaded insightface pack exposes no landmark_3d_68; "
                "this module needs 68 iBUG points. Use a 68-point detector "
                "(e.g. dlib/mediapipe wrapper) via CallableProvider."
            )
        return validate_landmarks(np.asarray(points)[:, :2])


class FaceFusion68LandmarkProvider:
    """Estimate 68 iBUG points from five face landmarks with FaceFusion FAN."""

    _FFHQ_TEMPLATE = np.asarray(
        [
            [0.37691676, 0.46864664],
            [0.62285697, 0.46912813],
            [0.50123859, 0.61331904],
            [0.39308822, 0.72541100],
            [0.61150205, 0.72490465],
        ],
        dtype=np.float32,
    )

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        *,
        session: Any = None,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        if model_path is None and session is None:
            raise ValueError("pass model_path or an ONNX session")
        self.model_path = Path(model_path).expanduser() if model_path else None
        self._session = session
        self.providers = list(providers) if providers else None

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        if self.model_path is None or not self.model_path.is_file():
            raise LandmarksUnavailable(
                f"68-point model not found: {self.model_path}"
            )
        try:
            import onnxruntime
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise LandmarksUnavailable(
                "onnxruntime is required for FaceFusion68LandmarkProvider"
            ) from exc
        self._session = onnxruntime.InferenceSession(
            str(self.model_path),
            providers=self.providers or resolve_providers(),
        )
        return self._session

    def predict(self, points5: Sequence[Sequence[float]]) -> np.ndarray:
        points = np.asarray(points5, dtype=np.float32)
        if points.shape != (5, 2) or not np.all(np.isfinite(points)):
            raise LandmarksUnavailable(
                f"expected five finite 2D face landmarks, got {points.shape}"
            )

        matrix, _ = cv2.estimateAffinePartial2D(
            points,
            self._FFHQ_TEMPLATE,
            method=cv2.RANSAC,
            ransacReprojThreshold=100,
        )
        if matrix is None:
            raise LandmarksUnavailable(
                "could not align five landmarks for the 68-point model"
            )
        aligned = cv2.transform(points[None], matrix).astype(np.float32)
        outputs = self._ensure_session().run(None, {"input": aligned})
        prediction = np.asarray(outputs[0], dtype=np.float32)
        if prediction.ndim == 3 and prediction.shape[0] == 1:
            prediction = prediction[0]
        if prediction.shape != (68, 2):
            raise LandmarksUnavailable(
                f"68-point model returned unsupported shape {prediction.shape}"
            )
        mapped = cv2.transform(
            prediction[None], cv2.invertAffineTransform(matrix)
        )[0]
        return validate_landmarks(mapped)


class _LandmarkFace(dict):
    """Minimal stand-in for ``insightface.app.common.Face``.

    ``insightface.model_zoo.landmark.Landmark.get`` reads ``face.bbox`` and
    stores the result with ``face[taskname] = pred``; a dict subclass provides
    both without depending on insightface's app package.
    """

    def __init__(self, bbox: Sequence[float]) -> None:
        super().__init__()
        self.bbox = np.asarray(bbox, dtype=np.float32).reshape(-1)[:4]


class InsightFace68LandmarkProvider:
    """Real 68-point landmarks from insightface's ``1k3d68.onnx``.

    ``FaceFusion68LandmarkProvider`` regresses 68 points from only five
    keypoints, so every mask, mouth lock and parser step inherits a systematic
    offset.  This provider runs the actual ``landmark_3d_68`` network on an
    aligned face crop, so the points are measured from pixels.  It needs the
    image and the detected face bbox, which the swapper supplies.
    """

    taskname = "landmark_3d_68"

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        *,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        if model_path is None:
            raise ValueError("pass the path to insightface's 1k3d68.onnx")
        self.model_path = Path(model_path).expanduser()
        self.providers = list(providers) if providers else None
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.model_path.is_file():
            raise LandmarksUnavailable(
                f"68-point landmark model not found: {self.model_path}"
            )
        try:
            import onnxruntime
            from insightface.model_zoo.landmark import Landmark
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise LandmarksUnavailable(
                "onnxruntime and insightface are required for the real "
                "68-point landmark model"
            ) from exc

        session = onnxruntime.InferenceSession(
            str(self.model_path),
            providers=self.providers or resolve_providers(),
        )
        # Construct Landmark directly instead of going through ModelRouter:
        # the router guesses the task from static input dimensions, while this
        # provider already knows it points at ``1k3d68.onnx``.
        model = Landmark(model_file=str(self.model_path), session=session)
        taskname = getattr(model, "taskname", None)
        if taskname != self.taskname:
            raise LandmarksUnavailable(
                f"{self.model_path.name} is not an insightface "
                f"landmark_3d_68 model (got {taskname!r})"
            )
        self._model = model
        return model

    def predict(
        self,
        points5: Sequence[Sequence[float]],
        *,
        image: Optional[np.ndarray] = None,
        bbox: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        points = np.asarray(points5, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 3:
            raise LandmarksUnavailable(
                f"expected at least three 2D keypoints, got {points.shape}"
            )
        if image is None or bbox is None:
            raise LandmarksUnavailable(
                "real 68-point landmarks need image= and bbox=; pass the frame "
                "you detected the face on"
            )
        bbox_array = np.asarray(bbox, dtype=np.float32).reshape(-1)
        if bbox_array.size < 4:
            raise LandmarksUnavailable(f"invalid face bbox: {bbox}")

        model = self._ensure_model()
        try:
            prediction = model.get(np.asarray(image), _LandmarkFace(bbox_array))
        except Exception as exc:  # pragma: no cover - model/library specific
            raise LandmarksUnavailable(
                f"68-point landmark inference failed: {exc}"
            ) from exc
        prediction = np.asarray(prediction, dtype=np.float64)
        if prediction.ndim != 2 or prediction.shape[0] != 68:
            raise LandmarksUnavailable(
                f"68-point model returned shape {prediction.shape}"
            )
        return validate_landmarks(prediction[:, :2])


class ArrayEmbeddingProvider:
    """Static embedding, useful for tests and pre-computed galleries."""

    def __init__(self, embedding: Sequence[float]) -> None:
        self.embedding = _unit(np.asarray(embedding, dtype=np.float64).reshape(-1))

    def embed(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.embedding.copy()


class CallableEmbeddingProvider:
    """Wrap ``fn(image_rgb) -> embedding`` (ArcFace, CLIP, custom)."""

    def __init__(self, fn: Callable[[np.ndarray], Sequence[float]]) -> None:
        if not callable(fn):
            raise TypeError("CallableEmbeddingProvider expects a callable")
        self.fn = fn

    def embed(self, image_rgb: np.ndarray) -> np.ndarray:
        return _unit(np.asarray(self.fn(image_rgb), dtype=np.float64).reshape(-1))


class InsightFaceEmbeddingProvider(InsightFaceProvider):
    """Reuse insightface's ``FaceAnalysis`` and return ``normed_embedding``.

    ``buffalo_l`` ships ArcFace recognition, so the embedding is the same
    identity signal the swapper conditions on.  This class deliberately
    inherits the detector lifecycle from :class:`InsightFaceProvider`.
    """

    def embed(self, image_rgb: np.ndarray) -> np.ndarray:
        import cv2

        analyser = self._ensure()
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        faces = analyser.get(bgr)
        if not faces:
            raise LandmarksUnavailable("no face detected in the image")

        faces = sorted(faces, key=lambda face: float(face.bbox[0]))
        if not -len(faces) <= self.face_index < len(faces):
            raise LandmarksUnavailable(
                f"face index {self.face_index} out of range ({len(faces)} faces)"
            )
        face = faces[self.face_index]

        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            embedding = getattr(face, "embedding", None)
        if embedding is None:
            raise LandmarksUnavailable(
                "the loaded insightface pack exposes no face embedding; "
                "use a recognition-enabled pack (e.g. buffalo_l)"
            )
        return _unit(np.asarray(embedding, dtype=np.float64))


def find_adaface_model() -> Optional[Path]:
    """Locate an AdaFace ONNX model without downloading anything."""
    env = os.environ.get("ROOP_ADAFACE_MODEL")
    if env:
        path = Path(env).expanduser()
        if path.is_file():
            return path
        raise LandmarksUnavailable(f"ROOP_ADAFACE_MODEL points to a missing file: {env}")

    root = Path(__file__).resolve().parents[2]
    for folder in (root / "models" / "roop", root / "models" / "adaface"):
        if not folder.is_dir():
            continue
        for pattern in ("*adaface*.onnx", "adaface*.onnx"):
            for candidate in sorted(folder.glob(pattern)):
                return candidate
    return None


def _kps_from_result(result: Any) -> np.ndarray:
    """Pull five alignment points out of a detector / face object."""
    if isinstance(result, (list, tuple)):
        if not result:
            raise LandmarksUnavailable("detector returned no faces")
        result = result[0]
    if isinstance(result, np.ndarray):
        points = result
        if points.ndim == 2 and points.shape[0] == 5:
            return points[:, :2].astype(np.float64)
        if points.ndim == 2 and points.shape[0] == 68:
            return five_points_from_68(points)
    kps = getattr(result, "kps", None)
    if kps is not None:
        points = np.asarray(kps, dtype=np.float64).reshape(-1, 2)
        if points.shape[0] >= 5:
            return points[:5]
    for attribute in ("landmark_3d_68", "landmark_2d_68", "landmark_2d_106"):
        points = getattr(result, attribute, None)
        if points is not None:
            array = np.asarray(points, dtype=np.float64)
            if array.ndim == 2 and array.shape[0] == 68:
                return five_points_from_68(array)
    raise LandmarksUnavailable(
        "detector result has no five-point keypoints; pass a detector that "
        "returns kps or 68 iBUG landmarks"
    )


class OnnxEmbeddingProvider:
    """Model-agnostic ONNX face-recognition provider (ArcFace / AdaFace / ...).

    The provider owns only *alignment + preprocessing + normalisation*.  Face
    detection is delegated to ``detector`` (any callable returning a face with
    ``kps`` / 68 landmarks) or to insightface when it is installed.  This keeps
    the class usable with a pre-computed aligned crop in tests and avoids
    hard-coding one model's mean/std (all of them are configurable).
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        *,
        session: Any = None,
        detector: Optional[Callable[[np.ndarray], Any]] = None,
        face_index: int = 0,
        input_size: Optional[Sequence[int]] = (112, 112),
        mean: Sequence[float] = (127.5, 127.5, 127.5),
        std: Sequence[float] = (128.0, 128.0, 128.0),
        color_order: str = "bgr",
        providers: Optional[Sequence[str]] = None,
        output_index: int = 0,
    ) -> None:
        if session is None and model_path is None:
            raise ValueError("pass model_path or an already-created session")
        if color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")
        self.model_path = Path(model_path).expanduser() if model_path else None
        self._session = session
        self.detector = detector
        self.face_index = int(face_index)
        self.input_size = tuple(int(v) for v in input_size) if input_size else None
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.maximum(
            np.asarray(std, dtype=np.float32).reshape(1, 1, 3), 1e-6
        )
        self.color_order = color_order
        self.providers = list(providers) if providers else None
        self.output_index = int(output_index)
        self._analyser: Any = None

    @property
    def available(self) -> bool:
        return self._session is not None or (
            self.model_path is not None and self.model_path.is_file()
        )

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        if self.model_path is None or not self.model_path.is_file():
            raise LandmarksUnavailable(f"embedding model not found: {self.model_path}")
        try:
            import onnxruntime
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise LandmarksUnavailable(
                "onnxruntime is required for OnnxEmbeddingProvider; pass a session"
            ) from exc
        self._session = onnxruntime.InferenceSession(
            str(self.model_path),
            providers=self.providers or resolve_providers(),
        )
        return self._session

    def _resolve_input_size(self) -> tuple[int, int]:
        if self.input_size is not None:
            return self.input_size
        try:
            shape = self._ensure_session().get_inputs()[0].shape
        except Exception:  # pragma: no cover - exotic session objects
            return (112, 112)
        height = shape[2] if len(shape) == 4 else 112
        width = shape[3] if len(shape) == 4 else 112
        return (
            int(height) if isinstance(height, (int, np.integer)) and int(height) > 0 else 112,
            int(width) if isinstance(width, (int, np.integer)) and int(width) > 0 else 112,
        )

    def _ensure_detector(self) -> Any:
        if self._analyser is None:
            try:
                import insightface
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise LandmarksUnavailable(
                    "insightface is not installed; pass detector=... or an "
                    "already-aligned detector adapter"
                ) from exc
            providers, ctx_id = onnx_runtime()
            self._analyser = insightface.app.FaceAnalysis(
                name="buffalo_l", providers=self.providers or providers
            )
            self._analyser.prepare(
                ctx_id=ctx_id if self.providers is None else _ctx_id_for(self.providers),
                det_size=(640, 640),
            )
        return self._analyser

    def _detect(self, image_rgb: np.ndarray) -> np.ndarray:
        if self.detector is not None:
            return _kps_from_result(self.detector(image_rgb))
        import cv2

        analyser = self._ensure_detector()
        faces = analyser.get(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        if not faces:
            raise LandmarksUnavailable("no face detected in the image")
        faces = sorted(faces, key=lambda face: float(face.bbox[0]))
        if not -len(faces) <= self.face_index < len(faces):
            raise LandmarksUnavailable(
                f"face index {self.face_index} out of range ({len(faces)} faces)"
            )
        return _kps_from_result(faces[self.face_index])

    def embed(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return a unit-length identity embedding for ``image_rgb``."""
        import cv2

        session = self._ensure_session()
        image = np.asarray(image_rgb)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.ndim != 3 or image.shape[2] < 3:
            raise ValueError(f"expected HxWx3 image, got {image.shape}")
        image = np.ascontiguousarray(image[:, :, :3])
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        kps = self._detect(image)
        height, width = self._resolve_input_size()
        crop, _ = align_face(image, kps=kps, size=(width, height))
        if self.color_order == "bgr":
            crop = crop[:, :, ::-1]
        blob = crop.astype(np.float32)
        blob = (blob - self.mean) / self.std
        blob = np.transpose(blob, (2, 0, 1))[None]
        blob = np.ascontiguousarray(blob, dtype=np.float32)

        try:
            input_name = session.get_inputs()[0].name
        except Exception:  # pragma: no cover - injected fake sessions
            input_name = "input"
        outputs = session.run(None, {input_name: blob})
        vector = np.asarray(outputs[self.output_index], dtype=np.float64).reshape(-1)
        return _unit(vector)


class AdaFaceEmbeddingProvider(OnnxEmbeddingProvider):
    """ONNX AdaFace provider with the official 112px / BGR preprocessing."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        **kwargs: Any,
    ) -> None:
        if model_path is None and kwargs.get("session") is None:
            model_path = find_adaface_model()
        kwargs.setdefault("input_size", (112, 112))
        kwargs.setdefault("mean", (127.5, 127.5, 127.5))
        kwargs.setdefault("std", (128.0, 128.0, 128.0))
        kwargs.setdefault("color_order", "bgr")
        super().__init__(model_path, **kwargs)


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    if vector.size < 2:
        raise ValueError("an embedding needs at least two components")
    if not np.all(np.isfinite(vector)):
        raise ValueError("embedding contains NaN or inf")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("embedding is all zeros")
    return vector / norm


_PROVIDERS: Dict[str, type] = {
    "insightface": InsightFaceProvider,
    "array": ArrayProvider,
    "json": JsonProvider,
    "callable": CallableProvider,
}

_EMBEDDING_PROVIDERS: Dict[str, type] = {
    "insightface": InsightFaceEmbeddingProvider,
    "adaface": AdaFaceEmbeddingProvider,
    "onnx": OnnxEmbeddingProvider,
    "array": ArrayEmbeddingProvider,
    "callable": CallableEmbeddingProvider,
}


def get_provider(name: str = "insightface", **kwargs: Any) -> LandmarkProvider:
    """Factory used by the CLI and by ``pipeline``."""
    if name not in _PROVIDERS:
        raise ValueError(
            f"unknown landmark provider '{name}'; choose from {sorted(_PROVIDERS)}"
        )
    if name == "array":
        return ArrayProvider(kwargs["points"])
    if name == "json":
        return JsonProvider(kwargs["path"])
    if name == "callable":
        return CallableProvider(kwargs["fn"])
    return InsightFaceProvider(**kwargs)


def get_embedding_provider(name: str = "insightface", **kwargs: Any) -> EmbeddingProvider:
    """Factory for embedding providers used by multi-image identity fusion."""
    if name not in _EMBEDDING_PROVIDERS:
        raise ValueError(
            "unknown embedding provider '{}'; choose from {}".format(
                name, sorted(_EMBEDDING_PROVIDERS)
            )
        )
    if name == "array":
        return ArrayEmbeddingProvider(kwargs["embedding"])
    if name == "callable":
        return CallableEmbeddingProvider(kwargs["fn"])
    if name == "adaface":
        return AdaFaceEmbeddingProvider(**kwargs)
    if name == "onnx":
        return OnnxEmbeddingProvider(**kwargs)
    return InsightFaceEmbeddingProvider(**kwargs)
