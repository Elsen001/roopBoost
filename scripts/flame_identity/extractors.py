"""Pluggable sources of 68-point landmarks.

The retargeting core only needs a ``(68, 2)`` array, so every detector can be
plugged in: insightface, dlib, mediapipe, EMOCA's projected mesh or a JSON dump.
Keeping this behind a tiny protocol is what lets the prototype run (and be
tested) without insightface installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from .landmarks import validate_landmarks
from .types import LandmarksUnavailable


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
        self.providers = list(providers or ["CPUExecutionProvider"])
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

            self._analyser = insightface.app.FaceAnalysis(
                name=self.name, providers=self.providers
            )
            self._analyser.prepare(ctx_id=0, det_size=self.det_size)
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
    return InsightFaceEmbeddingProvider(**kwargs)
