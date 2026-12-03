"""Multi-image identity fusion.

A single frontal photo is a weak identity descriptor: ArcFace embeddings drift
as the face turns, and the 68-point geometry is noisier in profile.  Averaging
2-4 views (front, left/right half-profile) is a cheap, model-agnostic way to
make both the texture embedding and the shape descriptor more stable::

    from scripts.flame_identity import fuse_source_embeddings, fuse_source_shapes

    embedding = fuse_source_embeddings([front, left, right]).embedding
    shape = fuse_source_shapes([front, left, right]).shape

Fusion happens in *normalised* space:

* embeddings are L2-normalised before averaging and re-normalised afterwards,
  so a long embedding cannot dominate a short one;
* shape modes are scale-free ratios, so a weighted mean is already meaningful.

A robust (Huber-like) weighting pass down-weights a source that does not belong
to the same person (bad detection, extreme profile, sunglasses).  It is on by
default but can be disabled with ``robust=False``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .extractors import InsightFaceEmbeddingProvider, LandmarkProvider
from .pipeline import extract_source_shape, to_rgb_array
from .types import FaceShape, identity_distance

ImageLike = Union[str, Path, np.ndarray]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _normalise_weights(
    weights: Optional[Sequence[float]], count: int
) -> np.ndarray:
    if count < 1:
        raise ValueError("at least one source is required")
    if weights is None:
        return np.full(count, 1.0 / count, dtype=np.float64)

    values = np.asarray(weights, dtype=np.float64).reshape(-1)
    if values.size != count:
        raise ValueError(
            f"expected {count} weights, got {values.size}"
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("weights must be finite and non-negative")
    total = float(values.sum())
    if total <= 1e-12:
        raise ValueError("weights must not all be zero")
    return values / total


def as_normed_embedding(value: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return a unit-length float64 copy of ``value``.

    Accepts both a raw embedding and an already-normalised one, which keeps the
    API tolerant of different insightface model packs.
    """
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.size < 2:
        raise ValueError("an embedding needs at least two components")
    if not np.all(np.isfinite(vector)):
        raise ValueError("embedding contains NaN or inf")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("embedding is all zeros")
    return vector / norm


def cosine_similarity(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Cosine similarity in ``[-1, 1]`` for two arbitrary-length vectors."""
    left = as_normed_embedding(a)
    right = as_normed_embedding(b)
    if left.size != right.size:
        raise ValueError(
            f"embedding dimensions differ: {left.size} vs {right.size}"
        )
    return float(np.clip(np.dot(left, right), -1.0, 1.0))


def _weighted_unit_mean(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    mean = np.sum(matrix * weights[:, None], axis=0)
    norm = float(np.linalg.norm(mean))
    if norm <= 1e-12:
        # Degenerate case: the sources cancel out.  Return a valid unit vector
        # instead of NaN; callers can inspect ``mean_similarity`` and reject it.
        mean = np.mean(matrix, axis=0)
        norm = float(np.linalg.norm(mean))
    return mean / max(norm, 1e-12)


# --------------------------------------------------------------------------- #
# embeddings
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EmbeddingFusion:
    """Result of fusing several ArcFace-style embeddings."""

    embedding: np.ndarray
    weights: np.ndarray
    similarities: np.ndarray
    mean_similarity: float
    outliers: Tuple[int, ...] = ()

    def __len__(self) -> int:
        return int(self.weights.size)

    def as_dict(self) -> dict:
        return {
            "dimension": int(self.embedding.size),
            "weights": [float(w) for w in self.weights],
            "similarities": [float(s) for s in self.similarities],
            "mean_similarity": float(self.mean_similarity),
            "outliers": list(self.outliers),
        }


def fuse_embeddings(
    embeddings: Iterable[Sequence[float] | np.ndarray],
    weights: Optional[Sequence[float]] = None,
    *,
    robust: bool = True,
    min_similarity: float = 0.2,
    max_iterations: int = 4,
) -> EmbeddingFusion:
    """Fuse ``2..N`` normalised face embeddings into one identity vector.

    Parameters
    ----------
    embeddings:
        One embedding per source view.  They must all have the same dimension.
    weights:
        Optional prior weights (e.g. front image = 1.0, profiles = 0.7).
    robust:
        Re-estimate weights from each source's similarity to the current fused
        direction.  A view with ``cos < min_similarity`` is effectively dropped.
    min_similarity:
        Similarity floor used by the robust weighting.  ``0.2`` is deliberately
        permissive; real ArcFace scores for the same person are typically
        ``0.4-0.9``, while a different person is near ``0``.
    """
    vectors = [as_normed_embedding(item) for item in embeddings]
    if not vectors:
        raise ValueError("at least one embedding is required")
    dimensions = {int(v.size) for v in vectors}
    if len(dimensions) != 1:
        raise ValueError(f"embeddings have different dimensions: {sorted(dimensions)}")

    matrix = np.stack(vectors, axis=0)  # (N, D), rows are unit vectors
    base = _normalise_weights(weights, len(vectors))
    current = base.copy()

    for _ in range(max_iterations if robust else 1):
        fused = _weighted_unit_mean(matrix, current)
        similarities = np.clip(matrix @ fused, -1.0, 1.0)
        if not robust:
            break

        # Confidence is 1 for a perfect match and 0 at the floor.  Multiplying
        # by the prior keeps user-provided view weights meaningful.
        span = max(1.0 - min_similarity, 1e-6)
        confidence = np.clip((similarities - min_similarity) / span, 0.0, 1.0)
        updated = base * confidence
        if float(updated.sum()) <= 1e-12:
            updated = base.copy()
        current = updated / float(updated.sum())

    fused = _weighted_unit_mean(matrix, current)
    similarities = np.clip(matrix @ fused, -1.0, 1.0)
    mean_similarity = float(np.dot(current, similarities))
    outliers = tuple(int(i) for i in np.flatnonzero(similarities < min_similarity))

    return EmbeddingFusion(
        embedding=fused,
        weights=current,
        similarities=similarities,
        mean_similarity=mean_similarity,
        outliers=outliers,
    )


def fuse_normed_embeddings(
    embeddings: Iterable[Sequence[float] | np.ndarray],
    weights: Optional[Sequence[float]] = None,
    **kwargs,
) -> EmbeddingFusion:
    """Alias that makes the expected input contract explicit."""
    return fuse_embeddings(embeddings, weights, **kwargs)


# --------------------------------------------------------------------------- #
# shape descriptors
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ShapeFusion:
    """Result of fusing several 68-landmark shape descriptors."""

    shape: FaceShape
    weights: np.ndarray
    distances: np.ndarray
    spread: float
    outliers: Tuple[int, ...] = ()

    def __len__(self) -> int:
        return int(self.weights.size)

    def as_dict(self) -> dict:
        return {
            "shape": self.shape.as_dict(),
            "weights": [float(w) for w in self.weights],
            "distances": [float(d) for d in self.distances],
            "spread": float(self.spread),
            "outliers": list(self.outliers),
        }


def fuse_shapes(
    shapes: Iterable[FaceShape],
    weights: Optional[Sequence[float]] = None,
    *,
    robust: bool = True,
    outlier_scale: float = 3.0,
    iterations: int = 6,
) -> ShapeFusion:
    """Fuse multiple :class:`FaceShape` descriptors.

    The robust pass works per mode: it compares each source to the current
    weighted mean using a median-absolute-deviation scale, then applies a
    Huber-style weight.  This rejects a profile view whose jaw width was
    measured badly without throwing away the useful front view.
    """
    items = list(shapes)
    if not items:
        raise ValueError("at least one shape is required")

    matrix = np.stack([item.vector() for item in items], axis=0)  # (N, M)
    if matrix.ndim != 2 or matrix.shape[1] != len(items[0]):
        raise ValueError("shape descriptors have incompatible lengths")
    base = _normalise_weights(weights, len(items))
    current = base.copy()

    for _ in range(iterations if robust else 1):
        mean = np.sum(matrix * current[:, None], axis=0)
        if not robust:
            break

        median = np.median(matrix, axis=0)
        mad = np.median(np.abs(matrix - median), axis=0)
        # 1.4826 * MAD is a robust sigma estimate.  The second term keeps
        # near-constant modes (MAD == 0) from producing infinite z-scores.
        scale = np.maximum(
            1.4826 * mad,
            1e-3 * np.maximum(np.abs(median), 1e-6),
        )
        z = np.abs(matrix - mean) / scale
        mode_weights = np.minimum(1.0, outlier_scale / np.maximum(z, 1e-9))
        # A source may be an outlier in one mode but useful in another: take the
        # mean weight across modes instead of multiplying them into oblivion.
        updated = base * np.mean(mode_weights, axis=1)
        if float(updated.sum()) <= 1e-12:
            updated = base.copy()
        current = updated / float(updated.sum())

    fused_vector = np.sum(matrix * current[:, None], axis=0)
    fused = FaceShape(tuple(float(v) for v in fused_vector))
    distances = np.asarray(
        [identity_distance(fused, item) for item in items], dtype=np.float64
    )
    spread = float(np.dot(current, distances))

    median_distance = float(np.median(distances))
    mad_distance = float(np.median(np.abs(distances - median_distance)))
    threshold = median_distance + max(
        outlier_scale * 1.4826 * mad_distance,
        1e-2,
    )
    outliers = tuple(int(i) for i in np.flatnonzero(distances > threshold))

    return ShapeFusion(
        shape=fused,
        weights=current,
        distances=distances,
        spread=spread,
        outliers=outliers,
    )


# --------------------------------------------------------------------------- #
# source-image convenience wrappers
# --------------------------------------------------------------------------- #
def _as_items(value) -> list:
    if isinstance(value, (str, Path, np.ndarray, FaceShape, Mapping)):
        return [value]
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    # Generators are wrapped as a single view only when they are clearly not an
    # image (PIL images expose ``mode`` and are not sequences).
    if hasattr(value, "__iter__") and not hasattr(value, "mode"):
        return list(value)
    return [value]


def fuse_source_shapes(
    sources,
    *,
    provider: Optional[LandmarkProvider] = None,
    face_index: int = 0,
    weights: Optional[Sequence[float]] = None,
    flame_model=None,
    flame_model_path=None,
    **fusion_kwargs,
) -> ShapeFusion:
    """Extract and fuse a shape descriptor from 2-4 source images.

    ``sources`` may mix images, ``(68, 2)`` landmark arrays, ``FaceShape``
    instances and ``FlameFit`` mappings.  Passing one ``provider`` reuses the
    detector (and its loaded model) across all views.
    """
    items = _as_items(sources)
    shapes = [
        extract_source_shape(
            item,
            provider=provider,
            face_index=face_index,
            flame_model=flame_model,
            flame_model_path=flame_model_path,
        )
        for item in items
    ]
    return fuse_shapes(shapes, weights, **fusion_kwargs)


def fuse_source_embeddings(
    images: Sequence[ImageLike],
    *,
    provider=None,
    face_index: int = 0,
    weights: Optional[Sequence[float]] = None,
    **fusion_kwargs,
) -> EmbeddingFusion:
    """Detect and fuse ArcFace embeddings from 2-4 source images."""
    items = _as_items(images)
    if provider is None:
        provider = InsightFaceEmbeddingProvider(face_index=face_index)
    vectors = [provider.embed(to_rgb_array(item)) for item in items]
    return fuse_embeddings(vectors, weights, **fusion_kwargs)


@dataclass
class IdentityGallery:
    """Small in-memory gallery of shapes and embeddings for one person."""

    shapes: List[FaceShape] = field(default_factory=list)
    embeddings: List[np.ndarray] = field(default_factory=list)

    def add_shape(self, shape: FaceShape) -> "IdentityGallery":
        if not isinstance(shape, FaceShape):
            shape = FaceShape(tuple(shape))
        self.shapes.append(shape)
        return self

    def add_embedding(self, embedding: Sequence[float] | np.ndarray) -> "IdentityGallery":
        self.embeddings.append(as_normed_embedding(embedding))
        return self

    def fuse_shape(self, **kwargs) -> Optional[ShapeFusion]:
        if not self.shapes:
            return None
        return fuse_shapes(self.shapes, **kwargs)

    def fuse_embedding(self, **kwargs) -> Optional[EmbeddingFusion]:
        if not self.embeddings:
            return None
        return fuse_embeddings(self.embeddings, **kwargs)

    def __len__(self) -> int:
        return max(len(self.shapes), len(self.embeddings))
