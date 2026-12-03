"""Embedding-based face tracking for multi-face video.

Index-based selection ("swap face 0") is unstable: the detector sorts by the
leftmost bounding box, so as soon as two people cross or one turns away the
indices swap and the wrong person is modified.  This tracker follows a concrete
person by ArcFace embedding similarity instead::

    tracker = EmbeddingTracker(similarity_threshold=0.35)
    for frame in video:
        matches = tracker.update(detect(frame))
        for match in matches:
            if match.track.track_id != wanted_track:
                continue
            plan = plan_retarget(match.observation.landmarks, source_shape)
            plan = tracker.smooth_plan(match.track.track_id, plan)
            frame = warp_image(frame, plan.landmarks, plan.retargeted)

Each :class:`FaceTrack` owns its own :class:`TemporalSmoother`, so the geometry
filter of one identity can never be averaged with another's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .retarget import RetargetPlan, TemporalSmoother


def _unit(vector: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError("an embedding needs at least two components")
    if not np.all(np.isfinite(arr)):
        raise ValueError("embedding contains NaN or inf")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("embedding is all zeros")
    return arr / norm


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ax0, ay0, ax1, ay1 = (float(v) for v in a[:4])
    bx0, by0, bx1, by1 = (float(v) for v in b[:4])
    inter_w = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    inter_h = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = inter_w * inter_h
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-9 else 0.0


@dataclass
class FaceObservation:
    """One detected face in one frame."""

    bbox: Sequence[float]
    embedding: Optional[Sequence[float] | np.ndarray] = None
    landmarks: Optional[np.ndarray] = None
    keypoints: Optional[np.ndarray] = None
    score: float = 1.0
    meta: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bbox = np.asarray(self.bbox, dtype=np.float64).reshape(-1)
        if bbox.size != 4:
            raise ValueError(f"bbox must have 4 values, got {bbox.size}")
        self.bbox = bbox
        if self.embedding is not None:
            self.embedding = _unit(self.embedding)
        if self.landmarks is not None:
            self.landmarks = np.asarray(self.landmarks, dtype=np.float64)
        if self.keypoints is not None:
            self.keypoints = np.asarray(self.keypoints, dtype=np.float64)

    @property
    def has_embedding(self) -> bool:
        return self.embedding is not None and len(self.embedding) > 0


@dataclass
class FaceTrack:
    """A single person followed across frames."""

    track_id: int
    embedding: np.ndarray
    bbox: np.ndarray
    hits: int = 1
    misses: int = 0
    age: int = 1
    first_frame: int = 0
    last_frame: int = 0
    smoother: TemporalSmoother = field(default_factory=TemporalSmoother)

    def observe(
        self,
        observation: FaceObservation,
        *,
        frame_index: int,
        momentum: float = 0.8,
    ) -> None:
        if self.embedding.size > 0 and observation.has_embedding:
            if self.embedding.size == len(observation.embedding):
                mixed = momentum * self.embedding + (1.0 - momentum) * observation.embedding
                self.embedding = _unit(mixed)
            else:
                self.embedding = _unit(observation.embedding)
        elif observation.has_embedding:
            self.embedding = _unit(observation.embedding)

        self.bbox = np.asarray(observation.bbox, dtype=np.float64).copy()
        self.hits += 1
        self.misses = 0
        self.age += 1
        self.last_frame = int(frame_index)

    def smooth(self, plan: RetargetPlan) -> RetargetPlan:
        """Apply this track's own temporal filter to a retargeting plan."""
        return self.smoother.smooth(plan)

    @property
    def has_embedding(self) -> bool:
        return self.embedding.size > 0


@dataclass
class TrackMatch:
    """Assignment of an observation to a (possibly new) track."""

    observation: FaceObservation
    track: FaceTrack
    similarity: float
    is_new: bool = False


class EmbeddingTracker:
    """Greedy embedding tracker with optional IoU fallback.

    Greedy matching is enough for the intended 2-8 face case and avoids a SciPy
    dependency.  Embedding similarity is the primary signal; bounding-box IoU is
    only used when an observation has no embedding (e.g. a detector that does
    not run recognition every frame).
    """

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.35,
        iou_threshold: float = 0.2,
        max_age: int = 15,
        embedding_momentum: float = 0.8,
        iou_weight: float = 0.0,
        smoother_options: Optional[dict] = None,
    ) -> None:
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in [-1, 1]")
        if not 0.0 <= iou_weight <= 1.0:
            raise ValueError("iou_weight must be in [0, 1]")
        if max_age < 0:
            raise ValueError("max_age must be >= 0")
        if not 0.0 <= embedding_momentum <= 1.0:
            raise ValueError("embedding_momentum must be in [0, 1]")

        self.similarity_threshold = float(similarity_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.embedding_momentum = float(embedding_momentum)
        self.iou_weight = float(iou_weight)
        self.smoother_options = dict(smoother_options or {})

        self._tracks: Dict[int, FaceTrack] = {}
        self._next_id = 0
        self._frame = -1

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    @property
    def tracks(self) -> List[FaceTrack]:
        return [self._tracks[key] for key in sorted(self._tracks)]

    def __len__(self) -> int:
        return len(self._tracks)

    def get(self, track_id: int) -> Optional[FaceTrack]:
        return self._tracks.get(int(track_id))

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 0
        self._frame = -1

    def update(
        self,
        observations: Iterable[FaceObservation],
        *,
        frame_index: Optional[int] = None,
    ) -> List[TrackMatch]:
        """Assign observations to tracks and return matches in input order."""
        obs_list = list(observations)
        if frame_index is None:
            self._frame += 1
        else:
            self._frame = int(frame_index)
        frame = self._frame

        pairs: List[Tuple[float, int, int]] = []
        for track in self._tracks.values():
            for index, obs in enumerate(obs_list):
                score = self._score(track, obs)
                threshold = (
                    self.similarity_threshold
                    if track.has_embedding and obs.has_embedding
                    else self.iou_threshold
                )
                if score >= threshold:
                    pairs.append((score, track.track_id, index))

        pairs.sort(key=lambda item: item[0], reverse=True)
        assigned_tracks = set()
        assigned_obs = set()
        matches: Dict[int, TrackMatch] = {}

        for score, track_id, obs_index in pairs:
            if track_id in assigned_tracks or obs_index in assigned_obs:
                continue
            track = self._tracks[track_id]
            obs = obs_list[obs_index]
            track.observe(
                obs,
                frame_index=frame,
                momentum=self.embedding_momentum,
            )
            assigned_tracks.add(track_id)
            assigned_obs.add(obs_index)
            matches[obs_index] = TrackMatch(obs, track, float(score), is_new=False)

        # Tracks that were not seen this frame age out after ``max_age`` misses.
        for track_id, track in list(self._tracks.items()):
            if track_id in assigned_tracks:
                continue
            track.misses += 1
            track.age += 1
            if track.misses > self.max_age:
                del self._tracks[track_id]

        # Remaining observations start new tracks.
        for index, obs in enumerate(obs_list):
            if index in assigned_obs:
                continue
            embedding = (
                _unit(obs.embedding) if obs.has_embedding else np.zeros(0, dtype=np.float64)
            )
            track = FaceTrack(
                track_id=self._next_id,
                embedding=embedding,
                bbox=np.asarray(obs.bbox, dtype=np.float64).copy(),
                first_frame=frame,
                last_frame=frame,
                smoother=TemporalSmoother(**self.smoother_options),
            )
            self._tracks[track.track_id] = track
            self._next_id += 1
            matches[index] = TrackMatch(obs, track, 1.0, is_new=True)

        return [matches[index] for index in range(len(obs_list))]

    def identify(
        self,
        embedding: Sequence[float] | np.ndarray,
        *,
        threshold: Optional[float] = None,
        include_lost: bool = True,
    ) -> Optional[FaceTrack]:
        """Return the track whose averaged embedding is closest to ``embedding``."""
        query = _unit(embedding)
        cutoff = self.similarity_threshold if threshold is None else float(threshold)
        best: Optional[FaceTrack] = None
        best_score = cutoff
        for track in self._tracks.values():
            if not include_lost and track.misses > 0:
                continue
            if not track.has_embedding or track.embedding.size != query.size:
                continue
            score = float(np.dot(track.embedding, query))
            if score >= best_score:
                best = track
                best_score = score
        return best

    def smoother_for(self, track_id: int) -> TemporalSmoother:
        track = self.get(track_id)
        if track is None:
            raise KeyError(f"unknown track id {track_id}")
        return track.smoother

    def smooth_plan(self, track_id: int, plan: RetargetPlan) -> RetargetPlan:
        """Smooth ``plan`` with the smoother that belongs to ``track_id``."""
        return self.smoother_for(track_id).smooth(plan)

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _score(self, track: FaceTrack, observation: FaceObservation) -> float:
        if track.has_embedding and observation.has_embedding:
            if track.embedding.size != len(observation.embedding):
                return -1.0
            similarity = float(np.dot(track.embedding, observation.embedding))
            if self.iou_weight > 0.0:
                similarity = (
                    (1.0 - self.iou_weight) * similarity
                    + self.iou_weight * _iou(track.bbox, observation.bbox)
                )
            return similarity
        return _iou(track.bbox, observation.bbox)


#: Short alias for call sites that prefer the shorter name.
FaceTracker = EmbeddingTracker
