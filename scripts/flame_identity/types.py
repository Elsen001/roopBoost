"""Shared types for the 3D-aware identity retargeting prototype.

The module describes a face by a small vector of *dimensionless* ratios measured
between 68 iBUG landmarks.  Because every mode is a length divided by another
length, the descriptor is invariant to image scale, in-plane rotation and
translation -- the properties identity transfer actually needs.

The same descriptor can be produced from

* 68 landmarks of a real photo (``landmarks.measure_modes``), or
* a neutral FLAME / 3DMM mesh (``flame.shape_from_flame``).

That is what makes retargeting possible: the source identity can come from a
fitted 3D model, the target identity from a single 2D frame, and both are
compared in the same units.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

#: Ordered shape descriptors.  See ``landmarks.measure_modes`` for the exact
#: definition of every entry.
MODES: Tuple[str, ...] = (
    "width_height",  # bizygomatic width / nasion-chin height
    "cheek_ratio",   # cheekbone width / face width
    "jaw_ratio",     # jaw width / cheekbone width    (wide vs. narrow jaw)
    "jaw_taper",     # lower jaw width / jaw width    (square vs. tapered chin)
    "chin_length",   # chin below mouth / face height
    "eye_spacing",   # inter-pupillary distance / face width
    "eye_width",     # palpebral fissure / inter-pupillary distance
    "nose_width",    # alar width / face width
    "mouth_width",   # mouth corners / face width
    "lower_third",   # eye line to chin / nasion-chin height
)

#: Relative importance of each mode when a single "identity distance" is
#: reported.  Bone structure dominates, soft features are down-weighted.
MODE_WEIGHTS: Dict[str, float] = {
    "width_height": 1.0,
    "cheek_ratio": 1.0,
    "jaw_ratio": 1.0,
    "jaw_taper": 0.8,
    "chin_length": 0.8,
    "eye_spacing": 0.4,
    "eye_width": 0.4,
    "nose_width": 0.5,
    "mouth_width": 0.6,
    "lower_third": 0.8,
}


class FlameIdentityError(RuntimeError):
    """Base error for the identity retargeting module."""


class LandmarksUnavailable(FlameIdentityError):
    """Raised when no 68-point landmark set can be produced for an image."""


class ModelNotFound(FlameIdentityError):
    """Raised when a FLAME / 3DMM model file is required but absent."""


@dataclass(frozen=True)
class FaceShape:
    """A scale-free face shape descriptor.

    ``values`` is ordered exactly like :data:`MODES`.  Instances are immutable
    and hashable, which makes them safe to cache next to a source face.
    """

    values: Tuple[float, ...]

    def __post_init__(self) -> None:
        values = tuple(float(v) for v in self.values)
        if len(values) != len(MODES):
            raise ValueError(
                f"FaceShape expects {len(MODES)} modes, got {len(values)}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("FaceShape contains non-finite values")
        object.__setattr__(self, "values", values)

    def vector(self) -> np.ndarray:
        return np.asarray(self.values, dtype=np.float64)

    def as_dict(self) -> Dict[str, float]:
        return dict(zip(MODES, self.values))

    def __len__(self) -> int:
        return len(self.values)

    def __iter__(self):
        return iter(self.values)

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.values[MODES.index(key)]
        return self.values[key]

    @classmethod
    def from_vector(
        cls, values: Sequence[float], modes: Sequence[str] = MODES
    ) -> "FaceShape":
        """Build a shape from a vector whose order is given by ``modes``."""
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if len(values) != len(modes):
            raise ValueError(
                f"expected {len(modes)} values for modes {modes}, got {len(values)}"
            )
        mapping = dict(zip(modes, values))
        missing = [m for m in MODES if m not in mapping]
        if missing:
            raise ValueError(f"missing shape modes: {missing}")
        return cls(tuple(float(mapping[m]) for m in MODES))

    @classmethod
    def from_dict(cls, mapping: Mapping[str, float]) -> "FaceShape":
        missing = [m for m in MODES if m not in mapping]
        if missing:
            raise ValueError(f"missing shape modes: {missing}")
        return cls(tuple(float(mapping[m]) for m in MODES))


def identity_distance(
    a: FaceShape,
    b: FaceShape,
    weights: Optional[Mapping[str, float]] = None,
) -> float:
    """Weighted relative distance between two shapes, in ``0..1``.

    Zero means identical proportions.  ``0.05`` is already a visible change of
    the jaw / cheek silhouette, so this is a practical acceptance metric
    (mirrors the role ArcFace cosine similarity plays for texture identity).
    """
    weights = weights or MODE_WEIGHTS
    av, bv = a.vector(), b.vector()
    denom = np.maximum(np.abs(av) + np.abs(bv), 1e-9)
    rel = 2.0 * np.abs(av - bv) / denom  # symmetric relative difference
    w = np.array([float(weights.get(m, 1.0)) for m in MODES])
    return float(np.sum(rel * w) / np.sum(w))


@dataclass
class RetargetReport:
    """Everything the caller needs to judge or log a retargeting step."""

    source: FaceShape
    target: FaceShape
    retargeted: FaceShape
    distance_before: float
    distance_after: float
    strength: float
    modes: Tuple[str, ...] = MODES
    mean_displacement_px: float = 0.0
    max_displacement_px: float = 0.0
    notes: str = ""

    @property
    def improvement(self) -> float:
        """Fraction of the identity gap that was removed (0..1)."""
        if self.distance_before <= 1e-9:
            return 0.0
        return 1.0 - self.distance_after / self.distance_before

    def delta(self) -> Dict[str, float]:
        return {
            m: self.retargeted[m] - self.target[m] for m in self.modes
        }

    def to_dict(self) -> Dict[str, object]:
        return {
            "source": self.source.as_dict(),
            "target": self.target.as_dict(),
            "retargeted": self.retargeted.as_dict(),
            "distance_before": self.distance_before,
            "distance_after": self.distance_after,
            "improvement": self.improvement,
            "strength": self.strength,
            "mean_displacement_px": self.mean_displacement_px,
            "max_displacement_px": self.max_displacement_px,
            "notes": self.notes,
        }
