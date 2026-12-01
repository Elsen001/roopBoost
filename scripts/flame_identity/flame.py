"""Minimal FLAME / 3DMM reader and identity extraction.

Only what identity transfer needs is implemented: linear shape and expression
blend shapes, plus a way to locate the 68 iBUG landmarks on the mesh.  Pose
blend shapes and linear blend skinning are intentionally omitted -- the shape
descriptor is measured in the *neutral* pose, so a rigid pose would only add
noise.

Supported model files (``.npz``) use the standard FLAME layout::

    v_template      (N, 3)
    shapedirs       (N, 3, 300)   # or flattened (3N, 300)
    expressiondirs  (N, 3, 100)   # optional
    landmark_embedding (N, 68)    # optional, argmax -> vertex index per landmark

If a landmark embedding is not present, indices are recovered by matching the
canonical 68-point template to the projected mesh.  That fallback is good
enough for ratio measurements but is not exact on the jaw silhouette.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .landmarks import TEMPLATE_68, shape_from_points
from .types import FaceShape, ModelNotFound

_ENV_VAR = "ROOP_FLAME_MODEL"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_flame_model() -> Optional[Path]:
    """Look for a FLAME model in the environment or ``models/flame``."""
    env = os.environ.get(_ENV_VAR)
    if env:
        path = Path(env).expanduser()
        if path.is_file():
            return path
        raise ModelNotFound(f"{_ENV_VAR} points to a missing file: {env}")

    for folder in (
        _repo_root() / "models" / "flame",
        _repo_root() / "models" / "roop",
    ):
        if folder.is_dir():
            for pattern in ("flame*.npz", "*.npz"):
                for candidate in sorted(folder.glob(pattern)):
                    return candidate
    return None


def _as_basis(array: np.ndarray, n_vertices: int) -> Optional[np.ndarray]:
    """Normalise a blend-shape tensor to ``(3N, D)``."""
    if array is None:
        return None
    arr = np.asarray(array, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[0] * arr.shape[1] != n_vertices * 3:
            raise ValueError(f"unexpected blend-shape shape {arr.shape}")
        arr = arr.reshape(-1, arr.shape[-1])
    elif arr.ndim == 2:
        if arr.shape[0] != n_vertices * 3:
            raise ValueError(f"unexpected blend-shape shape {arr.shape}")
    else:
        raise ValueError(f"unexpected blend-shape rank {arr.ndim}")
    return arr


@dataclass
class FlameFit:
    """Identity (and optional expression) coefficients from any fitter."""

    shape: np.ndarray
    expression: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.shape = np.asarray(self.shape, dtype=np.float64).reshape(-1)
        if self.expression is not None:
            self.expression = np.asarray(
                self.expression, dtype=np.float64
            ).reshape(-1)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "FlameFit":
        """Accept the key names used by FLAME, DECA, EMOCA and our own exports."""
        def pick(*names: str) -> Optional[np.ndarray]:
            for name in names:
                if name in data and data[name] is not None:
                    return np.asarray(data[name], dtype=np.float64)
            return None

        shape = pick("shape", "shape_params", "beta", "betas", "shape_code")
        if shape is None:
            raise ValueError(
                "no shape coefficients found (expected one of: "
                "shape, shape_params, beta, betas, shape_code)"
            )
        expression = pick("expression", "exp", "expression_params", "exp_code")
        return cls(shape=shape, expression=expression)

    @classmethod
    def from_file(cls, path: str | Path) -> "FlameFit":
        path = Path(path).expanduser()
        if not path.is_file():
            raise ModelNotFound(f"FLAME fit not found: {path}")
        if path.suffix in (".json", ".yaml", ".yml"):
            with open(path, "r", encoding="utf-8") as handle:
                return cls.from_mapping(json.load(handle))
        if path.suffix == ".npy":
            loaded = np.load(path, allow_pickle=True)
            if loaded.dtype == object:
                loaded = loaded.item()
            if isinstance(loaded, Mapping):
                return cls.from_mapping(loaded)
            return cls(shape=loaded)
        with np.load(path, allow_pickle=True) as data:
            return cls.from_mapping(dict(data))


class FlameModel:
    """Read-only FLAME mesh with linear shape / expression evaluation."""

    def __init__(
        self,
        path: Optional[str | Path] = None,
        landmark_indices: Optional[Sequence[int]] = None,
    ) -> None:
        resolved = Path(path).expanduser() if path else find_flame_model()
        if resolved is None:
            raise ModelNotFound(
                "no FLAME model found; set the "
                f"{_ENV_VAR} environment variable or place flame2020.npz in "
                f"{_repo_root() / 'models' / 'flame'}"
            )
        if not resolved.is_file():
            raise ModelNotFound(f"FLAME model not found: {resolved}")

        self.path = resolved
        with np.load(resolved, allow_pickle=True) as data:
            keys = set(data.files)
            if "v_template" not in keys:
                raise ModelNotFound(
                    f"{resolved} has no 'v_template' (keys: {sorted(keys)})"
                )
            self.v_template = np.asarray(data["v_template"], dtype=np.float64)
            self.shapedirs = _as_basis(
                data["shapedirs"] if "shapedirs" in keys else None,
                self.v_template.shape[0],
            )
            expression_key = next(
                (k for k in ("expressiondirs", "expdirs", "expression_dirs") if k in keys),
                None,
            )
            self.expressiondirs = _as_basis(
                data[expression_key] if expression_key else None,
                self.v_template.shape[0],
            )
            self.landmark_embedding = (
                np.asarray(data["landmark_embedding"], dtype=np.float64)
                if "landmark_embedding" in keys
                else None
            )

        self._indices = (
            np.asarray(landmark_indices, dtype=np.int64)
            if landmark_indices is not None
            else None
        )

    @property
    def n_vertices(self) -> int:
        return int(self.v_template.shape[0])

    @property
    def n_shape(self) -> int:
        return 0 if self.shapedirs is None else int(self.shapedirs.shape[1])

    @property
    def n_expression(self) -> int:
        return 0 if self.expressiondirs is None else int(self.expressiondirs.shape[1])

    def vertices(
        self,
        shape: Optional[Sequence[float]] = None,
        expression: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        verts = self.v_template.reshape(-1).copy()

        if shape is not None and self.shapedirs is not None:
            beta = np.asarray(shape, dtype=np.float64).reshape(-1)
            k = min(len(beta), self.shapedirs.shape[1])
            if k:
                verts += self.shapedirs[:, :k] @ beta[:k]

        if expression is not None and self.expressiondirs is not None:
            psi = np.asarray(expression, dtype=np.float64).reshape(-1)
            k = min(len(psi), self.expressiondirs.shape[1])
            if k:
                verts += self.expressiondirs[:, :k] @ psi[:k]

        return verts.reshape(-1, 3)

    # ------------------------------------------------------------------ #
    # Landmarks on the mesh
    # ------------------------------------------------------------------ #
    def landmark_indices(self) -> np.ndarray:
        if self._indices is not None:
            return self._indices

        embedding = self.landmark_embedding
        if embedding is not None and embedding.size == self.n_vertices * 68:
            self._indices = np.argmax(embedding.reshape(self.n_vertices, 68), axis=0)
        else:
            self._indices = _match_template(self.vertices())
        return self._indices

    def landmark_points(
        self,
        shape: Optional[Sequence[float]] = None,
        expression: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        verts = self.vertices(shape=shape, expression=expression)
        return verts[self.landmark_indices()]


def _match_template(vertices: np.ndarray, template: np.ndarray = TEMPLATE_68) -> np.ndarray:
    """Greedy nearest-vertex assignment of the canonical template to a mesh."""
    proj = np.asarray(vertices, dtype=np.float64)[:, :2]
    target = np.asarray(template, dtype=np.float64)

    def normalise(points: np.ndarray) -> np.ndarray:
        centred = points - points.mean(axis=0)
        scale = float(np.ptp(centred, axis=0).mean()) or 1.0
        return centred / scale

    target_n = normalise(target)
    best: Tuple[float, Optional[np.ndarray]] = (float("inf"), None)

    for flip in (1.0, -1.0):
        cand = normalise(proj * np.array([1.0, flip]))
        d2 = ((cand[:, None, :] - target_n[None, :, :]) ** 2).sum(axis=-1)
        order = np.argsort(d2, axis=0)
        used = set()
        chosen = np.empty(len(target_n), dtype=np.int64)
        for j in range(len(target_n)):
            for idx in order[:, j]:
                idx = int(idx)
                if idx not in used:
                    used.add(idx)
                    chosen[j] = idx
                    break
        cost = float(np.mean(d2[chosen, np.arange(len(target_n))]))
        if cost < best[0]:
            best = (cost, chosen)

    if best[1] is None:
        raise ModelNotFound("could not match landmarks to the FLAME mesh")
    return best[1]


def shape_from_flame(
    model: FlameModel,
    fit: FlameFit,
    *,
    use_expression: bool = False,
) -> FaceShape:
    """Project a fitted FLAME identity onto the shared shape descriptor.

    Expression is ignored by default: identity is what we want to transfer, and
    a smile or a raised brow would otherwise bias the mouth and chin ratios.
    """
    points = model.landmark_points(
        shape=fit.shape,
        expression=fit.expression if use_expression else None,
    )
    return shape_from_points(points[:, :2])


def load_flame_identity(
    fit_path: str | Path,
    model: Optional[FlameModel] = None,
    model_path: Optional[str | Path] = None,
) -> FaceShape:
    fit = FlameFit.from_file(fit_path)
    model = model or FlameModel(model_path)
    return shape_from_flame(model, fit)
