"""Fiziki işıqlandırma: spherical-harmonics relighting + IC-Light adapteri.

``harmonize_colors`` yalnız ümumi rəng tonunu (LAB orta/dispersiya) düzəldir.
İşığın *istiqamətini* dəyişmir: sağdan vuran işıq, burun/çənə kölgəsi və ya
kənar işıq (rim light) swap-dan sonra da mənbə fotoqrafiyasının işığında qalır.

Bu modul üz səthinin təqribi normal xəritəsini qurur və səhnənin işığını ikinci
dərəcəli real spherical harmonics (9 əmsal) ilə modelləşdirir.  Əvvəlcə hədəf
kadrın işığı, sonra swap olunmuş üzün öz işığı eyni normal xəritədə ölçülür;
nisbət tətbiq edilərək swap hədəfin işığına köçürülür::

    relighter = SphericalHarmonicsRelighter(strength=0.7)
    fixed = relighter(swapped_rgb, reference=target_rgb, mask_points=points)

Neyral yol da açıqdır: ``ICLightRelighter`` istənilən IC-Light / IC-Light-FC
pipeline-ını eyni ``Refiner`` interfeysinə sarır.  Model ağırlıqları bu repoya
daxil deyil və heç bir endirmə avtomatik baş vermir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

from .harmonize import mask_from_points


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _as_u8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _face_mask(
    shape: Sequence[int],
    mask_points: Optional[Sequence[Sequence[float]]],
    mask: Optional[np.ndarray],
    feather: float,
) -> np.ndarray:
    if mask is not None:
        result = np.asarray(mask)
        if result.shape[:2] != tuple(shape[:2]):
            raise ValueError("mask must match the image size")
        return result
    if mask_points is None:
        raise ValueError("pass mask_points or mask")
    return mask_from_points(mask_points, shape, feather=feather)


def _luminance(image: np.ndarray) -> np.ndarray:
    arr = _as_u8_rgb(image).astype(np.float32)
    return (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0


def _face_span(points: np.ndarray) -> float:
    return float(max(np.ptp(points[:, 0]), np.ptp(points[:, 1])))


# --------------------------------------------------------------------------- #
# approximate surface normals
# --------------------------------------------------------------------------- #
def face_normals(
    points: Sequence[Sequence[float]],
    shape: Sequence[int],
    *,
    horizontal: float = 0.42,
    vertical: float = 0.55,
) -> np.ndarray:
    """Smooth head-like normal map from the face bounding ellipse.

    A real 3DMM would be better, but a single elliptical dome already captures
    the low-order shading (left/right, top/bottom) that second-order spherical
    harmonics can represent.  The map is defined analytically, so it is smooth at
    the face border and needs no mesh topology.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 3:
        raise ValueError("at least three face points are needed")
    span = _face_span(pts)
    if span < 4.0:
        raise ValueError("face points are too small")

    height, width = int(shape[0]), int(shape[1])
    centre = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    sigma_x = max(1.0, horizontal * span)
    sigma_y = max(1.0, vertical * span)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - float(centre[0])) / (sigma_x * sigma_x)
    ny = (yy - float(centre[1])) / (sigma_y * sigma_y)
    dome = np.exp(
        -0.5 * ((xx - float(centre[0])) / sigma_x) ** 2
        - 0.5 * ((yy - float(centre[1])) / sigma_y) ** 2
    )
    # Analytic gradient of the Gaussian dome; scale by the face span so the
    # slope is resolution independent.
    gx = -nx * dome * span
    gy = -ny * dome * span
    normals = np.stack([-gx, -gy, np.ones_like(dome)], axis=-1)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    return normals / np.maximum(lengths, 1e-9)


# --------------------------------------------------------------------------- #
# real spherical harmonics (order 2, 9 coefficients)
# --------------------------------------------------------------------------- #
def sh_basis(normals: np.ndarray) -> np.ndarray:
    """Evaluate the 9 real SH basis functions for unit normals.

    Input ``(..., 3)`` -> output ``(..., 9)`` in the standard
    Ramamoorthi-Hanrahan order ``[Y00, Y1-1, Y10, Y11, Y2-2 .. Y22]``.
    """
    n = np.asarray(normals, dtype=np.float64)
    if n.shape[-1] != 3:
        raise ValueError(f"normals must have a last axis of 3, got {n.shape}")
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack(
        [
            0.282095 * np.ones_like(x),
            0.488603 * y,
            0.488603 * z,
            0.488603 * x,
            1.092548 * x * y,
            1.092548 * y * z,
            0.315392 * (3.0 * z * z - 1.0),
            1.092548 * x * z,
            0.546274 * (x * x - y * y),
        ],
        axis=-1,
    )


def fit_sh(
    luminance: np.ndarray,
    normals: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    max_samples: int = 20000,
) -> np.ndarray:
    """Least-squares SH coefficients of a luminance image over a region."""
    values = np.asarray(luminance, dtype=np.float64)
    basis = sh_basis(normals)
    if values.shape[:2] != basis.shape[:2]:
        raise ValueError("luminance and normals must have the same size")

    if mask is None:
        selection = np.ones(values.shape[:2], dtype=bool)
    else:
        region = np.asarray(mask)
        if region.shape[:2] != values.shape[:2]:
            raise ValueError("mask must match the image size")
        selection = region > 127
    if selection.sum() < 16:
        raise ValueError("not enough face pixels to fit lighting")

    rows = np.flatnonzero(selection.reshape(-1))
    if rows.size > max_samples:
        # Deterministic stride keeps the fit stable across runs.
        step = int(np.ceil(rows.size / max_samples))
        rows = rows[::step]

    design = basis.reshape(-1, 9)[rows]
    target = values.reshape(-1)[rows]
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coefficients.astype(np.float64)


def evaluate_sh(normals: np.ndarray, coefficients: Sequence[float]) -> np.ndarray:
    """Shading field for unit ``normals`` and 9 SH ``coefficients``."""
    coeffs = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if coeffs.size != 9:
        raise ValueError(f"expected 9 SH coefficients, got {coeffs.size}")
    return sh_basis(normals) @ coeffs


def _hemisphere(count: int = 256) -> np.ndarray:
    """Fibonacci hemisphere with ``+z`` facing the camera."""
    index = np.arange(count, dtype=np.float64) + 0.5
    # cos(theta) in (0, 1): polar angle 0..90 degrees.
    z = 1.0 - index / count
    radius = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    golden = np.pi * (3.0 - np.sqrt(5.0))
    phi = index * golden
    return np.stack([radius * np.cos(phi), radius * np.sin(phi), z], axis=-1)


def dominant_direction(coefficients: Sequence[float]) -> np.ndarray:
    """Unit vector that maximises the SH shading on the visible hemisphere."""
    directions = _hemisphere()
    shading = sh_basis(directions) @ np.asarray(coefficients, dtype=np.float64)
    best = int(np.argmax(shading))
    return directions[best]


@dataclass
class LightEstimate:
    """Second-order spherical-harmonics description of the scene light."""

    coefficients: np.ndarray
    direction: np.ndarray
    ambient: float
    intensity: float
    confidence: float

    def as_dict(self) -> dict:
        return {
            "direction": [float(v) for v in self.direction],
            "ambient": float(self.ambient),
            "intensity": float(self.intensity),
            "confidence": float(self.confidence),
        }


def estimate_light(
    image: np.ndarray,
    points: Sequence[Sequence[float]],
    *,
    mask: Optional[np.ndarray] = None,
    feather: float = 0.0,
    color_order: str = "rgb",
) -> LightEstimate:
    """Fit SH lighting of ``image`` on the face described by ``points``."""
    if color_order not in ("rgb", "bgr"):
        raise ValueError("color_order must be 'rgb' or 'bgr'")
    rgb = _as_u8_rgb(image)
    if color_order == "bgr":
        rgb = rgb[:, :, ::-1].copy()
    region = (
        np.asarray(mask)
        if mask is not None
        else mask_from_points(points, rgb.shape[:2], feather=feather)
    )
    normals = face_normals(points, rgb.shape[:2])
    luminance = _luminance(rgb)
    coefficients = fit_sh(luminance, normals, region)

    shading = evaluate_sh(normals, coefficients)
    inner = np.asarray(region) > 127
    if inner.sum() > 0:
        residual = luminance[inner] - shading[inner]
        total = float(np.var(luminance[inner]))
        confidence = 1.0 - float(np.var(residual)) / total if total > 1e-9 else 0.0
    else:
        confidence = 0.0

    ambient = float(np.clip(np.percentile(shading[inner], 5.0), 0.0, 1.0)) if inner.any() else 0.0
    high = float(np.percentile(shading[inner], 95.0)) if inner.any() else 0.0
    return LightEstimate(
        coefficients=coefficients,
        direction=dominant_direction(coefficients),
        ambient=ambient,
        intensity=float(np.clip(high - ambient, 0.0, 1.0)),
        confidence=float(np.clip(confidence, 0.0, 1.0)),
    )


# --------------------------------------------------------------------------- #
# relighting
# --------------------------------------------------------------------------- #
def relight(
    image: np.ndarray,
    target_light: LightEstimate,
    points: Sequence[Sequence[float]],
    *,
    mask: Optional[np.ndarray] = None,
    feather: float = 0.08,
    strength: float = 0.7,
    max_gain: float = 2.0,
    color_order: str = "rgb",
    amortize: bool = True,
) -> np.ndarray:
    """Re-shade ``image`` so its face carries ``target_light``'s direction.

    Only the L channel of LAB is scaled; hue and chroma are untouched.  The gain
    is clamped to ``1/max_gain .. max_gain`` so a bad fit cannot blow the face
    out.  With ``amortize`` the source light is divided out first (intrinsic
    image assumption), otherwise the target shading is simply multiplied in.
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    if max_gain < 1.0:
        raise ValueError("max_gain must be >= 1")

    rgb = _as_u8_rgb(image)
    working = rgb[:, :, ::-1].copy() if color_order == "bgr" else rgb
    region = _face_mask(working.shape[:2], points, mask, feather=feather)
    normals = face_normals(points, working.shape[:2])

    target_shading = evaluate_sh(normals, target_light.coefficients)
    if amortize:
        source_light = estimate_light(working, points, mask=region)
        source_shading = evaluate_sh(normals, source_light.coefficients)
    else:
        source_shading = np.ones_like(target_shading)

    floor = 1e-3
    ratio = np.maximum(target_shading, floor) / np.maximum(source_shading, floor)
    ratio = np.clip(ratio, 1.0 / max_gain, max_gain)
    gain = 1.0 + strength * (ratio - 1.0)

    lab = cv2.cvtColor(working, cv2.COLOR_RGB2LAB).astype(np.float32)
    # OpenCV 8-bit LAB stores L in 0..255; scale relatively so the operation is
    # independent of that encoding.
    lab[:, :, 0] = np.clip(lab[:, :, 0] * gain, 0.0, 255.0)

    corrected = cv2.cvtColor(
        np.clip(lab, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2RGB
    ).astype(np.float32)

    alpha = (np.asarray(region).astype(np.float32) / 255.0)[..., None]
    base = working.astype(np.float32)
    output = np.where(
        alpha > 0.0, corrected * alpha + base * (1.0 - alpha) + 0.5, base
    )
    output = np.clip(output, 0.0, 255.0).astype(np.uint8)
    if color_order == "bgr":
        output = output[:, :, ::-1].copy()
    return output


def relight_face(
    swapped: np.ndarray,
    reference: np.ndarray,
    points: Sequence[Sequence[float]],
    *,
    mask_points: Optional[Sequence[Sequence[float]]] = None,
    feather: float = 0.08,
    strength: float = 0.7,
    max_gain: float = 2.0,
    color_order: str = "rgb",
    target_light: Optional[LightEstimate] = None,
) -> np.ndarray:
    """Measure the light of ``reference`` and apply it to ``swapped``."""
    target = _as_u8_rgb(reference)
    if target.shape[:2] != _as_u8_rgb(swapped).shape[:2]:
        raise ValueError("swapped and reference must have the same size")
    points = mask_points if mask_points is not None else points
    light = target_light or estimate_light(
        target, points, color_order=color_order
    )
    return relight(
        swapped,
        light,
        points,
        feather=feather,
        strength=strength,
        max_gain=max_gain,
        color_order=color_order,
    )


# --------------------------------------------------------------------------- #
# Refiner adapters
# --------------------------------------------------------------------------- #
@dataclass
class SphericalHarmonicsRelighter:
    """Model-free relighting refiner (no downloads, numpy/OpenCV only)."""

    # Shading changes, geometry does not.
    moves_geometry = False

    strength: float = 0.7
    feather: float = 0.08
    max_gain: float = 2.0
    color_order: str = "rgb"
    last_light: Optional[LightEstimate] = field(default=None, init=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength must be in [0, 1]")
        if self.max_gain < 1.0:
            raise ValueError("max_gain must be >= 1")
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")

    def __call__(
        self,
        image: np.ndarray,
        *,
        reference: np.ndarray,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        mask: Optional[np.ndarray] = None,
        target_light: Optional[LightEstimate] = None,
        **_: object,
    ) -> np.ndarray:
        if mask_points is None:
            raise ValueError("mask_points (face landmarks) required")
        target = _as_u8_rgb(reference)
        light = target_light or estimate_light(
            target, mask_points, color_order=self.color_order
        )
        self.last_light = light
        return relight(
            image,
            light,
            mask_points,
            mask=mask,
            feather=self.feather,
            strength=self.strength,
            max_gain=self.max_gain,
            color_order=self.color_order,
        )


@dataclass
class ICLightRelighter:
    """Adapter from an IC-Light style pipeline to the ``Refiner`` protocol.

    The callable ``pipeline`` is expected to accept ``image=`` (a PIL image or
    the crop produced by :class:`FaceCropRefiner`), the usual diffusers keywords
    and, when ``pass_reference`` is true, the target frame under
    ``reference_key`` (``reference_image`` by default).  All model-specific
    arguments can be fixed through ``pipeline_kwargs``.

    IC-Light repaints the crop, so the wrapper must be followed by a landmark
    refresh in the swapper (``moves_geometry`` is therefore true when used
    standalone).  Wrapped in ``FaceCropRefiner`` the crop wrapper reports the
    move instead.
    """

    pipeline: Callable[..., Any]
    # A diffusion relight can shift the face by a few pixels through its VAE
    # round-trip, so later stages must re-measure the landmarks.
    moves_geometry = True
    prompt: str = "a portrait lit by the same light as the scene, natural shadows"
    negative_prompt: str = "flat lighting, overexposed, plastic"
    steps: int = 4
    strength: float = 0.35
    guidance: float = 0.0
    pipeline_kwargs: Mapping[str, Any] = field(default_factory=dict)
    pass_reference: bool = True
    reference_key: str = "reference_image"
    color_order: str = "rgb"

    def __post_init__(self) -> None:
        if not callable(self.pipeline):
            raise TypeError("ICLightRelighter expects a callable pipeline")
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if not 0.0 < self.strength <= 1.0:
            raise ValueError("strength must be in (0, 1]")

    def __call__(
        self,
        image: np.ndarray,
        *,
        reference: Optional[np.ndarray] = None,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        from PIL import Image

        array = _as_u8_rgb(image)
        if self.color_order == "bgr":
            array = array[:, :, ::-1].copy()
        pil = Image.fromarray(array)

        call_kwargs = dict(self.pipeline_kwargs)
        call_kwargs.update(kwargs)
        call_kwargs.pop("mask_points", None)
        call_kwargs.pop("mask", None)
        call_kwargs.setdefault("prompt", self.prompt)
        call_kwargs.setdefault("negative_prompt", self.negative_prompt)
        call_kwargs.setdefault("num_inference_steps", self.steps)
        call_kwargs.setdefault("strength", self.strength)
        call_kwargs.setdefault("guidance_scale", self.guidance)

        if reference is not None and self.pass_reference:
            ref = _as_u8_rgb(reference)
            if self.color_order == "bgr":
                ref = ref[:, :, ::-1].copy()
            call_kwargs.setdefault(self.reference_key, Image.fromarray(ref))

        result = self.pipeline(image=pil, **call_kwargs)
        images = getattr(result, "images", result)
        if isinstance(images, (list, tuple)):
            if not images:
                raise ValueError("IC-Light pipeline returned no images")
            images = images[0]
        if hasattr(images, "convert"):
            images = images.convert("RGB")
        output = _as_u8_rgb(np.asarray(images))
        if self.color_order == "bgr":
            output = output[:, :, ::-1].copy()
        return output
