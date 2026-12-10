"""Kamera xüsusiyyətlərinin klonlanması (motion blur + defocus + grain).

Bir neyral swap + refiner həmişə "kristal kimi təmiz" üz verir.  Real videoda
isə kamera və ya baş tərpənəndə üz bulanıqlaşır (motion blur), fokusdan çıxır
(defocus) və qaranlıqda sensor küyü (grain) görünür.  Nəticədə üz kadrdan
qopur, çünki ətrafındakı bütün piksellər daha "çirkli"dir.

Bu modul orijinal hədəf üz bölgəsindən üç ölçü götürür və onları swap olunmuş
üzə köçürür:

* **kəskinlik** -- Laplacian dispersiyası (defocus / motion blur səviyyəsi);
* **istiqamət** -- istiqamətli qradiyent dispersiyasının minimumu (hərəkət bucağı);
* **küy** -- Immerkaer operatoru ilə düz səthlərdə mütləq sensor standart sapması.

Ən etibarlı yol mütləq "sigma" tapmaq deyil, *uyğunlaşdırmaqdır*: orijinalın
kəskinliyinə çatana qədər swap olunmuş üzü bisection ilə yumşaldırıq, sonra
küy fərqini əlavə edirik::

    fixed = match_camera_characteristics(swapped, reference=target_frame)

Refiner kimi də işlədilə bilər (``FaceCropRefiner`` və ya pipeline daxilində)::

    refiner = CameraMatcher(strength=1.0, seed=0)
    fixed = refiner(swapped_rgb, reference=target_rgb, mask_points=points)

Bütün əməliyyatlar yalnız üz maskası daxilində aparılır; maskadan kənar
piksellər bit-exact qalır.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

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


def _gray(image: np.ndarray) -> np.ndarray:
    image = _as_u8_rgb(image)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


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
    soft = mask_from_points(mask_points, shape, feather=feather)
    if feather <= 0:
        return soft

    # The camera tests (and the swap contract) require every pixel outside the
    # hard landmark hull to stay bit-exact, so the mask cannot fade *outward*.
    # Fading inward with a smoothstep gives a soft grain/blur transition that
    # still reaches exactly zero on the silhouette; clipping with ``min`` would
    # leave a hard 128 -> 0 step there.
    hard = mask_from_points(mask_points, shape, feather=0.0)
    points = np.asarray(mask_points, dtype=np.float64).reshape(-1, 2)
    span = float(max(np.ptp(points[:, 0]), np.ptp(points[:, 1])))
    feather_px = max(2.0, float(feather) * span)

    inside = (hard > 127).astype(np.uint8)
    depth = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    ramp = np.clip(depth / feather_px, 0.0, 1.0)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)  # smoothstep, 0 at the hull edge
    region = np.clip(soft.astype(np.float32) * ramp, 0.0, 255.0)
    return region.astype(np.uint8)


def _flat_selection(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mask pixels with little structure, where noise can be measured honestly."""
    inner = np.asarray(mask) > 127
    if inner.sum() < 32:
        return inner
    smooth = cv2.medianBlur(gray, 3)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    values = gradient[inner]
    cutoff = float(np.percentile(values, 35.0))
    flat = inner & (gradient <= max(cutoff, 1e-3))
    if flat.sum() < 32:
        return inner
    return flat


# --------------------------------------------------------------------------- #
# measurements
# --------------------------------------------------------------------------- #
def estimate_sharpness(
    image: np.ndarray,
    *,
    mask_points: Optional[Sequence[Sequence[float]]] = None,
    mask: Optional[np.ndarray] = None,
    denoise: bool = True,
) -> float:
    """Laplacian variance inside the face region (higher = sharper).

    The image is median-filtered first by default so sensor grain does not get
    mistaken for detail; otherwise a noisy 128px swap looks ``sharp`` next to a
    clean 4K frame.
    """
    gray = _gray(image)
    region = _face_mask(gray.shape, mask_points, mask, feather=0.0)
    if denoise:
        gray = cv2.medianBlur(gray, 3)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    values = lap[np.asarray(region) > 127]
    if values.size < 16:
        return 0.0
    return float(np.var(values))


def estimate_noise_sigma(
    image: np.ndarray,
    *,
    mask_points: Optional[Sequence[Sequence[float]]] = None,
    mask: Optional[np.ndarray] = None,
) -> float:
    """Robust sensor-noise sigma (0..255 scale) from flat skin pixels.

    Uses the Immerkaer operator ``[[1,-2,1],[-2,4,-2],[1,-2,1]]``: its response
    to white Gaussian noise is ``6 * sigma / sqrt(pi/2)``, so the mean absolute
    response gives an absolute sigma instead of a content-dependent ratio.  Only
    low-gradient mask pixels are used so eyelashes and edges do not inflate it.
    """
    gray = _gray(image)
    region = _face_mask(gray.shape, mask_points, mask, feather=0.0)
    selection = _flat_selection(gray, region)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    response = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kernel)
    values = np.abs(response[selection])
    if values.size < 16:
        return 0.0
    sigma = float(np.sqrt(np.pi / 2.0) * np.mean(values) / 6.0)
    return float(np.clip(sigma, 0.0, 64.0))


def estimate_motion_blur(
    image: np.ndarray,
    *,
    mask_points: Optional[Sequence[Sequence[float]]] = None,
    mask: Optional[np.ndarray] = None,
    max_length: float = 40.0,
    min_anisotropy: float = 0.18,
    angle_step: float = 3.0,
) -> Dict[str, float]:
    """Estimate motion-blur direction and strength from directional gradients.

    A line kernel along ``theta`` attenuates high frequencies in that direction,
    so the variance of the directional derivative ``cos(theta) gx + sin(theta) gy``
    is *smallest* along the motion.  The depth of that dip (anisotropy) grows with
    the blur length.  Isotropic defocus leaves the curve almost flat, which is
    why ``length`` collapses to zero below ``min_anisotropy``.
    """
    gray = _gray(image)
    region = _face_mask(gray.shape, mask_points, mask, feather=0.0)
    inner = np.asarray(region) > 127
    if inner.sum() < 64:
        return {"angle": 0.0, "length": 0.0, "elongation": 1.0, "spread": 0.0}

    values = gray.astype(np.float32)
    gx = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=3)
    gx = gx[inner]
    gy = gy[inner]

    angles = np.arange(0.0, 180.0, float(angle_step))
    variances = np.empty_like(angles)
    for index, angle in enumerate(angles):
        theta = np.deg2rad(angle)
        directional = np.cos(theta) * gx + np.sin(theta) * gy
        variances[index] = float(np.var(directional))

    best = int(np.argmin(variances))
    angle = float(angles[best])
    # Quadratic refinement around the sampled minimum (parabola through 3 points).
    if 0 < best < len(angles) - 1:
        left, centre, right = variances[best - 1], variances[best], variances[best + 1]
        denominator = left - 2.0 * centre + right
        if abs(denominator) > 1e-12:
            offset = 0.5 * (left - right) / denominator
            angle = float(angles[best] + np.clip(offset, -1.0, 1.0) * angle_step)
    angle %= 180.0

    high = float(variances.max())
    low = float(variances.min())
    anisotropy = float((high - low) / max(high, 1e-9))
    if anisotropy < min_anisotropy:
        length = 0.0
    else:
        # Empirical monotonic mapping; length saturates because the gradient
        # anisotropy does.  Absolute resolution is handled by max_length.
        length = float(np.clip(20.0 * anisotropy, 1.0, max_length))

    return {
        "angle": angle,
        "length": length,
        "elongation": 1.0 + anisotropy,
        "spread": float(np.sqrt(max(low, 0.0))),
    }


def estimate_contrast(
    image: np.ndarray,
    *,
    mask_points: Optional[Sequence[Sequence[float]]] = None,
    mask: Optional[np.ndarray] = None,
) -> float:
    """Standard deviation of luminance inside the face region."""
    gray = _gray(image).astype(np.float32)
    region = _face_mask(gray.shape, mask_points, mask, feather=0.0)
    values = gray[np.asarray(region) > 127]
    return float(np.std(values)) if values.size > 0 else 0.0


@dataclass
class CameraProfile:
    """Measured camera / sensor fingerprint of one frame."""

    sharpness: float
    noise_sigma: float
    motion_angle: float
    motion_length: float
    motion_strength: float
    contrast: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "sharpness": self.sharpness,
            "noise_sigma": self.noise_sigma,
            "motion_angle": self.motion_angle,
            "motion_length": self.motion_length,
            "motion_strength": self.motion_strength,
            "contrast": self.contrast,
        }


def measure_camera_profile(
    image: np.ndarray,
    *,
    mask_points: Optional[Sequence[Sequence[float]]] = None,
    mask: Optional[np.ndarray] = None,
    max_length: float = 40.0,
) -> CameraProfile:
    """Measure blur, motion and grain in one pass."""
    motion = estimate_motion_blur(
        image, mask_points=mask_points, mask=mask, max_length=max_length
    )
    return CameraProfile(
        sharpness=estimate_sharpness(
            image, mask_points=mask_points, mask=mask
        ),
        noise_sigma=estimate_noise_sigma(
            image, mask_points=mask_points, mask=mask
        ),
        motion_angle=motion["angle"],
        motion_length=motion["length"],
        motion_strength=motion["elongation"],
        contrast=estimate_contrast(
            image, mask_points=mask_points, mask=mask
        ),
    )


# --------------------------------------------------------------------------- #
# degradation
# --------------------------------------------------------------------------- #
def motion_blur_kernel(
    length: float, angle_deg: float, thickness: float = 1.0
) -> np.ndarray:
    """Normalised line kernel for motion blur."""
    length = float(max(1.0, length))
    thickness = float(max(0.5, thickness))
    diameter = int(np.ceil(length + 2.0 * thickness)) + 2
    if diameter % 2 == 0:
        diameter += 1
    kernel = np.zeros((diameter, diameter), dtype=np.float32)
    centre = diameter // 2
    theta = np.deg2rad(float(angle_deg))
    dx, dy = np.cos(theta), np.sin(theta)
    half = 0.5 * length
    p0 = (
        int(round(centre - dx * half)),
        int(round(centre - dy * half)),
    )
    p1 = (
        int(round(centre + dx * half)),
        int(round(centre + dy * half)),
    )
    cv2.line(kernel, p0, p1, 1.0, thickness=max(1, int(round(thickness))))
    total = float(kernel.sum())
    if total <= 0.0:
        kernel[centre, centre] = 1.0
        return kernel
    return kernel / total


def _apply_mask(
    image: np.ndarray,
    processed: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Composite ``processed`` onto ``image`` using ``mask`` (feathered alpha)."""
    alpha = (np.asarray(mask).astype(np.float32) / 255.0)[..., None]
    base = np.asarray(image).astype(np.float32)
    blended = processed.astype(np.float32) * alpha + base * (1.0 - alpha)
    out = np.where(alpha > 0.0, blended + 0.5, base)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _blurred(
    image: np.ndarray, sigma: float, angle: float = 0.0, length: float = 0.0
) -> np.ndarray:
    if length > 0.0:
        kernel = motion_blur_kernel(length, angle)
        return cv2.filter2D(image, cv2.CV_8U, kernel, borderType=cv2.BORDER_REPLICATE)
    if sigma > 0.0:
        return cv2.GaussianBlur(
            image, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE
        )
    return image


def _blur_to_variance(
    image: np.ndarray,
    target: float,
    mask: np.ndarray,
    *,
    max_sigma: float = 8.0,
    tolerance: float = 0.02,
) -> np.ndarray:
    """Gaussian-blur ``image`` until its Laplacian variance approaches ``target``."""
    current = estimate_sharpness(image, mask=mask)
    if target <= 1e-6 or current <= target * (1.0 + tolerance):
        return image

    low, high = 0.0, float(max_sigma)
    best = image
    best_error = abs(current - target)
    for _ in range(12):
        mid = 0.5 * (low + high)
        candidate = _blurred(image, mid)
        value = estimate_sharpness(candidate, mask=mask)
        error = abs(value - target)
        if error < best_error:
            best, best_error = candidate, error
        if error <= tolerance * target:
            break
        if value > target:
            low = mid
        else:
            high = mid
    return _apply_mask(image, best, mask)


def _match_sharpness(
    image: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    *,
    max_sigma: float = 8.0,
    tolerance: float = 0.02,
) -> np.ndarray:
    """Blur ``image`` until its Laplacian variance is close to ``reference``."""
    target = estimate_sharpness(reference, mask=mask)
    return _blur_to_variance(
        image, target, mask, max_sigma=max_sigma, tolerance=tolerance
    )


def _add_grain(
    image: np.ndarray,
    sigma: float,
    mask: np.ndarray,
    rng: np.random.Generator,
    *,
    monochrome: bool = False,
) -> np.ndarray:
    if sigma <= 0.0:
        return image
    arr = np.asarray(image).astype(np.float32)
    if monochrome:
        noise = rng.normal(0.0, sigma, size=arr.shape[:2]).astype(np.float32)
        noise = noise[..., None]
    else:
        noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    alpha = (np.asarray(mask).astype(np.float32) / 255.0)[..., None]
    out = arr + noise * alpha
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def _match_noise(
    image: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    *,
    strength: float = 1.0,
) -> np.ndarray:
    target = estimate_noise_sigma(reference, mask=mask)
    current = estimate_noise_sigma(image, mask=mask)
    if target <= current:
        return image
    add = float(np.sqrt(max(target * target - current * current, 0.0))) * strength
    # The estimator measures luminance sigma; monochrome grain adds exactly that
    # to every channel, so no chroma correction factor is needed.
    return _add_grain(image, add, mask, rng, monochrome=True)


def apply_camera_profile(
    image: np.ndarray,
    profile: CameraProfile,
    *,
    mask_points: Optional[Sequence[Sequence[float]]] = None,
    mask: Optional[np.ndarray] = None,
    feather: float = 0.08,
    strength: float = 1.0,
    seed: Optional[int] = None,
    blur: bool = True,
    grain: bool = True,
    max_sigma: float = 8.0,
) -> np.ndarray:
    """Apply a measured profile to an already-composed frame."""
    source = _as_u8_rgb(image)
    region = _face_mask(
        source.shape[:2], mask_points, mask, feather=feather
    )
    rng = np.random.default_rng(seed)
    result = source

    if blur and profile.motion_length > 0.0:
        blurred = _blurred(
            result,
            0.0,
            profile.motion_angle,
            max(1.0, profile.motion_length * strength),
        )
        result = _apply_mask(result, blurred, region)

    if blur and profile.sharpness > 0.0:
        result = _blur_to_variance(
            result, profile.sharpness, region, max_sigma=max_sigma
        )

    if grain and profile.noise_sigma > 0.0:
        result = _add_grain(
            result, profile.noise_sigma * strength, region, rng, monochrome=True
        )
    return result


def _is_sharper(
    image: np.ndarray, target_sharpness: float, mask: np.ndarray, *, tolerance: float = 0.02
) -> bool:
    """True when ``image`` carries more detail than the reference already has.

    Motion blur is a *degradation*: it may only be applied when the swap is
    sharper than the target.  Structured edges (glasses, hair) can fool the
    directional estimator into reporting a long motion blur on a perfectly sharp
    frame; without this gate an 11 px blur was smeared over a sharp target and
    destroyed the swap's identity.
    """
    return estimate_sharpness(image, mask=mask) > float(target_sharpness) * (
        1.0 + tolerance
    )


def match_camera_characteristics(
    swapped: np.ndarray,
    reference: np.ndarray,
    *,
    mask_points: Optional[Sequence[Sequence[float]]] = None,
    mask: Optional[np.ndarray] = None,
    feather: float = 0.08,
    strength: float = 1.0,
    max_sigma: float = 8.0,
    seed: Optional[int] = None,
    blur: bool = True,
    grain: bool = True,
    profile: Optional[CameraProfile] = None,
) -> np.ndarray:
    """Give ``swapped`` the blur / motion / grain of the ``reference`` frame.

    ``reference`` must be the target frame *before* the swap.  If ``profile`` is
    supplied it is reused (useful for every frame of a clip), otherwise it is
    measured once here.
    """
    target = _as_u8_rgb(reference)
    source = _as_u8_rgb(swapped)
    if target.shape != source.shape:
        raise ValueError(
            f"swapped and reference sizes differ: {source.shape} vs {target.shape}"
        )

    region = _face_mask(source.shape[:2], mask_points, mask, feather=feather)
    measured = profile or measure_camera_profile(target, mask=region)
    rng = np.random.default_rng(seed)
    result = source

    if blur and measured.motion_length > 0.0:
        if _is_sharper(result, measured.sharpness, region):
            length = max(1.0, measured.motion_length * strength)
            blurred = _blurred(result, 0.0, measured.motion_angle, length)
            result = _apply_mask(result, blurred, region)

    if blur and strength > 0.0:
        result = _match_sharpness(
            result, target, region, max_sigma=max_sigma
        )

    if grain and strength > 0.0:
        result = _match_noise(result, target, region, rng, strength=strength)

    return result


# --------------------------------------------------------------------------- #
# Refiner adapter
# --------------------------------------------------------------------------- #
@dataclass
class CameraMatcher:
    """Refiner that copies the target camera's blur and grain onto the swap.

    Parameters
    ----------
    strength:
        ``0`` disables the effect, ``1`` matches the reference fully.
    feather:
        Soft edge of the face mask, as a fraction of the face span.
    max_sigma:
        Upper bound on the Gaussian blur used while matching sharpness.
    seed:
        When set, every call restarts the grain sequence from this seed, so
        identical frames give identical output (stills, tests).  ``None`` keeps
        one running generator, so grain differs from frame to frame (video).
    blur / grain:
        Independent switches for debugging or when a restorer adds its own.
    """

    # Blur / grain do not move the face: skip the expensive landmark refresh.
    moves_geometry = False

    strength: float = 1.0
    feather: float = 0.08
    max_sigma: float = 8.0
    seed: Optional[int] = None
    blur: bool = True
    grain: bool = True
    color_order: str = "rgb"
    last_profile: Optional[CameraProfile] = field(default=None, init=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength must be in [0, 1]")
        if self.max_sigma < 0.0:
            raise ValueError("max_sigma must be >= 0")
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")
        self._rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        """Restart the deterministic grain sequence (same seed -> same frames)."""
        self._rng = np.random.default_rng(self.seed)

    def __call__(
        self,
        image: np.ndarray,
        *,
        reference: np.ndarray,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        mask: Optional[np.ndarray] = None,
        profile: Optional[CameraProfile] = None,
        **_: object,
    ) -> np.ndarray:
        target = _as_u8_rgb(reference)
        source = _as_u8_rgb(image)
        if self.color_order == "bgr":
            target = target[:, :, ::-1].copy()
            source = source[:, :, ::-1].copy()

        region = _face_mask(source.shape[:2], mask_points, mask, feather=self.feather)
        measured = profile or measure_camera_profile(target, mask=region)
        self.last_profile = measured
        result = source

        if self.blur and measured.motion_length > 0.0 and self.strength > 0.0:
            if _is_sharper(result, measured.sharpness, region):
                blurred = _blurred(
                    result,
                    0.0,
                    measured.motion_angle,
                    max(1.0, measured.motion_length * self.strength),
                )
                result = _apply_mask(result, blurred, region)

        if self.blur and self.strength > 0.0:
            result = _match_sharpness(
                result, target, region, max_sigma=self.max_sigma
            )

        if self.grain and self.strength > 0.0:
            rng = (
                np.random.default_rng(self.seed)
                if self.seed is not None
                else self._rng
            )
            result = _match_noise(
                result, target, region, rng, strength=self.strength
            )

        if self.color_order == "bgr":
            result = result[:, :, ::-1].copy()
        return result
