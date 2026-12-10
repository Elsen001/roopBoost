"""Ağız / dodaq korreksiyası (mouth and lip stabilisation).

Face swap-in ən çox şikayət olunan yeri ağızdır: inswapper hədəfin ifadəsini
götürsə də, mənbə şəxsin dişləri və dodaq teksturası hədəfin bağlı ağzına
"sızır".  Nəticədə:

* bağlı ağızda açıq dişlər görünür,
* açıq ağızda hədəfin diş/tonqal hərəkəti itir,
* dodaq rəngi swap-dan sonra mənbə fotosunun işığında qalır,
* kadr-kadr "ağız açıldı / bağlandı" titrəməsi yaranır.

Bu modul model tələb etməyən üç qat əlavə edir:

1. **Ağız kilidi** -- dişlər, damaq və ağız boşluğu həmişə hədəf kadrından
   götürülür.  Hədəf ağzı açıqdırsa, dodaqlar da hədəfdən götürülür: açıq ağız
   *ifadədir*, swapın bağlı dodaqları onu bağlı saxlaya bilməz.  Bağlı ağızda
   isə dodaqlar swapdan qalır və yalnız dodaq tikişi qorunur.
2. **Dodaq rəngi transferi** -- hədəfin dodaq tonu (LAB orta/dispersiya) swap
   olunmuş dodaqlara köçürülür, tekstura qalır.
3. **Histerezis** -- açıq/bağlı ağız qərarı kadr-kadr titrəmir.

68 iBUG nöqtəsi: 48-59 xarici dodaq, 60-67 daxili dodaq.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from .landmarks import face_span, validate_landmarks
from .parsing import L_LIP, MOUTH, U_LIP

OUTER_LIPS = tuple(range(48, 60))
INNER_LIPS = tuple(range(60, 68))
LIP_LABELS = frozenset({U_LIP, L_LIP})
INNER_MOUTH_LABELS = frozenset({MOUTH})
MOUTH_LABELS = frozenset({MOUTH, U_LIP, L_LIP})

#: Mouth opening (lip separation / mouth width) above which the mouth is
#: treated as visibly open.  ``mouth_openness`` combines the inner-lip height
#: (precise for smiles) with the outer-lip separation (kept measurable when the
#: 3D-68 model collapses the inner points onto the teeth).  On the combined
#: scale the neutral iBUG template is ~0.07, a typical closed real face
#: ~0.10-0.12 and a wide-open mouth >0.20.  Keep this above the closed range so
#: a resting face is not restored as "open" every frame.
OPEN_THRESHOLD = 0.13


def _as_u8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _inner_height(points: np.ndarray) -> float:
    # 62 / 66 are the upper / lower inner-lip midpoints in iBUG-68.
    return float(np.linalg.norm(points[62] - points[66]))


def mouth_openness(points68: Sequence[Sequence[float]]) -> float:
    """Dimensionless opening: lip separation divided by outer mouth width.

    Two measurements are combined because they fail in different situations:

    * inner-lip height (62/66) is precise for small openings and smiles, but on
      a real dark/open mouth the 3D-68 model often collapses the inner points
      onto the teeth -- that reads as "closed" even while the mouth is wide
      open, which made the mouth lock choose the closed-mouth seam branch;
    * outer-lip height (51/57) stays measurable there; the iBUG template's
      neutral outer ratio (~0.19) is shifted to the neutral inner ratio (~0.07)
      before taking the maximum.
    """
    points = validate_landmarks(points68)
    width = float(np.linalg.norm(points[48] - points[54]))
    if width <= 1e-9:
        return 0.0
    inner = float(_inner_height(points) / width)
    outer = float(np.linalg.norm(points[51] - points[57]) / width)
    return float(max(inner, outer - 0.117))


def mouth_state(
    points68: Sequence[Sequence[float]],
    *,
    parted: float = OPEN_THRESHOLD,
    open_threshold: float = 0.18,
) -> str:
    """Classify the mouth as ``"closed"``, ``"parted"`` or ``"open"``."""
    ratio = mouth_openness(points68)
    if ratio < parted:
        return "closed"
    if ratio < open_threshold:
        return "parted"
    return "open"


@dataclass(frozen=True)
class MouthGeometry:
    """Measured mouth geometry for one frame."""

    outer: np.ndarray
    inner: np.ndarray
    openness: float
    width: float
    height: float
    centre: np.ndarray
    state: str

    @property
    def is_open(self) -> bool:
        return self.state != "closed"

    def as_dict(self) -> dict:
        return {
            "openness": float(self.openness),
            "width": float(self.width),
            "height": float(self.height),
            "centre": [float(v) for v in self.centre],
            "state": self.state,
        }


def mouth_geometry(points68: Sequence[Sequence[float]]) -> MouthGeometry:
    points = validate_landmarks(points68)
    outer = points[list(OUTER_LIPS)]
    inner = points[list(INNER_LIPS)]
    width = float(np.linalg.norm(outer[0] - outer[6]))
    height = float(np.linalg.norm(outer[3] - outer[9]))
    return MouthGeometry(
        outer=outer,
        inner=inner,
        openness=mouth_openness(points),
        width=width,
        height=height,
        centre=outer.mean(axis=0),
        state=mouth_state(points),
    )


# --------------------------------------------------------------------------- #
# masks
# --------------------------------------------------------------------------- #
def _fill_polygon(
    points: np.ndarray, shape: Sequence[int], *, padding: float = 0.0
) -> np.ndarray:
    height, width = int(shape[0]), int(shape[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if padding > 0:
        centre = pts.mean(axis=0)
        pts = centre + (pts - centre) * (1.0 + float(padding))
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    return mask


def _feather(mask: np.ndarray, amount: float, reference_span: float) -> np.ndarray:
    if amount <= 0:
        return mask
    radius = max(1.0, float(amount) * max(reference_span, 1.0))
    return cv2.GaussianBlur(mask, (0, 0), radius / 2.5)


def mouth_mask(
    points68: Sequence[Sequence[float]],
    shape: Sequence[int],
    *,
    include_inner: bool = True,
    lips_only: bool = False,
    feather: float = 0.10,
    padding: float = 0.02,
) -> np.ndarray:
    """Soft mask of the mouth.

    ``include_inner=True`` covers the whole mouth opening (lips + teeth).
    ``lips_only=True`` subtracts the inner-lip polygon, so only the coloured
    lips remain -- this is what a lip-colour transfer should use.
    """
    points = validate_landmarks(points68)
    outer = points[list(OUTER_LIPS)]
    inner = points[list(INNER_LIPS)]
    span = face_span(points)

    mask = _fill_polygon(outer, shape, padding=padding)
    inner_mask = None
    has_opening = False
    if lips_only or not include_inner:
        inner_mask = _fill_polygon(inner, shape, padding=padding * 0.5)
        has_opening = int(inner_mask.sum()) > 0 and cv2.contourArea(
            np.round(inner).astype(np.int32).reshape(-1, 1, 2)
        ) >= 3.0
        if has_opening:
            mask[inner_mask > 0] = 0
    mask = _feather(
        mask, feather, max(mouth_geometry(points).width, span * 0.15)
    )
    # Feathering pulls colour back into the opening; remove it again so a lip
    # colour transfer can never tint the teeth / cavity.
    if has_opening and inner_mask is not None:
        mask[inner_mask > 0] = 0
    return mask


def inner_mouth_mask(
    points68: Sequence[Sequence[float]],
    shape: Sequence[int],
    *,
    feather: float = 0.04,
) -> np.ndarray:
    """Mask of the mouth opening (teeth / tongue / dark cavity)."""
    points = validate_landmarks(points68)
    inner = points[list(INNER_LIPS)]
    if cv2.contourArea(np.round(inner).astype(np.int32).reshape(-1, 1, 2)) < 3.0:
        return np.zeros((int(shape[0]), int(shape[1])), dtype=np.uint8)
    mask = _fill_polygon(inner, shape)
    return _feather(mask, feather, mouth_geometry(points).width)


def mouth_seam_mask(
    points68: Sequence[Sequence[float]],
    shape: Sequence[int],
    *,
    thickness: Optional[float] = None,
    feather: float = 0.15,
) -> np.ndarray:
    """Thin band along the inner-lip contour, for a *closed* mouth.

    When the target mouth is closed the inner-lip polygon has almost no area,
    so there are no teeth to copy back -- yet the swap can still paint the
    source's open mouth onto the target's lip seam.  A narrow band along the
    seam removes that leak without replacing the target's lips.
    """
    points = validate_landmarks(points68)
    inner = points[list(INNER_LIPS)]
    width = mouth_geometry(points).width
    pixels = (
        max(1, int(round(float(thickness) * width)))
        if thickness is not None
        else max(1, int(round(0.06 * width)))
    )
    mask = np.zeros((int(shape[0]), int(shape[1])), dtype=np.uint8)
    cv2.polylines(
        mask,
        [np.round(inner).astype(np.int32)],
        True,
        255,
        thickness=pixels,
        lineType=cv2.LINE_AA,
    )
    return _feather(mask, feather, max(width, 1.0))


def lip_mask(
    points68: Sequence[Sequence[float]],
    shape: Sequence[int],
    *,
    feather: float = 0.08,
) -> np.ndarray:
    return mouth_mask(points68, shape, lips_only=True, feather=feather)


def teeth_mask_from_labels(labels: np.ndarray) -> np.ndarray:
    """Teeth / inner mouth from a face-parser label map (class ``MOUTH``)."""
    label_map = np.asarray(labels)
    if label_map.ndim != 2:
        raise ValueError(f"expected an HxW label map, got {label_map.shape}")
    return np.isin(label_map, [MOUTH]).astype(np.uint8) * 255


def teeth_mask_from_image(
    reference: np.ndarray,
    points68: Sequence[Sequence[float]],
    *,
    brightness: float = 0.55,
    saturation: float = 0.38,
) -> np.ndarray:
    """Model-free teeth detector inside the inner-lip polygon.

    Teeth are the only large, bright and low-saturation region *inside* the
    mouth.  The search is restricted to the inner lips, so highlights on skin or
    the nose cannot leak in.
    """
    rgb = _as_u8_rgb(reference)
    points = validate_landmarks(points68)
    region = inner_mouth_mask(points, rgb.shape[:2], feather=0.0) > 0
    if int(region.sum()) < 8:
        return np.zeros(rgb.shape[:2], dtype=np.uint8)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    value = hsv[:, :, 2] / 255.0
    chroma = hsv[:, :, 1] / 255.0
    local = value[region]
    threshold = max(float(brightness), float(np.percentile(local, 55.0)))
    teeth = region & (value >= threshold) & (chroma <= float(saturation))

    mask = (teeth.astype(np.uint8) * 255)
    if int(mask.sum()) == 0:
        return mask
    kernel = np.ones((2, 2), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) >= 2:
            cleaned[labels == index] = 255
    return cleaned


# --------------------------------------------------------------------------- #
# lip colour
# --------------------------------------------------------------------------- #
def transfer_lip_color(
    swapped: np.ndarray,
    reference: np.ndarray,
    points68: Sequence[Sequence[float]],
    *,
    labels: Optional[np.ndarray] = None,
    strength: float = 0.5,
    feather: float = 0.08,
    color_order: str = "rgb",
) -> np.ndarray:
    """Move the target lip colour onto the swapped lips (LAB statistics).

    Only the *low-frequency* colour of the lip region is transferred, so the
    swapped lip texture and specular highlights remain.  ``strength=0`` is a
    no-op; ``1`` fully adopts the target lip tone.
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    if color_order not in ("rgb", "bgr"):
        raise ValueError("color_order must be 'rgb' or 'bgr'")

    current = _as_u8_rgb(swapped)
    target = _as_u8_rgb(reference)
    if current.shape != target.shape:
        raise ValueError("swapped and reference must have the same size")
    if color_order == "bgr":
        current = current[:, :, ::-1].copy()
        target = target[:, :, ::-1].copy()

    points = validate_landmarks(points68)
    region = lip_mask(points, current.shape[:2], feather=feather)
    if labels is not None:
        parser_lips = np.isin(
            np.asarray(labels), np.asarray(sorted(LIP_LABELS), dtype=np.int64)
        ).astype(np.uint8) * 255
        region = np.minimum(region, parser_lips)
    if int(region.max()) == 0:
        return np.asarray(swapped).copy()

    alpha = (region.astype(np.float32) / 255.0) * float(strength)
    selection = alpha > 0.0
    if int(selection.sum()) >= 16:
        current_lab = cv2.cvtColor(current, cv2.COLOR_RGB2LAB).astype(np.float32)
        target_lab = cv2.cvtColor(target, cv2.COLOR_RGB2LAB).astype(np.float32)

        source_values = current_lab[selection]
        target_values = target_lab[selection]
        source_mean = source_values.mean(axis=0)
        source_std = np.maximum(source_values.std(axis=0), 1e-6)
        target_mean = target_values.mean(axis=0)
        target_std = np.maximum(target_values.std(axis=0), 1e-6)

        # Do not let a flat target lip region erase the swapped texture: the
        # per-channel gain is bounded instead of copying target_std verbatim.
        gain = np.clip(target_std / source_std, 0.5, 2.0)
        matched = (current_lab - source_mean) * gain + target_mean
        mixed = current_lab * (1.0 - alpha[..., None]) + matched * alpha[..., None]
        corrected = cv2.cvtColor(
            np.clip(mixed, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2RGB
        )
        output = np.where(
            selection[..., None], corrected, current
        )
    else:
        output = current.copy()

    if color_order == "bgr":
        output = output[:, :, ::-1].copy()
    return output


# --------------------------------------------------------------------------- #
# inner-mouth lock
# --------------------------------------------------------------------------- #
def lock_mouth(
    swapped: np.ndarray,
    reference: np.ndarray,
    points68: Sequence[Sequence[float]],
    *,
    labels: Optional[np.ndarray] = None,
    parser=None,
    preserve_inner: bool = True,
    preserve_teeth: bool = True,
    strength: float = 1.0,
    feather: float = 0.15,
    lip_color: float = 0.0,
    color_order: str = "rgb",
    openness: Optional[float] = None,
    open_threshold: Optional[float] = None,
) -> np.ndarray:
    """Restore the target's mouth / teeth onto a swapped face.

    A closed target mouth keeps the swapped outer lips (identity) and only
    protects the inner-lip seam; this is what removes the classic "source teeth
    appear in the target's closed mouth" artefact.  An open/parted target mouth
    takes the whole mouth -- outer lips and cavity -- from ``reference`` because
    the opening is the target's expression, not an identity trait: without it a
    swap rendered with closed lips keeps the mouth shut in eating / speaking
    videos.

    ``labels`` may be a pre-computed parser map for ``reference``.  When only a
    parser object is available it is called lazily.  Without either, teeth are
    detected from brightness inside the inner-lip polygon.

    ``openness`` overrides the measured inner-lip ratio and ``open_threshold``
    the decision boundary; :class:`MouthLock` uses them to feed the hysteretic
    value so the open/closed mask choice does not flicker between frames.
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    if color_order not in ("rgb", "bgr"):
        raise ValueError("color_order must be 'rgb' or 'bgr'")

    current = _as_u8_rgb(swapped)
    target = _as_u8_rgb(reference)
    if current.shape != target.shape:
        raise ValueError("swapped and reference must have the same size")
    if color_order == "bgr":
        current = current[:, :, ::-1].copy()
        target = target[:, :, ::-1].copy()

    points = validate_landmarks(points68)
    if labels is None and parser is not None:
        labels = parser.parse(target)

    if lip_color > 0.0:
        current = transfer_lip_color(
            current,
            target,
            points,
            labels=labels,
            strength=float(lip_color),
            feather=0.08,
            color_order="rgb",
        )

    region = np.zeros(current.shape[:2], dtype=np.uint8)
    if preserve_inner:
        ratio = mouth_openness(points) if openness is None else float(openness)
        threshold = (
            OPEN_THRESHOLD if open_threshold is None else float(open_threshold)
        )
        if ratio >= threshold:
            opening = inner_mouth_mask(
                points, current.shape[:2], feather=feather
            )
            if int(opening.max()) > 0:
                # An open mouth is an *expression*: lips and cavity belong to
                # the target.  Restoring only the inner polygon left the swap's
                # closed lips sealing the mouth, and teeth got pasted onto the
                # seam (the "mouth never opens / chin smears" bug).
                inside = mouth_mask(
                    points,
                    current.shape[:2],
                    include_inner=True,
                    feather=feather,
                    padding=0.05,
                )
            else:
                # Landmarks give an "open" ratio but the inner polygon has no
                # measurable area (degenerate points): nothing to copy.
                inside = np.zeros(current.shape[:2], dtype=np.uint8)
        else:
            # Closed mouth: protect the inner-lip seam, where an open source
            # mouth would otherwise leak teeth onto the target's lips.  Keep the
            # band narrow so the swapped lip texture survives.
            inside = mouth_seam_mask(
                points, current.shape[:2], feather=min(float(feather), 0.08)
            )
        region = np.maximum(region, inside)
    if preserve_teeth:
        region = np.maximum(region, teeth_mask_from_image(target, points))
    if labels is not None:
        region = np.maximum(region, teeth_mask_from_labels(labels))

    if int(region.max()) == 0:
        output = current
    else:
        alpha = (region.astype(np.float32) / 255.0) * float(strength)
        alpha_3 = alpha[..., None]
        blended = (
            target.astype(np.float32) * alpha_3
            + current.astype(np.float32) * (1.0 - alpha_3)
        )
        output = np.where(
            alpha_3 > 0.0, blended + 0.5, current.astype(np.float32)
        )
        output = np.clip(output, 0.0, 255.0).astype(np.uint8)

    if color_order == "bgr":
        output = output[:, :, ::-1].copy()
    return output


@dataclass
class MouthLock:
    """Refiner that protects the inner mouth and optionally matches lip tone.

    The class is stateful only for the open/closed hysteresis; the image result
    is stateless, so it is safe to reuse across clips after :meth:`reset`.
    """

    # Copies pixels into the existing mouth; the face does not move.
    moves_geometry = False

    preserve_inner: bool = True
    preserve_teeth: bool = True
    strength: float = 1.0
    feather: float = 0.15
    lip_color: float = 0.0
    open_threshold: float = OPEN_THRESHOLD
    hysteresis: float = 0.5
    color_order: str = "rgb"
    requires_68: bool = True
    _openness: Optional[float] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength must be in [0, 1]")
        if not 0.0 <= self.lip_color <= 1.0:
            raise ValueError("lip_color must be in [0, 1]")
        if not 0.0 <= self.hysteresis < 1.0:
            raise ValueError("hysteresis must be in [0, 1)")
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")

    def reset(self) -> None:
        self._openness = None

    def smoothed_openness(self, points68: Sequence[Sequence[float]]) -> float:
        measured = mouth_openness(points68)
        if self._openness is None:
            self._openness = measured
        else:
            self._openness = (
                self.hysteresis * self._openness
                + (1.0 - self.hysteresis) * measured
            )
        return float(self._openness)

    def __call__(
        self,
        image: np.ndarray,
        *,
        reference: Optional[np.ndarray] = None,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        labels: Optional[np.ndarray] = None,
        parser=None,
        **_,
    ) -> np.ndarray:
        if reference is None:
            raise ValueError("MouthLock needs the pre-swap reference frame")
        if mask_points is None:
            raise ValueError("MouthLock needs mask_points (68 landmarks)")
        points = validate_landmarks(mask_points)
        smoothed = self.smoothed_openness(points)
        return lock_mouth(
            image,
            reference,
            points,
            labels=labels,
            parser=parser,
            preserve_inner=self.preserve_inner,
            preserve_teeth=self.preserve_teeth,
            strength=self.strength,
            feather=self.feather,
            lip_color=self.lip_color,
            color_order=self.color_order,
            openness=smoothed,
            open_threshold=self.open_threshold,
        )


__all__ = [
    "INNER_LIPS",
    "INNER_MOUTH_LABELS",
    "LIP_LABELS",
    "MOUTH_LABELS",
    "OPEN_THRESHOLD",
    "OUTER_LIPS",
    "MouthGeometry",
    "MouthLock",
    "inner_mouth_mask",
    "lip_mask",
    "lock_mouth",
    "mouth_geometry",
    "mouth_mask",
    "mouth_openness",
    "mouth_seam_mask",
    "mouth_state",
    "teeth_mask_from_image",
    "teeth_mask_from_labels",
    "transfer_lip_color",
]
