"""Occlusion-aware compositing with a light face parser (BiSeNet / face_parser).

A landmark hull says *where the face is*, not *what is in front of it*.  When
hair, sunglasses, a hand or a microphone crosses the face, a hull mask paints
the swapped skin over that object and the result instantly reads as fake.

A 19-class face parser (the common ``face_parser.onnx`` / CelebAMask-HQ label
set) gives a per-pixel answer instead.  The compositor keeps the swapped pixels
only on skin / eyes / brows (and optionally lips), and copies everything else --
hair, glasses, hats, hands, background -- from the original frame::

    parser = OnnxFaceParser("models/roop/face_parser.onnx")
    fixed = composite_with_parsing(swapped_rgb, original_rgb, parser)

The ONNX runtime is optional: pass a pre-computed label map (or any object with
``parse(image_rgb) -> labels``) and this module works with just numpy/OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

try:  # OpenCV is already a project dependency.
    import cv2
except ImportError as exc:  # pragma: no cover - import-time environment guard
    raise ImportError("opencv-python is required for face parsing") from exc

from .onnx_providers import resolve_providers as default_onnx_providers


# --------------------------------------------------------------------------- #
# CelebAMask-HQ / face_parser label set (19 classes)
# --------------------------------------------------------------------------- #
BACKGROUND = 0
SKIN = 1
NOSE = 2
EYE_GLASSES = 3
L_EYE = 4
R_EYE = 5
L_BROW = 6
R_BROW = 7
L_EAR = 8
R_EAR = 9
MOUTH = 10
U_LIP = 11
L_LIP = 12
HAIR = 13
HAT = 14
EAR_R = 15
NECK = 16
NECK_L = 17
CLOTH = 18

LABEL_NAMES = {
    BACKGROUND: "background",
    SKIN: "skin",
    NOSE: "nose",
    EYE_GLASSES: "eye_glasses",
    L_EYE: "left_eye",
    R_EYE: "right_eye",
    L_BROW: "left_brow",
    R_BROW: "right_brow",
    L_EAR: "left_ear",
    R_EAR: "right_ear",
    MOUTH: "mouth",
    U_LIP: "upper_lip",
    L_LIP: "lower_lip",
    HAIR: "hair",
    HAT: "hat",
    EAR_R: "earring",
    NECK: "neck",
    NECK_L: "neck_l",
    CLOTH: "cloth",
}

#: Regions that belong to the face and should receive swapped pixels.
DEFAULT_SWAP_LABELS = frozenset(
    {SKIN, NOSE, L_EYE, R_EYE, L_BROW, R_BROW, L_EAR, R_EAR, EAR_R}
)
LIP_LABELS = frozenset({U_LIP, L_LIP})
#: Inner mouth (teeth / tongue / cavity).  It belongs to the target expression,
#: not to the source identity, so it is protected even when lips are swapped.
INNER_MOUTH_LABELS = frozenset({MOUTH})
NECK_LABELS = frozenset({NECK, NECK_L})
EAR_LABELS = frozenset({L_EAR, R_EAR, EAR_R})

#: Things that may occlude the face.  These must stay from the original frame.
OCCLUDER_LABELS = frozenset({EYE_GLASSES, HAIR, HAT, CLOTH})

#: FaceFusion / yakhyo ``bisenet_resnet_34.onnx`` -> CelebAMask-HQ canonical.
#: The model's class order differs (nose=10, mouth=11, ...); remapping it here
#: keeps every downstream mask / occlusion rule on the canonical IDs above.
FACEFUSION_BISENET_LABEL_MAP = (
    0,   # background
    1,   # skin
    6,   # l_brow -> L_BROW
    7,   # r_brow -> R_BROW
    4,   # l_eye -> L_EYE
    5,   # r_eye -> R_EYE
    3,   # eye_g -> EYE_GLASSES
    8,   # l_ear -> L_EAR
    9,   # r_ear -> R_EAR
    15,  # ear_r -> EAR_R
    2,   # nose -> NOSE
    10,  # mouth -> MOUTH
    11,  # u_lip -> U_LIP
    12,  # l_lip -> L_LIP
    16,  # neck -> NECK
    17,  # neck_l -> NECK_L
    18,  # cloth -> CLOTH
    13,  # hair -> HAIR
    14,  # hat -> HAT
)


class FaceParsingError(RuntimeError):
    """Base error for parsing / occlusion compositing."""


class FaceParsingUnavailable(FaceParsingError):
    """Raised when the ONNX parser is requested but cannot be loaded."""


@runtime_checkable
class FaceParser(Protocol):
    """Anything that returns an ``HxW`` integer label map for an RGB image."""

    def parse(self, image_rgb: np.ndarray) -> np.ndarray:  # pragma: no cover
        ...


# --------------------------------------------------------------------------- #
# mask construction
# --------------------------------------------------------------------------- #
def swap_label_set(
    *,
    include_lips: bool = True,
    include_neck: bool = False,
    include_ears: bool = True,
) -> frozenset:
    labels = set(DEFAULT_SWAP_LABELS)
    if include_lips:
        labels.update(LIP_LABELS)
    if include_neck:
        labels.update(NECK_LABELS)
    if not include_ears:
        labels.difference_update(EAR_LABELS)
    return frozenset(labels)


def build_swap_mask(
    labels: np.ndarray,
    *,
    swap_labels: Optional[Iterable[int]] = None,
    include_lips: bool = True,
    include_neck: bool = False,
    include_ears: bool = True,
    protect_mouth: bool = True,
    close: bool = True,
    dilate: float = 0.0,
) -> np.ndarray:
    """Build a ``uint8`` 0/255 mask from a parser label map.

    ``labels`` must have shape ``(H, W)``.  ``dilate`` is a fraction of the
    image's larger side and is disabled by default: growing the mask would
    immediately eat into the glasses / hair it is supposed to protect.

    ``protect_mouth`` removes the inner-mouth class from the active set even if
    ``swap_labels`` contains it.  Teeth and the mouth cavity carry the target's
    expression; swapping them is the main cause of the "wrong teeth" artefact.
    """
    label_map = np.asarray(labels)
    if label_map.ndim != 2:
        raise ValueError(f"expected an HxW label map, got {label_map.shape}")

    active = (
        frozenset(int(v) for v in swap_labels)
        if swap_labels is not None
        else swap_label_set(
            include_lips=include_lips,
            include_neck=include_neck,
            include_ears=include_ears,
        )
    )
    if protect_mouth:
        active = frozenset(active) - INNER_MOUTH_LABELS
    if not active:
        return np.zeros(label_map.shape, dtype=np.uint8)

    mask = np.isin(label_map, np.asarray(sorted(active), dtype=label_map.dtype))
    mask = (mask.astype(np.uint8) * 255)

    if close:
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if dilate > 0:
        radius = max(1, int(round(dilate * max(label_map.shape[:2]))))
        kernel = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
        mask = cv2.dilate(mask, kernel)

    return mask


def protect_occlusions(
    mask: np.ndarray,
    labels: np.ndarray,
    *,
    occluders: Iterable[int] = OCCLUDER_LABELS,
    feather: float = 0.0,
) -> np.ndarray:
    """Remove occluder pixels from an existing face mask.

    Useful when the mask came from landmarks (or another detector) and you only
    want to punch glasses/hair out of it.  With ``feather > 0`` the cut is soft
    (a blurred alpha rather than a hard 0/255 edge).
    """
    mask_arr = np.asarray(mask)
    label_map = np.asarray(labels)
    if mask_arr.shape[:2] != label_map.shape[:2]:
        raise ValueError("mask and label map must have the same size")

    protected = np.isin(
        label_map, np.asarray(sorted(int(v) for v in occluders))
    ).astype(np.uint8) * 255
    if feather > 0:
        radius = max(1, int(round(feather * max(label_map.shape[:2]))))
        protected = cv2.GaussianBlur(
            protected, (0, 0), max(1.0, radius / 2.5)
        )
        alpha = 1.0 - protected.astype(np.float32) / 255.0
        return np.clip(mask_arr.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    out = mask_arr.copy()
    out[protected > 0] = 0
    return out


# --------------------------------------------------------------------------- #
# ONNX parser
# --------------------------------------------------------------------------- #
class OnnxFaceParser:
    """Thin wrapper around a 19-class BiSeNet/face_parser ONNX model.

    The defaults match the widely used ``face_parser.onnx``: RGB input,
    ImageNet mean/std, NCHW float32, 512x512, ``argmax`` label output.
    Every one of those is configurable because parsers in the wild differ.

    ``session`` may be injected (anything with ``run`` / ``get_inputs``), which
    makes the class testable without onnxruntime or a model download.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        *,
        session=None,
        input_size: Optional[Sequence[int]] = None,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
        color_order: str = "rgb",
        num_labels: int = 19,
        label_map: Optional[Sequence[int]] = None,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        if session is None and model_path is None:
            raise ValueError("pass model_path or an already-created session")
        if color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")

        self.model_path = Path(model_path).expanduser() if model_path else None
        self._session = session
        self.input_size = tuple(int(v) for v in input_size) if input_size else None
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        self.color_order = color_order
        self.num_labels = int(num_labels)
        if label_map is not None:
            mapped = np.asarray(label_map, dtype=np.int32).reshape(-1)
            if mapped.size != self.num_labels:
                raise ValueError(
                    f"label_map must have {self.num_labels} entries, got "
                    f"{mapped.size}"
                )
            if mapped.min() < 0:
                raise ValueError("label_map entries must be non-negative")
            self.label_map: Optional[np.ndarray] = mapped
        else:
            self.label_map = None
        self.providers = list(providers) if providers else None

    @property
    def available(self) -> bool:
        return self._session is not None or (
            self.model_path is not None and self.model_path.is_file()
        )

    def _ensure_session(self):
        if self._session is not None:
            return self._session
        if self.model_path is None or not self.model_path.is_file():
            raise FaceParsingUnavailable(
                f"face parser model not found: {self.model_path}"
            )
        try:
            import onnxruntime
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise FaceParsingUnavailable(
                "onnxruntime is required for OnnxFaceParser; install it or pass "
                "pre-computed labels to composite_with_parsing"
            ) from exc

        self._session = onnxruntime.InferenceSession(
            str(self.model_path),
            providers=list(self.providers or default_onnx_providers()),
        )
        return self._session

    def _resolve_input_size(self) -> tuple[int, int]:
        if self.input_size is not None:
            return self.input_size
        session = self._ensure_session()
        try:
            shape = session.get_inputs()[0].shape
        except Exception:  # pragma: no cover - exotic session objects
            return (512, 512)

        height = shape[2] if len(shape) == 4 else None
        width = shape[3] if len(shape) == 4 else None
        if not isinstance(height, (int, np.integer)) or int(height) <= 0:
            height = 512
        if not isinstance(width, (int, np.integer)) or int(width) <= 0:
            width = 512
        return int(height), int(width)

    def _preprocess(self, image_rgb: np.ndarray) -> np.ndarray:
        height, width = self._resolve_input_size()
        image = np.asarray(image_rgb)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB image, got {image.shape}")
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        if self.color_order == "bgr":
            image = image[:, :, ::-1]
        blob = image.astype(np.float32) / 255.0
        blob = (blob - self.mean) / self.std
        blob = np.transpose(blob, (2, 0, 1))[None]
        return np.ascontiguousarray(blob, dtype=np.float32)

    @staticmethod
    def _labels_from_output(output: np.ndarray, num_labels: int) -> np.ndarray:
        logits = np.asarray(output)
        if logits.ndim == 4:
            # Accept NCHW and NHWC, whichever axis looks like the class axis.
            if logits.shape[1] == num_labels or logits.shape[-1] == num_labels:
                logits = logits[0]
            elif logits.shape[1] == 1:
                logits = logits[0, 0]
            else:
                logits = logits[0]

        if logits.ndim == 3:
            if logits.shape[0] == 1 and logits.shape[-1] != 1:
                logits = logits[0]
            elif logits.shape[0] == num_labels and logits.shape[-1] != num_labels:
                logits = np.moveaxis(logits, 0, -1)

        if logits.ndim == 2:
            if logits.dtype == np.bool_:
                return logits.astype(np.uint8)
            return (logits > 0.5).astype(np.uint8)
        if logits.ndim == 3:
            if logits.shape[-1] == 1:
                return (logits[..., 0] > 0.5).astype(np.uint8)
            return np.argmax(logits, axis=-1).astype(np.int32)
        raise ValueError(f"unsupported parser output shape {logits.shape}")

    def parse(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return an ``HxW`` label map in the *original* image resolution."""
        session = self._ensure_session()
        image = np.asarray(image_rgb)
        blob = self._preprocess(image)
        try:
            input_name = session.get_inputs()[0].name
        except Exception:  # pragma: no cover - injected fake sessions
            input_name = "input"
        outputs = session.run(None, {input_name: blob})
        labels = self._labels_from_output(outputs[0], self.num_labels)
        if self.label_map is not None:
            labels = self.label_map[np.asarray(labels, dtype=np.int32)]
        height, width = image.shape[:2]
        if labels.shape != (height, width):
            labels = cv2.resize(
                labels.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
        return labels.astype(np.int32)


# --------------------------------------------------------------------------- #
# compositing
# --------------------------------------------------------------------------- #
@dataclass
class ParsedComposite:
    """Result of occlusion-aware compositing."""

    image: np.ndarray
    mask: np.ndarray
    alpha: np.ndarray
    labels: np.ndarray

    def protected_mask(self, occluders: Iterable[int] = OCCLUDER_LABELS) -> np.ndarray:
        return (
            np.isin(self.labels, np.asarray(sorted(int(v) for v in occluders)))
            .astype(np.uint8)
            * 255
        )


def _as_u8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def composite_with_parsing(
    swapped: np.ndarray,
    original: np.ndarray,
    parser: Optional[FaceParser] = None,
    *,
    labels: Optional[np.ndarray] = None,
    labels_swapped: Optional[np.ndarray] = None,
    parse_swapped: bool = False,
    swap_labels: Optional[Iterable[int]] = None,
    include_lips: bool = True,
    include_neck: bool = False,
    include_ears: bool = True,
    protect_mouth: bool = True,
    feather: float = 0.02,
    color_order: str = "rgb",
) -> ParsedComposite:
    """Keep swapped pixels only where the parser says the face is visible.

    ``original`` must be the target frame *before* the swap.  ``parser`` and
    ``labels`` are alternatives; if both are given, ``labels`` wins.  Everything
    outside the selected labels is copied bit-exactly from ``original``.

    ``parse_swapped=True`` (or an explicit ``labels_swapped``) parses the
    *swapped* frame as well and takes the face region from it.  Parsing only the
    target frame makes every pixel the parser does not call "face" revert to the
    target: when a swapped brow is labelled ``hair`` (or the face has moved a
    few pixels after LivePortrait/SDXL), the target's brow/lip outline is pasted
    back over the swap -- the other half of the "two eyebrows" bug.  Occluders
    (hair, glasses, hats) are still taken from the target labels, so real
    occlusions stay protected.

    ``protect_mouth`` keeps the inner mouth (teeth, tongue, cavity) from the
    target frame while the outer lips still receive swapped pixels.  This is the
    parser-side half of the mouth fix; :func:`scripts.flame_identity.mouth.lock_mouth`
    does the same without a parser using 68 landmarks.
    """
    if color_order not in ("rgb", "bgr"):
        raise ValueError("color_order must be 'rgb' or 'bgr'")

    original_rgb = _as_u8_rgb(original)
    swapped_rgb = _as_u8_rgb(swapped)
    if original_rgb.shape != swapped_rgb.shape:
        raise ValueError(
            f"swapped and original sizes differ: "
            f"{swapped_rgb.shape} vs {original_rgb.shape}"
        )
    if color_order == "bgr":
        original_rgb = original_rgb[:, :, ::-1].copy()
        swapped_rgb = swapped_rgb[:, :, ::-1].copy()

    if labels is None:
        if parser is None and labels_swapped is None:
            raise ValueError("pass parser or a pre-computed labels array")
        if parser is not None:
            labels = parser.parse(original_rgb)
    label_map = np.asarray(labels) if labels is not None else None
    if label_map is not None and label_map.shape != original_rgb.shape[:2]:
        raise ValueError(
            f"label map shape {label_map.shape} does not match image "
            f"{original_rgb.shape[:2]}"
        )

    if labels_swapped is None and parse_swapped and parser is not None:
        labels_swapped = parser.parse(swapped_rgb)
    swapped_labels = (
        np.asarray(labels_swapped) if labels_swapped is not None else None
    )
    if swapped_labels is not None:
        if swapped_labels.shape != swapped_rgb.shape[:2]:
            raise ValueError(
                f"swapped label map shape {swapped_labels.shape} does not match "
                f"image {swapped_rgb.shape[:2]}"
            )
    else:
        swapped_labels = label_map

    if swapped_labels is None:
        raise ValueError("pass parser, labels or labels_swapped")

    mask = build_swap_mask(
        swapped_labels,
        swap_labels=swap_labels,
        include_lips=include_lips,
        include_neck=include_neck,
        include_ears=include_ears,
        protect_mouth=protect_mouth,
    )
    # Occluders must come from the target frame: the swapper paints over glasses
    # and hair, so the swapped frame cannot tell us what was in front.
    if label_map is not None and swapped_labels is not label_map:
        occluders = np.isin(
            label_map, np.asarray(sorted(OCCLUDER_LABELS), dtype=label_map.dtype)
        )
        mask[occluders] = 0

    if protect_mouth:
        inner_mouth = np.isin(
            swapped_labels,
            np.asarray(sorted(INNER_MOUTH_LABELS), dtype=swapped_labels.dtype),
        )
        if label_map is not None:
            inner_mouth = inner_mouth | np.isin(
                label_map,
                np.asarray(sorted(INNER_MOUTH_LABELS), dtype=label_map.dtype),
            )
        mask[inner_mouth] = 0

    alpha = mask.astype(np.float32) / 255.0
    if feather > 0:
        radius = max(1.0, feather * max(original_rgb.shape[:2]))
        alpha = cv2.GaussianBlur(alpha, (0, 0), radius / 2.5)
        alpha[mask == 0] = 0.0
    alpha = np.clip(alpha, 0.0, 1.0)

    alpha_3 = alpha[..., None]
    blended = (
        swapped_rgb.astype(np.float32) * alpha_3
        + original_rgb.astype(np.float32) * (1.0 - alpha_3)
    )
    # np.where keeps protected pixels bit-exact; a plain lerp would leave a
    # sub-1/255 residue even at alpha == 0.
    output = np.where(alpha_3 > 0.0, blended + 0.5, original_rgb.astype(np.float32))
    output = np.clip(output, 0.0, 255.0).astype(np.uint8)

    if color_order == "bgr":
        output = output[:, :, ::-1].copy()

    return ParsedComposite(
        image=output,
        mask=mask,
        alpha=alpha,
        labels=label_map if label_map is not None else swapped_labels,
    )


def composite_swapped_face(*args, **kwargs) -> ParsedComposite:
    """Alias with a name that reads well at call sites."""
    return composite_with_parsing(*args, **kwargs)
