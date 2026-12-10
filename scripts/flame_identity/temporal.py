"""Optical-flow əsaslı cross-frame refiner (tekstura titrəməsinə qarşı).

``TemporalSmoother`` yalnız *koordinat* titrəməsini kəsir.  GFPGAN və ya
diffusion refiner hər kadrda dəri məsamələrini və xırda kölgələri bir az fərqli
çəkdiyi üçün "tekstura qaynaması" (texture flickering) qalır: üz yerində
sabitdir, amma dərisi kadrdan kadra qaynayır.

Bu modul iki yol təklif edir:

1. **Cross-frame flow** -- əvvəlki kadrın swap olunmuş üzünü cari kadra optical
   flow ilə sürüşdürüb yüngül qarışdırır.  Flow *orijinal* kadrlar arasında
   hesablanır, ona görə baş hərəkəti düzgün izləyir::

       refiner = CrossFrameRefiner(weight=0.4)
       stable = refiner(swapped, reference=target_frame, mask_points=points)

2. **Temporal attention window** -- 4-8 kadrı birdən emal edən pipeline üçün
   pəncərə meneceri.  Neyral modelin özü temporal attention verirsə, kadrları
   tək-tək yox, qrupla göndərmək lazımdır::

       stable_frames = temporal_attention_refine(frames, pipe, window=6)

Flow estimator DIS (default), Farneback və ya xarici RAFT callable-ı ola bilər;
heç biri model endirmir və opencv-python kifayətdir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import cv2
import numpy as np

from .harmonize import mask_from_points
from .landmarks import face_span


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


# --------------------------------------------------------------------------- #
# landmark jitter filter (One Euro)
# --------------------------------------------------------------------------- #
class OneEuroFilter:
    """Adaptive low-pass: strong at rest, weak during fast head motion.

    A plain EMA on face landmarks either leaves jitter (short memory) or makes
    the whole swapped face lag behind the head (long memory).  One Euro uses
    the *speed* of the signal: the cutoff rises with it, so a still face is
    heavily smoothed while a moving head passes through almost untouched.
    """

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 8.0,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            raise ValueError("One Euro cutoffs must be positive")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x: Optional[float] = None
        self._dx = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * max(float(cutoff), 1e-6))
        return 1.0 / (1.0 + tau / max(float(dt), 1e-6))

    @staticmethod
    def _lowpass(value: float, alpha: float, previous: float) -> float:
        return alpha * value + (1.0 - alpha) * previous

    def reset(self) -> None:
        self._x = None
        self._dx = 0.0

    def __call__(
        self, value: float, dt: float, *, beta: Optional[float] = None
    ) -> float:
        if self._x is None:
            self._x = float(value)
            self._dx = 0.0
            return self._x
        derivative = (float(value) - self._x) / max(float(dt), 1e-6)
        smoothed_derivative = self._lowpass(
            derivative,
            self._alpha(self.d_cutoff, dt),
            self._dx,
        )
        cutoff = self.min_cutoff + float(
            self.beta if beta is None else beta
        ) * abs(smoothed_derivative)
        self._x = self._lowpass(
            float(value), self._alpha(cutoff, dt), self._x
        )
        self._dx = smoothed_derivative
        return self._x


class _LandmarkState:
    def __init__(self, smoother: "LandmarkSmoother") -> None:
        self.filters = [
            [OneEuroFilter(smoother.min_cutoff, smoother.beta, smoother.d_cutoff)
             for _ in range(2)]
            for _ in range(5)
        ]
        self.last: Optional[np.ndarray] = None

    def reset(self) -> None:
        for row in self.filters:
            for item in row:
                item.reset()
        self.last = None


class LandmarkSmoother:
    """Stabilise the five alignment points of a face across video frames.

    Only the keypoints are filtered.  ``swapper._stabilize_face_landmarks``
    then applies the resulting rigid delta to the 68-point map, so the mouth
    lock and parser masks move with the stabilised pose instead of the raw
    per-frame detection noise.  A large jump resets the state (scene cut,
    person switch) instead of smearing the previous face into the new one.
    """

    def __init__(
        self,
        *,
        fps: float = 30.0,
        min_cutoff: float = 1.5,
        beta: float = 8.0,
        d_cutoff: float = 1.0,
        reset_jump: float = 0.35,
    ) -> None:
        if fps <= 0 or not np.isfinite(fps):
            fps = 30.0
        if reset_jump <= 0:
            raise ValueError("reset_jump must be positive")
        self.fps = float(fps)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset_jump = float(reset_jump)
        self._states: dict[object, _LandmarkState] = {}

    def reset(self, key: object = 0) -> None:
        state = self._states.get(key)
        if state is not None:
            state.reset()

    def smooth(
        self, points: Sequence[Sequence[float]], *, key: object = 0
    ) -> np.ndarray:
        array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if array.shape[0] < 5:
            raise ValueError("landmark smoothing needs five alignment points")
        array = array[:5]
        if not np.all(np.isfinite(array)):
            raise ValueError("landmark smoothing received non-finite points")

        state = self._states.get(key)
        if state is None:
            state = _LandmarkState(self)
            self._states[key] = state

        span = max(face_span(array), 1.0)
        if state.last is not None:
            jump = float(
                np.median(np.linalg.norm(array - state.last, axis=1)) / span
            )
            if jump > self.reset_jump:
                state.reset()
        state.last = array.copy()

        dt = 1.0 / self.fps
        # beta is specified in normalised face units; convert the pixel-speed
        # derivative into those units so the filter is scale-invariant.
        beta = self.beta / span
        output = np.empty_like(array)
        for point in range(5):
            for axis in range(2):
                output[point, axis] = state.filters[point][axis](
                    array[point, axis], dt, beta=beta
                )
        return output


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(_as_u8_rgb(image), cv2.COLOR_RGB2GRAY)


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
        return np.full(shape[:2], 255, dtype=np.uint8)
    return mask_from_points(mask_points, shape, feather=feather)


# --------------------------------------------------------------------------- #
# flow estimation
# --------------------------------------------------------------------------- #
def _dis_flow(prev_gray: np.ndarray, next_gray: np.ndarray, preset: int) -> np.ndarray:
    flow = cv2.DISOpticalFlow_create(preset)
    flow.setUseSpatialPropagation(True)
    flow.setFinestScale(0)
    return flow.calc(prev_gray, next_gray, None)


def _farneback_flow(
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    *,
    levels: int = 3,
    winsize: int = 21,
    iterations: int = 5,
) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        next_gray,
        None,
        0.5,
        int(levels),
        int(winsize),
        int(iterations),
        5,
        1.2,
        0,
    )


def _smooth_flow(flow: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            cv2.medianBlur(flow[:, :, 0].astype(np.float32), 5),
            cv2.medianBlur(flow[:, :, 1].astype(np.float32), 5),
        ],
        axis=-1,
    )


@dataclass
class FlowEstimator:
    """Dense optical flow between two frames (DIS / Farneback / RAFT)."""

    method: str = "dis"
    raft: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None
    dis_preset: int = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    smooth: bool = True
    max_magnitude: Optional[float] = None

    def __post_init__(self) -> None:
        if self.method not in ("dis", "farneback", "raft"):
            raise ValueError("method must be 'dis', 'farneback' or 'raft'")
        if self.method == "raft" and self.raft is None:
            raise ValueError("method='raft' needs a callable raft=...")

    def estimate(self, previous: np.ndarray, current: np.ndarray) -> np.ndarray:
        prev_rgb = _as_u8_rgb(previous)
        curr_rgb = _as_u8_rgb(current)
        if prev_rgb.shape != curr_rgb.shape:
            raise ValueError(
                f"frames differ in size: {prev_rgb.shape} vs {curr_rgb.shape}"
            )

        if self.method == "raft":
            flow = np.asarray(self.raft(prev_rgb, curr_rgb), dtype=np.float32)
            if flow.shape != prev_rgb.shape[:2] + (2,):
                raise ValueError(
                    f"RAFT must return (H, W, 2), got {flow.shape}"
                )
        else:
            prev_gray = np.ascontiguousarray(_gray(prev_rgb))
            curr_gray = np.ascontiguousarray(_gray(curr_rgb))
            if self.method == "dis":
                flow = _dis_flow(prev_gray, curr_gray, self.dis_preset)
            else:
                flow = _farneback_flow(prev_gray, curr_gray)
            flow = np.asarray(flow, dtype=np.float32)

        if self.smooth:
            flow = _smooth_flow(flow)
        if self.max_magnitude is not None:
            magnitude = np.linalg.norm(flow, axis=-1, keepdims=True)
            scale = np.minimum(1.0, self.max_magnitude / np.maximum(magnitude, 1e-6))
            flow = flow * scale
        return np.asarray(flow, dtype=np.float32)


def estimate_flow(
    previous: np.ndarray,
    current: np.ndarray,
    *,
    method: str = "dis",
    raft: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    smooth: bool = True,
    max_magnitude: Optional[float] = None,
) -> np.ndarray:
    """Convenience wrapper around :class:`FlowEstimator`."""
    estimator = FlowEstimator(
        method=method,
        raft=raft,
        smooth=smooth,
        max_magnitude=max_magnitude,
    )
    return estimator.estimate(previous, current)


def warp_with_flow(
    image: np.ndarray,
    flow: np.ndarray,
    *,
    border_mode: int = cv2.BORDER_REPLICATE,
) -> np.ndarray:
    """Resample ``image`` along ``flow`` (forward warp with a backward lookup).

    OpenCV's DIS/Farneback flow is the displacement *from* the previous frame
    *to* the current one: content at ``prev(x)`` lands at ``current(x + flow)``.
    To synthesise the current frame we therefore sample the previous frame at
    ``grid - flow``.  RAFT adapters should return the same convention (negate
    the network output if it uses backward flow).
    """
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"expected HxW or HxWxC image, got {arr.shape}")
    flow = np.asarray(flow, dtype=np.float32)
    if flow.shape != arr.shape[:2] + (2,):
        raise ValueError(
            f"flow must be (H, W, 2) matching the image, got {flow.shape}"
        )

    height, width = arr.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    map_x = grid_x - flow[:, :, 0]
    map_y = grid_y - flow[:, :, 1]
    return cv2.remap(
        arr, map_x, map_y, cv2.INTER_LINEAR, borderMode=border_mode
    )


def temporal_flicker(
    frames: Sequence[np.ndarray],
    *,
    mask: Optional[np.ndarray] = None,
) -> float:
    """Mean absolute frame-to-frame difference inside ``mask``.

    A quick, model-free proxy for texture flickering: lower is more stable.
    """
    if len(frames) < 2:
        return 0.0
    arrays = [np.asarray(frame, dtype=np.float32) for frame in frames]
    if mask is None:
        selection = None
    else:
        region = np.asarray(mask)
        if region.ndim == 2:
            region = region[..., None]
        selection = region > 127
    total = 0.0
    for a, b in zip(arrays, arrays[1:]):
        diff = np.abs(a - b)
        if selection is not None:
            diff = diff[np.broadcast_to(selection, diff.shape)]
        total += float(np.mean(diff)) if diff.size else 0.0
    return total / (len(arrays) - 1)


def blend_warped(
    warped: np.ndarray,
    current: np.ndarray,
    *,
    mask: Optional[np.ndarray] = None,
    weight: float = 0.35,
) -> np.ndarray:
    """Blend a flow-warped previous frame into the current one inside ``mask``."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    current_arr = np.asarray(current)
    warped_arr = np.asarray(warped)
    if current_arr.shape != warped_arr.shape:
        raise ValueError(
            f"warped and current differ in size: {warped_arr.shape} vs {current_arr.shape}"
        )
    if mask is None:
        alpha = np.full(current_arr.shape[:2], weight, dtype=np.float32)
    else:
        region = np.asarray(mask)
        if region.shape[:2] != current_arr.shape[:2]:
            raise ValueError("mask must match the frame size")
        alpha = (region.astype(np.float32) / 255.0) * float(weight)
    if current_arr.ndim == 3:
        alpha = alpha[..., None]

    base = current_arr.astype(np.float32)
    mixed = warped_arr.astype(np.float32) * alpha + base * (1.0 - alpha)
    output = np.where(alpha > 0.0, mixed + 0.5, base)
    return np.clip(output, 0.0, 255.0).astype(np.uint8)


def flow_blend(
    previous: np.ndarray,
    current: np.ndarray,
    *,
    mask: Optional[np.ndarray] = None,
    weight: float = 0.35,
    method: str = "dis",
    raft: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """Estimate ``previous -> current`` flow, warp and blend in one call."""
    flow = estimate_flow(previous, current, method=method, raft=raft)
    warped = warp_with_flow(previous, flow)
    return blend_warped(warped, current, mask=mask, weight=weight)


# --------------------------------------------------------------------------- #
# stateful refiner
# --------------------------------------------------------------------------- #
@dataclass
class CrossFrameRefiner:
    """Keep a swapped face stable across frames with flow-guided blending.

    The refiner stores the previous *original* frame (to estimate head motion)
    and the previous *result* (to carry texture).  On every call it warps the
    previous result along the flow and mixes it into the new result inside the
    face mask.  ``weight=0`` is a no-op, ``1`` freezes the first frame.

    It is deliberately stateful: call :meth:`reset` when the clip or identity
    changes.
    """

    # Flow-guided texture blending does not redefine the face pose, so no
    # landmark refresh is needed after it.
    moves_geometry = False

    weight: float = 0.35
    feather: float = 0.08
    method: str = "dis"
    raft: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None
    max_magnitude: Optional[float] = 12.0
    color_order: str = "rgb"
    _previous_original: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _previous_result: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _estimator: Optional[FlowEstimator] = field(default=None, init=False, repr=False)
    frames_seen: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError("weight must be in [0, 1]")
        if self.color_order not in ("rgb", "bgr"):
            raise ValueError("color_order must be 'rgb' or 'bgr'")
        self._estimator = FlowEstimator(
            method=self.method,
            raft=self.raft,
            max_magnitude=self.max_magnitude,
        )

    def reset(self) -> None:
        self._previous_original = None
        self._previous_result = None
        self.frames_seen = 0

    def __call__(
        self,
        image: np.ndarray,
        *,
        reference: Optional[np.ndarray] = None,
        mask_points: Optional[Sequence[Sequence[float]]] = None,
        mask: Optional[np.ndarray] = None,
        **_: object,
    ) -> np.ndarray:
        current = _as_u8_rgb(image)
        original = _as_u8_rgb(reference) if reference is not None else current.copy()
        if self.color_order == "bgr":
            current = current[:, :, ::-1].copy()
            original = original[:, :, ::-1].copy()
        if original.shape != current.shape:
            raise ValueError(
                f"reference and image differ in size: "
                f"{original.shape} vs {current.shape}"
            )

        region = _face_mask(
            current.shape[:2], mask_points, mask, feather=self.feather
        )
        if self._previous_original is None or self._previous_result is None:
            self._previous_original = original.copy()
            self._previous_result = current.copy()
            self.frames_seen = 1
            return current

        assert self._estimator is not None
        flow = self._estimator.estimate(self._previous_original, original)
        warped = warp_with_flow(self._previous_result, flow)
        output = blend_warped(
            warped, current, mask=region, weight=self.weight
        )

        self._previous_original = original.copy()
        self._previous_result = output.copy()
        self.frames_seen += 1
        if self.color_order == "bgr":
            output = output[:, :, ::-1].copy()
        return output


# --------------------------------------------------------------------------- #
# temporal-attention window
# --------------------------------------------------------------------------- #
@dataclass
class TemporalAttentionWindow:
    """Run a batch-aware (temporal attention) refiner over frame windows.

    ``pipeline`` receives a list of frames and must return the same number of
    frames.  Windows overlap by ``overlap`` frames, but each frame is taken from
    exactly one window, so the output length always matches the input.
    """

    pipeline: Callable[..., Sequence[np.ndarray]]
    window: int = 4
    overlap: int = 0

    def __post_init__(self) -> None:
        if not callable(self.pipeline):
            raise TypeError("TemporalAttentionWindow expects a callable pipeline")
        if self.window < 1:
            raise ValueError("window must be >= 1")
        if not 0 <= self.overlap < self.window:
            raise ValueError("overlap must satisfy 0 <= overlap < window")

    def process(
        self, frames: Sequence[np.ndarray], **kwargs
    ) -> List[np.ndarray]:
        items = list(frames)
        count = len(items)
        if count == 0:
            return []
        if self.window == 1:
            result = self.pipeline(items, **kwargs)
            return _validate_result(result, count)

        step = self.window - self.overlap
        output: List[np.ndarray] = []
        start = 0
        while start < count:
            end = min(start + self.window, count)
            chunk = items[start:end]
            refined = _validate_result(
                self.pipeline(chunk, **kwargs), len(chunk)
            )
            take = len(chunk) if end == count else step
            output.extend(refined[:take])
            if end == count:
                break
            start += step
        # A very short tail can leave fewer frames than requested when the last
        # window was skipped; fill from the last processed value if needed.
        while len(output) < count:
            output.append(output[-1])
        return output[:count]


def _validate_result(
    result: Sequence[np.ndarray], expected: int
) -> List[np.ndarray]:
    items = list(result)
    if len(items) != expected:
        raise ValueError(
            f"temporal pipeline returned {len(items)} frames for {expected} inputs"
        )
    return [np.asarray(item) for item in items]


def temporal_attention_refine(
    frames: Sequence[np.ndarray],
    pipeline: Callable[..., Sequence[np.ndarray]],
    *,
    window: int = 4,
    overlap: int = 0,
    **kwargs,
) -> List[np.ndarray]:
    """Apply a batch/temporal-attention refiner to a clip in windows."""
    return TemporalAttentionWindow(
        pipeline=pipeline, window=window, overlap=overlap
    ).process(frames, **kwargs)
