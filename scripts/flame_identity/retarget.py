"""Identity retargeting: turn a shape difference into landmark displacement.

The solve is small and closed-form.  In the canonical frame we have a measured
mode vector ``m`` for the target face and a desired vector ``m*`` taken from the
source identity.  With the numerical Jacobian ``J = dm/dp`` (10 x 136), the
minimum-norm landmark displacement that realises the change is

    dp = J^T (J J^T + lambda I)^-1 (m* - m)

``lambda`` keeps the step bounded where a mode is insensitive to landmark
motion, and a per-point clamp prevents anatomically impossible jumps.  Measuring
*relative* change (``(m* - m) / m``) makes a 5% jaw-width difference cost the
same on a 100 px and a 1000 px face.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Sequence, Tuple

import numpy as np

from .landmarks import (
    apply_similarity,
    denormalize_landmarks,
    face_span,
    measure_modes,
    mode_jacobian,
    normalize_landmarks,
    shape_from_points,
    similarity_fit,
    validate_landmarks,
)
from .types import MODES, FaceShape, RetargetReport, identity_distance


@dataclass
class RetargetPlan:
    """Landmark correspondence plus the report describing it."""

    landmarks: np.ndarray          # original target landmarks, (68, 2)
    retargeted: np.ndarray         # displaced landmarks, (68, 2)
    report: RetargetReport

    @property
    def displacement(self) -> np.ndarray:
        return self.retargeted - self.landmarks

    @property
    def is_identity(self) -> bool:
        return bool(np.allclose(self.landmarks, self.retargeted, atol=1e-9))


def _similarity_basis(points: np.ndarray) -> np.ndarray:
    """Orthonormal-ish basis of the similarity tangent space, interleaved.

    The shape descriptor is invariant to translation, in-plane rotation and
    uniform scale, so those directions are *null space* for the solver: it can
    shrink or shift the whole face for free.  That is visually wrong (the face
    would change size without any identity change), so every step is projected
    off this subspace.
    """
    x, y = points[:, 0], points[:, 1]
    ones, zeros = np.ones_like(x), np.zeros_like(x)
    columns = [
        np.stack([ones, zeros], axis=1),   # translation x
        np.stack([zeros, ones], axis=1),   # translation y
        np.stack([-y, x], axis=1),         # rotation
        np.stack([x, y], axis=1),          # uniform scale
    ]
    return np.stack([c.reshape(-1) for c in columns], axis=1)  # (2N, 4)


def _remove_similarity(points: np.ndarray, displacement: np.ndarray) -> np.ndarray:
    """Subtract the similarity component from a ``(68, 2)`` displacement."""
    basis = _similarity_basis(points)
    flat = displacement.reshape(-1)
    coeffs, *_ = np.linalg.lstsq(basis, flat, rcond=None)
    return (flat - basis @ coeffs).reshape(-1, 2)


def _clamp_total(
    canon: np.ndarray, work: np.ndarray, max_displacement: float
) -> np.ndarray:
    total = work - canon
    norms = np.linalg.norm(total, axis=1)
    too_far = norms > max_displacement
    if np.any(too_far):
        work = work.copy()
        work[too_far] = canon[too_far] + total[too_far] * (
            max_displacement / norms[too_far]
        )[:, None]
    return work


def plan_retarget(
    target_landmarks: Sequence[Sequence[float]],
    source_shape: FaceShape,
    *,
    strength: float = 0.6,
    modes: Sequence[str] = MODES,
    max_rel_change: float = 0.35,
    max_displacement: float = 0.15,
    regularization: float = 1e-2,
    iterations: int = 3,
) -> RetargetPlan:
    """Compute displaced target landmarks so its shape moves toward ``source_shape``.

    Parameters
    ----------
    target_landmarks:
        68 iBUG points of the face that will be modified.
    source_shape:
        Identity to move toward (``0.0`` = no change, ``1.0`` = full match).
    max_rel_change:
        Safety cap on how far a single ratio may be pushed, e.g. ``0.35`` means
        at most +-35 %.  Prevents a bad detection from producing a caricature.
    max_displacement:
        Per-landmark cap in canonical units (1.0 ~ inter-ocular distance).
    iterations:
        Gauss-Newton refinements.  Ratios are non-linear in the landmarks (a
        wider jaw also changes the face height used as denominator), so a single
        linear step overshoots by up to ~5 %; three iterations converge.
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    points = validate_landmarks(target_landmarks)
    selected = tuple(modes)
    unknown = [m for m in selected if m not in MODES]
    if unknown:
        raise ValueError(f"unknown shape modes: {unknown}")

    canon, transform = normalize_landmarks(points)
    measured = measure_modes(canon)
    idx = np.array([MODES.index(m) for m in selected])
    desired = np.asarray([source_shape[m] for m in selected], dtype=np.float64)

    # Interpolate in *mode* space so strength == 0 is a bit-exact no-op.
    start = measured[idx]
    goal = start + strength * (desired - start)

    work = canon.copy()
    for _ in range(iterations):
        current = measure_modes(work)[idx]
        relative = (goal - current) / np.maximum(np.abs(current), 1e-6)
        relative = np.clip(relative, -max_rel_change, max_rel_change)
        delta = relative * current
        if float(np.max(np.abs(delta))) < 1e-9:
            break

        jac = mode_jacobian(work)[idx]  # (k, 136)
        gram = jac @ jac.T
        lam = regularization * max(float(np.trace(gram)) / max(len(selected), 1), 1e-6)
        step = jac.T @ np.linalg.solve(gram + lam * np.eye(len(selected)), delta)
        step = _remove_similarity(work, step.reshape(-1, 2))
        work = _clamp_total(canon, work + step, max_displacement)

    displacement = work - canon
    norms = np.linalg.norm(displacement, axis=1)
    moved = denormalize_landmarks(work, transform)

    retargeted_shape = FaceShape(tuple(measure_modes(moved).tolist()))
    report = RetargetReport(
        source=source_shape,
        target=FaceShape(tuple(measured.tolist())),
        retargeted=retargeted_shape,
        distance_before=identity_distance(source_shape, FaceShape(tuple(measured.tolist()))),
        distance_after=identity_distance(source_shape, retargeted_shape),
        strength=float(strength),
        modes=selected,
        mean_displacement_px=float(np.mean(norms) * face_span(points)),
        max_displacement_px=float(np.max(norms) * face_span(points)),
    )
    return RetargetPlan(landmarks=points, retargeted=moved, report=report)


def plan_retarget_to_landmarks(
    target_landmarks: Sequence[Sequence[float]],
    source_landmarks: Sequence[Sequence[float]],
    *,
    strength: float = 0.6,
    max_displacement: float = 0.15,
    remove_similarity: bool = True,
) -> RetargetPlan:
    """Warp ``target_landmarks`` toward a full source landmark set.

    ``plan_retarget`` moves only ten scale-free *ratios*.  A FLAME / 3DMM or a
    second photo provides the complete 68-point shape, so this variant aligns
    the source landmarks to the target (similarity transform) and applies the
    residual displacement.  The similarity component is removed by default --
    otherwise the face would also grow / rotate / translate "for free".
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if max_displacement <= 0:
        raise ValueError("max_displacement must be positive")

    target = validate_landmarks(target_landmarks)
    source = validate_landmarks(source_landmarks)

    scale, rot, translation = similarity_fit(source, target)
    aligned_source = apply_similarity(source, scale, rot, translation)
    displacement = (aligned_source - target) * float(strength)
    if remove_similarity:
        displacement = _remove_similarity(target, displacement)

    moved = target + displacement
    moved = _clamp_total(
        target, moved, float(max_displacement) * face_span(target)
    )

    source_shape = shape_from_points(aligned_source)
    target_shape = shape_from_points(target)
    retargeted_shape = shape_from_points(moved)
    norms = np.linalg.norm(moved - target, axis=1)
    report = RetargetReport(
        source=source_shape,
        target=target_shape,
        retargeted=retargeted_shape,
        distance_before=identity_distance(source_shape, target_shape),
        distance_after=identity_distance(source_shape, retargeted_shape),
        strength=float(strength),
        modes=MODES,
        mean_displacement_px=float(np.mean(norms)),
        max_displacement_px=float(np.max(norms)),
        notes="full-landmark (FLAME / second photo) retargeting",
    )
    return RetargetPlan(landmarks=target, retargeted=moved, report=report)


def retarget_landmarks(
    target_landmarks: Sequence[Sequence[float]],
    source_shape: FaceShape,
    **kwargs,
) -> Tuple[np.ndarray, RetargetReport]:
    """Convenience wrapper returning ``(retargeted_landmarks, report)``."""
    plan = plan_retarget(target_landmarks, source_shape, **kwargs)
    return plan.retargeted, plan.report


def blend_plans(
    base: RetargetPlan, extra: RetargetPlan, weight: float
) -> RetargetPlan:
    """Lerp two plans on the same face (useful for multi-frame smoothing)."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    points = base.landmarks + weight * (extra.landmarks - base.landmarks)
    moved = base.retargeted + weight * (extra.retargeted - base.retargeted)
    return _with_displacement(base, moved, landmarks=points)


def _with_displacement(
    plan: RetargetPlan,
    moved: np.ndarray,
    landmarks: Optional[np.ndarray] = None,
) -> RetargetPlan:
    """Return a copy of ``plan`` whose retargeted points are ``moved``.

    A fresh report is created instead of mutating ``plan.report``: smoothed plans
    must not overwrite the reports of the frames they were built from.
    """
    points = plan.landmarks if landmarks is None else np.asarray(landmarks)
    span = face_span(points)
    norms = np.linalg.norm(np.asarray(moved) - points, axis=1)
    shape = FaceShape(tuple(measure_modes(moved).tolist()))
    report = replace(
        plan.report,
        retargeted=shape,
        distance_after=identity_distance(plan.report.source, shape),
        mean_displacement_px=float(np.mean(norms) * span),
        max_displacement_px=float(np.max(norms) * span),
    )
    return RetargetPlan(landmarks=points, retargeted=np.asarray(moved), report=report)


@dataclass
class TemporalSmoother:
    """Frame-to-frame stabiliser for the *displacement field*.

    Smoothing absolute coordinates is wrong for video: when the head moves, the
    warp lags one or two frames behind and the whole face visibly "swims".  The
    displacement ``retargeted - landmarks`` is what must be stable -- it encodes
    the identity change, not the camera motion -- so only that field is filtered.
    Head motion then passes through untouched.

    Parameters
    ----------
    alpha:
        Memory of the exponential moving average.  ``0.7`` keeps ~3 frames,
        ``0.9`` ~10 frames.  ``1.0`` freezes the first displacement.
    velocity:
        Optional lead term in ``0..1``.  Part of the last change is extrapolated
        before mixing, which removes the lag of a plain EMA on fast motion.
        ``0`` disables it (no overshoot).
    max_step:
        Hard cap on how much the displacement may change in one frame, in
        canonical units (``1.0`` ~ inter-ocular distance).  Protects against a
        single bad detection whipping the face sideways.  ``None`` disables.
    """

    alpha: float = 0.7
    velocity: float = 0.0
    max_step: Optional[float] = 0.05
    _state: Optional[np.ndarray] = field(default=None, repr=False, init=False)
    _previous: Optional[np.ndarray] = field(default=None, repr=False, init=False)

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 <= self.velocity <= 1.0:
            raise ValueError("velocity must be in [0, 1]")
        if self.max_step is not None and self.max_step <= 0:
            raise ValueError("max_step must be positive or None")

    def reset(self) -> None:
        """Forget the history (e.g. when the clip or the source identity changes)."""
        self._state = None
        self._previous = None

    def smooth(self, plan: RetargetPlan) -> RetargetPlan:
        """Return a stabilised copy of ``plan``; keeps internal state per call."""
        measured = np.asarray(plan.retargeted, dtype=np.float64) - np.asarray(
            plan.landmarks, dtype=np.float64
        )
        if self._state is None or self._state.shape != measured.shape:
            self._state = measured.copy()
            self._previous = measured.copy()
            return plan

        predicted = self._state + self.velocity * (self._state - self._previous)
        state = self.alpha * predicted + (1.0 - self.alpha) * measured

        if self.max_step is not None:
            step = state - self._state
            lengths = np.linalg.norm(step, axis=1)
            too_far = lengths > self.max_step
            if np.any(too_far):
                state = state.copy()
                state[too_far] = self._state[too_far] + step[too_far] * (
                    self.max_step / lengths[too_far]
                )[:, None]

        self._previous = self._state
        self._state = state
        return _with_displacement(plan, plan.landmarks + state)


def smooth_plans(
    plans: Sequence[RetargetPlan],
    alpha: float = 0.7,
    *,
    velocity: float = 0.0,
    max_step: Optional[float] = 0.05,
) -> list:
    """Exponential moving average over consecutive frames of a clip.

    Landmark wobble between frames is the main source of the "crawling" look in
    geometry-driven swaps; ``alpha = 0.7`` keeps ~3 frames of memory.  Only the
    displacement is filtered, so head motion is not delayed (see
    :class:`TemporalSmoother`).
    """
    smoother = TemporalSmoother(alpha=alpha, velocity=velocity, max_step=max_step)
    return [smoother.smooth(plan) for plan in plans]
