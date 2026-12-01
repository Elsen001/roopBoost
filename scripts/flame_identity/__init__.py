"""3D-aware identity retargeting prototype (FLAME / 3DMM -> 68 landmarks).

Public surface::

    from scripts.flame_identity import (
        FaceShape, MODES, identity_distance,
        plan_retarget, retarget_landmarks,
        ThinPlateSpline, warp_image,
        FlameModel, FlameFit, shape_from_flame,
        retarget_identity_geometry,
    )

Nothing in this package replaces inswapper's texture transfer.  It supplies the
geometry step in front of it: the target face is deformed so its bone-structure
ratios (jaw width, cheek width, face length, chin) approach the source identity
before any pixels are swapped.
"""

from __future__ import annotations

from .extractors import (
    ArrayProvider,
    CallableProvider,
    InsightFaceProvider,
    JsonProvider,
    LandmarkProvider,
    get_provider,
)
from .flame import (
    FlameFit,
    FlameModel,
    find_flame_model,
    load_flame_identity,
    shape_from_flame,
)
from .harmonize import (
    CallableRefiner,
    ColorHarmonizer,
    Refiner,
    harmonize_colors,
    mask_from_points,
)
from .landmarks import (
    TEMPLATE_68,
    face_span,
    measure_modes,
    normalize_landmarks,
    shape_from_points,
    validate_landmarks,
)
from .pipeline import (
    RetargetResult,
    detect_landmarks,
    extract_source_shape,
    retarget_identity_geometry,
    to_rgb_array,
)
from .retarget import (
    RetargetPlan,
    TemporalSmoother,
    plan_retarget,
    retarget_landmarks,
    smooth_plans,
)
from .tps import ThinPlateSpline, boundary_anchors, warp_image, warp_points
from .types import (
    MODE_WEIGHTS,
    MODES,
    FaceShape,
    FlameIdentityError,
    LandmarksUnavailable,
    ModelNotFound,
    RetargetReport,
    identity_distance,
)

__all__ = [
    "MODES",
    "MODE_WEIGHTS",
    "TEMPLATE_68",
    "ArrayProvider",
    "CallableProvider",
    "CallableRefiner",
    "ColorHarmonizer",
    "FaceShape",
    "FlameFit",
    "FlameIdentityError",
    "FlameModel",
    "InsightFaceProvider",
    "JsonProvider",
    "LandmarkProvider",
    "LandmarksUnavailable",
    "ModelNotFound",
    "Refiner",
    "RetargetPlan",
    "RetargetReport",
    "RetargetResult",
    "TemporalSmoother",
    "ThinPlateSpline",
    "boundary_anchors",
    "detect_landmarks",
    "extract_source_shape",
    "face_span",
    "find_flame_model",
    "get_provider",
    "harmonize_colors",
    "identity_distance",
    "load_flame_identity",
    "mask_from_points",
    "measure_modes",
    "normalize_landmarks",
    "plan_retarget",
    "retarget_identity_geometry",
    "retarget_landmarks",
    "shape_from_flame",
    "shape_from_points",
    "smooth_plans",
    "to_rgb_array",
    "validate_landmarks",
    "warp_image",
    "warp_points",
]
