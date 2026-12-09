"""Optional NSFW gate used by the swap pipeline.

``ifnude`` is an old, heavyweight dependency: it downloads its own model on
first use and fails to import on several Python/platform combinations.  It is
therefore treated as *optional* here.  When it is missing, or when the check
itself raises, the swap continues instead of dying with
``ModuleNotFoundError: No module named 'ifnude'`` -- which is what happened
before on any fresh install (Hugging Face Space, plain ``pip install``, ...).

The gate itself is **opt-in**: ``convert_to_sd(img)`` no longer runs the
detector unless the caller asks for it (``check_nsfw=True``).  The WebUI used
to block every explicit target image with no way to turn the check off, so the
UI now exposes a checkbox and passes its value down.
"""

import logging
import tempfile

logger = logging.getLogger("roop")

NSFW_THRESHOLD = 0.7


def is_nsfw(img) -> bool:
    """Return ``True`` only when a confidently explicit image was detected."""
    try:
        from ifnude import detect
    except Exception as exc:  # ImportError, broken wheel, missing model, ...
        logger.warning("ifnude is unavailable (%s); skipping the NSFW check", exc)
        return False

    try:
        return any(chunk["score"] > NSFW_THRESHOLD for chunk in detect(img))
    except Exception as exc:  # detector crashed on this image
        logger.warning("NSFW check failed (%s); continuing", exc)
        return False


def convert_to_sd(img, check_nsfw: bool = False):
    """Return ``[is_flagged, output_file]`` (the shape ``swapper`` expects).

    ``check_nsfw`` defaults to ``False``: the detector is only run when the
    caller explicitly asks for it, so the pipeline never blocks a frame by
    itself.  Pass ``True`` to keep the old "flag explicit images" behaviour.
    """
    flagged = is_nsfw(img) if check_nsfw else False
    return [flagged, tempfile.NamedTemporaryFile(delete=False, suffix=".png")]
