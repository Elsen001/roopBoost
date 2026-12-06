"""Optional NSFW gate used by the swap pipeline.

``ifnude`` is an old, heavyweight dependency: it downloads its own model on
first use and fails to import on several Python/platform combinations.  It is
therefore treated as *optional* here.  When it is missing, or when the check
itself raises, the swap continues instead of dying with
``ModuleNotFoundError: No module named 'ifnude'`` -- which is what happened
before on any fresh install (Hugging Face Space, plain ``pip install``, ...).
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


def convert_to_sd(img):
    """Return ``[is_flagged, output_file]`` (the shape ``swapper`` expects)."""
    return [is_nsfw(img), tempfile.NamedTemporaryFile(delete=False, suffix=".png")]
