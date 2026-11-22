"""Single-frame readings from a 5–50 mL graduated cylinder."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .result import Reading

if TYPE_CHECKING:
    from .calibration import Calibration

METHODS = ("fixed", "template", "gpt")
__all__ = ["Reading", "read_volume"]


def read_volume(
    photo: bytes | str | Path,
    method: str,
    *,
    calibration: Calibration | str | Path | None = None,
    client=None,
    debug_image: str | Path | None = None,
) -> Reading:
    """Read an encoded still image. A loaded calibration can be reused across calls."""
    if method not in METHODS:
        raise ValueError(f"Unknown reading method: {method!r}")
    if method == "gpt" and debug_image is not None:
        raise ValueError("Debug overlays are available for fixed and template readings.")
    data = photo if isinstance(photo, bytes) else Path(photo).read_bytes()
    if method == "gpt":
        if client is None:
            raise ValueError("Pass an authorized Responses client for GPT readings.")
        from .gpt_reader import read_gpt

        return read_gpt(data, client)

    import cv2
    import numpy as np
    from .calibration import IMAGE_FLAGS, load_calibration
    from .local_readers import draw_debug, read_local

    if calibration is None:
        raise ValueError("A calibration is required for a local reading.")
    if isinstance(calibration, (str, Path)):
        calibration = load_calibration(calibration)
    # Decode exactly the same pixel grid as the calibration tool.
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), IMAGE_FLAGS) if data else None
    if frame is None:
        return Reading(method, "unreadable", reason="invalid_image")
    result, diagnostics = read_local(frame, method, calibration)
    if debug_image is not None:
        if not isinstance(photo, bytes) and Path(photo).resolve() == Path(debug_image).resolve():
            raise ValueError("Choose a debug output different from the source image.")
        if not cv2.imwrite(str(debug_image), draw_debug(frame, result, diagnostics)):
            raise OSError(f"Could not save debug overlay to {debug_image}")
    return result
