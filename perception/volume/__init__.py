"""Single-frame readings from a 5–50 mL graduated cylinder."""

from __future__ import annotations

from pathlib import Path

from .result import Reading

METHODS = ("cv", "gpt", "api")
__all__ = ["METHODS", "Reading", "read_volume"]


def read_volume(
    photo: bytes | str | Path,
    method: str = "cv",
    *,
    client=None,
    debug_image: str | Path | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> Reading:
    """Read an encoded still image using cv, gpt, or api."""
    if method not in METHODS:
        raise ValueError(f"Unknown reading method: {method!r}")
    if method in ("gpt", "api") and debug_image is not None:
        raise ValueError("Debug overlays are available for cv readings.")
    data = photo if isinstance(photo, bytes) else Path(photo).read_bytes()
    if method == "gpt":
        if client is None:
            raise ValueError("Pass an authorized Responses client for GPT readings.")
        from .gpt_reader import read_gpt

        return read_gpt(data, client)
    if method == "api":
        from .api_reader import create_api_client, read_api

        resolved_client = client if client is not None else create_api_client(base_url=base_url)
        return read_api(data, resolved_client, model=model)

    import cv2
    from .cv_reader import draw_debug as draw_cv_debug
    from .cv_reader import read_cv
    from .image_input import decode_photo

    frame = decode_photo(data)
    if frame is None:
        return Reading(method, "unreadable", reason="invalid_image")
    result, diagnostics = read_cv(frame)
    if debug_image is not None:
        if not isinstance(photo, bytes) and Path(photo).resolve() == Path(debug_image).resolve():
            raise ValueError("Choose a debug output different from the source image.")
        if not cv2.imwrite(str(debug_image), draw_cv_debug(frame, result, diagnostics)):
            raise OSError(f"Could not save debug overlay to {debug_image}")
    return result
