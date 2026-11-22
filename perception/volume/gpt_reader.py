"""Read an original cylinder photograph with an already-authorized Responses client."""

import base64
import json
from typing import TYPE_CHECKING

from .result import Reading

if TYPE_CHECKING:
    from openai import OpenAI


_PROMPT = """Read the liquid volume from this photograph of a 50 mL graduated cylinder.
The first graduation is 5 mL, each division is 1 mL, and the numbered marks
are 10, 20, 30, 40 and 50 mL. Read the lowest point of the concave meniscus
against the graduations. Interpolate between marks if visible.
Use status "ok" with a numeric volume_ml for a reading from 5 to 50 mL inclusive.
Use "below_range" or "above_range" only if the visible liquid surface is clearly
below the first graduation or above the last graduation, respectively.
If the surface, scale, or their alignment cannot be read, use "unreadable".
Do not treat the base of the cylinder as a zero mark or guess a value for an
empty-looking cylinder. For every status other than "ok", set volume_ml to null."""

_FORMAT = {
    "type": "json_schema",
    "name": "cylinder_reading",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["ok", "below_range", "above_range", "unreadable"]},
            "volume_ml": {"type": ["number", "null"]},
        },
        "required": ["status", "volume_ml"],
        "additionalProperties": False,
    },
}


def _image_url(photo: bytes) -> str:
    if photo.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif photo.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif photo.startswith(b"RIFF") and photo[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise ValueError("The GPT reader accepts JPEG, PNG, or WebP photo bytes.")
    # Base64 is transport encoding. It preserves the original framing and pixels.
    return f"data:{mime};base64," + base64.b64encode(photo).decode("ascii")


def _parse_reading(content: str) -> Reading:
    try:
        result = json.loads(content)
    except (TypeError, ValueError):
        result = None
    if isinstance(result, dict) and result.keys() == {"status", "volume_ml"}:
        status, volume = result["status"], result["volume_ml"]
        if status == "ok" and type(volume) in (int, float) and 5 <= volume <= 50:
            return Reading("gpt", "ok", float(volume))
        if status in ("below_range", "above_range", "unreadable") and volume is None:
            return Reading("gpt", status)
    return Reading("gpt", "api_error", reason="invalid_response")


def _api_failure(code: str | None = None, status: int | None = None) -> Reading:
    # Error messages and response bodies may include request details. Return only
    # short, locally defined reasons that are safe to persist in evaluation tables.
    if code in ("subscription_sharing_usage_limit_exceeded", "insufficient_quota"):
        reason = "quota_exceeded"
    elif code == "subscription_sharing_usage_unavailable":
        reason = "usage_unavailable"
    elif code in ("timeout", "request_timeout") or status in (408, 504):
        reason = "timeout"
    elif code in ("rate_limit_exceeded", "rate_limit_error") or status == 429:
        reason = "rate_limited"
    elif status in (401, 403):
        reason = "access_denied"
    else:
        reason = "request_failed"
    return Reading("gpt", "api_error", reason=reason)


def read_gpt(photo: bytes, client: "OpenAI") -> Reading:
    """Send a single unchanged photograph. The caller owns the client's credentials."""
    content = [
        {"type": "input_text", "text": _PROMPT},
        {"type": "input_image", "image_url": _image_url(photo)},
    ]
    fragments = []
    try:
        with client.responses.create(
            model="gpt-6.2-sol",
            input=[{"role": "user", "content": content}],
            text={"format": _FORMAT},
            store=False,
            stream=True,
        ) as stream:
            for event in stream:
                if event.type == "response.output_text.delta":
                    fragments.append(event.delta)
                elif event.type == "response.completed":
                    final_text = getattr(getattr(event, "response", None), "output_text", None)
                    return _parse_reading(final_text or "".join(fragments))
                elif event.type == "response.failed":
                    return _api_failure(getattr(event.response.error, "code", None))
                elif event.type == "error":
                    return _api_failure(getattr(event, "code", None))
                elif event.type == "response.incomplete":
                    return Reading("gpt", "api_error", reason="incomplete_response")
    except TimeoutError:
        return Reading("gpt", "api_error", reason="timeout")
    except ConnectionError:
        return Reading("gpt", "api_error", reason="connection_error")
    except Exception as error:
        # Import only for SDK/transport exceptions. An injected offline client
        # can exercise the complete request and response path without an SDK.
        import httpx
        import openai

        if isinstance(error, (openai.APITimeoutError, httpx.TimeoutException)):
            return Reading("gpt", "api_error", reason="timeout")
        if isinstance(error, (openai.APIConnectionError, httpx.TransportError)):
            return Reading("gpt", "api_error", reason="connection_error")
        if isinstance(error, openai.APIError):
            return _api_failure(error.code, getattr(error, "status_code", None))
        raise
    # A limit or transport failure may follow a seemingly complete JSON delta.
    return Reading("gpt", "api_error", reason="interrupted_stream")
