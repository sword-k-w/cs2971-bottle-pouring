"""Read an original cylinder photograph via an OpenAI-compatible Chat Completions API."""

from __future__ import annotations

import base64
import json
import math
import os
import re
from typing import TYPE_CHECKING

from .gpt_reader import _PROMPT as _BASE_PROMPT
from .image_input import convert_heic_for_upload
from .result import Reading

if TYPE_CHECKING:
    from openai import OpenAI


# Shell environment variable that provides the API key.
API_KEY_ENV = "VOLUME_API_KEY"
# Optional environment variable overrides for base URL and model ID.
API_BASE_URL_ENV = "VOLUME_API_BASE_URL"
API_MODEL_ENV = "VOLUME_API_MODEL"

# Fill these in during testing, or override via env vars / CLI flags (--base-url, --model).
API_BASE_URL = ""
API_MODEL = ""
API_REASONING_EFFORT = "medium"
API_TIMEOUT = 60.0

_PROMPT = (
    _BASE_PROMPT
    + '\nReturn ONLY a JSON object with keys "status" and "volume_ml", with no extra text or markdown '
    '(for example, {"status": "ok", "volume_ml": 23.5} or {"status": "unreadable", "volume_ml": null}).'
)


def resolve_api_config(base_url: str | None = None, model: str | None = None) -> tuple[str, str]:
    """Resolve base URL and model ID from explicit args, env vars, or module constants."""
    resolved_url = (base_url if base_url is not None else os.environ.get(API_BASE_URL_ENV, "") or API_BASE_URL).strip()
    resolved_model = (model if model is not None else os.environ.get(API_MODEL_ENV, "") or API_MODEL).strip()
    if not resolved_url:
        raise ValueError(
            "API base URL is empty. Set API_BASE_URL in perception/volume/api_reader.py, "
            f"export {API_BASE_URL_ENV}, or pass --base-url."
        )
    if not resolved_model:
        raise ValueError(
            "Model ID is empty. Set API_MODEL in perception/volume/api_reader.py, "
            f"export {API_MODEL_ENV}, or pass --model."
        )
    return resolved_url, resolved_model


def create_api_client(
    base_url: str | None = None,
    *,
    api_key: str | None = None,
    api_key_env: str = API_KEY_ENV,
    timeout: float = API_TIMEOUT,
) -> "OpenAI":
    """Create an OpenAI-compatible client using an API key from a shell environment variable."""
    from openai import OpenAI

    key = (api_key if api_key is not None else os.environ.get(api_key_env, "")).strip()
    if not key:
        raise ValueError(f"API key is missing. Set the {api_key_env} environment variable.")
    resolved_url = (base_url if base_url is not None else os.environ.get(API_BASE_URL_ENV, "") or API_BASE_URL).strip()
    if not resolved_url:
        raise ValueError(
            "API base URL is empty. Set API_BASE_URL in perception/volume/api_reader.py, "
            f"export {API_BASE_URL_ENV}, or pass --base-url."
        )
    return OpenAI(api_key=key, base_url=resolved_url, timeout=timeout, max_retries=0)


def _image_url(photo: bytes) -> str:
    photo = convert_heic_for_upload(photo)
    if photo.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif photo.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif photo.startswith(b"RIFF") and photo[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise ValueError("The API reader accepts JPEG, PNG, WebP, or HEIC photo bytes.")
    return f"data:{mime};base64," + base64.b64encode(photo).decode("ascii")


def _extract_json_object(content: str) -> dict | None:
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        return parsed

    decoder = json.JSONDecoder()
    candidates = []
    pos = 0
    while True:
        start = cleaned.find("{", pos)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(cleaned, start)
        except ValueError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            candidates.append(obj)
        pos = end
    for obj in reversed(candidates):
        if obj.keys() == {"status", "volume_ml"}:
            return obj
    return candidates[-1] if candidates else None


def _parse_reading(content: str) -> Reading:
    result = _extract_json_object(content)
    if isinstance(result, dict) and result.keys() == {"status", "volume_ml"}:
        status, volume = result["status"], result["volume_ml"]
        if status == "ok" and type(volume) in (int, float) and math.isfinite(volume) and 5 <= volume <= 50:
            return Reading("api", "ok", float(volume))
        if status in ("below_range", "above_range", "unreadable") and volume is None:
            return Reading("api", status)
    return Reading("api", "api_error", reason="invalid_response")


def _api_failure(code: str | None = None, status: int | None = None) -> Reading:
    if code in ("insufficient_quota", "quota_exceeded"):
        reason = "quota_exceeded"
    elif code in ("timeout", "request_timeout") or status in (408, 504):
        reason = "timeout"
    elif code in ("rate_limit_exceeded", "rate_limit_error") or status == 429:
        reason = "rate_limited"
    elif status in (401, 403):
        reason = "access_denied"
    else:
        reason = "request_failed"
    return Reading("api", "api_error", reason=reason)


def read_api(photo: bytes, client: "OpenAI", model: str | None = None) -> Reading:
    """Send one photograph in OpenAI Chat Completions format without changing its framing."""
    resolved_model = (model if model is not None else os.environ.get(API_MODEL_ENV, "") or API_MODEL).strip()
    if not resolved_model:
        raise ValueError(
            "Model ID is empty. Set API_MODEL in perception/volume/api_reader.py, "
            f"export {API_MODEL_ENV}, or pass --model."
        )
    content = [
        {"type": "text", "text": _PROMPT},
        {"type": "image_url", "image_url": {"url": _image_url(photo)}},
    ]
    request_kwargs = {
        "model": resolved_model,
        "messages": [{"role": "user", "content": content}],
        "stream": False,
    }
    if API_REASONING_EFFORT:
        request_kwargs["reasoning_effort"] = API_REASONING_EFFORT
    try:
        response = client.chat.completions.create(**request_kwargs)
    except TimeoutError:
        return Reading("api", "api_error", reason="timeout")
    except ConnectionError:
        return Reading("api", "api_error", reason="connection_error")
    except Exception as error:
        try:
            import httpx
            import openai
        except ImportError:
            raise error

        if isinstance(error, (openai.APITimeoutError, httpx.TimeoutException)):
            return Reading("api", "api_error", reason="timeout")
        if isinstance(error, (openai.APIConnectionError, httpx.TransportError)):
            return Reading("api", "api_error", reason="connection_error")
        if isinstance(error, openai.APIError):
            return _api_failure(getattr(error, "code", None), getattr(error, "status_code", None))
        raise

    choices = getattr(response, "choices", None)
    if not choices:
        return Reading("api", "api_error", reason="invalid_response")
    message = getattr(choices[0], "message", None)
    text = getattr(message, "content", None)
    if isinstance(text, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
            for part in text
        )
    if not isinstance(text, str):
        return Reading("api", "api_error", reason="invalid_response")
    return _parse_reading(text)
