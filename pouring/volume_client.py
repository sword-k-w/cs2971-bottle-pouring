"""HTTP client for the perception.volume /read endpoint."""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass


VALID_STATUSES = {"ok", "below_range", "above_range", "unreadable"}


@dataclass(frozen=True)
class VolumeReading:
    status: str
    volume_ml: float | None = None
    reason: str | None = None
    capture_ms: float | None = None
    cv_ms: float | None = None
    used_focus_stack: bool = False

    @classmethod
    def from_payload(cls, payload: dict) -> "VolumeReading":
        status = payload.get("status")
        if status not in VALID_STATUSES:
            raise ValueError(f"invalid volume status: {status!r}")

        volume = payload.get("volume_ml")
        if status == "ok":
            if type(volume) not in (int, float) or not math.isfinite(volume):
                raise ValueError("status 'ok' requires a finite volume_ml")
            volume = float(volume)
        elif volume is not None:
            raise ValueError(f"status {status!r} requires volume_ml=null")

        return cls(
            status=status,
            volume_ml=volume,
            reason=payload.get("reason"),
            capture_ms=_optional_float(payload.get("capture_ms")),
            cv_ms=_optional_float(payload.get("cv_ms")),
            used_focus_stack=bool(payload.get("used_focus_stack", False)),
        )


def _optional_float(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


class VolumeHttpClient:
    def __init__(
        self,
        url: str = "http://127.0.0.1:8444/read",
        timeout_s: float = 15.0,
    ) -> None:
        self.url = url
        self.timeout_s = timeout_s

    def read(self) -> VolumeReading:
        with urllib.request.urlopen(self.url, timeout=self.timeout_s) as response:
            payload = json.loads(response.read())
        if not isinstance(payload, dict):
            raise ValueError("volume endpoint did not return a JSON object")
        return VolumeReading.from_payload(payload)
