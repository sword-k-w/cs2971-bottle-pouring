"""Source-container liquid-level input and adaptive pour-angle planning.

This module uses numeric measurements and deterministic rules only. It does
not load or call a neural-network model.
"""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass

from .controller import PourLevel, PourProfile


@dataclass(frozen=True)
class SourceLevelReading:
    fill_ratio: float
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.fill_ratio <= 1.0:
            raise ValueError("source fill_ratio must be in 0..1")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("source confidence must be in 0..1")

    @classmethod
    def from_payload(cls, payload: dict) -> "SourceLevelReading":
        if payload.get("status", "ok") != "ok":
            raise ValueError(f"source level is not readable: {payload.get('reason', 'unknown')}")
        ratio = payload.get("fill_ratio")
        confidence = payload.get("confidence", 1.0)
        if type(ratio) not in (int, float) or not math.isfinite(ratio):
            raise ValueError("source level endpoint requires a finite fill_ratio")
        if type(confidence) not in (int, float) or not math.isfinite(confidence):
            raise ValueError("source level confidence must be finite")
        return cls(float(ratio), float(confidence))


class SourceLevelHttpClient:
    def __init__(self, url: str, timeout_s: float = 10.0) -> None:
        self.url = url
        self.timeout_s = timeout_s

    def read(self) -> SourceLevelReading:
        with urllib.request.urlopen(self.url, timeout=self.timeout_s) as response:
            payload = json.loads(response.read())
        if not isinstance(payload, dict):
            raise ValueError("source level endpoint did not return a JSON object")
        return SourceLevelReading.from_payload(payload)


def estimate_start_angle(fill_ratio: float) -> float:
    """Return a conservative heuristic onset estimate in degrees.

    The points are initial engineering guesses, not a physical calibration.
    Linear interpolation keeps the behavior explicit and easy to replace with
    container geometry or measured data later.
    """
    if not 0.0 <= fill_ratio <= 1.0:
        raise ValueError("fill_ratio must be in 0..1")
    points = (
        (0.0, 35.0),
        (0.2, 28.0),
        (0.4, 18.0),
        (0.6, 12.0),
        (0.8, 8.0),
        (1.0, 5.0),
    )
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if fill_ratio <= x1:
            fraction = (fill_ratio - x0) / (x1 - x0)
            return y0 + fraction * (y1 - y0)
    return points[-1][1]


class SourceLevelAnglePlanner:
    """Estimate an initial angle, then increase it when no liquid is observed."""

    def __init__(
        self,
        reading: SourceLevelReading,
        base_profiles: dict[PourLevel, PourProfile],
        *,
        safety_margin_deg: float = 3.0,
        search_step_deg: float = 1.0,
        max_angle_deg: float = 35.0,
        detectable_delta_ml: float = 0.5,
        min_confidence: float = 0.5,
    ) -> None:
        if reading.confidence < min_confidence:
            raise ValueError(
                f"source level confidence {reading.confidence:.2f} is below "
                f"the required {min_confidence:.2f}"
            )
        if safety_margin_deg < 0 or search_step_deg <= 0 or max_angle_deg <= 0:
            raise ValueError("invalid adaptive angle limits")
        if detectable_delta_ml < 0:
            raise ValueError("detectable_delta_ml must be non-negative")
        self.reading = reading
        self.base_profiles = dict(base_profiles)
        self.search_step_deg = search_step_deg
        self.max_angle_deg = max_angle_deg
        self.detectable_delta_ml = detectable_delta_ml
        self.estimated_start_deg = estimate_start_angle(reading.fill_ratio)
        self.search_base_deg = max(1.0, self.estimated_start_deg - safety_margin_deg)
        self.onset_confirmed = False

    def profile_for(self, level: PourLevel) -> PourProfile:
        offsets = {
            PourLevel.FINE: 0.0,
            PourLevel.MEDIUM: 1.0,
            PourLevel.COARSE: 2.0,
        }
        base = self.base_profiles[level]
        angle = min(self.max_angle_deg, self.search_base_deg + offsets[level])
        return PourProfile(angle_deg=angle, hold_s=base.hold_s, motion_s=base.motion_s)

    def observe(self, poured_delta_ml: float) -> None:
        if poured_delta_ml >= self.detectable_delta_ml:
            self.onset_confirmed = True
            return
        next_angle = self.search_base_deg + self.search_step_deg
        if next_angle > self.max_angle_deg:
            raise RuntimeError(
                "maximum safe adaptive angle reached without detectable liquid output"
            )
        self.search_base_deg = next_angle

    def probe_profile(self, template: PourProfile) -> PourProfile:
        """Return the current onset-search profile without a pour-level offset."""
        return PourProfile(
            angle_deg=min(self.max_angle_deg, self.search_base_deg),
            hold_s=template.hold_s,
            motion_s=template.motion_s,
        )

    def observe_flow(self, detected: bool) -> None:
        """Advance onset search from a visual liquid-flow decision."""
        self.observe(self.detectable_delta_ml if detected else 0.0)


class FixedStartAnglePlanner:
    """Search visually from a configured conservative angle without a level estimate."""

    def __init__(self, start_deg: float = 20.0, step_deg: float = 1.0,
                 max_angle_deg: float = 35.0) -> None:
        if not (0 < start_deg <= max_angle_deg and step_deg > 0):
            raise ValueError("invalid fixed angle search")
        self.search_base_deg = float(start_deg)
        self.search_step_deg = float(step_deg)
        self.max_angle_deg = float(max_angle_deg)
        self.onset_confirmed = False
        self._bound_profiles: dict[PourLevel, PourProfile] | None = None
        self._base_profiles: dict[PourLevel, PourProfile] | None = None

    def probe_profile(self, template: PourProfile) -> PourProfile:
        return PourProfile(self.search_base_deg, template.hold_s, template.motion_s)

    def observe_flow(self, detected: bool) -> None:
        if detected:
            self.onset_confirmed = True
            self._refresh_formal_profiles()
            return
        next_angle = self.search_base_deg + self.search_step_deg
        if next_angle > self.max_angle_deg:
            raise RuntimeError("maximum safe adaptive angle reached without visible flow")
        self.search_base_deg = next_angle

    def formal_profiles(self, base: dict[PourLevel, PourProfile]) -> dict[PourLevel, PourProfile]:
        """Keep formal pulses at or above the discovered onset-search starting point."""
        self._base_profiles = dict(base)
        self._bound_profiles = {}
        self._refresh_formal_profiles()
        return self._bound_profiles

    def _refresh_formal_profiles(self) -> None:
        if self._bound_profiles is None or self._base_profiles is None:
            return
        offsets = {PourLevel.FINE: 0.0, PourLevel.MEDIUM: 1.0, PourLevel.COARSE: 2.0}
        self._bound_profiles.clear()
        self._bound_profiles.update({
            level: PourProfile(
                min(self.max_angle_deg, self.search_base_deg + offsets[level]),
                profile.hold_s,
                profile.motion_s,
            )
            for level, profile in self._base_profiles.items()
        })

