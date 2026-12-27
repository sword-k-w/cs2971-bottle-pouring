"""Stop-flow-align controller for placing a liquid stream inside a cylinder.

The perception service is expected to buffer observations during one short
trial pour.  The controller always returns the bottle to its reference pose
before reading the result or moving the arm laterally.
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Protocol

from .controller import PourProfile
from .standalone_motion import failure_message, guard_motion, request_hold


@dataclass(frozen=True)
class FlowReading:
    status: str
    flow_detected: bool = False
    inside_cylinder: bool = False
    error_x_mm: float | None = None
    error_y_mm: float | None = None
    confidence: float = 0.0
    reason: str | None = None

    @property
    def outcome(self) -> str:
        if self.status != "ok":
            return "unreliable"
        return "flow" if self.flow_detected else "no_flow"

    @classmethod
    def from_payload(cls, payload: dict) -> "FlowReading":
        status = payload.get("status")
        if status not in {"ok", "unreadable"}:
            raise ValueError(f"invalid flow status: {status!r}")
        confidence = _finite_float(payload.get("confidence", 0.0), "confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("flow confidence must be in 0..1")
        if status == "unreadable":
            return cls(status=status, confidence=confidence, reason=payload.get("reason"))

        flow_detected = payload.get("flow_detected")
        inside = payload.get("inside_cylinder")
        if type(flow_detected) is not bool or type(inside) is not bool:
            raise ValueError("flow_detected and inside_cylinder must be booleans")
        if not flow_detected:
            if inside:
                raise ValueError("inside_cylinder cannot be true without detected flow")
            return cls(status=status, confidence=confidence)

        error_x = _finite_float(payload.get("error_x_mm"), "error_x_mm")
        error_y = _finite_float(payload.get("error_y_mm"), "error_y_mm")
        return cls(
            status=status,
            flow_detected=True,
            inside_cylinder=inside,
            error_x_mm=error_x,
            error_y_mm=error_y,
            confidence=confidence,
        )


def _finite_float(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


class FlowHttpClient:
    def __init__(self, url: str, timeout_s: float = 10.0) -> None:
        self.url = url
        self.timeout_s = timeout_s

    def read(self) -> FlowReading:
        with urllib.request.urlopen(self.url, timeout=self.timeout_s) as response:
            payload = json.loads(response.read())
        if not isinstance(payload, dict):
            raise ValueError("flow endpoint did not return a JSON object")
        return FlowReading.from_payload(payload)

    def reset(self) -> None:
        request = urllib.request.Request(
            self.url.rsplit("/", 1)[0] + "/reset",
            data=b"",
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            if response.status != 200:
                raise OSError(f"flow reset endpoint returned HTTP {response.status}")


class FlowSource(Protocol):
    def read(self) -> FlowReading: ...

    def reset(self) -> None: ...


class AlignmentRobot(Protocol):
    def pour_pulse(self, profile: PourProfile) -> tuple[float, ...] | None: ...

    def return_upright(self) -> tuple[float, ...] | None: ...

    def apply_alignment_correction(self, x_mm: float, y_mm: float) -> None: ...

    def hold(self) -> None: ...


@dataclass(frozen=True)
class FlowAlignmentConfig:
    max_attempts: int = 8
    max_unreadable_retries: int = 2
    min_confidence: float = 0.65
    correction_gain: float = 0.7
    max_step_mm: float = 3.0
    max_total_correction_mm: float = 15.0
    settle_s: float = 1.0

    def __post_init__(self) -> None:
        if self.max_attempts <= 0 or self.max_unreadable_retries < 0:
            raise ValueError("invalid flow alignment attempt limits")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in 0..1")
        if not 0.0 < self.correction_gain <= 1.0:
            raise ValueError("correction_gain must be in 0..1")
        if self.max_step_mm <= 0 or self.max_total_correction_mm <= 0:
            raise ValueError("alignment correction limits must be positive")
        if self.settle_s < 0:
            raise ValueError("settle_s must be non-negative")


@dataclass(frozen=True)
class FlowAlignmentResult:
    attempts: int
    total_x_mm: float
    total_y_mm: float
    last_reading: FlowReading
    onset_angle_deg: float | None = None


class FlowAlignmentError(RuntimeError):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.attempts = 0
        self.stop_error: Exception | None = None


def read_probe(source: FlowSource, config: FlowAlignmentConfig) -> FlowReading:
    """Retry only the observation of this probe, without dispensing more liquid."""
    for _ in range(config.max_unreadable_retries + 1):
        try:
            reading = source.read()
        except (OSError, ValueError) as exc:
            raise FlowAlignmentError(f"flow reader failed: {exc}") from exc
        if reading.status == "ok" and reading.confidence >= config.min_confidence:
            return reading
    raise FlowAlignmentError(f"flow remained unreliable: {reading.reason or 'low confidence'}")


class FlowAlignmentController:
    """Probe, stop flow, correct the pose, and probe again."""

    def __init__(
        self,
        robot: AlignmentRobot,
        flow_source: FlowSource,
        probe_profile: PourProfile,
        config: FlowAlignmentConfig | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ) -> None:
        self.robot = robot
        self.flow_source = flow_source
        self.probe_profile = probe_profile
        self.config = config or FlowAlignmentConfig()
        self.sleep = sleep
        self.log = log

    def run(self) -> FlowAlignmentResult:
        total_x = 0.0
        total_y = 0.0

        with guard_motion(self.robot, FlowAlignmentError):
            self.robot.return_upright()
        for attempt in range(1, self.config.max_attempts + 1):
            self.log(
                f"flow alignment probe {attempt}/{self.config.max_attempts}: "
                f"angle={self.probe_profile.angle_deg:.1f} deg, "
                f"hold={self.probe_profile.hold_s:.2f} s"
            )
            try:
                self.flow_source.reset()
            except (OSError, TimeoutError, ValueError) as exc:
                raise self._failure(f"flow reader reset failed: {exc}") from exc
            with guard_motion(self.robot, FlowAlignmentError):
                self.robot.pour_pulse(self.probe_profile)
                self.robot.return_upright()
            self.sleep(self.config.settle_s)

            try:
                last = read_probe(self.flow_source, self.config)
            except FlowAlignmentError as exc:
                raise self._failure(str(exc)) from exc

            if not last.flow_detected:
                raise self._failure(
                    "probe produced no visible flow; increase onset angle separately"
                )
            if last.inside_cylinder:
                return FlowAlignmentResult(attempt, total_x, total_y, last)

            assert last.error_x_mm is not None and last.error_y_mm is not None
            step_x = _clamp(
                last.error_x_mm * self.config.correction_gain,
                self.config.max_step_mm,
            )
            step_y = _clamp(
                last.error_y_mm * self.config.correction_gain,
                self.config.max_step_mm,
            )
            next_x = total_x + step_x
            next_y = total_y + step_y
            if math.hypot(next_x, next_y) > self.config.max_total_correction_mm:
                raise self._failure("maximum cumulative alignment correction exceeded")

            self.log(
                f"stream missed cylinder: error=({last.error_x_mm:.1f}, "
                f"{last.error_y_mm:.1f}) mm; correction=({step_x:.1f}, "
                f"{step_y:.1f}) mm"
            )
            with guard_motion(self.robot, FlowAlignmentError):
                self.robot.apply_alignment_correction(step_x, step_y)
            total_x = next_x
            total_y = next_y

        raise self._failure("flow alignment attempt limit reached")

    def _failure(self, message: str) -> FlowAlignmentError:
        errors = request_hold(self.robot, return_upright=self.robot.return_upright)
        return FlowAlignmentError(failure_message(message, errors))


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))
