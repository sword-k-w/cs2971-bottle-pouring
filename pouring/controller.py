"""Stop-and-measure pouring state machine.

The controller never measures while liquid is intentionally flowing. Each cycle
executes one bounded pulse, returns the bottle upright, waits for the liquid to
settle, and requests a fresh volume reading.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Protocol

from .standalone_motion import failure_message, guard_motion, request_hold
from .volume_client import VolumeReading


class PourLevel(str, Enum):
    COARSE = "coarse"
    MEDIUM = "medium"
    FINE = "fine"


@dataclass(frozen=True)
class PourProfile:
    angle_deg: float
    hold_s: float
    motion_s: float = 1.0

    def __post_init__(self) -> None:
        if self.angle_deg <= 0 or self.hold_s < 0 or self.motion_s <= 0:
            raise ValueError("pour profile values must be positive")


DEFAULT_PROFILES = {
    PourLevel.COARSE: PourProfile(angle_deg=12.0, hold_s=0.8),
    PourLevel.MEDIUM: PourProfile(angle_deg=8.0, hold_s=0.4),
    PourLevel.FINE: PourProfile(angle_deg=4.0, hold_s=0.2),
}


@dataclass(frozen=True)
class PouringConfig:
    stop_margin_ml: float = 0.7
    fine_margin_ml: float = 2.0
    medium_margin_ml: float = 8.0
    settle_s: float = 2.0
    max_pulses: int = 20
    max_unreadable_retries: int = 3
    monotonic_tolerance_ml: float = 1.0
    profiles: dict[PourLevel, PourProfile] = field(
        default_factory=lambda: dict(DEFAULT_PROFILES)
    )

    def __post_init__(self) -> None:
        if self.stop_margin_ml < 0:
            raise ValueError("stop_margin_ml must be non-negative")
        if not self.stop_margin_ml < self.fine_margin_ml < self.medium_margin_ml:
            raise ValueError("expected stop_margin < fine_margin < medium_margin")
        if self.settle_s < 0 or self.max_pulses <= 0:
            raise ValueError("invalid settle time or pulse limit")
        if self.max_unreadable_retries < 0 or self.monotonic_tolerance_ml < 0:
            raise ValueError("invalid retry or tolerance value")
        missing = set(PourLevel) - set(self.profiles)
        if missing:
            raise ValueError(f"missing pour profiles: {sorted(x.value for x in missing)}")


class VolumeSource(Protocol):
    def read(self) -> VolumeReading: ...


class RobotPourer(Protocol):
    def pour_pulse(self, profile: PourProfile) -> tuple[float, ...] | None: ...

    def return_upright(self) -> tuple[float, ...] | None: ...

    def hold(self) -> None: ...

    def clear_action_queue(self) -> None: ...


class PourProfilePlanner(Protocol):
    def profile_for(self, level: PourLevel) -> PourProfile: ...

    def observe(self, poured_delta_ml: float) -> None: ...


@dataclass(frozen=True)
class PouringResult:
    target_ml: float
    final_volume_ml: float
    pulse_count: int
    readings: tuple[float, ...]


class PouringError(RuntimeError):
    pass


class PouringController:
    def __init__(
        self,
        robot: RobotPourer,
        volume_source: VolumeSource,
        config: PouringConfig | None = None,
        *,
        profile_planner: PourProfilePlanner | None = None,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ) -> None:
        self.robot = robot
        self.volume_source = volume_source
        self.config = config or PouringConfig()
        self.profile_planner = profile_planner
        self.sleep = sleep
        self.log = log

    def run(self, target_ml: float) -> PouringResult:
        if not 5.0 <= target_ml <= 50.0:
            raise ValueError("target_ml must be within the 5-50 mL cylinder range")

        pulse_count = 0
        abnormal_retries = 0
        last_volume = 0.0
        readings: list[float] = []
        pending_pulse_baseline: float | None = None

        self._return_upright()

        while pulse_count <= self.config.max_pulses:
            if pulse_count > 0:
                self.sleep(self.config.settle_s)

            try:
                reading = self.volume_source.read()
            except (OSError, TimeoutError, ValueError) as exc:
                raise self._failure(f"volume reader failed: {exc}") from exc

            self.log(self._format_reading(reading))

            if reading.status == "above_range":
                raise self._failure("volume is above the supported range")

            if reading.status in ("unreadable", "below_range"):
                abnormal_retries += 1
                if abnormal_retries > self.config.max_unreadable_retries:
                    raise self._failure(
                        f"volume remained unavailable: {reading.reason or reading.status}"
                    )
                self._return_upright()
                self.sleep(self.config.settle_s)
                continue
            elif reading.status == "ok" and reading.volume_ml is not None:
                current_volume = reading.volume_ml
                if current_volume + self.config.monotonic_tolerance_ml < last_volume:
                    abnormal_retries += 1
                    if abnormal_retries > self.config.max_unreadable_retries:
                        raise self._failure("volume readings remained non-monotonic")
                    self.log(
                        "ignoring non-monotonic reading "
                        f"{current_volume:.1f} mL after {last_volume:.1f} mL"
                    )
                    self._return_upright()
                    self.sleep(self.config.settle_s)
                    continue
                abnormal_retries = 0
                last_volume = max(last_volume, current_volume)
                readings.append(current_volume)
                if pending_pulse_baseline is not None and self.profile_planner is not None:
                    poured_delta = max(0.0, current_volume - pending_pulse_baseline)
                    try:
                        self.profile_planner.observe(poured_delta)
                    except RuntimeError as exc:
                        raise self._failure(str(exc)) from exc
                    self.log(f"last pulse delta: {poured_delta:.2f} mL")
                    pending_pulse_baseline = None
            else:
                raise self._failure(f"unsupported reading: {reading}")

            remaining = target_ml - current_volume
            if remaining <= self.config.stop_margin_ml:
                self._return_upright()
                return PouringResult(
                    target_ml=target_ml,
                    final_volume_ml=current_volume,
                    pulse_count=pulse_count,
                    readings=tuple(readings),
                )

            if pulse_count == self.config.max_pulses:
                break

            level = self._select_level(remaining)
            profile = (
                self.profile_planner.profile_for(level)
                if self.profile_planner is not None
                else self.config.profiles[level]
            )
            self.log(
                f"pulse {pulse_count + 1}: {level.value}, "
                f"remaining={remaining:.1f} mL, angle={profile.angle_deg:.1f} deg, "
                f"hold={profile.hold_s:.2f} s"
            )
            with guard_motion(self.robot, PouringError):
                self.robot.pour_pulse(profile)
                self.robot.return_upright()
            pending_pulse_baseline = current_volume
            pulse_count += 1

        raise self._failure(
            f"maximum pulse count reached; last reliable volume={last_volume:.1f} mL"
        )

    def _select_level(self, remaining_ml: float) -> PourLevel:
        if remaining_ml <= self.config.fine_margin_ml:
            return PourLevel.FINE
        if remaining_ml <= self.config.medium_margin_ml:
            return PourLevel.MEDIUM
        return PourLevel.COARSE

    def _return_upright(self) -> None:
        with guard_motion(self.robot, PouringError):
            self.robot.return_upright()

    def _failure(self, message: str) -> PouringError:
        errors = request_hold(self.robot, return_upright=self.robot.return_upright)
        return PouringError(failure_message(message, errors))

    @staticmethod
    def _format_reading(reading: VolumeReading) -> str:
        if reading.status == "ok":
            return f"volume: {reading.volume_ml:.1f} mL"
        suffix = f" ({reading.reason})" if reading.reason else ""
        return f"volume status: {reading.status}{suffix}"
