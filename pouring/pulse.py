"""One measured volume pulse. Only a verified return permits a peak decision."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

from controller.interfaces import PourExecutor
from controller.types import MotionResult
from .controller import PourProfile

STEP_DEG = 0.5
MAX_CORRECTIONS = 3


class PulseExecutor(ABC):
    """Optional paired motion. Direct single moves retain strict target verification."""

    @abstractmethod
    def volume_pulse(self, pulse: VolumePulse, sleep: Callable[[float], None]) -> MotionResult:
        ...


@dataclass
class VolumePulse:
    profile: PourProfile
    correction: int = 0
    peak_deg: float | None = None
    start_deg: float = 0.

    @property
    def command_deg(self) -> float:
        return self.profile.angle_deg + STEP_DEG * self.correction

    @property
    def speed(self) -> float:
        return self.command_deg / self.profile.motion_s

    def observe(self, displacement_deg: float) -> None:
        if not isfinite(displacement_deg):
            raise ValueError("invalid_j6_peak")
        if self.peak_deg is None or displacement_deg > self.peak_deg:
            self.peak_deg = displacement_deg

    def run(self, executor: PourExecutor, sleep: Callable[[float], None]) -> MotionResult:
        if isinstance(executor, PulseExecutor):
            return executor.volume_pulse(self, sleep)
        return self.standard(executor, sleep)

    def standard(self, executor: PourExecutor, sleep: Callable[[float], None]) -> MotionResult:
        # Unmodified executors verify both endpoints themselves.
        motion = executor.tilt_to(self.command_deg, self.speed)
        if not motion.success:
            return motion
        if self.profile.hold_s:
            sleep(self.profile.hold_s)
        return executor.return_upright()

    def describe(self) -> str:
        return (f"target_deg={self.profile.angle_deg:g} command_deg={self.command_deg:g} "
                f"correction={self.correction}/{MAX_CORRECTIONS}")

    def after_return(self, limit: float, progress: Callable[[str], None] | None) -> VolumePulse | None:
        """The caller has verified home. Compare to the original, never the corrected command."""
        if self.peak_deg is None:
            return None
        error = self.peak_deg - self.profile.angle_deg
        info = f"{self.describe()} peak_deg={self.peak_deg:.4f} error_deg={error:+.4f}"
        if progress:
            progress(f"pour returned {info}")
        # Allow for radian conversion noise at the strict half-degree boundary.
        if abs(error) < 0.5 - 1e-9:
            return None
        if error > 0:
            raise ValueError(f"j6_peak_overshoot {info}")
        # An allowed positive return offset is not evidence of a new tilt.
        if self.peak_deg <= max(0., self.start_deg) + 0.5:
            raise ValueError(f"j6_motion_unverified {info}")
        if self.correction >= MAX_CORRECTIONS:
            raise ValueError(f"j6_corrections_exhausted {info}")
        retry = VolumePulse(self.profile, self.correction + 1)
        if retry.command_deg > limit:
            raise ValueError(f"j6_correction_exceeds_limit {info} limit_deg={limit:g}")
        return retry
