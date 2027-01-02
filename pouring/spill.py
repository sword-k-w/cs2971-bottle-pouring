"""One phone comparison per completed pulse, shared by both volume launchers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from controller.interfaces import PourExecutor
from controller.validation import validate_hold

from .pulse import VolumePulse

if TYPE_CHECKING:
    from grab_and_move.pivot_control import ApproachResult
    from grab_and_move.spill import Spill

MAX_UNCERTAIN_RETRIES = 5
UNCERTAIN_TILT_STEP_DEG = 2.


@dataclass
class SpillMonitor:
    capture: Callable[[], bytes]
    compare: Callable[[str, str, float], Spill | Literal["uncertain"] | None]
    adjust: Callable[[PourExecutor, Spill], None]
    progress: Callable[[str], None]
    approach: Callable[[PourExecutor], ApproachResult | None]
    guard: Callable[[PourExecutor, VolumePulse], None] | None = None
    baseline: str | None = field(default=None, init=False, repr=False)
    pending: Spill | None = field(default=None, init=False, repr=False)
    corrections: int = field(default=0, init=False)
    retry_tilt_deg: float | None = field(default=None, init=False)
    uncertain_retries: int = field(default=0, init=False)

    @classmethod
    def phone(cls, capture, model, adjust, progress, approach):
        from openai import OpenAI
        from grab_and_move.spill import inspect_spill

        def compare(before, after, angle):
            with OpenAI(timeout=40., max_retries=0) as client:
                return inspect_spill(client, model, before, after, angle)

        progress("启用读数手机倒偏检测，每次倾倒后对比筒外水迹")
        return cls(capture, compare, adjust, progress, approach)

    def _reference(self, executor: PourExecutor) -> ApproachResult:
        reference = self.approach(executor)
        if reference is None:
            raise ValueError("spill_requires_visual_handoff")
        return reference

    def before(self, executor: PourExecutor, pulse: VolumePulse, *, limit_deg: float) -> VolumePulse:
        """Defer any move until the volume policy has authorized another dose."""
        from grab_and_move.spill import phone_image

        if self.retry_tilt_deg is not None:
            if self.uncertain_retries >= MAX_UNCERTAIN_RETRIES:
                raise ValueError("spill_uncertain_retry_limit")
            tilt = self.retry_tilt_deg
            delta = self._reference(executor).delta_for_tilt(tilt, limit_deg)
            pulse = VolumePulse(replace(pulse.profile, angle_deg=delta))
            self.uncertain_retries += 1
            self.retry_tilt_deg = None
            self.progress(f"spill_uncertain_retry={self.uncertain_retries}/{MAX_UNCERTAIN_RETRIES} "
                          f"target_tilt_deg={tilt:.2f} j6_delta_deg={delta:.4f}")
        elif self.pending is not None:
            if self.corrections >= 2:
                raise ValueError("spill_correction_limit")
            validate_hold(executor.get_state())
            self.corrections += 1
            self.progress(f"spill_adjustment={self.corrections}/2")
            self.adjust(executor, self.pending)
            self.pending = None
            self.baseline = None
        if self.guard:
            self.guard(executor, pulse)
        if self.baseline is None:
            self.progress("spill_baseline")
            self.baseline = phone_image(self.capture())
        validate_hold(executor.get_state())
        return pulse

    def after(self, executor: PourExecutor, pulse: VolumePulse) -> bool:
        """Return whether the next dose must follow this review instead of normal angle updates."""
        from grab_and_move.spill import phone_image

        if self.baseline is None or self.pending is not None or self.retry_tilt_deg is not None:
            raise ValueError("missing_spill_baseline")
        self.progress("spill_check")
        current = phone_image(self.capture())
        angle = pulse.command_deg if pulse.peak_deg is None else pulse.peak_deg
        verdict = self.compare(self.baseline, current, angle)
        self.baseline = current
        validate_hold(executor.get_state())
        if verdict == "uncertain":
            nominal = self._reference(executor).tilt_at_delta(pulse.profile.angle_deg)
            self.retry_tilt_deg = nominal + UNCERTAIN_TILT_STEP_DEG
            self.progress("spill_uncertain")
            return True
        self.pending = verdict
        if self.pending is None:
            self.progress("spill_clear")
            return False
        self.progress(f"spill_detected evidence={self.pending.evidence} phone_side={self.pending.side} "
                      f"j6_delta_deg={angle:.2f}")
        return True
