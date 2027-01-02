"""Keep the per-pulse reference private to the pour stage, including after resume."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from time import sleep
from typing import TYPE_CHECKING

from grab_and_move.console_feedback import CarryMonitor
from pouring.arm_executor import ArmRobotPourExecutor
from pouring.controller import PourProfile
from pouring.integration import (
    AdaptivePourConfig,
    AdaptivePourController,
    VolumeAngleSearchConfig,
)
from pouring.source_level import FixedStartAnglePlanner
from pouring.pulse import PulseExecutor, VolumePulse
from pouring.volume_policy import VolumePlan
from pouring_api import J6Controller
from robot.interfaces import ArmRobot

from ..interfaces import PourExecutor, VolumeReader
from ..types import MotionResult, PourReady, PourResult, PourState, Task
from ..validation import validate_binding, validate_hold
from .console import RuntimeJ6Adapter
from .stage import StageSession
from .vision import AlignedPreparation, J6Hold, J6Reference

if TYPE_CHECKING:
    from grab_and_move.pivot_control import ApproachResult
    from grab_and_move.spill import Spill


@dataclass(frozen=True)
class J6Setup:
    approach: Callable[..., ApproachResult]
    bind: Callable[[ArmRobot, PourReady, ApproachResult, J6Controller], PourExecutor]
    verified_warnings: frozenset[str] = frozenset()
    carry: CarryMonitor | None = None

    def __post_init__(self) -> None:
        if not callable(self.approach) or not callable(self.bind):
            raise TypeError("Missing J6 approach or executor binding")

    def __call__(self, devices: ArmRobot, ready: PourReady, *,
                 resume: bool = False, reference: J6Reference | None = None,
                 spill: Spill | None = None) -> PourExecutor:
        validate_binding(StageSession(devices), ready, "pour")
        if devices.mode != "live":
            raise ValueError("expected_live_hold")
        if spill is not None:
            if reference is None or reference.approach is None:
                raise ValueError("spill_requires_visual_handoff")
            result = self.approach(devices, ready, correction=(reference.approach, spill))
        elif not resume and isinstance(ready.preparation, AlignedPreparation):
            result = ready.preparation.approach
        else:
            result = self.approach(devices, ready)
        validate_binding(StageSession(devices), ready, "pour")
        if result is None or result.preview.problem:
            raise ValueError("invalid_j6_approach")
        wrist = J6Controller(RuntimeJ6Adapter(devices), arm=ready.arm, approach=result,
                             verified_warnings=self.verified_warnings, carry=self.carry)
        bound = self.bind(devices, ready, result, wrist)
        if reference is not None:
            reference.approach = result
        return bound


Prepare = Callable[[ArmRobot, PourReady], PourExecutor]
Progress = Callable[[str], None]


@dataclass
class _Cycle(PulseExecutor):
    """Only the pulse policy sees the relative reference established by the binding."""

    outer: ArmRobotPourExecutor | J6Hold
    prepare: Prepare
    progress: Progress
    resuming: bool = False
    prepared: PourExecutor | None = None

    @property
    def ready(self) -> PourReady:
        return self.outer.ready

    def get_state(self) -> PourState:
        if self.prepared is None:
            if isinstance(self.outer, J6Hold):
                return self.outer.relative_state()
            return self.outer.get_state()
        return self.prepared.get_state()

    def bind(self) -> PourExecutor:
        if self.prepared is None:
            # The initial handoff has just been measured by TaskController.
            # After a reread, check again before granting a new approach.
            if self.resuming or not isinstance(self.outer, J6Hold):
                validate_hold(self.get_state())
            aligned = (isinstance(self.prepare, J6Setup) and not self.resuming
                       and isinstance(self.ready.preparation, AlignedPreparation))
            if isinstance(self.prepare, J6Setup):
                self.progress("bind_j6" if aligned else "approach")
                reference = self.outer.reference if isinstance(self.outer, J6Hold) else None
                bound = self.prepare(self.outer.devices, self.ready, resume=self.resuming, reference=reference)
            else:
                self.progress("approach")
                bound = self.prepare(self.outer.devices, self.ready)
            self._accept(bound, aligned)
        return self.prepared

    def _accept(self, bound: PourExecutor, aligned: bool) -> None:
        validate_binding(StageSession(self.outer.devices), self.ready, "pour")
        if bound.ready != self.ready:
            raise ValueError("invalid_prepared_handoff")
        validate_hold(bound.get_state())
        if isinstance(self.outer, J6Hold) and not aligned:
            self.outer.capture_reference()
        self.prepared = bound
        self.progress("approach_verified")

    def correct_spill(self, spill: Spill) -> None:
        if (not isinstance(self.prepare, J6Setup) or not isinstance(self.outer, J6Hold)
                or not isinstance(self.ready.preparation, AlignedPreparation)):
            raise ValueError("spill_requires_visual_handoff")
        bound = self.prepare(self.outer.devices, self.ready, reference=self.outer.reference, spill=spill)
        self._accept(bound, aligned=False)

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        return self.bind().tilt_to(angle_deg, speed_deg_s)

    def volume_pulse(self, pulse: VolumePulse, sleep: Callable[[float], None]) -> MotionResult:
        executor = self.bind()
        self.progress("pour")
        result = pulse.run(executor, sleep)
        if isinstance(self.outer, J6Hold) and pulse.peak_deg is not None:
            self.outer.reference.pulse_returned = result.success and result.state.upright
        return result

    def return_upright(self) -> MotionResult:
        if self.prepared is None:
            raise ValueError("missing_pour_approach")
        return self.prepared.return_upright()

    def stop(self) -> None:
        if self.prepared is None:
            self.outer.stop()
        else:
            self.prepared.stop()


@dataclass(frozen=True)
class ApproachPour:
    policy: AdaptivePourController
    prepare: Prepare
    progress: Progress
    reference: J6Reference = field(default_factory=J6Reference)

    def __post_init__(self) -> None:
        if not callable(self.prepare) or not callable(self.progress):
            raise TypeError("Missing pour preparation or progress callback")

    def run(self, task: Task, ready: PourReady, executor: PourExecutor,
            reader: VolumeReader) -> PourResult:
        return self._run(task, ready, executor, reader, None)

    def resume_from_hold(self, task: Task, ready: PourReady, executor: PourExecutor,
                         reader: VolumeReader, previous: PourResult) -> PourResult:
        return self._run(task, ready, executor, reader, previous)

    def _run(self, task: Task, ready: PourReady, executor: PourExecutor,
             reader: VolumeReader, previous: PourResult | None) -> PourResult:
        if (not isinstance(executor, (ArmRobotPourExecutor, J6Hold)) or executor.ready != ready
                or isinstance(executor, J6Hold) != (ready.preparation is not None)):
            raise ValueError("invalid_hold_monitor")
        cycle = _Cycle(executor, self.prepare, self.progress, resuming=previous is not None)
        if previous is None:
            # A pre-tilted handoff is not the policy's zero. Establish the
            # actual pulse reference before the searcher checks its baseline.
            if isinstance(executor, J6Hold):
                cycle.bind()
            result = self.policy.run(task, ready, cycle, reader)
        else:
            result = self.policy.resume_from_hold(task, ready, cycle, reader, previous)
        # The wrist must finish its pulse before the reset owner takes over.
        # No withdrawal or homing is allowed under the pour grant.
        if cycle.prepared and (result.success or result.issue == "goal_unreached"):
            validate_binding(StageSession(executor.devices), ready, "pour")
            validate_hold(cycle.get_state())
            self.progress("pulse_reference_verified")
        return result


def volume_pour(config: AdaptivePourConfig, progress: Progress, *, prepare: Prepare,
                planner: FixedStartAnglePlanner, probe: PourProfile,
                search: VolumeAngleSearchConfig, sleep_fn: Callable[[float], None] = sleep) -> ApproachPour:
    """Use one fresh planner per task for both onset search and formal pulses."""
    if planner.max_angle_deg > config.max_angle_deg:
        raise ValueError("probe_limit_exceeds_pour_limit")
    search = replace(search, max_attempts=min(search.max_attempts, config.max_attempts))
    policy = VolumePlan(planner, probe, search, config).build(progress, sleep_fn=sleep_fn)
    return ApproachPour(policy, prepare, progress)
