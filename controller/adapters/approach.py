"""Keep the per-pulse reference private to the pour stage, including after resume."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from time import sleep
from typing import TYPE_CHECKING

from grab_and_move.console_feedback import CarryMonitor
from pouring.arm_executor import ArmRobotPourExecutor
from pouring.controller import PourProfile
from pouring.integration import (
    AdaptivePourConfig,
    AdaptivePourController,
    VolumeAngleSearchConfig,
    VolumeAngleSearcher,
)
from pouring.source_level import FixedStartAnglePlanner
from pouring_api import J6Controller
from robot.interfaces import ArmRobot

from ..interfaces import PourExecutor, VolumeReader
from ..types import MotionResult, PourReady, PourResult, PourState, Task
from ..validation import validate_binding, validate_hold
from .console import RuntimeJ6Adapter
from .stage import StageSession
from .vision import AlignedPreparation, J6Hold

if TYPE_CHECKING:
    from grab_and_move.pivot_control import ApproachResult


@dataclass(frozen=True)
class J6Setup:
    approach: Callable[[ArmRobot, PourReady], ApproachResult]
    bind: Callable[[ArmRobot, PourReady, ApproachResult, J6Controller], PourExecutor]
    verified_warnings: frozenset[str] = frozenset()
    carry: CarryMonitor | None = None

    def __post_init__(self) -> None:
        if not callable(self.approach) or not callable(self.bind):
            raise TypeError("Missing J6 approach or executor binding")

    def __call__(self, devices: ArmRobot, ready: PourReady, *,
                 resume: bool = False) -> PourExecutor:
        validate_binding(StageSession(devices), ready, "pour")
        if devices.mode != "live":
            raise ValueError("expected_live_hold")
        if not resume and isinstance(ready.preparation, AlignedPreparation):
            result = ready.preparation.approach
        else:
            result = self.approach(devices, ready)
        validate_binding(StageSession(devices), ready, "pour")
        if result is None or result.preview.problem:
            raise ValueError("invalid_j6_approach")
        wrist = J6Controller(RuntimeJ6Adapter(devices), arm=ready.arm, approach=result,
                             verified_warnings=self.verified_warnings, carry=self.carry)
        return self.bind(devices, ready, result, wrist)


Prepare = Callable[[ArmRobot, PourReady], PourExecutor]
Progress = Callable[[str], None]


@dataclass
class _Cycle:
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
            return self.outer.get_state()
        return self.prepared.get_state()

    def bind(self) -> PourExecutor:
        if self.prepared is None:
            if isinstance(self.outer, J6Hold):
                self.outer.verify_start()
            else:
                validate_hold(self.outer.get_state())
            if isinstance(self.prepare, J6Setup):
                aligned = not self.resuming and isinstance(self.ready.preparation, AlignedPreparation)
                self.progress("bind_j6" if aligned else "approach")
                bound = self.prepare(self.outer.devices, self.ready, resume=self.resuming)
            else:
                self.progress("approach")
                bound = self.prepare(self.outer.devices, self.ready)
            validate_binding(StageSession(self.outer.devices), self.ready, "pour")
            if bound.ready != self.ready:
                raise ValueError("invalid_prepared_handoff")
            validate_hold(bound.get_state())
            if isinstance(self.outer, J6Hold):
                self.outer.capture_reference()
            self.prepared = bound
            self.progress("approach_verified")
        return self.prepared

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        return self.bind().tilt_to(angle_deg, speed_deg_s)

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
    searcher = VolumeAngleSearcher(
        # Same fixed-start planner as pouring.live_cli. The searcher currently
        # annotates only SourceLevelAnglePlanner despite using their shared API.
        planner,  # type: ignore[arg-type]
        probe, replace(search, max_attempts=min(search.max_attempts, config.max_attempts)),
        sleep_fn=sleep_fn, progress=progress,
    )
    profiles = {level: replace(profile, motion_s=probe.motion_s) for level, profile in config.profiles.items()}
    policy = AdaptivePourController(
        replace(config, profiles=planner.formal_profiles(profiles),
                max_angle_deg=planner.max_angle_deg),
        onset_searcher=searcher, progress=progress, sleep_fn=sleep_fn,
    )
    return ApproachPour(policy, prepare, progress)
