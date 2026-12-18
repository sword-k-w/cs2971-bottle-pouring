"""Adapters that implement the shared controller pouring contracts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import degrees, isfinite
from time import sleep
from typing import Protocol

from controller.interfaces import PourExecutor, RobotSession, VolumeReader
from controller.types import MotionResult, PourReady, PourResult, PourState, Task, VolumeReading

from .controller import DEFAULT_PROFILES, PourLevel, PourProfile
from .flow_alignment import (
    FlowAlignmentConfig, FlowAlignmentError, FlowAlignmentResult, FlowReading, FlowSource,
)
from .robot import X2JointPourer
from .source_level import SourceLevelAnglePlanner


@dataclass(frozen=True)
class AdaptivePourConfig:
    """Bounded stop-and-measure policy settings."""

    fine_margin_ml: float = 2.0
    medium_margin_ml: float = 8.0
    settle_s: float = 2.0
    max_attempts: int = 20
    read_retries: int = 1
    profiles: dict[PourLevel, PourProfile] = field(
        default_factory=lambda: dict(DEFAULT_PROFILES)
    )

    def __post_init__(self) -> None:
        if not 0 < self.fine_margin_ml < self.medium_margin_ml:
            raise ValueError("expected 0 < fine_margin_ml < medium_margin_ml")
        if self.settle_s < 0 or self.max_attempts <= 0 or self.read_retries < 0:
            raise ValueError("invalid pouring limits")
        if set(self.profiles) != set(PourLevel):
            raise ValueError("profiles must define coarse, medium and fine")


@dataclass(frozen=True)
class AlignmentRequest:
    """One bounded, upright correction request derived from flow feedback."""

    ready: PourReady
    error_x_mm: float
    error_y_mm: float
    max_translation_mm: float
    instruction: str

    def __post_init__(self) -> None:
        values = (self.error_x_mm, self.error_y_mm, self.max_translation_mm)
        if not all(isfinite(value) for value in values) or self.max_translation_mm <= 0:
            raise ValueError("invalid_alignment_request")
        if not self.instruction.strip():
            raise ValueError("missing_alignment_instruction")


@dataclass(frozen=True)
class AlignmentCorrectionResult:
    success: bool
    reference_updated: bool
    error: str | None = None

    def __post_init__(self) -> None:
        if self.success:
            if not self.reference_updated or self.error is not None:
                raise ValueError("successful correction requires an updated reference")
        elif not self.error or self.reference_updated:
            raise ValueError("failed correction requires an error and no reference update")


class ReferenceUpdatingPourExecutor(PourExecutor, Protocol):
    def update_upright_reference(self) -> MotionResult: ...


class VlaMotionBackend(Protocol):
    """Robot-specific VLA runtime that performs one bounded adjustment."""

    def adjust_pour_pose(self, *, request: AlignmentRequest) -> bool: ...


class AlignmentCorrector(Protocol):
    def correct(
        self, request: AlignmentRequest, executor: ReferenceUpdatingPourExecutor,
    ) -> AlignmentCorrectionResult: ...


class JointGainCorrector:
    """Compatibility adapter for the calibrated local joint-gain correction."""

    def __init__(self, apply_correction: Callable[[float, float], None]) -> None:
        self.apply_correction = apply_correction

    def correct(
        self, request: AlignmentRequest, executor: ReferenceUpdatingPourExecutor,
    ) -> AlignmentCorrectionResult:
        del executor
        self.apply_correction(request.error_x_mm, request.error_y_mm)
        return AlignmentCorrectionResult(True, True)


class VlaAlignmentCorrector:
    """Use constrained VLA motion, then establish a measured upright reference."""

    def __init__(self, backend: VlaMotionBackend) -> None:
        self.backend = backend

    def correct(
        self, request: AlignmentRequest, executor: ReferenceUpdatingPourExecutor,
    ) -> AlignmentCorrectionResult:
        if executor.ready != request.ready:
            return AlignmentCorrectionResult(False, False, "alignment_handoff_mismatch")
        try:
            before = executor.get_state()
        except Exception as exc:
            return AlignmentCorrectionResult(False, False, f"state_check_failed: {exc}")
        if not _verified_upright(before):
            return AlignmentCorrectionResult(False, False, "unverified_upright_hold")
        try:
            moved = self.backend.adjust_pour_pose(request=request)
        except (ConnectionError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
            return AlignmentCorrectionResult(False, False, f"vla_backend_failed: {exc}")
        if moved is not True:
            return AlignmentCorrectionResult(False, False, "vla_motion_failed")
        updated = executor.update_upright_reference()
        if not updated.success or updated.state is None or not _verified_upright(updated.state):
            return AlignmentCorrectionResult(
                False, False, updated.error or "vla_reference_verification_failed"
            )
        return AlignmentCorrectionResult(True, True)


def _verified_upright(state: PourState) -> bool:
    return (state.upright is True and state.angle_deg == 0.0
            and state.grip_verified is True and state.base_stopped is True)


class AdaptivePourController:
    """Shared-controller implementation using bounded pulses and fresh readings."""

    def __init__(
        self,
        config: AdaptivePourConfig | None = None,
        *,
        aligner: ExecutorFlowAligner | None = None,
        sleep_fn: Callable[[float], None] = sleep,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config or AdaptivePourConfig()
        self.aligner = aligner
        self.sleep = sleep_fn
        self.progress = progress

    def run(
        self, task: Task, ready: PourReady, executor: PourExecutor, reader: VolumeReader
    ) -> PourResult:
        return self._run(task, ready, executor, reader, previous=None)

    def resume_from_hold(
        self,
        task: Task,
        ready: PourReady,
        executor: PourExecutor,
        reader: VolumeReader,
        previous: PourResult,
    ) -> PourResult:
        if previous.issue != "reading_unavailable" or previous.target_ml != task.target_ml:
            raise ValueError("invalid_resume")
        return self._run(task, ready, executor, reader, previous=previous)

    def _run(
        self,
        task: Task,
        ready: PourReady,
        executor: PourExecutor,
        reader: VolumeReader,
        previous: PourResult | None,
    ) -> PourResult:
        attempts = previous.attempts if previous else 0
        last_known = previous.last_known_ml if previous else 0.0
        needs_read = previous is not None

        if executor.ready != ready or ready.bottle.color != task.color:
            return PourResult(False, task.target_ml, None, attempts, "invalid_pour_handoff")

        # A probe pour adds liquid. Measure it before selecting a formal pulse.
        if previous is None and self.aligner is not None:
            try:
                aligned = self.aligner.run(executor)
            except FlowAlignmentError as exc:
                return PourResult(False, task.target_ml, None, attempts,
                                  f"flow_alignment_failed: {exc}")
            attempts += aligned.attempts
            needs_read = True

        while needs_read or attempts < self.config.max_attempts:
            state = self._state_or_stop(executor)
            if state is None:
                return PourResult(False, task.target_ml, None, attempts, "hold_changed")

            if not needs_read:
                remaining = task.target_ml - last_known
                profile = self.config.profiles[self._level(remaining)]
                attempts += 1
                speed = profile.angle_deg / profile.motion_s
                tilt = executor.tilt_to(profile.angle_deg, speed)
                if not tilt.success:
                    executor.stop()
                    return PourResult(False, task.target_ml, None, attempts,
                                      tilt.error or "tilt_failed")
                if profile.hold_s:
                    self.sleep(profile.hold_s)
                upright = executor.return_upright()
                if (not upright.success or upright.state is None
                        or upright.state.upright is not True
                        or upright.state.angle_deg != 0.0):
                    executor.stop()
                    return PourResult(False, task.target_ml, None, attempts,
                                      upright.error or "return_upright_failed")
                if self.config.settle_s:
                    self.sleep(self.config.settle_s)

            needs_read = False
            reading = self._read(reader)
            for _ in range(self.config.read_retries):
                if reading.status not in ("unreadable", "error"):
                    break
                reading = self._read(reader)

            if reading.status in ("unreadable", "error"):
                return self._verified_failure(
                    executor,
                    target_ml=task.target_ml,
                    measured_ml=None,
                    attempts=attempts,
                    error=reading.reason or reading.status,
                    issue="reading_unavailable", last_known_ml=last_known,
                )
            if reading.status in ("above_range", "below_range"):
                return self._verified_failure(
                    executor,
                    target_ml=task.target_ml,
                    measured_ml=None,
                    attempts=attempts,
                    error=reading.status,
                    issue="goal_unreached", last_known_ml=last_known,
                )
            measured = reading.volume_ml
            if measured is None:
                raise ValueError("missing_volume")
            if measured == task.target_ml:
                return PourResult(True, task.target_ml, measured, attempts)
            if measured > task.target_ml:
                return self._verified_failure(
                    executor,
                    target_ml=task.target_ml,
                    measured_ml=measured,
                    attempts=attempts,
                    error="overshoot",
                    issue="goal_unreached", last_known_ml=last_known,
                )
            if measured < last_known:
                for _ in range(self.config.read_retries):
                    reread = self._read(reader)
                    if (reread.status == "ok" and reread.volume_ml is not None
                            and reread.volume_ml >= last_known):
                        reading = reread
                        measured = reread.volume_ml
                        break
                else:
                    return self._verified_failure(
                        executor,
                        target_ml=task.target_ml,
                        measured_ml=None,
                        attempts=attempts,
                        error="non_monotonic_reading",
                        issue="reading_unavailable", last_known_ml=last_known,
                    )
                if measured > task.target_ml:
                    return self._verified_failure(
                        executor,
                        target_ml=task.target_ml,
                        measured_ml=measured,
                        attempts=attempts,
                        error="overshoot",
                        issue="goal_unreached", last_known_ml=last_known,
                    )
            last_known = measured

        return self._verified_failure(
            executor,
            target_ml=task.target_ml,
            measured_ml=last_known,
            attempts=attempts,
            error="attempt_limit",
            issue="goal_unreached", last_known_ml=last_known,
        )

    def _verified_failure(
        self,
        executor: PourExecutor,
        *,
        target_ml: float,
        measured_ml: float | None,
        attempts: int,
        error: str,
        issue: str,
        last_known_ml: float,
    ) -> PourResult:
        """Return a recoverable outcome only while the verified upright hold remains valid."""
        if self._state_or_stop(executor) is None:
            return PourResult(False, target_ml, None, attempts, "hold_changed")
        return PourResult(
            False,
            target_ml,
            measured_ml,
            attempts,
            error,
            issue=issue,
            last_known_ml=last_known_ml,
        )

    def _state_or_stop(self, executor: PourExecutor) -> PourState | None:
        try:
            state = executor.get_state()
        except Exception:
            executor.stop()
            return None
        if (state.upright is not True or state.angle_deg != 0.0
                or state.grip_verified is not True or state.base_stopped is not True):
            executor.stop()
            return None
        return state

    def _read(self, reader: VolumeReader) -> VolumeReading:
        try:
            reading = reader.read()
        except (ConnectionError, OSError, TimeoutError, ValueError) as exc:
            reading = VolumeReading("error", reason=type(exc).__name__)
        if self.progress:
            self.progress(f"reading status={reading.status} volume_ml={reading.volume_ml}")
        return reading

    def _level(self, remaining_ml: float) -> PourLevel:
        if remaining_ml <= self.config.fine_margin_ml:
            return PourLevel.FINE
        if remaining_ml <= self.config.medium_margin_ml:
            return PourLevel.MEDIUM
        return PourLevel.COARSE


class ExecutorFlowAligner:
    """Run stream alignment through the shared, handoff-bound PourExecutor."""

    def __init__(
        self,
        flow_source: FlowSource,
        probe_profile: PourProfile,
        apply_correction: Callable[[float, float], None] | None = None,
        config: FlowAlignmentConfig | None = None,
        *,
        corrector: AlignmentCorrector | None = None,
        angle_planner: SourceLevelAnglePlanner | None = None,
        sleep_fn: Callable[[float], None] = sleep,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.flow_source = flow_source
        self.probe_profile = probe_profile
        if (apply_correction is None) == (corrector is None):
            raise ValueError("provide exactly one alignment corrector")
        self.corrector = corrector or JointGainCorrector(apply_correction)  # type: ignore[arg-type]
        self.angle_planner = angle_planner
        self.config = config or FlowAlignmentConfig()
        self.sleep = sleep_fn
        self.progress = progress

    def run(self, executor: PourExecutor) -> FlowAlignmentResult:
        total_x = 0.0
        total_y = 0.0
        unreliable = 0
        last = FlowReading("unreadable", reason="not_started")
        active_profile = (
            self.angle_planner.probe_profile(self.probe_profile)
            if self.angle_planner is not None else self.probe_profile
        )
        onset_angle = None

        if not self._upright(executor):
            raise FlowAlignmentError("unverified_upright_hold")
        for attempt in range(1, self.config.max_attempts + 1):
            try:
                self.flow_source.reset()
            except (OSError, TimeoutError, ValueError) as exc:
                self._stop(executor)
                raise FlowAlignmentError(f"flow reader reset failed: {exc}") from exc

            speed = active_profile.angle_deg / active_profile.motion_s
            motion = executor.tilt_to(active_profile.angle_deg, speed)
            if not motion.success:
                self._stop(executor)
                raise FlowAlignmentError(motion.error or "probe_tilt_failed")
            if active_profile.hold_s:
                self.sleep(active_profile.hold_s)
            returned = executor.return_upright()
            if (not returned.success or returned.state is None
                    or returned.state.upright is not True):
                self._stop(executor)
                raise FlowAlignmentError(returned.error or "probe_return_failed")
            if self.config.settle_s:
                self.sleep(self.config.settle_s)

            try:
                last = self.flow_source.read()
            except (OSError, TimeoutError, ValueError) as exc:
                self._stop(executor)
                raise FlowAlignmentError(f"flow reader failed: {exc}") from exc
            if last.status == "unreadable" or last.confidence < self.config.min_confidence:
                unreliable += 1
                if unreliable > self.config.max_unreadable_retries:
                    self._stop(executor)
                    raise FlowAlignmentError("flow remained unreliable")
                continue
            unreliable = 0
            if not last.flow_detected:
                if self.angle_planner is None:
                    self._stop(executor)
                    raise FlowAlignmentError("probe produced no visible flow")
                try:
                    self.angle_planner.observe_flow(False)
                except RuntimeError as exc:
                    self._stop(executor)
                    raise FlowAlignmentError(str(exc)) from exc
                active_profile = self.angle_planner.probe_profile(self.probe_profile)
                if self.progress:
                    self.progress(
                        f"no flow at {motion.state.angle_deg if motion.state else 0:.1f} deg; "
                        f"next probe={active_profile.angle_deg:.1f} deg"
                    )
                continue
            if onset_angle is None:
                onset_angle = active_profile.angle_deg
                if self.angle_planner is not None:
                    self.angle_planner.observe_flow(True)
            if last.inside_cylinder:
                return FlowAlignmentResult(
                    attempt, total_x, total_y, last, onset_angle_deg=onset_angle
                )

            assert last.error_x_mm is not None and last.error_y_mm is not None
            step_x = self._clamp(last.error_x_mm * self.config.correction_gain)
            step_y = self._clamp(last.error_y_mm * self.config.correction_gain)
            next_x = total_x + step_x
            next_y = total_y + step_y
            if (next_x * next_x + next_y * next_y) ** 0.5 > self.config.max_total_correction_mm:
                self._stop(executor)
                raise FlowAlignmentError("maximum cumulative alignment correction exceeded")
            request = AlignmentRequest(
                ready=executor.ready,
                error_x_mm=step_x,
                error_y_mm=step_y,
                max_translation_mm=self.config.max_step_mm,
                instruction=self._instruction(step_x, step_y),
            )
            try:
                correction = self.corrector.correct(request, executor)
            except (OSError, RuntimeError, ValueError) as exc:
                self._stop(executor)
                raise FlowAlignmentError(f"alignment correction failed: {exc}") from exc
            if not correction.success or not correction.reference_updated:
                self._stop(executor)
                raise FlowAlignmentError(
                    f"alignment correction failed: {correction.error or 'unknown outcome'}"
                )
            if not self._upright(executor):
                self._stop(executor)
                raise FlowAlignmentError("hold_changed_after_correction")
            total_x, total_y = next_x, next_y
            if self.progress:
                self.progress(f"flow correction x={step_x:.1f} y={step_y:.1f} mm")

        self._stop(executor)
        raise FlowAlignmentError("flow alignment attempt limit reached")

    def _upright(self, executor: PourExecutor) -> bool:
        try:
            state = executor.get_state()
        except Exception:
            return False
        return (state.upright is True and state.angle_deg == 0.0
                and state.grip_verified is True and state.base_stopped is True)

    def _clamp(self, value: float) -> float:
        return max(-self.config.max_step_mm, min(self.config.max_step_mm, value))

    def _instruction(self, x_mm: float, y_mm: float) -> str:
        return (
            "Keep the bottle upright and keep the current gripper opening. Do not pour. "
            f"Make one small holding-hand adjustment, no more than "
            f"{self.config.max_step_mm:.1f} mm, so the liquid stream moves toward the "
            "graduated-cylinder "
            "opening. Keep the other arm, base, lift and head still. Do not intentionally "
            "change bottle orientation. Stop and hold after the adjustment. "
            f"Observed stream offset in the cylinder image frame: x={x_mm:.1f} mm, "
            f"y={y_mm:.1f} mm. The result will be verified by another short probe."
        )

    @staticmethod
    def _stop(executor: PourExecutor) -> None:
        executor.stop()


class X2PourExecutor:
    """Bind the existing X2 joint prototype to one verified controller handoff."""

    def __init__(
        self,
        session: RobotSession,
        ready: PourReady,
        pourer: X2JointPourer,
        *,
        hold_probe: Callable[[], tuple[bool, bool]],
        upright_tolerance_deg: float = 0.5,
    ) -> None:
        if (session.session_id != ready.robot.session_id
                or session.handoff_id != ready.robot.handoff_id
                or session.mode != ready.robot.mode
                or session.phase not in ("pour", "paused")):
            raise ValueError("executor_handoff_mismatch")
        control_epoch = getattr(session, "control_epoch", None)
        if type(control_epoch) is not int:
            raise ValueError("legacy_executor_requires_control_epoch")
        expected_arm = ready.arm
        if pourer.config.arm != expected_arm:
            raise ValueError("executor_arm_mismatch")
        if not isfinite(upright_tolerance_deg) or upright_tolerance_deg <= 0:
            raise ValueError("invalid_upright_tolerance")
        self.session = session
        self.ready = ready
        self.pourer = pourer
        self.hold_probe = hold_probe
        self.upright_tolerance_deg = upright_tolerance_deg
        self.control_epoch = control_epoch
        self.stopped = False

    def _bound(self, *, allow_paused: bool = False) -> bool:
        phases = ("pour", "paused") if allow_paused else ("pour",)
        return (
            not self.stopped
            and self.session.session_id == self.ready.robot.session_id
            and self.session.handoff_id == self.ready.robot.handoff_id
            and self.session.phase in phases
            and getattr(self.session, "control_epoch", None) == self.control_epoch
        )

    def get_state(self) -> PourState:
        if not self._bound(allow_paused=True):
            raise RuntimeError("executor_handoff_mismatch")
        measured = tuple(float(v) for v in self.pourer.arm.get_joint_states().position)
        index = self.pourer.config.joint_index
        delta = measured[index] - self.pourer.upright[index]
        angle = degrees(delta) * self.pourer.config.direction
        if abs(angle) <= self.upright_tolerance_deg:
            angle = 0.0
        grip_verified, base_stopped = self.hold_probe()
        return PourState(angle, angle == 0.0, grip_verified, base_stopped)

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        if (not self._bound() or not isfinite(angle_deg) or angle_deg < 0
                or not isfinite(speed_deg_s) or speed_deg_s <= 0):
            return MotionResult(False, error="invalid_tilt_or_handoff")
        before = self.get_state()
        if not before.grip_verified or not before.base_stopped:
            return MotionResult(False, error="hold_changed")
        self.pourer.pour_pulse(PourProfile(angle_deg, 0.0, max(0.05, angle_deg / speed_deg_s)))
        state = self.get_state()
        if not state.grip_verified or not state.base_stopped:
            return MotionResult(False, error="hold_changed")
        return MotionResult(True, state)

    def return_upright(self) -> MotionResult:
        if not self._bound():
            return MotionResult(False, error="executor_handoff_mismatch")
        self.pourer.return_upright()
        state = self.get_state()
        if not state.grip_verified or not state.base_stopped:
            return MotionResult(False, error="hold_changed")
        if not state.upright:
            return MotionResult(False, error="not_upright")
        return MotionResult(True, state)

    def update_upright_reference(self) -> MotionResult:
        """Adopt measured joints after an external upright VLA adjustment."""
        if not self._bound():
            return MotionResult(False, error="executor_handoff_mismatch")
        grip_verified, base_stopped = self.hold_probe()
        if not grip_verified or not base_stopped:
            return MotionResult(False, error="hold_changed")
        try:
            self.pourer.update_upright_reference()
            state = self.get_state()
        except (OSError, RuntimeError, ValueError) as exc:
            return MotionResult(False, error=f"reference_update_failed: {exc}")
        if not _verified_upright(state):
            return MotionResult(False, error="reference_update_unverified")
        return MotionResult(True, state)

    def stop(self) -> None:
        self.stopped = True
        self.pourer.clear_action_queue()
        self.pourer.hold()
        self.session.stop()
