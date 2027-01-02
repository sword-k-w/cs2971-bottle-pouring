"""Adapters that implement the shared controller pouring contracts."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from math import degrees, isfinite
from time import sleep
from typing import NoReturn, Protocol

from controller.interfaces import (
    PourExecutor,
    PourStopError,
    RobotSession,
    VolumeReader,
)
from controller.types import (
    MotionResult,
    PourReady,
    PourResult,
    PourState,
    Task,
    VolumeReading,
    volume_status,
)

from robot.j6_limits import within_j6_return

from .controller import DEFAULT_PROFILES, PourLevel, PourProfile
from .flow_alignment import (
    FlowAlignmentConfig,
    FlowAlignmentError,
    FlowAlignmentResult,
    FlowSource,
    read_probe,
)
from .robot import X2_RPC_TIMEOUT_S, X2JointPourer
from .pulse import PulseExecutor, VolumePulse
from .source_level import FixedStartAnglePlanner, SourceLevelAnglePlanner
from .spill import SpillMonitor
from .standalone_motion import describe_failure, request_hold


class HoldChanged(RuntimeError):
    """A failed hold check with the evidence from that same sample."""


@dataclass(frozen=True)
class X2HoldSample:
    baseline: float
    current: float
    drift_limit: float
    velocity: tuple[float, float, float]

    def check(self, stage: str, arm: str, j6_deg: float | None) -> tuple[bool, bool]:
        drift = abs(self.current - self.baseline)
        grip = drift <= self.drift_limit
        limit = 1e-3
        stopped = all(abs(value) <= limit for value in self.velocity)
        if not grip or not stopped:
            vx, vy, wz = self.velocity
            joint = "unknown" if j6_deg is None else f"{j6_deg:.4f}°"
            source = "last_J6" if stage == "before_return" else "J6"
            raise HoldChanged(
                f"hold_changed stage={stage} arm={arm} {source}={joint} "
                f"gripper={'OK' if grip else 'FAILED'} baseline={self.baseline:.8g} "
                f"current={self.current:.8g} drift={drift:.8g} limit={self.drift_limit:g} "
                f"chassis={'OK' if stopped else 'FAILED'} vx={vx:.8g} vy={vy:.8g} m/s "
                f"wz={wz:.8g} rad/s limit={limit:g}"
            )
        return grip, stopped


@dataclass(frozen=True)
class AdaptivePourConfig:
    """Bounded stop-and-measure policy settings."""

    fine_margin_ml: float = 2.0
    medium_margin_ml: float = 8.0
    settle_s: float = 2.0
    max_attempts: int = 100
    read_retries: int = 1
    no_change_angle_step_deg: float = 0.1
    max_angle_deg: float = 35.0
    no_change_delta_ml: float = 0.0
    profiles: dict[PourLevel, PourProfile] = field(
        default_factory=lambda: dict(DEFAULT_PROFILES)
    )
    retry_read_errors: bool = True
    tolerate_pulse_regression: bool = False

    def __post_init__(self) -> None:
        if not 0 < self.fine_margin_ml < self.medium_margin_ml:
            raise ValueError("expected 0 < fine_margin_ml < medium_margin_ml")
        if (self.settle_s < 0 or self.max_attempts <= 0 or self.read_retries < 0
                or self.no_change_angle_step_deg < 0 or self.max_angle_deg <= 0
                or self.no_change_delta_ml < 0):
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
    # "Upright" is the executor's measured reference pose, not necessarily a
    # world-vertical pose. The bottle may be pre-positioned at a non-zero
    # global orientation before pouring starts.
    return (state.upright is True and state.angle_deg == 0.0
            and state.grip_verified is True and state.base_stopped is True)


def _hold_error(executor: PourExecutor, reason: str = "hold_changed") -> str | None:
    try:
        state = executor.get_state()
        if not state.upright or state.angle_deg != 0.0:
            return f"{reason} stage=hold_check upright={state.upright} angle_deg={state.angle_deg:.4f}"
        return None if _verified_upright(state) else reason
    except HoldChanged as exc:
        return str(exc)
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - unknown feedback requires stop
        return f"{reason}: {describe_failure(exc)}"


def _return_after_hold(
    executor: PourExecutor, hold_s: float, sleep_fn: Callable[[float], None],
) -> MotionResult:
    if isinstance(executor, X2PourExecutor):
        return executor.return_upright(hold_s=hold_s, sleep_fn=sleep_fn)
    if hold_s:
        sleep_fn(hold_s)
    return executor.return_upright()


class AdaptivePourController:
    """Shared-controller implementation using bounded pulses and fresh readings."""

    def __init__(
        self,
        config: AdaptivePourConfig | None = None,
        *,
        aligner: ExecutorFlowAligner | None = None,
        onset_searcher: VolumeAngleSearcher | None = None,
        spill: SpillMonitor | None = None,
        sleep_fn: Callable[[float], None] = sleep,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config or AdaptivePourConfig()
        self.aligner = aligner
        self.onset_searcher = onset_searcher
        self.spill = spill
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
        last_reading = previous.last_known_ml if previous else None
        needs_read = previous is not None
        no_change_offset_deg = 0.0
        retry: VolumePulse | None = None

        if executor.ready != ready or ready.bottle.color != task.color:
            return PourResult(False, task.target_ml, None, attempts, "invalid_pour_handoff")

        # A probe pour adds liquid. Measure it before selecting a formal pulse.
        if previous is None and self.onset_searcher is not None:
            try:
                if isinstance(self.onset_searcher, VolumeAngleSearcher):
                    searched = self.onset_searcher.run(executor, reader, target_ml=task.target_ml, spill=self.spill)
                else:
                    searched = self.onset_searcher.run(executor, reader)
            except VolumeAngleSearchError as exc:
                total_attempts = attempts + exc.attempts
                failure = PourResult(
                    False, task.target_ml, None, total_attempts,
                    str(exc), issue=exc.issue if total_attempts else None,
                    last_known_ml=exc.last_known_ml,
                )
                if exc.stop_error is not None:
                    raise PourStopError(failure, exc.stop_error) from exc
                return failure
            attempts += searched.attempts
            if isinstance(searched, VolumeAngleSearchResult):
                if not attempts:
                    # An already full cylinder cannot count as a completed pour.
                    return PourResult(False, task.target_ml, searched.detected_ml, 0,
                                      "baseline_at_stop_threshold")
                # Do not restart pouring after a lower confirmation reading.
                last_known = searched.detected_ml
                last_reading = searched.detected_ml
            needs_read = True
        elif previous is None and self.aligner is not None:
            try:
                aligned = self.aligner.run(executor)
            except FlowAlignmentError as exc:
                result = PourResult(False, task.target_ml, None, attempts + exc.attempts,
                                    f"flow_alignment_failed: {exc}")
                if exc.stop_error is not None:
                    raise PourStopError(result, exc.stop_error) from exc
                return result
            attempts += aligned.attempts
            needs_read = True

        while needs_read or attempts < self.config.max_attempts:
            if error := _hold_error(executor):
                return self._stop_failed(executor, task.target_ml, attempts, error, last_reading)

            pulse_sent = False
            review_pending = False
            if not needs_read:
                remaining = task.target_ml - last_known
                base_profile = self.config.profiles[self._level(remaining)]
                angle = min(
                    self.config.max_angle_deg,
                    base_profile.angle_deg + no_change_offset_deg,
                )
                if angle <= 0:
                    return self._verified_failure(
                        executor, target_ml=task.target_ml, measured_ml=last_known,
                        attempts=attempts, error="invalid_pour_angle",
                        issue="goal_unreached", last_known_ml=last_known,
                    )
                pulse = retry or VolumePulse(PourProfile(angle, base_profile.hold_s, base_profile.motion_s))
                if self.spill:
                    try:
                        pulse = self.spill.before(executor, pulse, limit_deg=self.config.max_angle_deg)
                        no_change_offset_deg = max(0., pulse.profile.angle_deg - base_profile.angle_deg)
                    except Exception as exc:
                        return self._stop_failed(executor, task.target_ml, attempts,
                                                 f"spill_prepare_failed: {exc}", last_reading)
                attempts += 1
                if self.progress:
                    self.progress(f"pour attempt={attempts} angle_deg={pulse.command_deg:g} {pulse.describe()}")
                if isinstance(self.onset_searcher, VolumeAngleSearcher):
                    upright = pulse.run(executor, self.sleep)
                else:
                    tilt = executor.tilt_to(pulse.command_deg, pulse.speed)
                    if not tilt.success:
                        return self._stop_failed(
                            executor, task.target_ml, attempts, tilt.error or "tilt_failed", last_reading,
                        )
                    upright = _return_after_hold(executor, pulse.profile.hold_s, self.sleep)
                pulse_sent = True
                if (not upright.success or upright.state is None
                        or not _verified_upright(upright.state)):
                    return self._stop_failed(
                        executor, task.target_ml, attempts, upright.error or "return_upright_failed", last_reading,
                    )
                try:
                    retry = pulse.after_return(self.config.max_angle_deg, self.progress)
                except ValueError as exc:
                    return self._stop_failed(executor, task.target_ml, attempts, str(exc), last_reading)
                if self.config.settle_s:
                    self.sleep(self.config.settle_s)
                if self.spill:
                    try:
                        review_pending = self.spill.after(executor, pulse)
                    except Exception as exc:
                        return self._stop_failed(executor, task.target_ml, attempts,
                                                 f"spill_check_failed: {exc}", last_reading)

            needs_read = False
            # All samples, including corrections, follow the same terminal checks.
            regressed = False
            for _ in range(self.config.read_retries + 1):
                reading = self._read(reader)
                if reading.status == "error" and not self.config.retry_read_errors:
                    return self._verified_failure(
                        executor, target_ml=task.target_ml, measured_ml=None, attempts=attempts,
                        error=reading.reason or reading.status, issue="reading_unavailable",
                        last_known_ml=last_known,
                    )
                if reading.status in ("above_range", "below_range"):
                    break
                if reading.status == "ok" and reading.volume_ml is not None:
                    if (last_known is None or reading.volume_ml >= last_known
                            or (pulse_sent and self.config.tolerate_pulse_regression)):
                        break
                    regressed = True
            else:
                return self._verified_failure(
                    executor,
                    target_ml=task.target_ml,
                    measured_ml=None,
                    attempts=attempts,
                    error="non_monotonic_reading" if regressed
                    else reading.reason or reading.status,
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
            last_reading = measured
            status = volume_status(task.target_ml, measured)
            if status == "reached":
                return PourResult(True, task.target_ml, measured, attempts)
            if status == "over":
                return self._verified_failure(
                    executor,
                    target_ml=task.target_ml,
                    measured_ml=measured,
                    attempts=attempts,
                    error="overshoot",
                    issue="goal_unreached", last_known_ml=last_known,
                )
            effective_measured = max(last_known, measured) if last_known is not None else measured
            poured_delta = measured - last_known if last_known is not None else 0.0
            if retry is not None and poured_delta < 0:
                return self._stop_failed(executor, task.target_ml, attempts,
                                         "j6_correction_reading_regressed", last_reading)
            if review_pending:
                # Neither a miss nor an inconclusive image warrants stacking
                # tracking compensation or the normal no-flow increment.
                retry = None
                no_change_offset_deg = 0.
                last_known = effective_measured
                continue
            if retry is not None:
                # A new dose needs a fresh reading. Never stack the policy's
                # no-flow increment on top of the tracking correction.
                last_known = effective_measured
                continue
            if pulse_sent and poured_delta <= self.config.no_change_delta_ml:
                next_offset = no_change_offset_deg + self.config.no_change_angle_step_deg
                next_level_profile = self.config.profiles[
                    self._level(task.target_ml - effective_measured)
                ]
                if (self.config.no_change_angle_step_deg == 0
                        or next_level_profile.angle_deg + next_offset > self.config.max_angle_deg):
                    return self._verified_failure(
                        executor,
                        target_ml=task.target_ml,
                        measured_ml=effective_measured,
                        attempts=attempts,
                        error="no_volume_change_at_max_angle",
                        issue="goal_unreached", last_known_ml=measured,
                    )
                no_change_offset_deg = next_offset
                if self.progress:
                    self.progress(
                        f"no measurable volume increase; next pulse angle="
                        f"{next_level_profile.angle_deg + no_change_offset_deg:.1f} deg"
                    )
            elif pulse_sent:
                no_change_offset_deg = 0.0
            last_known = effective_measured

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
        last_known_ml: float | None,
    ) -> PourResult:
        """Return a recoverable outcome only while the verified upright hold remains valid."""
        if hold_error := _hold_error(executor):
            return self._stop_failed(executor, target_ml, attempts, hold_error, last_known_ml)
        return PourResult(
            False,
            target_ml,
            measured_ml,
            attempts,
            error,
            issue=issue,
            last_known_ml=last_known_ml,
        )

    @staticmethod
    def _stop_failed(
        executor: PourExecutor, target_ml: float, attempts: int, error: str, last_known_ml: float | None,
    ) -> PourResult:
        result = PourResult(False, target_ml, None, attempts, error, last_known_ml=last_known_ml)
        try:
            executor.stop()
        except Exception as exc:
            raise PourStopError(result, exc) from exc
        return result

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
        angle_planner: SourceLevelAnglePlanner | FixedStartAnglePlanner | None = None,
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
        self._attempts = 0
        try:
            return self._align(executor)
        except (Exception, KeyboardInterrupt) as exc:
            # An SDK call, operator interruption or VLA adjustment can fail
            # outside the normal MotionResult path.
            failure = (exc if isinstance(exc, FlowAlignmentError)
                       else FlowAlignmentError(describe_failure(exc)))
            failure.attempts = self._attempts
            try:
                executor.stop()
            except Exception as stop_error:  # noqa: BLE001 - preserve both failures for the owner
                failure.stop_error = stop_error
            if failure is exc:
                raise
            raise failure from exc

    def _align(self, executor: PourExecutor) -> FlowAlignmentResult:
        total_x = 0.0
        total_y = 0.0
        active_profile = (
            self.angle_planner.probe_profile(self.probe_profile)
            if self.angle_planner is not None else self.probe_profile
        )
        onset_angle = None

        if error := _hold_error(executor, "unverified_upright_hold"):
            raise FlowAlignmentError(error)
        for attempt in range(1, self.config.max_attempts + 1):
            try:
                self.flow_source.reset()
            except (OSError, TimeoutError, ValueError) as exc:
                raise FlowAlignmentError(f"flow reader reset failed: {exc}") from exc

            speed = active_profile.angle_deg / active_profile.motion_s
            self._attempts = attempt
            motion = executor.tilt_to(active_profile.angle_deg, speed)
            if not motion.success:
                raise FlowAlignmentError(motion.error or "probe_tilt_failed")
            returned = _return_after_hold(executor, active_profile.hold_s, self.sleep)
            if (not returned.success or returned.state is None
                    or not _verified_upright(returned.state)):
                raise FlowAlignmentError(returned.error or "probe_return_failed")
            if self.config.settle_s:
                self.sleep(self.config.settle_s)

            last = read_probe(self.flow_source, self.config)
            if not last.flow_detected:
                if self.angle_planner is None:
                    raise FlowAlignmentError("probe produced no visible flow")
                try:
                    self.angle_planner.observe_flow(False)
                except RuntimeError as exc:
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
                raise FlowAlignmentError(f"alignment correction failed: {exc}") from exc
            if not correction.success or not correction.reference_updated:
                raise FlowAlignmentError(
                    f"alignment correction failed: {correction.error or 'unknown outcome'}"
                )
            if error := _hold_error(executor, "hold_changed_after_correction"):
                raise FlowAlignmentError(error)
            total_x, total_y = next_x, next_y
            if self.progress:
                self.progress(f"flow correction x={step_x:.1f} y={step_y:.1f} mm")

        raise FlowAlignmentError("flow alignment attempt limit reached")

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


@dataclass(frozen=True)
class VolumeAngleSearchConfig:
    detectable_delta_ml: float = 0.5
    max_attempts: int = 100
    read_retries: int = 2
    settle_s: float = 2.0
    poll_interval_s: float = 0.5
    empty_baseline_zero: bool = False

    def __post_init__(self) -> None:
        if (not isfinite(self.detectable_delta_ml) or self.detectable_delta_ml <= 0
                or self.max_attempts <= 0 or self.read_retries < 0
                or self.settle_s < 0 or self.poll_interval_s < 0):
            raise ValueError("invalid volume angle search limits")


@dataclass(frozen=True)
class VolumeAngleSearchResult:
    attempts: int
    onset_angle_deg: float
    baseline_ml: float
    detected_ml: float


class VolumeAngleSearchError(RuntimeError):
    def __init__(
        self, message: str, *, attempts: int, issue: str | None = "reading_unavailable",
        last_known_ml: float | None = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.issue = issue
        self.last_known_ml = last_known_ml
        self.stop_error: Exception | None = None


class VolumeAngleSearcher:
    """Find an angle that produces a measurable increase in the cylinder reading."""

    def __init__(
        self,
        angle_planner: SourceLevelAnglePlanner | FixedStartAnglePlanner,
        probe_profile: PourProfile,
        config: VolumeAngleSearchConfig | None = None,
        *,
        sleep_fn: Callable[[float], None] = sleep,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.angle_planner = angle_planner
        self.probe_profile = probe_profile
        self.config = config or VolumeAngleSearchConfig()
        self.sleep = sleep_fn
        self.progress = progress

    def run(self, executor: PourExecutor, reader: VolumeReader, *,
            target_ml: float | None = None, spill: SpillMonitor | None = None) -> VolumeAngleSearchResult:
        self._require_hold(executor, attempts=0, last_known=None)
        baseline = self._read_valid(reader, attempts=0, last_known=None)
        initial_baseline = baseline
        if target_ml is not None and volume_status(target_ml, baseline) != "under":
            return VolumeAngleSearchResult(0, self.probe_profile.angle_deg, baseline, baseline)
        retry = None
        for attempt in range(1, self.config.max_attempts + 1):
            pulse = retry or VolumePulse(self.angle_planner.probe_profile(self.probe_profile))
            if spill:
                try:
                    pulse = spill.before(executor, pulse, limit_deg=self.angle_planner.max_angle_deg)
                    self.angle_planner.search_base_deg = pulse.profile.angle_deg
                except Exception as exc:
                    self._fail_motion(executor, f"spill_prepare_failed: {exc}", attempt - 1, baseline)
            profile = pulse.profile
            if self.progress:
                self.progress(f"pour probe={attempt} {pulse.describe()}")
            upright = pulse.run(executor, self.sleep)
            if (not upright.success or upright.state is None
                    or not _verified_upright(upright.state)):
                self._fail_motion(executor, upright.error or "probe_return_failed", attempt, baseline)
            try:
                retry = pulse.after_return(self.angle_planner.max_angle_deg, self.progress)
            except ValueError as exc:
                self._fail_motion(executor, str(exc), attempt, baseline)
            self._require_hold(executor, attempts=attempt, last_known=baseline)
            self.sleep(self.config.settle_s)
            try:
                review_pending = spill is not None and spill.after(executor, pulse)
            except Exception as exc:
                self._fail_motion(executor, f"spill_check_failed: {exc}", attempt, baseline)
            measured = self._read_valid(reader, attempts=attempt, last_known=baseline)
            delta = measured - initial_baseline
            if self.progress:
                self.progress(
                    f"volume probe {attempt}/{self.config.max_attempts}: "
                    f"angle={profile.angle_deg:.1f} deg, baseline={initial_baseline:.1f} ml, "
                    f"reading={measured:.1f} ml, delta={delta:.1f} ml"
                )
            if target_ml is not None and volume_status(target_ml, measured) != "under":
                return VolumeAngleSearchResult(attempt, profile.angle_deg, initial_baseline, measured)
            if review_pending or retry is not None:
                if retry is not None and measured < baseline:
                    self._fail_motion(executor, "j6_correction_reading_regressed", attempt, measured)
                if review_pending:
                    retry = None
                baseline = measured
                continue
            if delta >= self.config.detectable_delta_ml:
                self.angle_planner.observe_flow(True)
                return VolumeAngleSearchResult(
                    attempt, profile.angle_deg, initial_baseline, measured
                )
            try:
                self.angle_planner.observe_flow(False)
            except RuntimeError as exc:
                raise VolumeAngleSearchError(
                    str(exc), attempts=attempt, issue="goal_unreached", last_known_ml=measured,
                ) from exc
            baseline = measured
        raise VolumeAngleSearchError(
            "volume onset search attempt limit reached", attempts=self.config.max_attempts,
            issue="goal_unreached", last_known_ml=baseline,
        )

    @staticmethod
    def _fail_motion(executor: PourExecutor, error: str, attempt: int,
                     baseline: float | None) -> NoReturn:
        failure = VolumeAngleSearchError(error, attempts=attempt, issue=None, last_known_ml=baseline)
        try:
            executor.stop()
        except Exception as exc:
            # The shared console may already have revoked this grant.
            failure.stop_error = exc
        raise failure

    def _read_valid(
        self, reader: VolumeReader, *, attempts: int, last_known: float | None,
    ) -> float:
        last_reason = "volume_unavailable"
        for retry in range(self.config.read_retries + 1):
            try:
                reading = reader.read()
            except (ConnectionError, OSError, TimeoutError, ValueError) as exc:
                reading = VolumeReading("error", reason=type(exc).__name__)
            if reading.status == "ok" and reading.volume_ml is not None:
                return reading.volume_ml
            else:
                last_reason = reading.reason or reading.status
                empty_baseline_status = (
                    reading.status == "below_range"
                    or (
                        reading.status == "unreadable"
                        and reading.reason == "meniscus_not_visible"
                    )
                )
                if (self.config.empty_baseline_zero and empty_baseline_status
                        and (last_known is None or last_known == 0.0)):
                    return 0.0
            if retry < self.config.read_retries:
                self.sleep(self.config.poll_interval_s)
        raise VolumeAngleSearchError(
            f"volume reading unavailable during angle search: {last_reason}",
            attempts=attempts, issue="reading_unavailable", last_known_ml=last_known,
        )

    @staticmethod
    def _require_hold(
        executor: PourExecutor, *, attempts: int, last_known: float | None,
    ) -> None:
        try:
            state = executor.get_state()
        except HoldChanged as exc:
            VolumeAngleSearcher._fail_motion(executor, str(exc), attempts, last_known)
        except Exception as exc:
            VolumeAngleSearcher._fail_motion(executor, f"hold_feedback_failed: {exc}", attempts, last_known)
        if not _verified_upright(state):
            detail = (f"hold_changed stage=hold_check upright={state.upright} angle_deg={state.angle_deg:.4f} "
                      f"grip_verified={state.grip_verified} base_stopped={state.base_stopped}")
            VolumeAngleSearcher._fail_motion(executor, detail, attempts, last_known)


class X2PourExecutor(PulseExecutor):
    """Bind the existing X2 joint prototype to one verified controller handoff."""

    def __init__(
        self,
        session: RobotSession,
        ready: PourReady,
        pourer: X2JointPourer,
        *,
        hold_probe: Callable[[], X2HoldSample | tuple[bool, bool]],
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
        self._last_j6_deg: float | None = None
        self._last_probe_s = 0.0
        self.upright_tolerance_deg = upright_tolerance_deg
        self.control_epoch = control_epoch
        self.stopped = False

    def _bound(self, *, allow_paused: bool = False) -> bool:
        phases = ("pour", "paused") if allow_paused else ("pour",)
        return (
            not self.stopped
            and self.session.session_id == self.ready.robot.session_id
            and self.session.handoff_id == self.ready.robot.handoff_id
            and self.session.mode == self.ready.robot.mode
            and self.session.phase in phases
            and getattr(self.session, "control_epoch", None) == self.control_epoch
        )

    def _probe(self, stage: str) -> tuple[bool, bool]:
        sample = self.hold_probe()
        if isinstance(sample, X2HoldSample):
            return sample.check(stage, self.ready.arm, self._last_j6_deg)
        return sample

    def _sample(
        self, measured: tuple[float, ...] | None = None, *, stage: str = "hold_check",
    ) -> tuple[PourState, tuple[float, ...]]:
        if not self._bound(allow_paused=True):
            raise RuntimeError("executor_handoff_mismatch")
        if measured is None:
            sample = self.pourer.arm.get_joint_states(timeout=X2_RPC_TIMEOUT_S)
            measured = tuple(float(v) for v in sample.position)
        if len(measured) != 6 or not all(isfinite(v) for v in measured):
            raise ValueError("invalid_joint_feedback")
        index = self.pourer.config.joint_index
        delta = measured[index] - self.pourer.upright[index]
        angle = degrees(delta) * self.pourer.config.direction
        if (abs(angle) <= self.upright_tolerance_deg
                or (index == 5 and self.pourer.pulse_returned is True and within_j6_return(angle))):
            angle = 0.0
        self._last_j6_deg = degrees(measured[5])
        started = time.monotonic()
        grip_verified, base_stopped = self._probe(stage)
        self._last_probe_s = time.monotonic() - started
        if not self._bound(allow_paused=True):
            raise RuntimeError("executor_handoff_mismatch")
        return PourState(angle, angle == 0.0, grip_verified, base_stopped), measured

    def get_state(self) -> PourState:
        return self._sample()[0]

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        if (not self._bound() or not isfinite(angle_deg) or not 0 <= angle_deg <= 180
                or not isfinite(speed_deg_s) or speed_deg_s <= 0):
            return MotionResult(False, error="invalid_tilt_or_handoff")
        if angle_deg == 0:
            return self.return_upright()
        profile = PourProfile(angle_deg, 0.0, max(0.05, angle_deg / speed_deg_s))
        return self._move(lambda: self.pourer.pour_pulse(profile), angle_deg)

    def return_upright(
        self, *, hold_s: float = 0.0, sleep_fn: Callable[[float], None] = sleep,
    ) -> MotionResult:
        return self._move(self.pourer.return_upright, 0.0, hold_s=hold_s, sleep_fn=sleep_fn)

    def volume_pulse(self, pulse: VolumePulse, sleep: Callable[[float], None]) -> MotionResult:
        if self.pourer.config.joint_index != 5:
            motion = self.tilt_to(pulse.command_deg, pulse.speed)
            return _return_after_hold(self, pulse.profile.hold_s, sleep) if motion.success else motion
        if not (0 < pulse.command_deg <= 180 and isfinite(pulse.speed) and pulse.speed > 0):
            return MotionResult(False, error="invalid_tilt_or_handoff")
        profile = PourProfile(pulse.command_deg, 0., max(.05, pulse.profile.motion_s))
        motion = self._move(lambda: self.pourer.pour_pulse(profile, pulse=pulse),
                            pulse.command_deg, defer_peak=True)
        if not motion.success:
            return motion
        pulse.observe(motion.state.angle_deg)
        return self._move(lambda: self.pourer.return_upright(pulse=pulse), 0.,
                          hold_s=pulse.profile.hold_s, sleep_fn=sleep)

    def _move(
        self, dispatch: Callable[[], tuple[float, ...] | None], target: float,
        *, hold_s: float = 0.0, sleep_fn: Callable[[float], None] = sleep,
        defer_peak: bool = False,
    ) -> MotionResult:
        if not self._bound():
            return MotionResult(False, error="executor_handoff_mismatch")
        try:
            if target == 0:
                # Schedule the fresh grip/base check near the end of the hold.
                # The last probe estimates latency only, never the current state.
                window = min(self._last_probe_s, hold_s)
                if hold_s > window:
                    sleep_fn(hold_s - window)
                if not self._bound():
                    return MotionResult(False, error="executor_handoff_mismatch")
                started = time.monotonic()
                grip, stopped = self._probe("before_return")
                remaining = window - (time.monotonic() - started)
                if grip is True and stopped is True and remaining > 0:
                    sleep_fn(remaining)
            else:
                before, _ = self._sample(stage="before_tilt")
                grip, stopped = before.grip_verified, before.base_stopped
            if grip is not True or stopped is not True:
                stage = "before_return" if target == 0 else "before_tilt"
                return MotionResult(False, error=f"hold_changed stage={stage} grip_verified={grip} "
                                                 f"base_stopped={stopped}")
            if not self._bound():
                return MotionResult(False, error="executor_handoff_mismatch")
            # Use the very sample that verified all six joints. Older adapters
            # with no returned sample still require a fresh feedback read.
            measured = dispatch()
            state, _ = self._sample(measured if isinstance(measured, tuple) else None,
                                    stage="after_return" if target == 0 else "after_tilt")
        except HoldChanged as exc:
            return MotionResult(False, error=str(exc))
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - SDK transport boundary
            return MotionResult(False, error=f"joint_motion_failed: {describe_failure(exc)}")
        if state.grip_verified is not True or state.base_stopped is not True:
            stage = "after_return" if target == 0 else "after_tilt"
            return MotionResult(False, error=f"hold_changed stage={stage} grip_verified={state.grip_verified} "
                                             f"base_stopped={state.base_stopped}")
        if not defer_peak and abs(state.angle_deg - target) > self.upright_tolerance_deg:
            return MotionResult(False, error="target_angle_unverified")
        return MotionResult(True, state)

    def update_upright_reference(self, *, expected_deg: tuple[float, ...] | None = None) -> MotionResult:
        """Check the previous joint reference before adopting this same sample."""
        if not self._bound():
            return MotionResult(False, error="executor_handoff_mismatch")
        try:
            state, measured = self._sample()
            if not _verified_upright(state) or not self._bound():
                return MotionResult(False, error="reference_update_unverified")
            if expected_deg is not None and not all(
                abs(degrees(q) - target) <= .5 for q, target in zip(measured, expected_deg, strict=True)
            ):
                return MotionResult(False, error="visual_reference_mismatch")
            self.pourer.update_upright_reference(measured)
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - SDK transport boundary
            return MotionResult(False, error=f"reference_update_failed: {describe_failure(exc)}")
        return MotionResult(True, state)

    def stop(self) -> None:
        if self.stopped:
            return
        if not self._bound(allow_paused=True):
            raise RuntimeError("executor_handoff_mismatch")
        self.stopped = True
        errors = []
        try:
            if self.session.phase == "pour":
                errors = request_hold(self.pourer)
        finally:
            try:
                self.session.stop()
            except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - report every stop failure
                errors.append(f"session.stop: {describe_failure(exc)}")
        if errors:
            raise RuntimeError(", ".join(errors))
