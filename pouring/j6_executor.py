"""J6-only pulses for the pre-tilted holding arm."""

from __future__ import annotations

from math import atan2, degrees, hypot, isfinite
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from controller.adapters.stage import StageSession
from controller.types import MotionResult, PourReady, PourState
from controller.validation import validate_binding
from grab_and_move.console_feedback import CarryMonitor
from grab_and_move.pivot import J6_POUR_TILT_DEG, rotation
from pouring_api import J6Controller
from robot.errors import RobotError
from robot.feedback import hold_feedback
from robot.interfaces import ArmRobot
from robot.j6_limits import warn_pulse_drift, within_j6_return

from .integration import HoldChanged
from .robot import pour_direction
from .pulse import PulseExecutor, VolumePulse

if TYPE_CHECKING:
    from grab_and_move.pivot_control import ApproachResult


_TOL = 0.5


def _physical_hold(state, ready: PourReady) -> PourState:
    # Available with the visual route; never substitute synthetic grip feedback.
    from controller.adapters.vision import physical_hold

    return physical_hold(state, ready.robot.session_id, ready.bottle.axis_local, ready.arm)


class J6PourExecutor(PulseExecutor):
    """Use the CLI wrist displacement for the trip, or absolute tilt for legacy callers.

    The planner sees zero at the verified pulse reference. The physical hold
    monitor always checks the actual bottle tilt, including at that reference.
    """

    def __init__(self, devices: ArmRobot, ready: PourReady, result: ApproachResult,
                 wrist: J6Controller, *, relative_j6: bool = False) -> None:
        self.devices = devices
        self.ready = ready
        self.wrist = wrist
        self._direction = pour_direction(ready.arm, 5, None) if relative_j6 else None
        self._return_speed = 10.0
        self._pulse_returned = False
        self._pulse_started = False
        self._stopped = False
        self._failed = False
        if result.pose.frame != ready.arm+"_zero" or devices.mode != "live" or ready.preparation is None:
            raise ValueError("expected_live_preparation")
        self._validate()
        preview = result.preview
        self._reference = tuple(result.joints_deg)
        self._start = wrist.ready_deg
        self._sweep = getattr(result, "sweep", None) if relative_j6 else None
        self._end = self._sweep.end_j6_deg if self._sweep is not None else preview.end_j6_deg
        if (preview.problem or len(self._reference) != 6
                or not all(map(isfinite, (*self._reference, self._start, self._end,
                                          preview.start_j6_deg, preview.end_j6_deg, result.angle_deg,
                                          preview.pour_tilt_deg)))
                or abs(self._reference[5] - self._start) > 1e-6
                or abs(preview.start_j6_deg - self._start) > 1e-6 or self._start == self._end):
            raise ValueError("invalid_j6_preview")

        # J6 is the final local X rotation in arm_chain_tfs.
        self._rotation = rotation(result.pose)
        self._axis = np.asarray(ready.bottle.axis_local, dtype=float)
        if self._axis.shape != (3,) or not np.isclose(np.linalg.norm(self._axis), 1.0, atol=1e-3):
            raise ValueError("invalid_bottle_axis")
        self._initial = self._tilt(self._start)
        final = self._tilt(preview.end_j6_deg)
        self._maximum = min(final, preview.pour_tilt_deg)
        if (not isfinite(self._initial) or abs(self._initial - result.angle_deg) > _TOL
                or abs(final - preview.pour_tilt_deg) > _TOL
                or self._maximum <= self._initial):
            raise ValueError("inconsistent_bottle_axis")
        samples = np.linspace(self._start, self._end, int(abs(self._end - self._start) / _TOL) + 2)
        if not np.all(np.diff([self._tilt(j) for j in samples]) > 0):
            raise ValueError("non_monotonic_j6_preview")
        if not self.get_state().upright:
            raise ValueError("unverified_j6_reference")

    def _validate(self) -> None:
        validate_binding(StageSession(self.devices), self.ready, "pour")

    def _tilt(self, joint_deg: float) -> float:
        delta = Rotation.from_euler("x", joint_deg - self._start, degrees=True)
        x, y, z = (self._rotation * delta).apply(self._axis)
        return degrees(atan2(hypot(x, y), z))

    def _target(self, angle_deg: float) -> float:
        if self._direction is not None:
            available = self._direction * (self._end - self._start)
            target = self._start + self._direction * angle_deg
            if angle_deg <= 0 or (target - self._end) * self._direction > 0:
                reason = self._sweep.obstruction if self._sweep is not None else None
                raise ValueError(f"tilt_outside_j6_sweep requested={angle_deg:g} available={available:.2f}"
                                 + (f" {reason}" if reason else ""))
            return target
        if not self._initial < angle_deg <= self._maximum + 1e-9:
            raise ValueError("tilt_outside_j6_preview")
        lo, hi = sorted((self._start, self._end))
        return brentq(lambda j: self._tilt(j) - min(angle_deg, self._maximum), lo, hi)

    def _sample(self, stage: str = "hold_check") -> tuple[PourState, float]:
        self._validate()
        feedback = self.devices.get_state(timeout_s=1)
        self._validate()
        arm = self.ready.arm
        prefix = f"hold_changed stage={stage}"
        try:
            hold = _physical_hold(feedback, self.ready)
        except RobotError as exc:
            raise HoldChanged(f"{prefix} {exc}") from exc
        if not hold.grip_verified or not hold.base_stopped:
            raise HoldChanged(f"{prefix} grip_verified={hold.grip_verified} base_stopped={hold.base_stopped} "
                              f"{hold_feedback(feedback, arm)}")
        monitor = self.wrist.carry_monitor
        if isinstance(monitor, CarryMonitor):
            try:
                monitor.feedback(feedback)
            except RobotError as exc:
                raise HoldChanged(f"{prefix} {exc} {hold_feedback(feedback, arm)}") from exc
        else:
            baseline = self.ready.preparation.opening_rad
            drift = abs(feedback.grippers[arm].opening_rad - baseline)
            if not drift <= .04:
                raise HoldChanged(f"{prefix} gripper=FAILED baseline={baseline:.8g} drift={drift:.8g} "
                                  f"limit=0.04 rad {hold_feedback(feedback, arm)}")
        q = tuple(map(degrees, feedback.arms[self.ready.arm].positions_rad))
        if len(q) != 6 or not all(map(isfinite, q)):
            raise RuntimeError("arm_reference_changed")
        if self._pulse_started:
            warn_pulse_drift(q, self._reference, stage=stage)
        elif any(abs(a - b) > _TOL for a, b in zip(q[:5], self._reference[:5])):
            raise RuntimeError("arm_reference_changed")
        lo, hi = sorted((self._start, self._end))
        returned = self._pulse_returned and within_j6_return(q[5] - self._start)
        if ((not returned and not lo - _TOL <= q[5] <= hi + _TOL)
                or abs(self._tilt(q[5]) - hold.angle_deg) > _TOL):
            raise RuntimeError("inconsistent_j6_feedback")
        if self._pulse_returned:
            home = (returned and within_j6_return(hold.angle_deg - self._initial)
                    and hold.angle_deg < J6_POUR_TILT_DEG)
        else:
            home = abs(q[5] - self._start) <= _TOL and abs(hold.angle_deg - self._initial) <= _TOL
        angle = (q[5] - self._start) * self._direction if self._direction is not None else hold.angle_deg
        state = PourState(0.0 if home else angle, home, hold.grip_verified, hold.base_stopped)
        return state, q[5]

    def get_state(self) -> PourState:
        return self._sample()[0]

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        return self._move(angle_deg, speed_deg_s)

    def return_upright(self) -> MotionResult:
        return self._move(0.0, self._return_speed)

    def volume_pulse(self, pulse: VolumePulse, sleep) -> MotionResult:
        if self._direction is None:
            return pulse.standard(self, sleep)
        motion = self._move(pulse.command_deg, pulse.speed, pulse=pulse)
        if not motion.success:
            return motion
        if pulse.profile.hold_s:
            sleep(pulse.profile.hold_s)
        return self._move(0., self._return_speed, pulse=pulse)

    def _move(self, angle: float, speed: float, *, pulse: VolumePulse | None = None) -> MotionResult:
        try:
            if self._failed or self._stopped:
                raise RuntimeError("j6_executor_inactive")
            if not isfinite(angle) or not isfinite(speed) or not 5 <= speed <= 20:
                raise ValueError("invalid_tilt_or_speed")
            self._pulse_started = pulse is not None
            before, current = self._sample("before_return" if angle == 0 else "before_tilt")
            target = self._start if angle == 0 else self._target(angle)
            if angle and (not before.upright or abs(target - self._start) <= _TOL):
                raise ValueError("invalid_pulse_start_or_displacement")
            if angle and self._direction is not None:
                # The CLI uses the same nominal motion time in both directions.
                self._return_speed = speed
            elif angle:
                # Match the requested mean bottle speed on this arc, without
                # exceeding the wrist's speed ceiling. Return speed is joint-space.
                ratio = abs(target - self._start) / (angle - self._initial)
                speed = min(20., speed * max(1., ratio))
            self._validate()
            if angle == 0:
                future = self.wrist.return_to_ready(speed)
            elif pulse is not None:
                future = self.wrist.rotate_j6_to(target, speed, pulse_outbound=True)
            else:
                future = self.wrist.rotate_j6_to(target, speed)
            receipt = future.result(timeout=abs(target - current) / speed + 15)
            if not abs(receipt.target_deg - target) <= 1e-6:
                raise RuntimeError("unverified_j6_receipt")
            deferred = pulse is not None and angle != 0
            self._pulse_returned = pulse is not None and angle == 0
            error = receipt.actual_deg - target
            verified = within_j6_return(error) if self._pulse_returned else abs(error) <= _TOL
            if not deferred and not verified:
                raise RuntimeError("unverified_j6_receipt")
            after, actual = self._sample("after_return" if angle == 0 else "after_tilt")
            if pulse is not None:
                if not abs(actual - receipt.actual_deg) <= _TOL:
                    raise RuntimeError("inconsistent_j6_receipt")
                if angle:
                    pulse.start_deg = (receipt.start_deg - self._start) * self._direction
                for q in (current, receipt.start_deg, receipt.peak_deg, receipt.actual_deg, actual):
                    if q is not None:
                        pulse.observe((q - self._start) * self._direction)
            if not deferred and (after.upright != (angle == 0) or abs(after.angle_deg - angle) > _TOL
                                 or (angle != 0 and abs(actual - target) > _TOL)):
                raise RuntimeError("unverified_j6_motion")
            return MotionResult(True, after)
        except (Exception, KeyboardInterrupt) as exc:
            # The pulse controller owns the stop. Never retry an ambiguous move.
            self._failed = True
            message = str(exc) or type(exc).__name__
            if isinstance(exc, RobotError):
                message += " action=return" if angle == 0 else " action=tilt"
            return MotionResult(False, error=message)

    def stop(self) -> None:
        if not self._stopped:
            self._validate()
            self._stopped = True
            self.devices.stop()
