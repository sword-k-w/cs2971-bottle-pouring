"""Run the team's visual pick, place and approach drivers on an existing X1 lease."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import degrees, radians
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from grab_and_move import ConfirmationFree, GPTPlacePlanner, HeldBottle
from grab_and_move.console_feedback import SITE_WARNINGS, CarryMonitor, holding_opening
from grab_and_move.pick_gpt import POSITION_SIDES, gpt_pose_planner, tray_side
from grab_and_move.place import original_target
from grab_and_move.place_gpt import references
from grab_and_move.test.live_pick import (
    DEFAULT_CALIBRATION_DIR,
    position_calibration,
    run_pick,
)
from grab_and_move.test.live_place import run_place
from grab_and_move.test.pick_console import (
    CAMERAS,
    REQUIRED,
    PickHTTP,
    _retry_link,
    opening,
    require,
    site_warnings,
    stationary,
)
from pouring.arm_executor import ArmRobotPourExecutor
from robot.errors import RobotError, StopUnconfirmed
from robot.feedback import hold_feedback
from robot.interfaces import ArmRobot, Robot, RobotView
from robot.j6_limits import warn_pulse_drift, within_j6_return
from robot.supervision import SupervisionPolicy
from robot.x1_console import X1VisionConsole

from ..interfaces import HoldReport
from ..types import Color, J6Preparation, MotionResult, PourReady, PourState
from ..validation import validate_binding, validate_stationary_hold
from .stage import StageSession

if TYPE_CHECKING:
    from grab_and_move.pivot_control import ApproachResult
    from grab_and_move.spill import Spill


@dataclass(frozen=True)
class AlignedPreparation(J6Preparation):
    """One stationary handoff with the exact geometry used for the J6 preview."""

    approach: ApproachResult


class SharedVision(PickHTTP):
    """Keep PickHTTP's guarded four-frame capture and the runtime's sole heartbeat."""

    def __init__(self, devices: ArmRobot, side=None):
        self.side = side
        self.devices = devices
        self.console = X1VisionConsole(devices, approach_arm=side)
        # PickHTTP uses truthiness for its in-session checks. The credential
        # itself stays inside X1SdkConnection. Never call PourConsole._call.
        self._token: Any = None
        self._next_pulse = float("inf")

    @contextmanager
    def control(self, *, motion=True, lease_timeout_s=None) -> Iterator[None]:
        with self.console.control():
            self._token = True
            try:
                yield
            finally:
                self._token = None

    def _call(self, path, body=None, *, timeout_s=1.):
        if body is None and path in ("status?page=arms", "status?page=lift-head", "status?page=chassis"):
            return _retry_link(path, lambda attempt: self.console.read(
                path.split("=")[1], min(timeout_s, .25) if attempt else timeout_s))
        if path == "rpc" and isinstance(body, dict):
            key = body.get("key")
            if key in CAMERAS.values() and body == {"key": key, "data": {}}:
                return self.console.camera(key, timeout_s)
        if not self._token:
            raise RobotError("inactive_visual_sequence")
        if path == "stop":
            # A global stop revokes this grant, including on grip loss.
            try:
                self.devices.stop()
            except StopUnconfirmed:
                # The runtime records the unconfirmed stop. Preserve the
                # driver's original failure, including on its monitor thread.
                return {"ok": False, "errors": ["stop_unconfirmed"]}
            return {}
        if path == "pose":
            side = body["side"]
            if (body["frame"] != side + "_arm_neutral" or body["execution"] != "single_arm_ik"
                    or body["speed"] != .025 or body["angular_speed"] != radians(10)):
                raise RobotError("unsupported_visual_pose")
            return self.console.pose(side, tuple(body["xyz"]), tuple(body["rpy"]))
        if path == "gripper":
            return self.console.grip(body["side"], body["target"], body["speed"])
        raise RobotError("unsupported_visual_request")

    def joint_home(self, side):
        result = self.console.home(side)
        job = result.get("job", result)
        return result.get("job_id") or (job.get("id") if isinstance(job, dict) else job)

    def get_joint_states(self, *, timeout):
        return self.console.arm_joint_states(self.side, timeout)


@dataclass(frozen=True)
class Vision:
    """Per-task model and calibration. No standalone CLI, lease or SDK connection."""

    client: Any
    model: str
    directory: Path = DEFAULT_CALIBRATION_DIR
    verified_warnings: frozenset[str] = frozenset()
    confirmation_free: bool = False
    carry: CarryMonitor | None = None
    expected_position: str | None = None
    max_j6_delta_deg: float | None = None
    progress: Callable[[str], None] | None = None

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.verified_warnings <= SITE_WARNINGS:
            raise ValueError("invalid_vision_configuration")

    def _common(self):
        from grab_and_move.test.live_pivot import calibration
        return calibration(self.directory / "common.json")

    def check(self, color: Color) -> tuple[str, float]:
        """Validate every possible slot and estimate the prepared tilt offline."""

        from grab_and_move import PlaceTarget
        from grab_and_move.pivot import ArmModel, vector
        from grab_and_move.pivot_gpt import Reference, reference_directory
        from grab_and_move.prepare_pour import pour_targets
        common = self._common()
        for slot in POSITION_SIDES:
            references(position_calibration(self.directory, common, slot), PlaceTarget(color, slot))

        angles = []
        for side in ("left", "right"):
            ref = Reference.load(reference_directory(self.directory, side), common).for_arm(side)
            arm = ArmModel(vector(common["neutral_origin_m"][side]), vector(common["tcp_offset_m"][side]),
                           common["lift_m"], (0., 0.), side)
            joints = tuple(map(radians, pour_targets(side)[side]))
            angles.append(ref.bottle.angle(arm.fk(joints)))
        return common["id"], max(angles)

    @contextmanager
    def _trial(self, trial):
        """Supply only the stage session. The standalone drivers own the trial."""
        http = trial.http
        trial.session_id = http.devices.session_id
        with http.control():
            status = http.ready(required=REQUIRED)
            trial.warnings = site_warnings(status)
            require(trial.warnings <= self.verified_warnings, "未经核实的组件告警")
            stationary(status, trial.cal, warnings=trial.warnings)
            trial._begin(status)
            yield
            trial._active()
            final = http.ready(required=REQUIRED)
            stationary(final, trial.cal, warnings=trial.warnings)
            trial._check_held(final)
            if trial.placing:
                require(trial.placed and not trial.held, "未确认放瓶完成")
            elif self.carry is not None:
                self.carry.bind(tray_side(trial.cal["position"]))
                self.carry.start(final)

    def pick(self, devices: Robot, color: Color) -> HeldBottle:
        require(devices.phase == "grasp", "抓瓶阶段授权无效")
        return run_pick(SharedVision(devices), color, self._common(), self.directory,
                        gpt_pose_planner(self.client, self.model),
                        confirmation=ConfirmationFree() if self.confirmation_free else None,
                        session=self._trial, expected_position=self.expected_position)

    def place(self, devices: Robot, held: HeldBottle) -> None:
        require(devices.phase == "reset" and devices.session_id == held.session_id, "归位阶段授权无效")
        target = original_target(held)
        cal = position_calibration(self.directory, self._common(), target.position)
        run_place(SharedVision(devices), held, cal, GPTPlacePlanner(self.client, self.model),
                  confirmation=ConfirmationFree() if self.confirmation_free else None,
                  session=self._trial, carry=self.carry)

    def _align(self, devices: ArmRobot, side, *, correction: tuple[ApproachResult, Spill] | None = None):
        from grab_and_move.pivot_control import ApproachResult, refine_spill
        from grab_and_move.pivot_gpt import PivotPlanner, Reference, reference_directory
        from grab_and_move.test.live_pivot import align_prepared, measured_arm, monitored

        cal = self._common()
        ref = Reference.load(reference_directory(self.directory, side), cal).for_arm(side)
        planner = PivotPlanner(self.client, self.model, ref, cal)
        http = SharedVision(devices, side)
        warnings = site_warnings(http.ready(required=REQUIRED))
        require(warnings <= self.verified_warnings, "未经核实的组件告警")
        with monitored(http, cal, http, None, warnings=warnings, carry=self.carry, side=side) as driver:
            if correction is None:
                result, arm = align_prepared(driver, planner, cal, side=side, approach_only=True)
            else:
                arm = measured_arm(driver, cal, side)
                result = refine_spill(driver, planner, arm, *correction)
            if not isinstance(result, ApproachResult):
                raise RobotError("invalid_approach_result")
            if self.max_j6_delta_deg is not None:
                result = result.with_j6_sweep(arm, self.max_j6_delta_deg)
                if self.progress and result.sweep is not None:
                    start = result.joints_deg[5]
                    predicted = abs(result.preview.end_j6_deg - start)
                    available = abs(result.sweep.end_j6_deg - start)
                    self.progress(f"j6_sweep arm={side} onset_delta_deg={predicted:.2f} "
                                  f"available_delta_deg={available:.2f}"
                                  + (f" {result.sweep.obstruction}" if result.sweep.obstruction else ""))
            # align has rechecked the final camera frame before accepting j6_ready.
            return result, arm, opening(driver.observed, side)

    def align_and_observe(self, devices: Robot, held: HeldBottle) -> HoldReport:
        """Align once and publish the final fitted bottle and rim with fresh feedback."""
        from grab_and_move.pivot import J6_POUR_TILT_DEG

        require(devices.phase == "grasp" and devices.session_id == held.session_id,
                "持瓶观测授权无效")
        hold_id = uuid4().hex
        before = devices.get_observation(required=(), timeout_s=1)
        result, arm, grip_rad = self._align(devices, held.arm)
        bottle = result.bottle
        mouth, _ = bottle.geometry(result.pose, arm.tcp)
        joints = tuple(map(radians, result.joints_deg))
        after = devices.get_observation(required=(), timeout_s=1)
        state = after.state
        physical = physical_hold(state, held.session_id, bottle.axis_local, held.arm)
        require(physical.angle_deg < J6_POUR_TILT_DEG
                and abs(physical.angle_deg - result.angle_deg) <= ArmRobotPourExecutor.upright_tolerance_deg,
                "视觉瓶轴与交接反馈不一致")
        preparation = AlignedPreparation(after.observation_id, physical.angle_deg, grip_rad, joints, result)
        require(abs(state.grippers[held.arm].opening_rad - grip_rad) <= .04
                and max(abs(a-b) for a, b in zip(state.arms[held.arm].positions_rad, joints, strict=True))
                <= radians(.5), "视觉观测与交接反馈不一致")
        return {
            "session_id": held.session_id, "hold_request_id": hold_id,
            "hold_observation_id": before.observation_id,
            "request": {
                "environment": devices.mode, "request_id": uuid4().hex,
                "previous": {"command": {"cmd": "hold", "request_id": hold_id},
                             "result": {"status": "feedback_verified", "feedback": {"holding": True}},
                             "executed": True},
                "context": {
                    "target": held.color, "arm": held.arm, "frame": "chassis_base_link",
                    "observation_id": after.observation_id,
                    "robot_status": {"motion": {"is_moving": state.base.is_moving,
                                                "is_navigating": state.base.is_navigating}},
                    "scene": {"holding": True, "payload": {
                        "arm": held.arm, "height": bottle.height_m, "radius": bottle.body_radius_m,
                        "offset": bottle.height_m - bottle.grip_to_mouth_m,
                        "axis_local": bottle.axis_local.tolist(), "trial_verified": True,
                    }},
                },
            },
            "measurements": {
                "observation_id": after.observation_id, "bottle_color": held.color,
                "mouth_xyz_m": (arm.origin + mouth).tolist(), "rim_xyz_m": (arm.origin + result.rim_m).tolist(),
                "outer_radius_m": bottle.cylinder_outer_radius_m, "grip_verified": True,
                "upright": physical.upright, "preparation": preparation,
            },
        }

    def approach(self, devices: ArmRobot, ready: PourReady, *,
                 correction: tuple[ApproachResult, Spill] | None = None) -> ApproachResult:
        """Re-align only when a resumed task actually requires another pulse."""
        validate_binding(StageSession(devices), ready, "pour")
        result, _, _ = self._align(devices, ready.arm, correction=correction)
        return result


def physical_hold(state, session_id, axis_local, arm) -> PourState:
    from math import atan2, degrees, hypot

    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    policy = SupervisionPolicy(measured_only=True)
    checks = {"session": state.session_id == session_id, "health": policy.accepts_health(state),
              "idle": policy.accepts_idle(state), "contact": policy.accepts_contact(state, arm),
              "opening": holding_opening(state.grippers[arm].opening_rad, arm)}
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise RobotError(f"未确认停稳或持瓶 failed={','.join(failed)} {hold_feedback(state, arm)}")
    q = state.arms[arm].tcp_pose.quaternion_xyzw
    x, y, z = Rotation.from_quat(q).apply(axis_local)
    tilt = degrees(atan2(hypot(x, y), z))
    upright = tilt <= ArmRobotPourExecutor.upright_tolerance_deg
    return PourState(0. if upright else tilt, upright, grip_verified=True, base_stopped=True)


@dataclass
class J6Reference:
    """Keep the latest alignment across stage changes, without retaining device grants."""

    joints_rad: tuple[float, ...] | None = None
    pulse_returned: bool = False
    approach: ApproachResult | None = None

    def measure(self, devices: RobotView, ready: PourReady) -> PourState:
        feedback = devices.get_state(timeout_s=1)
        state = physical_hold(feedback, ready.robot.session_id, ready.bottle.axis_local, ready.arm)
        if ready.preparation is not None:
            expected = self.joints_rad or ready.preparation.joints_rad
            actual = feedback.arms[ready.arm].positions_rad
            if self.pulse_returned:
                warn_pulse_drift(tuple(map(degrees, actual)), tuple(map(degrees, expected)), stage="handoff")
                require(within_j6_return(degrees(actual[5] - expected[5])), "持瓶臂偏离粗调参考位")
            else:
                for a, b in zip(actual, expected, strict=True):
                    require(abs(a-b) <= radians(.5), "持瓶臂偏离粗调参考位")
        return state


@dataclass
class J6Hold:
    """Read absolute tilt throughout the pour. Only the bound wrist may move."""

    devices: ArmRobot
    ready: PourReady
    reference: J6Reference = field(default_factory=J6Reference)

    def get_state(self) -> PourState:
        validate_binding(StageSession(self.devices), self.ready, "pour")
        return self.reference.measure(self.devices, self.ready)

    def capture_reference(self) -> None:
        """Only a new, verified alignment can replace the initial handoff pose."""
        validate_binding(StageSession(self.devices), self.ready, "pour")
        feedback = self.devices.get_state(timeout_s=1)
        physical_hold(feedback, self.ready.robot.session_id, self.ready.bottle.axis_local, self.ready.arm)
        self.reference.joints_rad = tuple(feedback.arms[self.ready.arm].positions_rad)
        self.reference.pulse_returned = False

    def relative_state(self) -> PourState:
        """The policy can reread at its verified zero before deciding to realign."""
        state = self.get_state()
        validate_stationary_hold(self.ready, state)
        return PourState(0., True, state.grip_verified, state.base_stopped)

    def tilt_to(self, angle_deg: float, speed_deg_s: float) -> MotionResult:
        raise RobotError("j6_binding_required")

    def return_upright(self) -> MotionResult:
        raise RobotError("j6_binding_required")

    def stop(self) -> None:
        self.devices.stop()


@dataclass(frozen=True)
class PausedHold:
    devices: RobotView
    ready: PourReady
    reference: J6Reference = field(default_factory=J6Reference)

    def get_state(self) -> PourState:
        validate_binding(StageSession(self.devices), self.ready, "paused")
        return self.reference.measure(self.devices, self.ready)
