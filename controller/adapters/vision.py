"""Run the team's visual pick, place and approach drivers on an existing X1 lease."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import radians
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from grab_and_move import (
    AutomaticConfirmation,
    ConfirmationFree,
    GPTPlacePlanner,
    HeldBottle,
    pick_bottle,
    place_bottle,
)
from grab_and_move.console_feedback import SITE_WARNINGS, CarryMonitor, holding_opening
from grab_and_move.pick_gpt import POSITION_SIDES, gpt_pose_planner, tray_side
from grab_and_move.place import original_target
from grab_and_move.place_gpt import references
from grab_and_move.test.live_pick import (
    DEFAULT_CALIBRATION_DIR,
    ReportPlanner,
    position_calibration,
)
from grab_and_move.test.live_place import LivePlace, ReportPlacePlanner
from grab_and_move.test.pick_console import (
    CAMERAS,
    REQUIRED,
    LivePick,
    PickHTTP,
    _retry_link,
    opening,
    require,
    site_warnings,
    stationary,
)
from pouring.arm_executor import ArmRobotPourExecutor
from robot.errors import RobotError, StopUnconfirmed
from robot.interfaces import ArmRobot, Robot, RobotView
from robot.supervision import SupervisionPolicy
from robot.x1_console import X1VisionConsole

from ..interfaces import HoldReport
from ..types import Color, J6Preparation, MotionResult, PourReady, PourState
from ..validation import validate_binding, validate_hold, validate_start
from .stage import StageSession

if TYPE_CHECKING:
    from grab_and_move.pivot_control import ApproachResult


class SharedVision(PickHTTP):
    """Keep PickHTTP's guarded four-frame capture and the runtime's sole heartbeat."""

    def __init__(self, devices: ArmRobot, side="left"):
        self.side = side
        self.devices = devices
        self.console = X1VisionConsole(devices)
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
        from grab_and_move.pivot_gpt import Reference
        from grab_and_move.prepare_pour import pour_targets
        common = self._common()
        ref = Reference.load(self.directory / "pour", common)
        for slot in POSITION_SIDES:
            references(position_calibration(self.directory, common, slot), PlaceTarget(color, slot))

        angles = []
        for side in ("left", "right"):
            arm = ArmModel(vector(common["neutral_origin_m"][side]), vector(common["tcp_offset_m"][side]),
                           common["lift_m"], (0., 0.), side)
            joints = tuple(map(radians, pour_targets(side)[side]))
            angles.append(ref.for_arm(side).bottle.angle(arm.fk(joints)))
        return common["id"], max(angles)

    @contextmanager
    def _trial(self, devices, color, cal, planner, *, placing=False):
        http = SharedVision(devices)
        if self.confirmation_free:
            confirmation = ConfirmationFree()
        else:
            confirmation = AutomaticConfirmation(lambda point: trial.review(point, planner, color))
        trial = (LivePlace(http, cal, confirmation=confirmation, carry=self.carry) if placing
                 else LivePick(http, cal, confirmation=confirmation))
        trial.session_id = devices.session_id
        with http.control():
            status = http.ready(required=REQUIRED)
            trial.warnings = site_warnings(status)
            require(trial.warnings <= self.verified_warnings, "未经核实的组件告警")
            stationary(status, cal, warnings=trial.warnings)
            trial._begin(status)
            yield trial
            trial._active()
            final = http.ready(required=REQUIRED)
            stationary(final, trial.cal, warnings=trial.warnings)
            trial._check_held(final)
            if not placing and self.carry is not None:
                self.carry.bind(tray_side(trial.cal["position"]))
                self.carry.start(final)

    def pick(self, devices: Robot, color: Color) -> HeldBottle:
        require(devices.phase == "grasp", "抓瓶阶段授权无效")
        common = self._common()
        planner = gpt_pose_planner(self.client, self.model)
        with self._trial(devices, color, common, planner) as trial:
            def select(position):
                require("position" not in trial.cal, "不能重复选择原瓶位")
                trial.cal = position_calibration(self.directory, common, position)

            report = ReportPlanner(planner, select_position=select, confirmation=trial.confirmation)
            return pick_bottle(trial, color, console=trial, planner=report)

    def place(self, devices: Robot, held: HeldBottle) -> None:
        require(devices.phase == "reset" and devices.session_id == held.session_id, "归位阶段授权无效")
        target = original_target(held)
        cal = position_calibration(self.directory, self._common(), target.position)
        references(cal, target)
        planner = GPTPlacePlanner(self.client, self.model)
        with self._trial(devices, held.color, cal, planner, placing=True) as trial:
            place_bottle(trial, held, console=trial, planner=ReportPlacePlanner(planner))
            require(trial.placed and not trial.held, "未确认放瓶完成")

    @contextmanager
    def _prepared(self, devices: ArmRobot, side):
        from grab_and_move.pivot import ArmModel, vector
        from grab_and_move.pivot_gpt import PivotPlanner, Reference
        from grab_and_move.test.live_pivot import monitored, verify_prepared

        cal = self._common()
        planner = PivotPlanner(self.client, self.model, Reference.load(self.directory / "pour", cal).for_arm(side), cal)
        http = SharedVision(devices, side)
        status = http.ready(required=REQUIRED)
        warnings = site_warnings(status)
        require(warnings <= self.verified_warnings, "未经核实的组件告警")
        stationary(status, cal, warnings=warnings)
        verify_prepared(status, side)
        # Approach only uses SDK joint feedback. No SDK sending capability.
        if self.carry is not None:
            self.carry.console(status)
        with monitored(http, cal, http, None, warnings=warnings, carry=self.carry, side=side) as driver:
            verify_prepared(driver.anchor, side)
            head = driver.anchor["readings"]["head"]
            arm = ArmModel(vector(cal["neutral_origin_m"][side]), vector(cal["tcp_offset_m"][side]),
                           cal["lift_m"], (head["pitch"], head["yaw"]), side)
            driver.measure()
            yield driver, planner, arm

    def observe_hold(self, devices: Robot, held: HeldBottle) -> HoldReport:
        """Fit two new views without sending the proposed approach motion."""
        from grab_and_move.pivot import J6_POUR_TILT_DEG, GripFit, preview_j6, vector

        require(devices.phase == "grasp" and devices.session_id == held.session_id,
                "持瓶观测授权无效")
        hold_id = uuid4().hex
        before = devices.get_observation(required=(), timeout_s=1)
        with self._prepared(devices, held.arm) as (driver, planner, arm):
            fit = GripFit(planner.ref.bottle)
            first = driver.capture(1)
            grip = planner.plan(first, stage="grip")
            driver.recheck()
            bottle = fit.observe(first.pose, arm.tcp, mouth_m=grip["mouth_m"], axis=grip["axis"])
            view = driver.capture(2)
            require(bottle.angle(view.pose) < J6_POUR_TILT_DEG, "准备位已达到预计出液角")
            preview = preview_j6(arm, bottle, view.active_joints)
            reply = planner.plan(view, stage="approach", bottle=bottle, j6_preview=preview)
            status = driver.recheck()
            bottle = fit.observe(view.pose, arm.tcp, mouth_m=reply["mouth_m"], axis=reply["axis"])
            rim = vector(reply["rim_m"])
            mouth, axis = bottle.geometry(view.pose, arm.tcp)
            bottle.check_gap(mouth, axis, rim)
            angle = bottle.angle(view.pose)
            require(angle < J6_POUR_TILT_DEG, "准备位已达到预计出液角")
            _, joints = driver.measure()
            driver.recheck()
            grip_rad = opening(status, held.arm)
            require(holding_opening(grip_rad, held.arm, status), "运输后持瓶爪开度异常")
        after = devices.get_observation(required=(), timeout_s=1)
        state = after.state
        physical = physical_hold(state, held.session_id, bottle.axis_local, held.arm)
        require(physical.angle_deg < J6_POUR_TILT_DEG
                and abs(physical.angle_deg - angle) <= ArmRobotPourExecutor.upright_tolerance_deg,
                "视觉瓶轴与交接反馈不一致")
        preparation = J6Preparation(after.observation_id, physical.angle_deg, grip_rad, tuple(joints))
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
                "mouth_xyz_m": (arm.origin + mouth).tolist(), "rim_xyz_m": (arm.origin + rim).tolist(),
                "outer_radius_m": bottle.cylinder_outer_radius_m, "grip_verified": True,
                "upright": physical.upright, "preparation": preparation,
            },
        }

    def approach(self, devices: ArmRobot, ready: PourReady) -> ApproachResult:
        from grab_and_move.pivot_control import ApproachResult, align

        validate_binding(StageSession(devices), ready, "pour")
        with self._prepared(devices, ready.arm) as (driver, planner, arm):
            result = align(driver, planner, arm, approach_only=True)
            if not isinstance(result, ApproachResult):
                raise RobotError("invalid_approach_result")
            return result


def physical_hold(state, session_id, axis_local, arm) -> PourState:
    from math import atan2, degrees, hypot

    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    policy = SupervisionPolicy(measured_only=True)
    require(state.session_id == session_id and policy.accepts_health(state) and policy.accepts_idle(state)
            and policy.accepts_contact(state, arm) and holding_opening(state.grippers[arm].opening_rad, arm),
            "未确认停稳或持瓶")
    q = state.arms[arm].tcp_pose.quaternion_xyzw
    x, y, z = Rotation.from_quat(q).apply(axis_local)
    tilt = degrees(atan2(hypot(x, y), z))
    upright = tilt <= ArmRobotPourExecutor.upright_tolerance_deg
    return PourState(0. if upright else tilt, upright, grip_verified=True, base_stopped=True)


@dataclass
class J6Hold:
    """Read absolute tilt throughout the pour. Only the bound wrist may move."""

    devices: ArmRobot
    ready: PourReady

    _reference: tuple[float, ...] | None = None

    def capture_reference(self) -> None:
        """Record the stationary pose after visual approach, before any pulse."""
        state = self._feedback()
        physical_hold(state, self.ready.robot.session_id, self.ready.bottle.axis_local, self.ready.arm)
        self._reference = tuple(state.arms[self.ready.arm].positions_rad)

    def _feedback(self):
        validate_binding(StageSession(self.devices), self.ready, "pour")
        state = self.devices.get_state(timeout_s=1)
        pose = self.ready.preparation
        require(pose is not None and holding_opening(state.grippers[self.ready.arm].opening_rad, self.ready.arm),
                "交接后持瓶爪开度异常")
        if self._reference is not None:
            require(max(abs(a-b) for a, b in zip(state.arms[self.ready.arm].positions_rad, self._reference, strict=True))
                    <= radians(.5), "倾倒结束后未回到粗调起点")
        return state

    def get_state(self) -> PourState:
        return physical_hold(self._feedback(), self.ready.robot.session_id, self.ready.bottle.axis_local, self.ready.arm)

    def verify_start(self) -> None:
        state = self._feedback()
        pose = self.ready.preparation
        require(pose is not None and max(
            abs(a-b) for a, b in zip(state.arms[self.ready.arm].positions_rad, pose.joints_rad, strict=True)
        ) <= radians(.5), "粗调前关节反馈变化")
        validate_start(self.ready, physical_hold(state, self.ready.robot.session_id, self.ready.bottle.axis_local, self.ready.arm))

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

    def get_state(self) -> PourState:
        validate_binding(StageSession(self.devices), self.ready, "paused")
        state = physical_hold(self.devices.get_state(timeout_s=1), self.ready.robot.session_id,
                              self.ready.bottle.axis_local, self.ready.arm)
        validate_hold(state)
        return state
