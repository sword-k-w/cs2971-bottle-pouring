"""Grasp, transfer and return through the current stage's device grant."""
from collections.abc import Callable
from dataclasses import dataclass
from math import dist
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from controller.adapters.grasp import GraspAdapter
from controller.adapters.stage import StageSession
from controller.interfaces import GraspFailure, HoldReport, RobotSession
from controller.models import ModelProvider, model_session
from controller.types import Color, PourReady, ResetResult
from controller.validation import validate_binding, validate_grasp_session
from robot.interfaces import Robot

from ..execution.transfer import aligned, cylinder, handoff_geometry, tray_coordinates, xyz_world
from ..navigation.station_motion import Blocked
from ..safety.wrist_geometry import wrist_model
from .motion import Motion, bottle_pose, verify
from .observations import Perception, X1Perception
from .planning import AstraProvider, Turns


@dataclass(frozen=True)
class ReturnPlan:
    session_id: str
    hold_frame: str
    slot: tuple[float, float, float]  # original bottle bottom in odometry, metres
    opening_rad: float


@dataclass
class Transfer:
    """One task's factories. Only measurements survive the change of grant."""
    site: dict
    settings: dict
    perceive: Perception
    model: ModelProvider
    plan: ReturnPlan | None = None
    progress: Callable[[str], None] | None = None

    @classmethod
    def astra(cls, site, settings, calibration_id, *, calibration=None, progress=None):
        """Use the scoped Robot frames and calibrated perception, without synthetic detections."""
        perception = X1Perception(calibration_id, calibration, wrist_model(site))
        return cls(site, settings, perception, AstraProvider(), progress=progress)

    def grasp_factory(self, devices: Robot) -> GraspAdapter:
        return GraspAdapter(GraspBackend(devices, self))

    def reset_factory(self, devices: Robot, ready: PourReady) -> "ResetController":
        return ResetController(devices, ready, self)


def check_bottle(b, expected, tol, payload=None):
    at = [*b["center_xy_m"], b["support_z_m"]]
    if (not np.isfinite([*at, b["height_m"], b["radius_m"]]).all()
            or min(b["height_m"], b["radius_m"]) <= 0 or dist(at, expected) > tol):
        raise Blocked("unexpected_target_position")
    if payload and (not np.isfinite(b["top_z_m"])
                    or abs(b["top_z_m"]-expected[2]-payload["height"]) > tol
                    or abs(b["height_m"]-payload["height"]) > tol
                    or abs(b["radius_m"]-payload["radius"]) > tol):
        raise Blocked("bottle_dimensions_changed")


def held_frame(m):
    """Compare fresh RGB-D with the carried bottle and surveyed rim in this frame."""
    p = m.payload
    def check(state, scene):
        bottom, mouth = bottle_pose(state, p)
        check_bottle(scene.bottle, bottom, m.tol, p)
        geometry = handoff_geometry(m.cfg, m.context_data(state), p, bottom, mouth, scene.points)
        return scene.bottle["color"], geometry
    return m.capture(check, support=lambda state: bottle_pose(state, p)[0][2])


class GraspBackend:
    def __init__(self, devices: Robot, transfer: Transfer):
        self.devices, self.transfer = devices, transfer

    def pick(self, expected=None):
        m = self.m
        second = expected is not None
        support = m.site["table_z_m" if second else "support_z_m"]

        def identify(state, scene):
            aligned(m.cfg, state.base.odometry, "source")
            if not state.empty_grippers or abs(state.lift.height_m-.40) > .005:
                raise Blocked("invalid_pick_state")
            b = scene.bottle
            check_bottle(b, [*b["center_xy_m"], support], m.tol)
            slot = xyz_world([*b["center_xy_m"], support], state.base.odometry)
            if second:
                if dist(slot, expected) > m.tol:
                    raise Blocked("wrong_staged_bottle")
            else:
                along, depth = tray_coordinates(m.cfg, slot[:2])
                width, length = m.cfg["source_size_m"]
                if min(width/2-abs(along), depth, length-depth) < b["radius_m"]+m.site["margin_m"]:
                    raise Blocked("target_outside_tray")
            ratio = m.settings["grasp"]["regrasp_ratio"] if second else .5
            return dict(bottle=b, bottle_odom_m=slot.tolist(), horizontal=second,
                        pinch_xyz_m=[*b["center_xy_m"], support+b["height_m"]*ratio])
        def locate():
            return m.capture(identify, support=support, source=not second)

        obs, ctx, a, initial = m.plan("pose", "approach", locate,
             instruction="选择抓取臂和预抓姿态。第一次俯角向下，重抓时水平，roll 为零。"
                         "xyz 是预抓点，在 pinch_xyz_m 沿工具前向反方向退 5–14 cm，横向偏差小于 1 cm。")
        rot = Rotation.from_euler("ZYX", [a["yaw"], a["pitch"], a["roll"]], degrees=True)
        back = rot.inv().apply(np.array(initial["pinch_xyz_m"])-a["xyz"])
        if (a.get("set_down") or not .05 <= back[0] <= .14 or np.linalg.norm(back[1:]) > .01
                or abs(a["roll"]) > 3 or (abs(a["pitch"]) > 3 if second else not 0 < a["pitch"] < 90)):
            raise Blocked("invalid_pick_pose")
        m.side = side = a["arm"]
        m.move_arm(obs, ctx, a)

        def same_target():
            obs, data = locate()
            if dist(data["bottle_odom_m"], initial["bottle_odom_m"]) > m.tol:
                raise Blocked("target_moved")
            return obs, data
        m.pose("pinch", lambda obs, d: d["pinch_xyz_m"], read=same_target)

        def centered():
            obs, data = same_target()
            tcp = obs.state.arms[side].tcp_pose
            b = data["bottle"]
            if (dist(tcp.position_m, data["pinch_xyz_m"]) > .005
                    or not 0 < tcp.position_m[2]-support < b["height_m"]
                    or dist(b["center_xy_m"], tcp.position_m[:2]) > min(.005, b["radius_m"])):
                raise Blocked("target_moved")
            return obs, data
        obs, ctx, _, data = m.plan("close", "close", centered, instruction="确认指垫与目标对齐后闭爪。")
        fresh = data["bottle"]
        tcp = obs.state.arms[side].tcp_pose
        offset = tcp.position_m[2]-support
        grip = verify(self.devices.gripper.close(side, context=ctx), ctx)
        if grip.contact != "CANDIDATE" or not .15 < grip.opening_rad < .72:
            raise Blocked("no_contact_candidate")
        axis = Rotation.from_quat(tcp.quaternion_xyzw).inv().apply([0, 0, 1])
        m.payload = dict(arm=side, height=fresh["height_m"], radius=fresh["radius_m"],
                         offset=offset, axis_local=axis.tolist(), trial_verified=False,
                         grip=grip.opening_rad)
        obs, ctx, a, _ = m.plan("pose", "trial_lift", bottle=fresh,
            instruction="保持当前工具角度和水平位置，规划竖直试提 1–6 cm，建议 3 cm。")
        lift_rot = Rotation.from_euler("ZYX", [a["yaw"], a["pitch"], a["roll"]], degrees=True)
        if (a.get("set_down") or dist(a["xyz"][:2], tcp.position_m[:2]) > .003
                or not .01 <= a["xyz"][2]-tcp.position_m[2] <= .06
                or abs(np.dot(lift_rot.as_quat(), tcp.quaternion_xyzw)) < np.cos(np.deg2rad(.5))):
            raise Blocked("invalid_trial_lift")
        m.move_arm(obs, ctx, a)

        def trial(state, scene):
            bottom, _ = bottle_pose(state, m.payload)
            # The support supplied to the fitter is a hypothesis. Confirm the
            # displacement independently using the unclipped observed cap height.
            rise = bottom[2]-support
            cap_rise = scene.bottle["top_z_m"]-fresh["top_z_m"]
            if not .01 <= rise <= .06 or abs(cap_rise-rise) > min(.01, m.tol):
                raise Blocked("trial_lift_unconfirmed")
            check_bottle(scene.bottle, bottom, min(m.tol, .01), m.payload)
            return dict(trial=scene.bottle, before=fresh, rise_m=float(rise), contact=grip.contact)
        m.plan("confirm_grip", "confirm_grip",
               lambda: m.capture(trial, support=lambda state: float(bottle_pose(state, m.payload)[0][2])),
               instruction="对比试提前后的图像和瓶盖位移，确认无滑移才 stable=true。")
        m.payload["trial_verified"] = True
        return tuple(data["bottle_odom_m"])

    def hold(self, slot):
        m, p = self.m, self.m.payload
        m.drive("destination")

        def hover(obs, _):
            x, y, z, r = cylinder(m.cfg, obs.state.base.odometry)
            task = m.settings["task"]
            gap = r+p["radius"]+task["cylinder_gap_m"]
            return (x, y+(gap if m.side == "left" else -gap),
                    z+task["mouth_height_diff_m"]-p["height"]+p["offset"])
        m.pose("hover", hover, travel=True)

        def confirm():
            obs, (_, geometry) = held_frame(m)
            return obs, dict(geometry=geometry)
        before, _, command, _ = m.plan("hold", "hold", confirm,
                                       instruction="确认已停车、瓶身直立且量筒旁几何合格后 hold。")
        stopped = self.devices.base.stop()
        if stopped.session_id != self.devices.session_id or stopped.scope != "base" or not stopped.confirmed:
            raise Blocked("base_stop_unconfirmed")
        m.state_ok(self.devices.get_state(timeout_s=1))
        after, (color, (mouth, rim, radius)) = held_frame(m)
        if after.observation_id == before.observation_id:
            raise Blocked("stale_post_hold")
        base = after.state.base
        context = dict(target=m.color, arm=m.side, frame="chassis_base_link",
                       observation_id=after.observation_id, scene=dict(holding=True, payload=dict(p)),
                       robot_status=dict(motion=dict(is_moving=base.is_moving, is_navigating=base.is_navigating)))
        previous = dict(command=command, executed=True,
                        result=dict(status="feedback_verified", feedback=dict(holding=True)))
        self.transfer.plan = ReturnPlan(after.session_id, after.observation_id, slot, p["grip"])
        return dict(session_id=after.session_id, hold_request_id=command["request_id"],
                    hold_observation_id=before.observation_id,
                    request=dict(environment=self.devices.mode, request_id=uuid4().hex,
                                 previous=previous, context=context),
                    measurements=dict(observation_id=after.observation_id, bottle_color=color,
                                      mouth_xyz_m=mouth, rim_xyz_m=rim, outer_radius_m=radius,
                                      grip_verified=True, upright=True))

    def grasp_and_transfer(self, color: Color, robot: RobotSession) -> HoldReport | GraspFailure:
        t = self.transfer
        try:
            validate_grasp_session(robot, self.devices.session_id)
            validate_grasp_session(StageSession(self.devices), robot.session_id)
            with model_session(t.model) as sid:
                self.m = m = Motion(self.devices, t.site, t.settings, t.perceive, color, Turns(t.model, sid, progress=t.progress))
                obs = m.capture()
                aligned(m.cfg, obs.state.base.odometry, "source")
                if not obs.state.empty_grippers:
                    raise Blocked("empty_grippers_required")
                m.lift(.40)
                m.slot = self.pick()
                staging = (*m.cfg["staging_xy_m"], m.site["table_z_m"])
                m.place(staging, returning=False)
                self.pick(staging)
                return self.hold(m.slot)
        except (Blocked, ValueError) as exc:
            return {"error": str(exc) or "transfer_blocked"}


@dataclass
class ResetController:
    devices: Robot
    ready: PourReady
    transfer: Transfer

    def run(self, robot: RobotSession) -> ResetResult:
        ready, t = self.ready, self.transfer
        try:
            validate_binding(robot, ready, "reset")
            validate_binding(StageSession(self.devices), ready, "reset")
            plan, b = t.plan, ready.bottle
            if (plan is None or plan.session_id != ready.robot.session_id
                    or plan.hold_frame != ready.robot.observation_id):
                raise Blocked("missing_original_slot")
            with model_session(t.model) as sid:
                m = Motion(self.devices, t.site, t.settings, t.perceive, b.color, Turns(t.model, sid, progress=t.progress))
                m.side, m.slot = ready.arm, plan.slot
                m.payload = dict(arm=ready.arm, height=b.height_m, radius=b.radius_m,
                                 offset=b.grasp_offset_m, axis_local=b.axis_local,
                                 trial_verified=True, grip=plan.opening_rad)
                _, (_, (mouth, rim, radius)) = held_frame(m)
                if (dist(mouth, b.mouth_xyz_m) > m.tol or dist(rim, ready.cylinder.rim_xyz_m) > m.tol
                        or abs(radius-ready.cylinder.outer_radius_m) > m.tol):
                    raise Blocked("outside_reset_region")
                m.drive("source")
                m.place(plan.slot, returning=True)
            return ResetResult(True)
        except (Blocked, ValueError) as exc:
            return ResetResult(False, str(exc) or "reset_blocked")
