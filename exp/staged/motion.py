"""Bounded observations and feedback-checked moves for one controller stage."""
from math import atan2, dist, hypot, cos, radians

import numpy as np
from scipy.spatial.transform import Rotation

from robot.errors import ObservationError
from robot.interfaces import Robot
from robot.trajectory import CartesianPoint, CartesianTrajectory
from robot.types import Pose

from ..execution.transfer import aligned, local, placement_geometry, validate_transfer, xyz_world
from ..navigation.navigation import fuse_views
from ..navigation.plan_exit import angle
from ..navigation.station_motion import Blocked, ObservationMissing, SPARSE_MAX_POINTS
from ..planners.base import vector
from .observations import Perception, inside_source
from .planning import Turns


def verify(result, ctx):
    if result.request_id != ctx.request_id or result.status != "SUCCEEDED" or result.state is None:
        raise Blocked(result.error.code if result.error else "unverified_action")
    return result.state


def bottle_pose(state, payload):
    side = payload["arm"]
    grip = state.grippers[side]
    if grip.contact != "CANDIDATE" or abs(grip.opening_rad-payload["grip"]) > .04:
        raise Blocked("grip_changed")
    tcp = state.arms[side].tcp_pose
    axis = Rotation.from_quat(tcp.quaternion_xyzw).apply(payload["axis_local"])
    if axis[2] < cos(radians(3)):
        raise Blocked("bottle_not_upright")
    bottom = tcp.position_m-payload["offset"]*axis
    return bottom, bottom+payload["height"]*axis


class Motion:
    def __init__(self, devices: Robot, site, settings, perceive: Perception, color, turns: Turns):
        self.devices, self.site, self.settings = devices, site, settings
        self.perceive, self.color = perceive, color
        self.cfg = validate_transfer(site)
        vector(self.cfg.get("staging_xy_m"), 2)
        vector(self.cfg.get("transport_tcp_m"), 3)
        for key in ("destination_route", "source_route"):
            route = self.cfg.get(key)
            if not isinstance(route, (list, tuple)) or not route:
                raise ValueError(f"Missing {key}")
            for waypoint in route:
                vector(waypoint, 3)
        self.tol = self.cfg["position_tol_m"]
        self.payload = None
        self.last_seq = -1
        self.turns = turns
        self.side = settings["grasp"]["arm"]
        self.slot = None

    def state_ok(self, state):
        if (state.session_id != self.devices.session_id or state.health != "OK"
                or not state.stationary or state.base.odometry is None):
            raise Blocked("unverified_feedback")
        if self.payload:
            bottle_pose(state, self.payload)

    def capture(self, check=None, *, support=None, source=False):
        """Only repeat read-only work. Never retry a dispatched command."""
        for attempt in range(3):
            try:
                obs = self.devices.get_observation(required=("head_rgb", "head_depth"),
                                                   optional=("left_wrist_rgb", "right_wrist_rgb"),
                                                   timeout_s=2)
                self.state_ok(obs.state)
                if obs.capture_seq <= self.last_seq or not self.devices.confirms_observation(obs.observation_id):
                    raise Blocked("stale_capture")
                self.last_seq = obs.capture_seq
                if check is None:
                    return obs
                z = support(obs.state) if callable(support) else support
                accept = None
                if source:
                    accept = lambda b: inside_source(self.cfg, obs.state.base.odometry, b)
                scene = self.perceive(obs, self.color, z, self.payload, accept=accept)
                if scene.observation_id != obs.observation_id:
                    raise Blocked("measurement_observation_mismatch")
                if support is not None:
                    if not scene.bottle:
                        raise ObservationMissing("target_missing")
                    if scene.bottle["color"] != self.color:
                        raise Blocked("wrong_bottle")
                return obs, check(obs.state, scene)
            except (ObservationMissing, ObservationError):
                if attempt == 2:
                    raise

    def plan(self, cmd, step, read=None, **details):
        """An observe proposal repeats the complete measurement, never the last action."""
        for _ in range(3):
            obs, fields = read() if read else (self.capture(), {})
            params = {**details, **fields}
            ctx, a = self.turns.decide(self, obs, cmd, step, params)
            if a["cmd"] == cmd:
                return obs, ctx, a, params
        raise Blocked("observation_budget_exhausted")

    def context_data(self, state):
        return dict(scene=dict(odom=state.base.odometry), task=self.settings["task"],
                    regrasp_ratio=self.settings["grasp"]["regrasp_ratio"])

    def move_arm(self, obs, ctx, a):
        side, xyz = a["arm"], a["xyz"]
        start = obs.state.arms[side].tcp_pose
        rotation = Rotation.from_euler("ZYX", [a["yaw"], a["pitch"], a["roll"]], degrees=True)
        end = Pose(tuple(map(float, xyz)), tuple(rotation.as_quat().tolist()))
        for x, y, radius, top in a["obstacles"]:
            margin = self.payload["radius"] if self.payload else self.site["margin_m"]
            for point in np.linspace(start.position_m, xyz, 1+max(1, int(dist(start.position_m, xyz)/.01))):
                if point[2] <= top and dist(point[:2], [x, y]) < radius+margin:
                    raise Blocked("approach_obstructed")
        if self.payload:
            axis = Rotation.from_quat(end.quaternion_xyzw).apply(self.payload["axis_local"])
            if side != self.payload["arm"] or axis[2] < cos(radians(3)):
                raise Blocked("invalid_carry_pose")
        duration = max(1., dist(start.position_m, end.position_m)/.08)
        path = CartesianTrajectory(side, (CartesianPoint(0, start), CartesianPoint(duration, end)))
        arm = self.devices.arm
        valid = arm.validate_trajectory(path, context=ctx)
        if not valid.valid:
            raise Blocked(valid.error.code)
        result = arm.execute_trajectory(path, context=ctx)
        measured = verify(result, ctx).tcp_pose
        if (result.last_confirmed_index != len(path.points)-1 or dist(measured.position_m, xyz) > .005
                or abs(np.dot(measured.quaternion_xyzw, end.quaternion_xyzw)) < cos(radians(1.5))):
            raise Blocked("arm_goal_unconfirmed")

    def pose(self, step, target, *, read=None, set_down=False, travel=False):
        """Plan one segment at a time. Carry moves can have intermediate waypoints."""
        def sample():
            obs, details = read() if read else (self.capture(), {})
            goal = target(obs, details) if callable(target) else target
            return obs, dict(details, goal_xyz_m=list(map(float, goal)))

        while True:
            obs, ctx, a, data = self.plan("pose", step, sample, set_down=set_down,
                intermediate_allowed=travel, instruction="保持当前工具 ZYX 角。可分段时向目标推进，否则一次到达，误差不超过 3 mm。")
            tcp = obs.state.arms[self.side].tcp_pose
            goal = data["goal_xyz_m"]
            error = dist(a["xyz"], goal)
            rot = Rotation.from_euler("ZYX", [a["yaw"], a["pitch"], a["roll"]], degrees=True)
            if (bool(a.get("set_down")) != set_down
                    or abs(np.dot(rot.as_quat(), tcp.quaternion_xyzw)) < cos(radians(.5))):
                raise Blocked("unexpected_pose_orientation")
            if error > .003:
                start = np.asarray(tcp.position_m)
                direction = np.asarray(goal)-start
                delta = np.asarray(a["xyz"])-start
                if (not travel or error >= dist(start, goal)-.005
                        or np.linalg.norm(np.cross(delta, direction)) > .02*np.linalg.norm(direction)
                        or np.dot(delta, direction) > np.dot(direction, direction)):
                    raise Blocked("unexpected_pose_target")
            if set_down and (dist(tcp.position_m[:2], a["xyz"][:2]) > .005
                             or tcp.position_m[2] <= a["xyz"][2]):
                raise Blocked("vertical_descent_required")
            self.move_arm(obs, ctx, a)
            if error <= .003:
                return

    def lift(self, height):
        if abs(self.capture().state.lift.height_m-height) <= .005:
            return
        _, ctx, a, _ = self.plan("lift", "lift", height_m=height, instruction="升降到本阶段要求高度。")
        if abs(a["height"]-height) > .005:
            raise Blocked("wrong_lift_height")
        if abs(verify(self.devices.lift.move_to(a["height"], context=ctx), ctx).height_m-height) > .005:
            raise Blocked("lift_goal_unconfirmed")

    def drive(self, station):
        """Bound each proposed turn/translation by the surveyed segment and fresh odometry."""
        if not self.payload or not self.payload["trial_verified"]:
            raise Blocked("trial_required")
        x_tcp, y_tcp, z_tcp = self.cfg["transport_tcp_m"]
        self.pose("transport", self.cfg["transport_tcp_m"], travel=True)
        # Fixed joints carry the TCP with the lift. Keep the configured target
        # as the reference so a displaced arm cannot redefine its own goal.
        start_height = self.capture().state.lift.height_m
        self.lift(.50)
        for waypoint in self.cfg[station+"_route"]:
            x, y, yaw = waypoint
            observations = 0
            while True:
                obs = self.capture()
                state = obs.state
                expected = (x_tcp, y_tcp, z_tcp + (state.lift.height_m - start_height))
                if (abs(state.lift.height_m-.50) > .005 or
                        dist(state.arms[self.side].tcp_pose.position_m, expected) > .01):
                    raise Blocked("transport_pose_changed")
                px, py, heading = state.base.odometry
                distance = hypot(x-px, y-py)
                if distance <= self.tol:
                    kind, limit = "turn", angle(yaw-heading)
                    if abs(limit) <= radians(self.cfg["heading_tol_deg"]):
                        break
                else:
                    turn = angle(atan2(y-py, x-px)-heading)
                    kind, limit = ("move", distance) if abs(turn) <= .005 else ("turn", turn)
                ctx, a = self.turns.decide(self, obs, "drive", "drive_"+station, dict(
                    waypoint_odom=waypoint, kind=kind, signed_limit=limit,
                    instruction="按当前 kind 选择有符号的分段距离或转角。与 signed_limit 同号且不超出范围。"))
                if a["cmd"] == "observe":
                    observations += 1
                    if observations >= 3:
                        raise Blocked("observation_budget_exhausted")
                    continue
                observations = 0
                if a["kind"] != kind or a["amount"]*limit <= 0 or abs(a["amount"]) > abs(limit)+1e-6:
                    raise Blocked("drive_outside_segment")
                command = self.devices.base.move if kind == "move" else self.devices.base.rotate
                result = verify(command(a["amount"], context=ctx), ctx)
                if result.odometry is None:
                    raise Blocked("odometry_missing")
        aligned(self.cfg, self.capture().state.base.odometry, station)
        self.lift(.40)

    def placement_frame(self, slot, returning):
        """Check the entire footprint, including the support under the measured set-down."""
        p = self.payload
        views = []
        def check(state, scene):
            pose = state.base.odometry
            aligned(self.cfg, pose, "source")
            if abs(state.lift.height_m-.40) > .005:
                raise Blocked("placement_height")
            xy = local(slot[:2], pose)
            placement_geometry(self.site, self.context_data(state), xy, returning, slot,
                               slot[2], p["radius"], scene.points)
            points = scene.points
            if views and scene.view is None:
                raise ObservationMissing("depth_review_unavailable")
            if scene.view is not None:
                views.append(scene.view)
                if len(views) == 3:
                    if scene.mapper is None:
                        raise ObservationMissing("missing_depth_calibration")
                    points = fuse_views(views, scene.mapper, self.site["margin_m"], lambda *a, **kw: None)
            delta = points-slot
            occupied = ((np.linalg.norm(delta[:, :2], axis=1) < p["radius"]+self.site["margin_m"])
                        & (delta[:, 2] > .005) & (delta[:, 2] < p["height"]))
            if occupied.any():
                if scene.view and occupied.sum() <= SPARSE_MAX_POINTS and len(views) < 3:
                    raise ObservationMissing("recheck_sparse_depth")
                raise Blocked("placement_occupied")
            if len(views) == 2:
                raise ObservationMissing("second_depth_confirmation_required")
            return dict(contact_xyz_m=[*xy.tolist(), slot[2]+p["offset"]], support_verified=True)
        return self.capture(check)

    def place(self, slot, *, returning):
        p = self.payload
        if not p or not p["trial_verified"]:
            raise Blocked("unverified_placement")
        side = p["arm"]
        def placement():
            return self.placement_frame(slot, returning)

        self.pose("above_return_slot" if returning else "above_staging",
                  lambda obs, d: np.array(d["contact_xyz_m"])+[0, 0, .10], read=placement, travel=True)
        self.pose("set_down", lambda obs, d: d["contact_xyz_m"], read=placement, set_down=True)
        def supported():
            obs, details = placement()
            bottom, _ = bottle_pose(obs.state, p)
            if dist(xyz_world(bottom, obs.state.base.odometry), slot) > .005:
                raise Blocked("set_down_unconfirmed")
            return obs, details
        _, ctx, a, _ = self.plan("open", "release", supported,
                                 instruction="复核已支撑后选择开爪角度 0.8 到 1.44 rad。")
        if a.get("supported") is not True or a["rad"] < .8:
            raise Blocked("release_not_confirmed")
        opened = verify(self.devices.gripper.open(side, a["rad"], context=ctx), ctx)
        if opened.contact != "NONE" or abs(opened.opening_rad-a["rad"]) > .04:
            raise Blocked("release_unconfirmed")
        self.payload = None

        def retreat_goal(obs, _):
            if obs.state.grippers[side].contact != "NONE":
                raise Blocked("release_unconfirmed")
            tcp = obs.state.arms[side].tcp_pose
            return tcp.position_m-Rotation.from_quat(tcp.quaternion_xyzw).apply([.10, 0, 0])

        retreat = retreat_goal(self.capture(), {})
        self.pose("retreat", retreat_goal)
        def released(state, scene):
            b = scene.bottle
            at = xyz_world([*b["center_xy_m"], b["support_z_m"]], state.base.odometry)
            if (not state.empty_grippers or dist(at, slot) > self.tol
                    or dist(state.arms[side].tcp_pose.position_m, retreat) > .005
                    or abs(b["height_m"]-p["height"]) > self.tol
                    or abs(b["radius_m"]-p["radius"]) > self.tol):
                raise Blocked("returned_bottle_unconfirmed")
            return dict(bottle=b, release_verified=True, retreat_verified=True)
        def final_view():
            return self.capture(released, support=slot[2], source=returning)
        if returning:
            self.plan("finish", "verify_return", final_view, instruction="目标回到原位、夹爪已退让才 finish。")
        else:
            final_view()
