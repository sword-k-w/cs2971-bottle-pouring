"""Session-local checks for the X1 controller. No reads from previous experiments."""
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from common import to_dict_safe
from grasp.x1_real_kinematics import pinch_pose
from navigation import navigation as nav
from navigation.plan_exit import plan_exit
from navigation.station_motion import Blocked, Scene, SparseConflict, check_path, support_patch, upright
from safety.wrist_geometry import wrist_model
from safety.official_enclosures import LIMITS, enclosures

ARMS = ("left", "right")
# Maximum planar offset from the first sample of a stationary recheck.
STATIONARY_XY_TOLERANCE_M = 0.001
# Numerical deadbands only. Within the 1.5 s recheck even continuous
# translation at this threshold would stay below the 1 mm baseline limit.
STATIONARY_SPEED_M_S = .0005
STATIONARY_YAW_RAD = .00001
STATIONARY_RATE_RAD_S = .000005


def stationary(status, controller, *, allow_idle=False, lease=None, record=None):
    """Recheck a transient motion flag without issuing or replaying commands."""
    motion = status["motion"]
    if motion.get("is_navigating") is not False or type(motion.get("is_moving")) is not bool:
        raise RuntimeError("Navigation active or missing chassis feedback")
    speed = motion.get("linear_velocity", {})
    if (not motion["is_moving"] and isinstance(speed, dict)
            and not any(speed.values()) and not motion.get("angular_velocity")):
        return status

    if "safety" not in status or "health" not in status:
        raise RuntimeError("Missing safety feedback during chassis recheck")
    warnings = check_status(status)
    initial = status.get("execution", {})
    start = time.monotonic()
    baseline = None
    previous_stamp = 0
    settled = 0
    for i in range(7):
        if i:
            time.sleep(.06)
            if lease is not None:
                lease.check()
            status = controller.check_health(allow_idle=allow_idle)
            current = status.get("execution", {})
            if (check_status(status) - warnings or
                    any(current.get(k) != initial.get(k) for k in ("control_owner", "operation_mode")) or
                    (current.get("system_uptime") or 0) < (initial.get("system_uptime") or 0)):
                raise RuntimeError("Robot state changed during chassis recheck")
        motion = status["motion"]
        v = motion.get("linear_velocity") or {}
        w = motion.get("angular_velocity")
        if (motion.get("is_navigating") is not False or type(motion.get("is_moving")) is not bool
                or not isinstance(v, dict)
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in (v.get("x"), v.get("y"), v.get("resultant"), w))):
            if record is not None:
                # Invalid data can contain NaN, which the JSONL logger rejects.
                record("stationary_rejected", reason="navigation_or_invalid_feedback", raw=repr(motion))
            raise RuntimeError("Navigation active or invalid chassis feedback")
        if max(math.hypot(v["x"], v["y"]), abs(v["resultant"])) > STATIONARY_SPEED_M_S:
            if record is not None:
                record("stationary_rejected", reason="translation", motion=motion)
            raise RuntimeError("Chassis translation during recheck")
        msg = controller.robot.chassis.get_odometry(timeout=.5)
        pose = nav.odom_pose(msg)
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if baseline is None:
            baseline = pose
        offset_m = math.dist(pose[:2], baseline[:2])
        yaw_delta = nav.angle(pose[2]-baseline[2])
        if record is not None:
            record("stationary_recheck", motion=motion, stamp_ns=stamp, pose=pose.tolist(),
                   offset_m=offset_m, yaw_delta_rad=yaw_delta)
        # Subtracting nonzero coordinates can round an exact 1 mm offset up.
        outside = offset_m > STATIONARY_XY_TOLERANCE_M and not math.isclose(
            offset_m, STATIONARY_XY_TOLERANCE_M, rel_tol=0., abs_tol=1e-12)
        if outside or abs(yaw_delta) > STATIONARY_YAW_RAD:
            raise RuntimeError("Odometry changed during chassis recheck")
        if stamp <= 0 or stamp < previous_stamp or time.monotonic()-start > 1.5:
            raise RuntimeError("Invalid or late odometry during chassis recheck")
        if motion["is_moving"] or abs(w) > STATIONARY_RATE_RAD_S:
            settled = 0
        elif stamp > previous_stamp:
            settled += 1
        previous_stamp = stamp
        if settled == 2:
            return status
    raise Blocked("Chassis did not settle on fresh feedback")


def check_status(status):
    safety = status["safety"]
    faults = {k for k, v in safety.get("component_health", {}).items() if v == "error"}
    if (safety.get("emergency_stop_active") is not False or safety.get("fault_alerts") != []
            or status["health"].get("active_error_count") != 0
            or faults - {"body", "left_gripper", "right_gripper"}):
        raise RuntimeError("Emergency stop, active error or unexpected component fault")
    return faults


def require_success(reply):
    if reply.is_success is not True:
        raise RuntimeError("SDK rejected command")


def near(a, b, tolerance):
    return bool(np.all(np.abs(np.subtract(a, b)) <= tolerance))


def near_pose(a, b, tolerance):
    return near(a[:2], b[:2], tolerance) and abs(nav.angle(a[2]-b[2])) <= tolerance


def sample(body, key, end, step):
    start = np.array(body[key])
    count = max(1, math.ceil(float(np.max(abs(start-end)))/step))
    for value in np.linspace(start, end, count+1):
        yield dict(body, **{key: value.tolist()})


class Supervisor:
    def __init__(self, controller, lease, site, record):
        self.c, self.lease, self.site, self.record = controller, lease, site, record
        self.cables = wrist_model(site)
        self.mask = site.get("self_mask_m", .008)
        self.margin = max(.04, site["margin_m"])
        self.bounds = site["verified_bounds_m"]
        self.payload = self.transport = self.bottle = None
        self.release_goal = None  # An attempted release remains unresolved until verify_action.
        self.support = site["support_z_m"]
        self.warnings = None
        self.survey = self.origin = self.uptime = None
        self.views = []
        self.stopped = False
        self.holding = False
        self.returning = False
        self.cancel_event = None

    def check_cancelled(self):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise RuntimeError("Python session stop requested")

    @property
    def placement_z(self):
        return self.site["support_z_m" if self.returning else "table_z_m"]

    def begin_return(self, arm):
        """Only the local session owner may request a transition out of hold."""
        if (not self.holding or self.returning or not self.payload
                or self.payload["arm"] != arm or not self.payload["trial_verified"]):
            raise RuntimeError("Invalid return handoff")
        self.current()
        self.transport = None
        self.invalidate_survey()
        self.returning = True
        self.holding = False

    def read(self, moving=False):
        self.lease.check()
        status = self.c.check_health(allow_idle=False)
        warnings = check_status(status)
        if self.warnings is not None and warnings - self.warnings:
            raise RuntimeError("New component error: " + str(sorted(warnings - self.warnings)))
        self.warnings = warnings
        uptime = status["execution"].get("system_uptime")
        if uptime is not None and self.uptime is not None and uptime < self.uptime:
            raise RuntimeError("Robot rebooted")
        self.uptime = uptime
        if not moving:
            stationary(status, self.c, lease=self.lease, record=self.record)
        b = self.c.read_live_joints_and_body()
        for side in ARMS:
            if not np.isfinite([*b["q_"+side], b[f"grip_{side}_rad"], b["lift_m"],
                                *b["head_pitch_yaw_rad"]]).all():
                raise RuntimeError("Invalid body feedback")
        try:
            # Intentional separation changes the grip, but never disables tilt monitoring.
            upright(b, self.payload, release_goal=self.release_goal)
        except Blocked as exc:
            raise RuntimeError("Measured bottle tilt") from exc
        return b

    def stop(self):
        if self.stopped:
            return
        # Never acquire control or change mode to stop another owner.
        nav.velocity(self.c, 0., 0.)
        time.sleep(.4)
        stationary(self.c.check_health(allow_idle=False), self.c, record=self.record)
        self.stopped = True
        self.record("base_stopped", pose=nav.odom(self.c).tolist())

    def invalidate_survey(self):
        self.survey = None

    def require_map_age(self):
        if self.survey is None or time.monotonic()-self.survey_time > self.site["max_age_s"]:
            raise Blocked("Fresh survey required")

    def require_survey(self):
        self.require_map_age()
        if not near_pose(nav.odom(self.c), self.survey_pose, .008):
            raise Blocked("Survey invalidated by chassis movement")

    def measure_scene(self, obs, status):
        stationary(status, self.c, lease=self.lease, record=self.record)
        self.read()
        self.origin = nav.odom(self.c)
        self.turn = Path(obs["step_dir"]).parent
        self.seen = time.monotonic()
        self.views = []
        self.points = nav.surface(self.c, obs, self.origin, self.payload, self.mask, self.cables,
                                  views=self.views)
        scene = dict(table_z_m=self.site["table_z_m"], support_z_m=self.support,
                     obstacles_xyr_top_m=[], odom=self.origin.tolist(), payload=self.payload, holding=self.holding)
        return scene

    def current(self):
        if time.monotonic()-self.seen > self.site["max_age_s"]:
            raise Blocked("Refresh observation before motion")
        if not near_pose(nav.odom(self.c), self.origin, .008):
            raise Blocked("Chassis changed since observation")
        return self.read()

    def approve_action(self, context, a):
        self.require_resolved_release()
        self.check_cancelled()
        if self.holding and a["cmd"] != "sense":
            raise Blocked("Holding position. Motion disabled.")
        self.stopped = False
        state = self.current()
        for k in ("q_left", "q_right", "head_pitch_yaw_rad", "lift_m", "grip_left_rad", "grip_right_rad"):
            if not near(context["body"][k], state[k], .01):
                raise Blocked("Body changed since observation")
        if a["cmd"] not in ("drive", "sense", "plan_exit", "transport"):
            self.invalidate_survey()
        if a["cmd"] in ("pose", "open", "close", "lift"):
            self.transport = None
        if not self.payload:
            self.bottle = None
        if "bottle" in context and not self.payload:
            self.bottle = context["bottle"]
            self.bottle_time = self.seen
        self.contact_plane = None
        if a.get("set_down") and (not self.payload or a["arm"] != self.payload["arm"]):
            raise Blocked("No bottle in the specified arm")
        if a["cmd"] == "pose" and self.payload and a["arm"] == self.payload["arm"]:
            if not self.payload["trial_verified"]:
                side = self.payload["arm"]
                pinch, _ = pinch_pose(side, state["q_"+side], state["lift_m"])
                if (not near(pinch[:2], a["xyz"][:2], .005) or
                        not pinch[2] < a["xyz"][2] <= self.payload["start_z"]+.06):
                    raise Blocked("Check the grip with a short vertical trial first")
                self.contact_plane = self.support
            elif a.get("set_down"):
                pos, _ = pinch_pose(a["arm"], state["q_"+a["arm"]], state["lift_m"])
                bottom = a["xyz"][2]-self.payload["offset"]
                if (not near(pos[:2], a["xyz"][:2], .003) or pos[2] <= a["xyz"][2]
                        or not 0 <= bottom-self.placement_z <= .005):
                    raise Blocked("Set-down requires vertical descent to measured support")
                self.contact_plane = self.placement_z
            context["carried"] = self.payload
        return True

    def stationary_scene(self, side=None):
        points = self.points
        if side and not self.payload and self.bottle and time.monotonic()-self.bottle_time < self.site["max_age_s"]:
            # Intentional contact: omit only the observed target from the gripper check.
            bottle = self.bottle
            xy = nav.world(np.array([[*bottle["center_xy_m"], 0.]]), self.origin)[0, :2]
            target = ((np.linalg.norm(points[:, :2]-xy, axis=1) <= bottle["radius_m"]) &
                      (points[:, 2] > bottle["support_z_m"]) & (points[:, 2] <= bottle["top_z_m"]))
            points = points[~target]
        return Scene(points, self.bounds, self.cables)

    def approve_path(self, context, state, plan, path):
        side = plan["arm"]
        self.arm = side
        self.initial = state
        self.start_odom = self.origin.copy()
        states = [dict(state, **{"q_"+side: q.tolist()}) for q in path]
        self._review(state, lambda: self._check_arm_path(context, state, side, states))
        self.current()
        return True

    def _review(self, body, check):
        """Retry only the geometric calculation. No SDK command is inside check."""
        try:
            check()
            return
        except SparseConflict as exc:
            if not self.views:
                raise
            self.record("depth_recheck", reason=str(exc))
        keys = ("q_left", "q_right", "head_pitch_yaw_rad", "lift_m", "grip_left_rad", "grip_right_rad")
        for _ in range(2):
            self.check_cancelled()
            self.current()
            obs = self.c.capture_step_observation(f"recheck-{len(self.views)}", output_root=self.turn)
            pose = nav.odom(self.c)
            if (not near_pose(pose, self.origin, .001) or
                    any(not near(obs["body"][k], body[k], .003) for k in keys)):
                raise Blocked("Pose changed during depth recheck")
            nav.surface(self.c, obs, pose, self.payload, self.mask, self.cables, views=self.views)
        self.points = nav.fuse_views(self.views, self.c.mapper, self.site["margin_m"], self.record)
        current = self.current()
        if any(not near(current[k], body[k], .003) for k in keys):
            raise Blocked("Pose changed during depth recheck")
        check()

    def _check_stationary(self, body, states, moving=None, *, side=None, margin=None):
        # Materialize generators so a second pass checks every waypoint.
        states = list(states)
        if margin is None:
            margin = self.site["margin_m"]
        def check():
            check_path(self.stationary_scene(side), self.origin, states, self.payload,
                       margin, self.record, moving)
        self._review(body, check)

    def _check_arm_path(self, context, state, side, states):
        margin = self.site["margin_m"]
        check_path(self.stationary_scene(), self.origin, states, self.payload, margin, self.record,
                   lambda name: (name.startswith(side+"_arm") and "gripper" not in name)
                   or name == side+"_wrist_cable")
        check_path(self.stationary_scene(side), self.origin, states, self.payload, margin, self.record,
                   lambda name: name.startswith(side+"_arm_gripper"))
        if self.payload and self.payload["arm"] == side:
            scene = self.stationary_scene()
            if self.contact_plane is not None:
                # The trial starts at contact, the set-down ends there. Apply
                # the depth tolerance only to this footprint and only for the
                # bottle. The commanded bottom still may not enter the support.
                contact_body = states[-1] if self.payload["trial_verified"] else state
                p, rot = pinch_pose(side, contact_body["q_"+side], state["lift_m"])
                bottom = p - self.payload["offset"]*rot.apply(self.payload["axis_local"])
                center = nav.world(bottom[None, :], self.origin)[0]
                center[2] = self.contact_plane
                tol = (self.site.get("transfer") or {}).get("position_tol_m", .005)
                patch = support_patch(self.points, center, self.payload["radius"], tol)
                contact = (self.points[:, 2] <= self.contact_plane) | patch
                if contact.all() and not patch.any():
                    raise Blocked("Insufficient contact observations")
                scene = Scene(self.points, self.bounds, self.cables, contact=contact)
                for sample_body in states:
                    pos, rot = pinch_pose(side, sample_body["q_"+side], state["lift_m"])
                    axis = rot.apply(self.payload["axis_local"])
                    low = pos[2]-self.payload["offset"]*axis[2]-np.linalg.norm(axis[:2])*self.payload["radius"]
                    if low < self.contact_plane-1e-5:
                        raise Blocked("Bottle would penetrate support")
            check_path(scene, self.origin, states, self.payload, margin, self.record,
                       lambda name: name == "bottle",
                       cylinders=context["scene"]["obstacles_xyr_top_m"])

    def approve_step(self, current, index, target):
        self.check_cancelled()
        self.lease.check()
        if time.monotonic()-self.seen > self.site["max_age_s"]:
            raise RuntimeError("Scene expired during arm segment")
        try:
            upright(current, self.payload)
        except Blocked as exc:
            raise RuntimeError("Measured bottle tilt during motion") from exc
        self.record("arm_step", arm=self.arm, index=index, measured=current, target=target.tolist())
        if not near_pose(nav.odom(self.c), self.start_odom, .008):
            return False
        keys = ["lift_m", "q_right" if self.arm == "left" else "q_left"]
        return all(near(current[k], self.initial[k], .01) for k in keys)

    def verify_result(self, plan, result):
        desired = Rotation.from_euler("ZYX", plan["zyx_deg"], degrees=True)
        actual = Rotation.from_euler("ZYX", result["zyx_deg"], degrees=True)
        # move_segment requires a literal True from every approval hook.
        return bool(np.linalg.norm(np.subtract(plan["xyz_m"], result["xyz_m"])) < .01
                    and (desired*actual.inv()).magnitude() < np.deg2rad(3))

    def require_resolved_release(self):
        if self.release_goal is not None:
            raise RuntimeError("Unconfirmed release: motion disabled, manual takeover required")

    def verify_action(self, context, a, result):
        body = self.read()
        if self.release_goal is not None:
            side = self.payload["arm"]
            opening = body[f"grip_{side}_rad"]
            if (a["cmd"] != "open" or a["arm"] != side or a["rad"] != self.release_goal
                    or result.get("contact_candidate") is not False
                    or not near(opening, self.release_goal, .045)
                    or opening <= self.payload["grip"] + .04):
                raise RuntimeError("Gripper release not verified")
            self.support = self.placement_z
            self.payload = None
            self.release_goal = None
        return True

    def transport_check(self, body):
        if self.holding:
            raise Blocked("Motion disabled during hold")
        if not near(body["lift_m"], .50, .005):
            raise Blocked("Measured lift is not at 50 cm")
        if self.transport is None or any(not near(body["q_"+s], self.transport["q_"+s], .045) for s in ARMS):
            raise Blocked("Confirm transport posture before survey and drive")
        if self.payload:
            if not self.payload["trial_verified"]:
                raise Blocked("Trial lift not confirmed")
            upright(body, self.payload)

    def set_head(self, yaw, pitch):
        from x2robot.sdk import HeadPose
        b = self.read()
        for key, v in (("head_yaw_joint", yaw), ("head_pitch_joint", pitch)):
            lo, hi = LIMITS[key]
            if not lo <= v <= hi:
                raise Blocked("Head target outside model limits")
        self._check_stationary(b, sample(b, "head_pitch_yaw_rad", [pitch, yaw], .03),
                               lambda n: n.startswith("head_"))
        self.current()
        self.check_cancelled()
        require_success(self.c.robot.head.set_pose(HeadPose(yaw=yaw, pitch=pitch), timeout=2))
        for _ in range(55):
            if near(self.read()["head_pitch_yaw_rad"], [pitch, yaw], .018):
                time.sleep(.35)
                return
            time.sleep(.1)
        raise RuntimeError("Head did not settle")

    def scan(self):
        self.invalidate_survey()
        first_seen = self.seen
        for i, (yaw, pitch) in enumerate(self.site["views_rad"]):
            self.set_head(yaw, pitch)
            obs = self.c.capture_step_observation(f"view-{i}", output_root=self.turn)
            pose = nav.odom(self.c)
            if not near_pose(pose, self.origin, .008):
                raise RuntimeError("Chassis changed during survey")
            points = nav.surface(self.c, obs, pose, self.payload, self.mask, self.cables, views=self.views)
            self.points = np.concatenate([self.points, points])
        self.survey = nav.fuse_views(self.views, self.c.mapper, self.margin, self.record)
        self.points = self.survey
        self.survey_pose = self.origin.copy()
        self.survey_time = first_seen
        np.save(self.turn/"world-cloud.npy", self.survey)
        return dict(points=len(self.survey), origin=self.origin.tolist())

    def lift(self, height):
        from x2robot.sdk import LiftPosition
        b = self.read()
        if self.payload and not self.payload["trial_verified"]:
            raise Blocked("Lift requires verified grasp")
        self._check_stationary(b, sample(b, "lift_m", height, .006),
                               lambda n: not n.startswith(("chassis", "left_wheel", "right_wheel")))
        self.current()
        for waypoint in list(sample(b, "lift_m", height, .015))[1:]:
            self.read()
            self.check_cancelled()
            require_success(self.c.robot.lift.set_lift_position(LiftPosition(position=waypoint["lift_m"]), timeout=1.2))
            for _ in range(35):
                measured = self.read()
                if any(not near(measured["q_"+s], b["q_"+s], .045) for s in ARMS):
                    raise RuntimeError("Arm drift during lift")
                if near(measured["lift_m"], waypoint["lift_m"], .003):
                    break
                time.sleep(.15)
            else:
                raise RuntimeError("Lift did not settle")
        return dict(measured_m=measured["lift_m"])

    def gripper(self, a):
        self.require_resolved_release()
        from x2robot.sdk import GripperPosition
        side = a["arm"]
        b = self.read()
        closing = a["cmd"] == "close"
        key = f"grip_{side}_rad"
        pos, rot = pinch_pose(side, b["q_"+side], b["lift_m"])
        if closing:
            if self.payload or not self.bottle or time.monotonic()-self.bottle_time > self.site["max_age_s"]:
                raise Blocked("Need fresh bottle dimensions and empty gripper")
            bottle = self.bottle
            offset = float(pos[2]-bottle["support_z_m"])
            if (not 0 < offset < bottle["height_m"] or
                    np.linalg.norm(pos[:2]-bottle["center_xy_m"]) > bottle["radius_m"]):
                raise Blocked("Pinch centre outside observed bottle")
        elif self.payload and side == self.payload["arm"]:
            if (a.get("supported") is not True or
                    not near(pos[2]-self.payload["offset"], self.placement_z, .005)):
                raise Blocked("Release requires observed table support")
        goal = .02 if closing else a["rad"]
        if (closing and b[key] <= .14) or (not closing and goal <= b[key]):
            raise Blocked("Gripper command inconsistent with current opening")
        self._check_stationary(b, sample(b, key, goal, .05),
                               lambda n: n.startswith(side+"_arm_gripper"), side=side)
        motor = getattr(self.c.robot, side+"_gripper")
        self.current()
        releasing = not closing and self.payload is not None and self.payload["arm"] == side
        for state in list(sample(b, key, goal, .075 if closing else .16))[1:]:
            self.read()
            target = state[key]
            self.check_cancelled()
            if releasing:
                self.release_goal = goal
            require_success(motor.set_position(GripperPosition(position=target), timeout=1.))
            time.sleep(.36 if closing else .24)
            measured = self.read()[key]
            if closing and measured-target >= .065:
                if not .14 <= measured < .72:
                    raise RuntimeError("Unexpected gripper resistance")
                self.payload = dict(arm=side, offset=offset, height=bottle["height_m"],
                                    radius=bottle["radius_m"], grip=measured, trial_verified=False,
                                    axis_local=rot.inv().apply([0, 0, 1]).tolist(),
                                    start_z=float(pos[2]))
                self.bottle = None
                return dict(contact_candidate=True, measured=measured)
        if not closing:
            if not near(measured, goal, .045):
                raise RuntimeError("Gripper opening not verified")

        if closing and measured >= .14:
            raise RuntimeError("Ambiguous gripper resistance")
        return dict(contact_candidate=False, measured=measured)

    def execute_auxiliary(self, context, a):
        self.require_resolved_release()
        cmd = a["cmd"]
        if cmd == "hold":
            if not self.payload or not self.payload["trial_verified"]:
                raise Blocked("Hold needs a verified grasp")
            self.stop()
            self.holding = True
            return dict(holding=True, body=self.read(), odom=nav.odom(self.c).tolist())
        if cmd == "sense":
            readings = {}
            for name, fn in [("odom", self.c.robot.chassis.get_odometry),
                             ("lidar", self.c.robot.radar.get_laser_scan)]:
                try:
                    readings[name] = to_dict_safe(fn(timeout=1))
                except Exception as exc:
                    readings[name] = {"warning": str(exc)}
            return readings
        if cmd == "head":
            self.set_head(a["yaw"], a["pitch"])
            return dict(head=self.read()["head_pitch_yaw_rad"])
        if cmd == "survey":
            return self.scan()
        if cmd == "lift":
            return self.lift(a["height"])
        if cmd in ("open", "close"):
            return self.gripper(a)
        if cmd == "confirm_grip":
            if not self.payload:
                raise Blocked("No contact candidate")
            if self.payload["trial_verified"]:
                raise Blocked("Trial lift already confirmed for this grip")
            side = self.payload["arm"]
            b = self.read()
            pos, _ = pinch_pose(side, b["q_"+side], b["lift_m"])
            if not .01 <= pos[2]-self.payload["start_z"] <= .06:
                raise Blocked("Trial lift not observed")
            self.payload["trial_verified"] = True
            return dict(grip_confirmed=True)
        if cmd == "transport":
            b = self.read()
            if not near(b["lift_m"], .50, .005):
                raise Blocked("Transport requires measured 50 cm lift")
            if self.payload:
                side = self.payload["arm"]
                if not .15 < b[f"grip_{side}_rad"] < .72:
                    raise Blocked("Transport grip outside observed range")
            if self.payload and not self.payload["trial_verified"]:
                raise Blocked("Verify grasp before transport")
            # Validate all parts at transport height before accepting the posture.
            self._check_stationary(b, [b], margin=self.margin)
            self.transport = b
            return dict(transport=b)
        if cmd in ("drive", "plan_exit"):
            self.require_survey()
            b = self.read()
            self.transport_check(b)
            points = np.concatenate([self.survey, self.points, nav.world(nav.lidar(self.c), self.origin)])
            scene = Scene(points, self.bounds, self.cables)
            if cmd == "plan_exit":
                return plan_exit(scene, enclosures(b, self.payload, self.cables), self.origin,
                                 np.array(a["goal"]), self.margin)
            try:
                return nav.drive(self, scene, a)
            finally:
                self.bottle = None
        raise Blocked("Unsupported command")
