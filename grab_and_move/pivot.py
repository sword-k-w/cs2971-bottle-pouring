"""X1 lip pivot. Positions in holding-arm neutral frame, metres, absolute bottle angles in degrees."""
from dataclasses import dataclass, replace
from functools import cached_property
from math import atan2, ceil, degrees, radians

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from exp.grasp.x1_real_kinematics import (GRASP_CENTER_M, JOINT_LOWER, JOINT_UPPER,
                                          arm_chain_tfs, solve_arm_ik)
from exp.safety.self_collision import REQUIRED, clearance
from robot.errors import RobotError
from .console_feedback import finite_number
from .pick_gpt import EndPose


UP = np.array([0., 0., 1.])
PLANE_TOL_M = .002
LIP_HEIGHT_M = (.005, .15)
MOUTH_TOL_M = .005
LIP_TOL_M = .003
AXIS_PRIOR_TOL_DEG = 15.
J6_POUR_TILT_DEG = 70  # Expected onset of flow, not a joint angle.
J6_SAMPLE_DEG = .5


@dataclass(frozen=True)
class AlignmentLimits:
    step_m: float
    step_deg: float
    tilt_increase_deg: float
    total_m: float
    total_deg: float
    max_moves: int


SPILL_LIMITS = AlignmentLimits(.020, 0., 0., .020, 0., 1)
ALIGNMENT_LIMITS = {
    "approach": AlignmentLimits(.020, 5., 5., .150, 30., 10),
    "fine": AlignmentLimits(.010, 2., .5, .050, 6., 6),
    "spill": replace(SPILL_LIMITS, step_deg=.5, tilt_increase_deg=.5, total_deg=.5),
}
# Leave tracking headroom inside the measured-motion limits above.
PLAN_LIMITS = {
    "approach": replace(ALIGNMENT_LIMITS["approach"], step_m=.015, step_deg=3., tilt_increase_deg=3.),
    "fine": replace(ALIGNMENT_LIMITS["fine"], step_m=.007, step_deg=1., tilt_increase_deg=.3),
}
MAX_REPLANS_PER_STAGE = 2
GAP_MARGIN_M = .004  # 1 mm half slice + 3 mm nominal clearance


class BottleClearanceError(RobotError):
    """Bottle envelope failed the cylinder clearance check for this pose."""


def check(condition, reason):
    if not condition:
        raise RobotError(reason)


def vector(raw, size=3):
    check(isinstance(raw, (tuple, list)) and len(raw) == size and all(map(finite_number, raw)),
          f"需要 {size} 个有限数值")
    return np.array(raw, dtype=float)


def validate_motion(angle_deg, speed_deg_s):
    if not finite_number(angle_deg) or not 30 <= angle_deg <= 90:
        raise ValueError("外部目标倾角须在 30–90°")
    if not finite_number(speed_deg_s) or not 5 <= speed_deg_s <= 20:
        raise ValueError("倾倒和回正角速度须在 5–20°/s")


def rotation(pose):
    check(pose.frame in ("left_zero", "right_zero"), "需要机械臂零位系末端位姿")
    return Rotation.from_euler("xyz", pose.rpy_deg, degrees=True)


def make_pose(position, rot, frame="left_zero"):
    return EndPose(frame, tuple(map(float, position)),
                   tuple(map(float, rot.as_euler("xyz", degrees=True))))


@dataclass(frozen=True)
class Bottle:
    upright_rpy_deg: tuple[float, float, float]
    grip_to_mouth_m: float
    lip_radius_m: float
    height_m: float
    body_radius_m: float
    cylinder_outer_radius_m: float
    # Per-hold displacement from the pinch centre to the closest point on the axis.
    lateral_local_m: tuple[float, float, float] = (0., 0., 0.)
    # Contiguous from the mouth. Each pair is (end depth, maximum outer radius).
    upper_sections_m: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):
        angles = vector(self.upright_rpy_deg)
        check(np.max(abs(angles)) <= 180 and all(map(finite_number, (
            self.grip_to_mouth_m, self.lip_radius_m, self.height_m,
            self.body_radius_m, self.cylinder_outer_radius_m)))
            and .01 < self.grip_to_mouth_m < self.height_m <= .5
            and 0 < self.lip_radius_m <= self.body_radius_m < .1
            and 0 < self.cylinder_outer_radius_m < .1, "请补全并核实瓶身、瓶口和量筒尺寸及直立角")
        lateral = vector(self.lateral_local_m)
        check(np.linalg.norm(lateral) < self.body_radius_m and abs(lateral @ self.axis_local) < 1e-7,
              "夹持偏心超出瓶身或与瓶轴不垂直")
        check(isinstance(self.upper_sections_m, (list, tuple)), "瓶颈和瓶肩分段须为数组")
        sections = []
        start, min_radius = 0., self.lip_radius_m
        for section in self.upper_sections_m:
            end, radius = vector(section, 2).tolist()
            check(start < end < self.height_m and min_radius <= radius <= self.body_radius_m,
                  "瓶身分段深度须递增且小于瓶高，外半径须从瓶口到瓶身不递减且不超过最大半径")
            sections.append((end, radius))
            start, min_radius = end, radius
        object.__setattr__(self, "upper_sections_m", tuple(sections))

    @property
    def axis_local(self):
        return Rotation.from_euler("xyz", self.upright_rpy_deg, degrees=True).inv().apply(UP)

    def geometry(self, pose, tcp_offset):
        rot = rotation(pose)
        axis = rot.apply(self.axis_local)
        mouth = pose.position_m + rot.apply(np.add(tcp_offset, self.lateral_local_m)) + axis * self.grip_to_mouth_m
        return mouth, axis

    def angle(self, pose):
        n = rotation(pose).apply(self.axis_local)
        return degrees(atan2(np.linalg.norm(n[:2]), n[2]))

    def lip_geometry(self, pose, tcp_offset, upright_xy=None):
        """Return the lowest lip point and the normal of the vertical rotation plane."""
        mouth, n = self.geometry(pose, tcp_offset)
        horizontal = np.linalg.norm(n[:2])
        if horizontal > 1e-9:
            direction = np.r_[n[:2]/horizontal, 0.]
            # Gravity projected onto the plane perpendicular to the bottle axis.
            radial = direction*n[2] - horizontal*UP
        else:
            # All points on a level rim are equally low. Select the pouring side.
            if upright_xy is None:
                upright_xy = (0., -1. if pose.frame == "left_zero" else 1.)
            direction = np.r_[upright_xy, 0.]
            radial = direction
        return mouth + self.lip_radius_m*radial, np.cross(UP, direction)

    @property
    def center_tol_m(self):
        return min(.003, self.cylinder_outer_radius_m/4)

    def check_alignment(self, lip, normal, rim):
        relative = lip-rim
        check(LIP_HEIGHT_M[0] <= relative[2] <= LIP_HEIGHT_M[1], "瓶口最低点高度不合适")
        check(np.linalg.norm(relative[:2]) <= self.center_tol_m, "瓶口最低点未对准量筒口中心上方")
        check(abs(relative @ normal) <= PLANE_TOL_M, "量筒轴线偏离瓶子旋转平面")

    def check_lip(self, pose, tcp, observed, aligned_rim=None, upright_xy=None):
        lip, normal = self.lip_geometry(pose, tcp, upright_xy)
        check(np.linalg.norm(lip-observed) <= LIP_TOL_M, "视觉下沿与本次夹持几何不一致")
        if aligned_rim is not None:
            self.check_alignment(lip, normal, aligned_rim)
            self.check_alignment(observed, normal, aligned_rim)
            self.check_gap(*self.geometry(pose, tcp), aligned_rim)
        return lip, normal

    @cached_property
    def _slices(self):
        # Sample both sides of each radius change, even for a section shorter than 2 mm.
        depths, radii = [], []
        start = 0.
        for end, radius in (*self.upper_sections_m, (self.height_m, self.body_radius_m)):
            samples = np.linspace(start, end, ceil((end-start)/.002)+1)
            depths.append(samples)
            radii.append(np.full_like(samples, radius))
            start = end
        return np.concatenate(depths), np.concatenate(radii)

    def check_gap(self, mouth, axis, rim):
        depths, radii = self._slices
        centers = mouth - depths[:, None]*axis
        bottom = centers[:, 2] - radii*np.linalg.norm(axis[:2]) - rim[2]
        distance = np.linalg.norm(centers[:, :2]-rim[:2], axis=1)
        required = radii + self.cylinder_outer_radius_m + GAP_MARGIN_M
        blocked = np.flatnonzero((bottom <= GAP_MARGIN_M) & (distance <= required))
        if blocked.size:
            i = blocked[0]
            raise BottleClearanceError(
                f"瓶身包络与量筒净空不足，沿瓶轴从瓶口向下 {depths[i]*1000:.1f} mm，"
                f"截面半径 {radii[i]*1000:.1f} mm，截面最低点相对筒口 {bottom[i]*1000:+.1f} mm，"
                f"截面中心到筒轴水平距离 {distance[i]*1000:.1f} mm"
                f"（最低点不高于筒口 {GAP_MARGIN_M*1000:g} mm 时须大于 {required[i]*1000:.1f} mm）")


class GripFit:
    """One hold, in the gripper frame. Never average world coordinates across moves."""

    def __init__(self, prior: Bottle):
        self.prior = prior
        self.samples = []

    def _bottle(self, offset, axis):
        axis = axis / np.linalg.norm(axis)
        distance = float(offset @ axis)
        lateral = offset - distance*axis
        # Only the upright axis is observable on a round bottle. Preserve the prior
        # heading by applying the shortest correction that brings this axis to +Z.
        prior = Rotation.from_euler("xyz", self.prior.upright_rpy_deg, degrees=True)
        correction, _ = Rotation.align_vectors(UP, prior.apply(axis))
        upright = (correction*prior).as_euler("xyz", degrees=True)
        return replace(self.prior, upright_rpy_deg=tuple(upright.tolist()), grip_to_mouth_m=distance,
                       lateral_local_m=tuple(lateral.tolist()))

    def check_sample(self, pose, tcp, *, mouth_m, axis, lip_m=None, aligned_rim=None):
        inv = rotation(pose).inv()
        offset = inv.apply(vector(mouth_m)-pose.position_m) - tcp
        n = inv.apply(vector(axis))
        check(abs(np.linalg.norm(n)-1) < .01, "视觉瓶轴须为从瓶底指向瓶口的单位向量")
        n /= np.linalg.norm(n)
        check(n @ self.prior.axis_local >= np.cos(radians(AXIS_PRIOR_TOL_DEG)), "瓶轴与直立先验偏差过大")
        sample = self._bottle(offset, n)
        check(sample.angle(pose) <= 90.000001, "观测瓶身超过水平")
        if lip_m is not None:
            sample.check_lip(pose, tcp, vector(lip_m), aligned_rim)
        return offset, n

    def observe(self, pose, tcp, *, mouth_m, axis, lip_m=None, aligned_rim=None):
        offset, n = self.check_sample(pose, tcp, mouth_m=mouth_m, axis=axis, lip_m=lip_m, aligned_rim=aligned_rim)
        samples = self.samples + [(offset, n)]
        mean_offset, mean_axis = np.mean(samples, axis=0)
        fitted = self._bottle(mean_offset, mean_axis)
        if lip_m is not None:
            fitted.check_lip(pose, tcp, vector(lip_m), aligned_rim)
        self.samples = samples
        return fitted


@dataclass(frozen=True)
class Pivot:
    bottle: Bottle
    tcp_offset: np.ndarray
    rim: np.ndarray
    point: np.ndarray
    axis: np.ndarray
    upright: Rotation
    lip_local: np.ndarray
    frame: str = "left_zero"

    @classmethod
    def establish(cls, bottle, offset, pose, *, direction_xy, pivot_m, rim_m, mouth_m):
        tcp, rim, proposed = vector(offset), vector(rim_m), vector(pivot_m)
        direction = np.r_[vector(direction_xy, 2), 0.]
        check(abs(np.linalg.norm(direction)-1) < .01, "倾倒方向须为水平单位向量")
        direction /= np.linalg.norm(direction)
        check(direction[1] < -.7 if pose.frame == "left_zero" else direction[1] > .7, "持瓶臂须向内倾倒")
        mouth, _ = bottle.geometry(pose, tcp)
        check(np.linalg.norm(mouth-vector(mouth_m)) <= MOUTH_TOL_M, "视觉瓶口与本次夹持估计不一致")
        angle = bottle.angle(pose)
        check(angle <= 90.000001, "起始倾角超出范围")
        point, axis = bottle.check_lip(pose, tcp, proposed, rim, direction[:2])
        check(np.cross(axis, UP) @ direction >= np.cos(radians(5)), "倾倒平面与瓶轴不一致")
        upright = Rotation.from_rotvec(-axis*radians(angle))*rotation(pose)
        local = rotation(pose).inv().apply(point-pose.position_m)
        return cls(bottle, tcp, rim, point, axis, upright, local, pose.frame)

    def pose_at(self, angle_deg):
        # Measured starts and interpolated poses can be below the minimum command.
        if not finite_number(angle_deg) or not 0 <= angle_deg <= 90:
            raise ValueError("几何倾角须在 0–90°")
        rot = Rotation.from_rotvec(self.axis*radians(angle_deg))*self.upright
        return make_pose(self.point-rot.apply(self.lip_local), rot, self.frame)

    def verify(self, measured, expected_angle):
        actual = self.bottle.angle(measured)
        self.bottle.check_gap(*self.bottle.geometry(measured, self.tcp_offset), self.rim)
        lip = measured.position_m + rotation(measured).apply(self.lip_local)
        error = (rotation(measured).inv()*rotation(self.pose_at(expected_angle))).magnitude()
        check(abs(actual-expected_angle) <= 1 and error <= radians(1)
              and np.linalg.norm(lip-self.point) <= .004, "瓶轴、倾角或虚拟支点跟踪超差")
        return actual


@dataclass(frozen=True)
class ArmModel:
    origin: np.ndarray
    tcp: np.ndarray
    lift: float
    head: tuple[float, float]
    side: str = "left"

    def fk(self, joints):
        tf = arm_chain_tfs(self.side, joints, self.lift)["gripper_base"]
        return make_pose(tf[:3, 3]-self.origin, Rotation.from_matrix(tf[:3, :3]), self.side+"_zero")

    def check_joints(self, joints):
        check(np.all((joints >= JOINT_LOWER) & (joints <= JOINT_UPPER)), "持瓶臂关节超出参考限位")
        check(clearance(self.side, joints, self.lift, self.head)[0] >= REQUIRED, "持瓶臂与机身净空不足")

    def solve(self, pose, seed):
        check(pose.frame == self.side+"_zero", "逆解坐标系与持瓶臂不匹配")
        roll, pitch, yaw = pose.rpy_deg
        # The existing X1 solver's pinch offset is fixed, not the site's measured TCP.
        pinch = self.origin + pose.position_m + rotation(pose).apply(GRASP_CENTER_M)
        q, _ = solve_arm_ik(self.side, pinch, pitch, yaw, self.lift, seed_q=seed,
                            roll_deg=roll, pos_tol_m=.0005, ang_tol_deg=.1)
        check(q is not None, "支点轨迹不可达")
        self.check_joints(q)
        return q


@dataclass(frozen=True)
class J6Preview:
    """Geometry only. Never send this prediction to the robot as a command."""
    start_j6_deg: float
    end_j6_deg: float
    pour_lip_m: tuple[float, float, float]
    problem: str | None
    pour_tilt_deg: float = J6_POUR_TILT_DEG


def j6_tilt(start_rotation, axis_local, signed_delta_deg):
    """J6 rotates about the final local X axis. Return bottle tilt from vertical."""
    delta = Rotation.from_euler("x", signed_delta_deg, degrees=True)
    x, y, z = (start_rotation * delta).apply(axis_local)
    return degrees(atan2(np.hypot(x, y), z))


def preview_j6(model, bottle, joints_deg, rim=None):
    """Hold measured J1–J5 fixed and trace the holding wrist up to the expected flow angle."""
    start = np.deg2rad(vector(joints_deg, 6))
    model.check_joints(start)
    initial = bottle.angle(model.fk(start))
    check(initial < J6_POUR_TILT_DEG, "瓶身已达到预计出液角，不能作为 J6 倾倒起点")

    def at(j6):
        q = start.copy()
        q[5] = j6
        return q

    def residual(j6):
        return bottle.angle(model.fk(at(j6))) - J6_POUR_TILT_DEG

    # Solve for bottle tilt using FK. J6 zero and the bottle's upright zero can differ.
    for limit in (JOINT_UPPER[5], JOINT_LOWER[5]):
        if residual(limit) < 0:
            continue
        end = brentq(residual, start[5], limit)
        final = model.fk(at(end))
        _, axis = bottle.geometry(final, model.tcp)
        if axis[1] * (1 if final.frame == "left_zero" else -1) >= -.7*np.linalg.norm(axis[:2]):
            continue  # Wrong side of the cylinder.
        previous = initial
        problem = None
        samples = ceil(abs(degrees(end-start[5]))/J6_SAMPLE_DEG)
        for j6 in np.linspace(start[5], end, samples+1):
            q = at(j6)
            model.check_joints(q)
            pose = model.fk(q)
            tilt = bottle.angle(pose)
            if tilt < previous-1e-6:
                break
            previous = tilt
            if rim is not None and problem is None:
                try:
                    bottle.check_gap(*bottle.geometry(pose, model.tcp), rim)
                except BottleClearanceError as exc:
                    problem = f"预计瓶身倾角 {tilt:.2f}° 时{exc}"
        else:
            lip, _ = bottle.lip_geometry(final, model.tcp)
            if rim is not None and problem is None:
                delta = rim-lip
                if np.linalg.norm(delta[:2]) > bottle.center_tol_m:
                    problem = (f"预计出液点偏离筒口，建议水平修正 X {delta[0]*1000:+.1f} mm，"
                               f"Y {delta[1]*1000:+.1f} mm")
                elif not LIP_HEIGHT_M[0] <= -delta[2] <= LIP_HEIGHT_M[1]:
                    problem = f"预计出液点相对筒口高度 {-delta[2]*1000:.1f} mm 超限"
            return J6Preview(degrees(start[5]), degrees(end), tuple(lip.tolist()), problem)
    raise RobotError("固定 J1–J5 后无法在关节限位内仅转 J6 向内增倾至预计出液角")


@dataclass(frozen=True)
class Path:
    times_s: np.ndarray
    joints: np.ndarray
    angles_deg: np.ndarray

    def at(self, time_s):
        return tuple(float(np.interp(time_s, self.times_s, column)) for column in self.joints.T)


def plan_tilt(pivot, model, start_joints, angle_deg, speed_deg_s):
    """Solve the entire motion before writing. Absolute angles, also for return."""
    validate_motion(angle_deg, speed_deg_s)
    seed = vector(start_joints, 6)
    model.check_joints(seed)
    start = model.fk(seed)
    a = pivot.bottle.angle(start)
    # The previous 90° endpoint may have a small measured overshoot. Allow
    # a return within the same 1° tracking tolerance, never command > 90°.
    check(a <= 91., "当前瓶身超过水平容差")
    a = min(a, 90.)
    pivot.verify(start, a)
    delta = abs(angle_deg-a)
    angles = np.linspace(a, angle_deg, ceil(delta)+1)
    joints = [seed]
    for value in angles[1:]:
        pose = pivot.pose_at(float(value))
        pivot.bottle.check_gap(*pivot.bottle.geometry(pose, model.tcp), pivot.rim)
        q = model.solve(pose, joints[-1])
        check(np.max(abs(q-joints[-1])) <= radians(3), "相邻逆解跳变")
        for fraction in (.5, 1.):
            actual = model.fk(joints[-1]+fraction*(q-joints[-1]))
            expected = angles[len(joints)-1]*(1-fraction)+value*fraction
            pivot.verify(actual, float(expected))
        joints.append(q)
    return Path(abs(angles-a)/speed_deg_s, np.array(joints), angles)
