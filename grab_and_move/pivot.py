"""Left-arm X1 lip pivot. Positions in left_zero metres, absolute bottle angles in degrees."""
from dataclasses import dataclass
from math import atan2, ceil, degrees, radians

import numpy as np
from scipy.spatial.transform import Rotation

from exp.grasp.x1_real_kinematics import (GRASP_CENTER_M, JOINT_LOWER, JOINT_UPPER,
                                          arm_chain_tfs, solve_arm_ik)
from exp.safety.self_collision import REQUIRED, clearance
from robot.errors import RobotError
from .console_feedback import finite_number
from .pick_gpt import EndPose


UP = np.array([0., 0., 1.])


def check(condition, reason):
    if not condition:
        raise RobotError(reason)


def vector(raw, size=3):
    check(isinstance(raw, (tuple, list)) and len(raw) == size and all(map(finite_number, raw)),
          f"需要 {size} 个有限数值")
    return np.array(raw, dtype=float)


def validate_motion(angle_deg, speed_deg_s):
    if not finite_number(angle_deg) or not 0 <= angle_deg <= 90:
        raise ValueError("瓶身绝对倾角须在 0–90°")
    if not finite_number(speed_deg_s) or not 5 <= speed_deg_s <= 20:
        raise ValueError("倾倒和回正角速度须在 5–20°/s")


def rotation(pose):
    check(pose.frame == "left_zero", "需要 left_zero 末端位姿")
    return Rotation.from_euler("xyz", pose.rpy_deg, degrees=True)


def make_pose(position, rot):
    return EndPose("left_zero", tuple(map(float, position)),
                   tuple(map(float, rot.as_euler("xyz", degrees=True))))


@dataclass(frozen=True)
class Bottle:
    upright_rpy_deg: tuple[float, float, float]
    grip_to_mouth_m: float
    lip_radius_m: float
    height_m: float
    body_radius_m: float
    cylinder_outer_radius_m: float

    def __post_init__(self):
        angles = vector(self.upright_rpy_deg)
        check(np.max(abs(angles)) <= 180 and all(map(finite_number, (
            self.grip_to_mouth_m, self.lip_radius_m, self.height_m,
            self.body_radius_m, self.cylinder_outer_radius_m)))
            and .01 < self.grip_to_mouth_m < self.height_m <= .5
            and 0 < self.lip_radius_m <= self.body_radius_m < .1
            and 0 < self.cylinder_outer_radius_m < .1, "请补全并核实瓶身、瓶口和量筒尺寸及直立角")

    @property
    def axis_local(self):
        return Rotation.from_euler("xyz", self.upright_rpy_deg, degrees=True).inv().apply(UP)

    def geometry(self, pose, tcp_offset):
        rot = rotation(pose)
        axis = rot.apply(self.axis_local)
        mouth = pose.position_m + rot.apply(tcp_offset) + axis * self.grip_to_mouth_m
        return mouth, axis

    def angle(self, pose):
        n = rotation(pose).apply(self.axis_local)
        return degrees(atan2(np.linalg.norm(n[:2]), n[2]))

    def check_gap(self, mouth, axis, rim):
        # Bound each 2 mm section by a horizontal disk and a Z interval.
        # Treat the full bottle, including the neck, as wide as its widest part.
        samples = np.linspace(0, self.height_m, ceil(self.height_m/.002)+1)
        centers = mouth - samples[:, None]*axis
        margin = .004  # 1 mm half slice + 3 mm nominal clearance
        low = centers[:, 2] - self.body_radius_m*np.linalg.norm(axis[:2]) <= rim[2]+margin
        gap = np.linalg.norm(centers[:, :2]-rim[:2], axis=1) - self.body_radius_m
        check(not np.any(low & (gap <= self.cylinder_outer_radius_m+margin)),
              "瓶身包络与量筒净空不足，请调整参考支点或倾角范围")


@dataclass(frozen=True)
class Pivot:
    bottle: Bottle
    tcp_offset: np.ndarray
    rim: np.ndarray
    point: np.ndarray
    axis: np.ndarray
    upright: Rotation
    lip_local: np.ndarray

    @classmethod
    def establish(cls, bottle, offset, pose, *, direction_xy, pivot_m, rim_m, mouth_m):
        tcp, rim, proposed = vector(offset), vector(rim_m), vector(pivot_m)
        direction = np.r_[vector(direction_xy, 2), 0.]
        check(abs(np.linalg.norm(direction)-1) < .01, "倾倒方向须为水平单位向量")
        direction /= np.linalg.norm(direction)
        check(direction[1] < -.7, "左臂应从量筒左侧向右倾倒")
        mouth, n = bottle.geometry(pose, tcp)
        check(np.linalg.norm(mouth-vector(mouth_m)) <= .005, "视觉瓶口与夹持标定不一致")
        angle = bottle.angle(pose)
        check(angle <= 90.000001, "起始倾角超出范围")
        if angle > .1:
            # Keep the actual bottle in its vertical tilt plane. GPT picks the
            # pouring side, the measured axis refines its azimuth.
            measured = np.r_[n[:2]/np.linalg.norm(n[:2]), 0.]
            check(measured @ direction >= np.cos(radians(5)), "倾倒平面与瓶轴不一致")
            direction = measured
        axis = np.cross(UP, direction)
        upright = Rotation.from_rotvec(-axis*radians(angle))*rotation(pose)
        if angle <= .1:
            upright = Rotation.align_vectors([UP], [n])[0]*rotation(pose)
        # At zero tilt this radial vector points toward the receiving vessel.
        # At positive tilt it is the normalized projection of gravity onto the lip plane.
        local = tcp + bottle.axis_local*bottle.grip_to_mouth_m + upright.inv().apply(direction)*bottle.lip_radius_m
        point = pose.position_m + rotation(pose).apply(local)
        check(np.linalg.norm(proposed-point) <= .003, "GPT 支点与实测下沿偏差超过 3 mm，需重新对准")
        relative = point-rim
        check(.005 <= relative[2] <= .15 and abs(relative @ axis) <= .01 and
              -.03 <= relative @ direction + bottle.cylinder_outer_radius_m <= .015,
              "支点不在量筒左边沿上方的允许区域")
        bottle.check_gap(mouth, n, rim)
        return cls(bottle, tcp, rim, point, axis, upright, local)

    def pose_at(self, angle_deg):
        validate_motion(angle_deg, 5)
        rot = Rotation.from_rotvec(self.axis*radians(angle_deg))*self.upright
        return make_pose(self.point-rot.apply(self.lip_local), rot)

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

    def fk(self, joints):
        tf = arm_chain_tfs("left", joints, self.lift)["gripper_base"]
        return make_pose(tf[:3, 3]-self.origin, Rotation.from_matrix(tf[:3, :3]))

    def check_joints(self, joints):
        check(np.all((joints >= JOINT_LOWER) & (joints <= JOINT_UPPER)), "左臂关节超出参考限位")
        check(clearance("left", joints, self.lift, self.head)[0] >= REQUIRED, "左臂与机身净空不足")

    def solve(self, pose, seed):
        roll, pitch, yaw = pose.rpy_deg
        # The existing X1 solver's pinch offset is fixed, not the site's measured TCP.
        pinch = self.origin + pose.position_m + rotation(pose).apply(GRASP_CENTER_M)
        q, _ = solve_arm_ik("left", pinch, pitch, yaw, self.lift, seed_q=seed,
                            roll_deg=roll, pos_tol_m=.0005, ang_tol_deg=.1)
        check(q is not None, "支点轨迹不可达")
        self.check_joints(q)
        return q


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
