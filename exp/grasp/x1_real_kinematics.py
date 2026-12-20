"""Exact forward/inverse kinematics, safety checks, and RGB-D registration for Quantum X1 Pro."""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

JOINT_LOWER = np.array([-2.70, 0.015, -2.76, -1.53, -1.36, -1.71], dtype=float)
JOINT_UPPER = np.array([2.70, 3.36, -0.015, 1.53, 1.36, 1.71], dtype=float)

# URDF physical limits allow J2 >= 0 and J3 <= 0 at factory homing; keep 0.015 rad
# inward margin on IK goals above, while allowing paths departing the zero zone.
PATH_JOINT_LOWER = np.array([-2.70, -0.002, -2.76, -1.53, -1.36, -1.71], dtype=float)
PATH_JOINT_UPPER = np.array([2.70, 3.36, 0.002, 1.53, 1.36, 1.71], dtype=float)

GRIPPER_MIN_RAD = 0.0
GRIPPER_MAX_RAD = 1.48
GRIPPER_PREGRASP_RAD = 1.35

# Inner middle rubber pad center in *_arm_gripper_base_link frame (meters)
GRASP_CENTER_M = np.array([0.150, 0.0, -0.010], dtype=float)
CALIB_DIR = Path(__file__).resolve().parents[1] / "data" / "head-registration-Ym7VUSCe"


def make_tf(xyz, rot: Rotation | None = None) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, 3] = xyz
    if rot is not None:
        T[:3, :3] = rot.as_matrix()
    return T


def jaw_angle_from_motor(motor_rad: float) -> float:
    return 0.5 * float(motor_rad) - 0.065


def base_to_lift_tf(lift_m: float) -> np.ndarray:
    return make_tf([-0.0385, 0.0, 0.360 + float(lift_m)])


def head_optical_tfs(lift_m: float, head_pitch_rad: float, head_yaw_rad: float, calib_dir: Path = CALIB_DIR):
    T = base_to_lift_tf(lift_m)
    T = T @ make_tf([0.1595, 0.0, 0.3745], Rotation.from_euler("z", float(head_yaw_rad)))
    T = T @ make_tf([0.0, 0.0, 0.062], Rotation.from_euler("y", float(head_pitch_rad)))
    T = T @ make_tf(
        [0.023835, -0.00767, 0.072827],
        Rotation.from_quat([0.0, 0.2948752872569537, 0.0, 0.955535747612369]),
    )
    T_depth_frame = T @ make_tf([0.01258, 0.02, 0.0123])
    R_opt = Rotation.from_quat([-0.5, 0.5, -0.5, 0.5])
    T_base_depth_opt = T_depth_frame @ make_tf([0.0, 0.0, 0.0], R_opt)

    calib = json.loads((calib_dir / "head-rgbd-calibration.json").read_text())
    color_from_depth = np.asarray(calib["color_from_depth"], dtype=float)
    T_base_color_opt = T_base_depth_opt @ np.linalg.inv(color_from_depth)
    return T_base_color_opt, T_base_depth_opt, color_from_depth


def arm_chain_tfs(side: str, q: np.ndarray, lift_m: float) -> dict[str, np.ndarray]:
    if side not in ("left", "right"):
        raise ValueError(f"Invalid arm side: {side}")
    q = np.asarray(q, dtype=float)
    y0 = 0.266 if side == "left" else -0.266
    frames = {}
    T = base_to_lift_tf(lift_m)
    frames["lift_link"] = T
    T = T @ make_tf([0.2305, y0, 0.0])
    frames["arm_base"] = T
    T = T @ make_tf([0.0, 0.0, 0.0613], Rotation.from_euler("z", q[0]))
    frames["link1"] = T
    T = T @ make_tf([0.025, 0.0, 0.0542], Rotation.from_euler("y", q[1]))
    frames["link2"] = T
    T = T @ make_tf([-0.260, 0.0, 0.0], Rotation.from_euler("y", q[2]))
    frames["link3"] = T
    T = T @ make_tf([0.2315, 0.0, 0.075], Rotation.from_euler("y", q[3]))
    frames["link4"] = T
    T = T @ make_tf([0.0825, 0.0, 0.085], Rotation.from_euler("z", q[4]))
    frames["link5"] = T
    T = T @ make_tf([0.0395, 0.0, -0.0945], Rotation.from_euler("x", q[5]))
    frames["gripper_base"] = T
    return frames


def pinch_pose(side: str, q: np.ndarray, lift_m: float) -> tuple[np.ndarray, Rotation]:
    T = arm_chain_tfs(side, q, lift_m)["gripper_base"]
    rot = Rotation.from_matrix(T[:3, :3])
    pos = T[:3, 3] + T[:3, :3] @ GRASP_CENTER_M
    return pos, rot


def gripper_keypoints_in_base(side: str, q: np.ndarray, lift_m: float, grip_motor_rad: float = 0.0) -> dict[str, np.ndarray]:
    T_gb = arm_chain_tfs(side, q, lift_m)["gripper_base"]
    jaw = jaw_angle_from_motor(grip_motor_rad)
    T_l = T_gb @ make_tf([0.077, 0.025, -0.010], Rotation.from_euler("z", jaw))
    T_r = T_gb @ make_tf([0.077, -0.025, -0.010], Rotation.from_euler("z", -jaw))
    return {
        "flange": T_gb[:3, 3],
        "pinch": T_gb[:3, 3] + T_gb[:3, :3] @ GRASP_CENTER_M,
        "left_root": T_l[:3, 3],
        "right_root": T_r[:3, 3],
        "left_mid": (T_l @ np.array([0.073, -0.008, 0.0, 1.0]))[:3],
        "right_mid": (T_r @ np.array([0.073, 0.008, 0.0, 1.0]))[:3],
        "left_tip": (T_l @ np.array([0.140, -0.015, 0.0, 1.0]))[:3],
        "right_tip": (T_r @ np.array([0.140, 0.015, 0.0, 1.0]))[:3],
        "flange_bottom": (T_gb @ np.array([0.055, 0.0, -0.036, 1.0]))[:3],
        "left_tip_bottom": (T_l @ np.array([0.140, -0.015, -0.020, 1.0]))[:3],
        "right_tip_bottom": (T_r @ np.array([0.140, 0.015, -0.020, 1.0]))[:3],
    }


def check_arm_safety(
    side: str,
    q: np.ndarray,
    lift_m: float,
    grip_motor_rad: float,
    table_z: float,
    min_table_clearance_m: float = 0.010,
    obstacles_xyr: list[tuple[float, float, float, float]] | None = None,
    head_pitch_yaw_rad=None,
) -> tuple[bool, str, dict]:
    q = np.asarray(q, dtype=float)
    if np.any(q < PATH_JOINT_LOWER - 1e-4) or np.any(q > PATH_JOINT_UPPER + 1e-4):
        return False, f"Joint out of bounds: {np.round(q, 3).tolist()}", {}

    frames = arm_chain_tfs(side, q, lift_m)
    kpts = gripper_keypoints_in_base(side, q, lift_m, grip_motor_rad)

    from safety.self_collision import REQUIRED, clearance

    wrist = frames["link5"][:3, 3]
    min_body_gap, link, other, upper = clearance(side, q, lift_m, head_pitch_yaw_rad)
    if min_body_gap < REQUIRED:
        return False, (f"3D clearance unverified: {link} vs {other}, "
                       f"model distance [{min_body_gap*1000:.2f}, {upper*1000:.2f}] mm, "
                       f"required {REQUIRED*1000:.1f} mm"), {
            "min_body_gap_m": min_body_gap, "upper_m": upper, "pair": [link, other]
        }

    check_pts = {
        "wrist": wrist - np.array([0, 0, 0.042]),
        "flange_bottom": kpts["flange_bottom"],
        "left_tip_bottom": kpts["left_tip_bottom"],
        "right_tip_bottom": kpts["right_tip_bottom"],
        "pinch_bottom": kpts["pinch"] - np.array([0, 0, 0.020]),
    }
    min_table_gap = 1.0
    for name, pt in check_pts.items():
        if pt[0] > 0.34:
            gap = float(pt[2] - table_z)
            min_table_gap = min(min_table_gap, gap)
            if gap < min_table_clearance_m:
                return False, f"{name} too low ({gap*1000:.1f} mm < {min_table_clearance_m*1000:.1f} mm)", {
                    "min_table_gap_m": min_table_gap
                }

    min_obs_gap = 1.0
    if obstacles_xyr:
        hand_pts = [
            kpts["flange"], kpts["left_root"], kpts["right_root"],
            kpts["left_mid"], kpts["right_mid"], kpts["left_tip"], kpts["right_tip"],
        ]
        for ox, oy, orad, otop_z in obstacles_xyr:
            for pt in hand_pts:
                if pt[2] < otop_z + 0.020:
                    gap = float(np.hypot(pt[0] - ox, pt[1] - oy) - orad - 0.014)
                    min_obs_gap = min(min_obs_gap, gap)
                    if gap < 0.008:
                        return False, f"Gripper near obstacle ({ox:.2f},{oy:.2f}): {gap*1000:.1f} mm", {
                            "min_obs_gap_m": min_obs_gap
                        }

    return True, "ok", {
        "min_body_gap_m": round(min_body_gap, 4),
        "min_table_gap_m": round(min_table_gap, 4),
        "min_obs_gap_m": round(min_obs_gap, 4),
    }


def solve_arm_ik(
    side: str,
    target_pinch_xyz: np.ndarray,
    pitch_deg: float,
    yaw_deg: float,
    lift_m: float,
    seed_q: np.ndarray | None = None,
    roll_deg: float = 0.0,
    pos_tol_m: float = 0.0025,
    ang_tol_deg: float = 2.5,
) -> tuple[np.ndarray | None, dict]:
    target_pinch_xyz = np.asarray(target_pinch_xyz, dtype=float)
    desired_rot = Rotation.from_euler("ZYX", [yaw_deg, pitch_deg, roll_deg], degrees=True)

    seeds = []
    if seed_q is not None:
        seeds.append(np.clip(np.asarray(seed_q, dtype=float), JOINT_LOWER + 1e-4, JOINT_UPPER - 1e-4))
    s_sign = -0.25 if side == "left" else 0.25
    seeds.extend([
        np.array([s_sign, 1.85, -1.20, -0.45, -s_sign, 0.0]),
        np.array([s_sign, 2.25, -1.15, -1.05, -s_sign, 0.0]),
        np.array([s_sign, 1.55, -0.60, -0.75, 0.0, 0.0]),
        np.array([2 * s_sign, 2.45, -1.60, -0.50, -s_sign, 0.0]),
    ])

    best_info = {"pos_err_m": 999.0, "ang_err_deg": 999.0}
    for s0 in seeds:
        s0 = np.clip(s0, JOINT_LOWER + 1e-4, JOINT_UPPER - 1e-4)

        def residual(q):
            pos, rot = pinch_pose(side, q, lift_m)
            rot_err = (desired_rot.inv() * rot).as_rotvec()
            return np.r_[pos - target_pinch_xyz, 0.18 * rot_err, 0.002 * (q - s0)]

        res = least_squares(
            residual, s0, bounds=(JOINT_LOWER, JOINT_UPPER),
            ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=160,
        )
        pos, rot = pinch_pose(side, res.x, lift_m)
        pos_err = float(np.linalg.norm(pos - target_pinch_xyz))
        ang_err = float(np.rad2deg((desired_rot.inv() * rot).magnitude()))
        if pos_err < best_info["pos_err_m"]:
            best_info = {
                "pos_err_m": pos_err, "ang_err_deg": ang_err,
                "pitch_deg": pitch_deg, "yaw_deg": yaw_deg, "roll_deg": roll_deg,
                "pinch_xyz_m": pos.tolist(),
            }
        if pos_err <= pos_tol_m and ang_err <= ang_tol_deg:
            return res.x.copy(), best_info

    return None, best_info


def validate_joint_path(
    side: str,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    lift_m: float,
    grip_motor_rad: float,
    table_z: float,
    step_rad: float = 0.025,
    min_table_clearance_m: float = 0.010,
    obstacles_xyr: list[tuple[float, float, float, float]] | None = None,
    head_pitch_yaw_rad=None,
) -> tuple[bool, str, list[np.ndarray]]:
    q_start = np.asarray(q_start, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)
    max_diff = float(np.max(np.abs(q_goal - q_start)))
    n_steps = max(1, int(np.ceil(max_diff / step_rad)))
    waypoints = []
    for i in range(1, n_steps + 1):
        alpha = i / n_steps
        q_i = q_start + alpha * (q_goal - q_start)
        ok, msg, _ = check_arm_safety(
            side, q_i, lift_m, grip_motor_rad, table_z,
            min_table_clearance_m=min_table_clearance_m,
            obstacles_xyr=obstacles_xyr, head_pitch_yaw_rad=head_pitch_yaw_rad,
        )
        if not ok:
            return False, f"Step {i}/{n_steps}: {msg}", []
        waypoints.append(q_i)
    return True, "ok", waypoints


class HeadRGBDMapper:
    def __init__(self, calib_dir: Path = CALIB_DIR):
        self.calib_dir = calib_dir
        rgb_info = json.loads((calib_dir / "rgb-info.json").read_text())
        depth_info = json.loads((calib_dir / "depth-info.json").read_text())
        calib = json.loads((calib_dir / "head-rgbd-calibration.json").read_text())
        self.K_rgb = np.asarray(rgb_info["k"], dtype=float).reshape(3, 3)
        self.D_rgb = np.asarray(rgb_info["d"], dtype=float)
        self.rgb_w, self.rgb_h = int(rgb_info["width"]), int(rgb_info["height"])
        self.K_depth = np.asarray(depth_info["k"], dtype=float).reshape(3, 3)
        self.D_depth = np.asarray(depth_info["d"], dtype=float)
        self.color_from_depth = np.asarray(calib["color_from_depth"], dtype=float)

    def depth_cloud_in_base(self, depth_mm: np.ndarray, lift_m: float, head_pitch_rad: float, head_yaw_rad: float):
        ys, xs = np.nonzero((depth_mm > 150) & (depth_mm < 2500))
        if len(xs) == 0:
            return np.zeros((0, 2)), np.zeros((0, 3)), np.zeros((0,))
        z_m = depth_mm[ys, xs].astype(float) / 1000.0
        uv_d = np.column_stack((xs, ys)).astype(float).reshape(-1, 1, 2)
        xy_norm = cv2.undistortPoints(uv_d, self.K_depth, self.D_depth if np.any(self.D_depth) else None).reshape(-1, 2)
        pts_d = np.column_stack((xy_norm[:, 0] * z_m, xy_norm[:, 1] * z_m, z_m))
        pts_c = pts_d @ self.color_from_depth[:3, :3].T + self.color_from_depth[:3, 3]
        uv_c, _ = cv2.projectPoints(pts_c.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K_rgb, self.D_rgb)
        uv_c = uv_c.reshape(-1, 2)
        T_bc, _, _ = head_optical_tfs(lift_m, head_pitch_rad, head_yaw_rad, self.calib_dir)
        pts_b = pts_c @ T_bc[:3, :3].T + T_bc[:3, 3]
        ok = (
            np.isfinite(uv_c).all(axis=1) & (pts_c[:, 2] > 0.15)
            & (uv_c[:, 0] >= 0) & (uv_c[:, 0] < self.rgb_w)
            & (uv_c[:, 1] >= 0) & (uv_c[:, 1] < self.rgb_h)
        )
        return uv_c[ok], pts_b[ok], pts_c[ok, 2]

    def project_base_to_rgb(self, pts_base: np.ndarray, lift_m: float, head_pitch_rad: float, head_yaw_rad: float) -> np.ndarray:
        pts_base = np.atleast_2d(np.asarray(pts_base, dtype=float))
        T_bc, _, _ = head_optical_tfs(lift_m, head_pitch_rad, head_yaw_rad, self.calib_dir)
        T_cb = np.linalg.inv(T_bc)
        pts_c = pts_base @ T_cb[:3, :3].T + T_cb[:3, 3]
        uv, _ = cv2.projectPoints(pts_c.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K_rgb, self.D_rgb)
        return uv.reshape(-1, 2)

