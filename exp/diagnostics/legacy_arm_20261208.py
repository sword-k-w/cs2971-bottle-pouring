"""Offline reconstruction of the Dec 8 single-arm checks. No live dispatch.

Keep the original numerical expressions for comparison against CPython 3.11
bytecode. This proxy cannot establish whole-robot or payload clearance.
"""
from __future__ import annotations

import numpy as np

from grasp.x1_real_kinematics import (
    JOINT_LOWER, JOINT_UPPER, arm_chain_tfs, gripper_keypoints_in_base,
)


def check_arm_safety(
    side: str,
    q: np.ndarray,
    lift_m: float,
    grip_motor_rad: float,
    table_z: float,
    min_table_clearance_m: float = 0.010,
    obstacles_xyr: list[tuple[float, float, float, float]] | None = None,
) -> tuple[bool, str, dict]:
    q = np.asarray(q, dtype=float)
    if np.any(q < JOINT_LOWER - 1e-4) or np.any(q > JOINT_UPPER + 1e-4):
        return False, f"Joint out of bounds: {np.round(q, 3).tolist()}", {}

    frames = arm_chain_tfs(side, q, lift_m)
    kpts = gripper_keypoints_in_base(side, q, lift_m, grip_motor_rad)

    elbow = frames["link3"][:3, 3]
    forearm_mid = 0.5 * (frames["link3"][:3, 3] + frames["link4"][:3, 3])
    wrist = frames["link5"][:3, 3]
    min_body_gap = 1.0
    for name, pt, rad in (
        ("elbow", elbow, 0.055),
        ("forearm", forearm_mid, 0.048),
        ("wrist", wrist, 0.045),
    ):
        dx = max(0.0, -0.22 - pt[0], pt[0] - 0.195)
        dy = max(0.0, abs(pt[1]) - 0.185)
        gap = float(np.hypot(dx, dy) - rad)
        min_body_gap = min(min_body_gap, gap)
        if gap < 0.020:
            return False, f"{name} too close to torso ({gap*1000:.1f} mm)", {
                "min_body_gap_m": min_body_gap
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
            obstacles_xyr=obstacles_xyr,
        )
        if not ok:
            return False, f"Step {i}/{n_steps}: {msg}", []
        waypoints.append(q_i)
    return True, "ok", waypoints
