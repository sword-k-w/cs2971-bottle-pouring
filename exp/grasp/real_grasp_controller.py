"""X1 real robot observation and left-arm motion primitives. No model API calls."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import grpc
import numpy as np

from common import connect_robot, decode_image, to_dict_safe
from navigation.station_motion import ObservationMissing

from grasp.x1_real_kinematics import (
    CALIB_DIR,
    GRIPPER_MAX_RAD,
    GRIPPER_MIN_RAD,
    HeadRGBDMapper,
    check_arm_safety,
    gripper_keypoints_in_base,
    pinch_pose,
    solve_arm_ik,
    validate_joint_path,
)
from perception.x1_scene_perception import (
    fit_bottle_in_bbox,
    intersect_pixel_with_z_plane,
    refine_yellow_bbox,
)

MIN_LIFT_M = 0.330
MAX_LIFT_M = 0.550
IDLE_DRIFT_LIMIT_RAD = 0.055


def rpc_retry(fn, *args, retries: int = 4, delay: float = 0.08, **kwargs):
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except grpc.RpcError as err:
            if attempt == retries - 1 or err.code() not in (
                grpc.StatusCode.UNAVAILABLE,
                grpc.StatusCode.DEADLINE_EXCEEDED,
            ):
                raise
            time.sleep(delay)


class X1RealGraspController:
    def __init__(self, server: str, run_dir: Path, *, calibration=CALIB_DIR):
        self.server = server
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.robot = connect_robot(server)
        self.mapper = HeadRGBDMapper(calibration)
        hold_file = self.run_dir / "right_arm_hold.json"
        if hold_file.exists():
            self.q_right_hold = np.asarray(json.loads(hold_file.read_text())["q_right_hold"], dtype=float)
        else:
            self.q_right_hold = None

    def check_health(self, allow_idle: bool = True) -> dict:
        reply = rpc_retry(self.robot.get_robot_status, timeout=1.0)
        if not reply.is_success or not isinstance(reply.data, dict):
            raise RuntimeError("Failed to read robot_status")
        data = reply.data
        safety, health, execution = data["safety"], data["health"], data["execution"]
        if (
            safety.get("emergency_stop_active") is not False
            or safety.get("fault_alerts")
            or health.get("active_error_count") != 0
        ):
            raise RuntimeError(f"Robot fault active: safety={safety}, health={health}")
        mode = execution.get("operation_mode")
        allowed = ("idle", "sdk") if allow_idle else ("sdk",)
        if mode not in allowed:
            raise RuntimeError(f"Unexpected operation_mode={mode} (expected {allowed})")
        if execution.get("control_owner") not in (None, "sdk"):
            raise RuntimeError(f"Robot owned by: {execution.get('control_owner')}")
        lift = float(rpc_retry(self.robot.lift.get_lift_position, timeout=1.0).position)
        if not np.isfinite(lift) or lift < MIN_LIFT_M - 0.002:
            raise RuntimeError(f"Lift {lift:.4f} m below safety minimum {MIN_LIFT_M} m")
        return data

    def enable_joint_sdk(self) -> dict:
        from x2robot.sdk import (
            ManipulatorControlMode,
            ManipulatorControlModeParam,
            RobotModeParam,
            RobotWorkMode,
        )

        data = self.check_health(allow_idle=True)
        if data["execution"].get("operation_mode") == "idle":
            r1 = self.robot.system.set_work_mode(RobotModeParam(mode=RobotWorkMode.SDK), timeout=1.5)
            if not r1.is_success:
                raise RuntimeError(f"set_work_mode(SDK) rejected: {r1.error_message}")
            time.sleep(0.25)
        self.check_health(allow_idle=False)
        cur_mode = self.robot.robot_control.get_manipulator_control_mode(timeout=1.0).mode
        if cur_mode != ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS:
            r2 = self.robot.robot_control.set_manipulator_control_mode(
                ManipulatorControlModeParam(mode=ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS),
                timeout=1.5,
            )
            if not r2.is_success:
                raise RuntimeError(f"set_manipulator_control_mode rejected: {r2.error_message}")
            time.sleep(0.2)
        rj = np.asarray(rpc_retry(self.robot.right_arm.get_joint_states, timeout=1.0).position, dtype=float)
        hold_file = self.run_dir / "right_arm_hold.json"
        if not hold_file.exists():
            hold_file.write_text(json.dumps({"q_right_hold": rj.tolist()}, indent=2))
            self.q_right_hold = rj.copy()
        return {"sdk_enabled": True, "q_right_hold": self.q_right_hold.tolist()}

    def read_live_joints_and_body(self) -> dict:
        lj = np.asarray(rpc_retry(self.robot.left_arm.get_joint_states, timeout=1.0).position, dtype=float)
        rj = np.asarray(rpc_retry(self.robot.right_arm.get_joint_states, timeout=1.0).position, dtype=float)
        lg = float(rpc_retry(self.robot.left_gripper.get_position, timeout=1.0).position)
        rg = float(rpc_retry(self.robot.right_gripper.get_position, timeout=1.0).position)
        lift = float(rpc_retry(self.robot.lift.get_lift_position, timeout=1.0).position)
        hp_msg = rpc_retry(self.robot.head.get_pose, timeout=1.0)
        hp, hy = float(hp_msg.pitch), float(hp_msg.yaw)
        if self.q_right_hold is not None:
            drift = float(np.max(np.abs(rj - self.q_right_hold)))
            if drift > IDLE_DRIFT_LIMIT_RAD:
                raise RuntimeError(f"Parked right arm drifted by {drift:.4f} rad")
        pinch_l, rot_l = pinch_pose("left", lj, lift)
        mat = rot_l.as_matrix()
        fwd_deg = float(np.rad2deg(np.arcsin(np.clip(abs(mat[2, 0]), 0.0, 1.0))))
        close_deg = float(np.rad2deg(np.arcsin(np.clip(abs(mat[2, 1]), 0.0, 1.0))))
        return {
            "lift_m": lift,
            "head_pitch_yaw_rad": [hp, hy],
            "q_left": lj.tolist(),
            "q_right": rj.tolist(),
            "grip_left_rad": lg,
            "grip_right_rad": rg,
            "left_pinch_xyz_m": pinch_l.tolist(),
            "left_euler_zyx_deg": rot_l.as_euler("ZYX", degrees=True).tolist(),
            "left_fwd_to_mouth_plane_deg": fwd_deg,
            "left_closing_to_mouth_plane_deg": close_deg,
            "left_z_up_cosine": float(mat[2, 2]),
        }

    def capture_step_observation(self, tag: str, target_xyz_hint: list[float] | None = None,
                                 *, output_root: Path | None = None) -> dict:
        step_dir = (output_root if output_root is not None else self.run_dir) / tag
        step_dir.mkdir(parents=True, exist_ok=output_root is None)

        def write_image(name, image):
            if not cv2.imwrite(str(step_dir / name), image):
                raise OSError(f"Could not save {step_dir / name}")

        readers = {
            "head_rgb": lambda: rpc_retry(self.robot.head_camera.get_rgb_image, timeout=1.5),
            "head_depth": lambda: rpc_retry(self.robot.head_camera.get_depth_image, timeout=1.5),
            "left_wrist": lambda: rpc_retry(self.robot.left_arm_camera.get_raw_image, timeout=1.5),
            "right_wrist": lambda: rpc_retry(self.robot.right_arm_camera.get_raw_image, timeout=1.5),
        }
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {k: pool.submit(fn) for k, fn in readers.items()}
            msgs, warnings = {}, {}
            for k, future in futs.items():
                try:
                    msgs[k] = future.result()
                except Exception as exc:
                    if not k.endswith("_wrist"):
                        raise
                    warnings[k] = str(exc)

        body = self.read_live_joints_and_body()
        frames = {}
        for k, msg in msgs.items():
            try:
                arr = decode_image(msg)
            except cv2.error:
                arr = None
            if arr is None:
                if k.endswith("_wrist"):
                    warnings[k] = "Failed to decode wrist image"
                    continue
                raise ObservationMissing(f"Failed to decode camera {k}")
            frames[k] = arr
            ext = ".png" if k == "head_depth" else ".jpg"
            write_image(f"{k}{ext}", arr)

        # Draw annotated head_rgb with FK gripper keypoints & optional target hint
        vis_head = frames["head_rgb"].copy()
        lift, (hp, hy) = body["lift_m"], body["head_pitch_yaw_rad"]
        for side, q_k, g_k, col in (
            ("left", np.asarray(body["q_left"]), body["grip_left_rad"], (255, 210, 40)),
            ("right", np.asarray(body["q_right"]), body["grip_right_rad"], (210, 120, 255)),
        ):
            kpts = gripper_keypoints_in_base(side, q_k, lift, g_k)
            for kn in ("pinch", "left_tip", "right_tip"):
                uv = self.mapper.project_base_to_rgb(kpts[kn], lift, hp, hy)[0].astype(int)
                if 0 <= uv[0] < 1280 and 0 <= uv[1] < 720:
                    cv2.circle(vis_head, tuple(uv), 5, col, -1)
                    cv2.putText(vis_head, f"{side[0]}_{kn}", (uv[0] + 6, uv[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
        if target_xyz_hint is not None:
            uv_t = self.mapper.project_base_to_rgb(np.asarray(target_xyz_hint), lift, hp, hy)[0].astype(int)
            cv2.drawMarker(vis_head, tuple(uv_t), (0, 255, 80), cv2.MARKER_CROSS, 20, 2)
        write_image("head_overlay.jpg", vis_head)

        # Draw wrist alignment guide on left_wrist (640x480, jaw center seam ~ u=324)
        if warnings:
            body["camera_warnings"] = warnings
        if "left_wrist" in frames:
            vis_lw = frames["left_wrist"].copy()
            h_w, w_w = vis_lw.shape[:2]
            cx = 324
            cv2.line(vis_lw, (cx, 0), (cx, h_w), (0, 255, 120), 1, cv2.LINE_AA)
            for dx in (-100, -50, 50, 100):
                cv2.line(vis_lw, (cx + dx, h_w // 2 - 12), (cx + dx, h_w // 2 + 12), (0, 200, 255), 1)
            write_image("left_wrist_guide.jpg", vis_lw)

        (step_dir / "body_state.json").write_text(json.dumps(body, indent=2))
        return {"step_dir": str(step_dir), "body": body}

    def move_left_joints_smooth(
        self,
        q_goal: np.ndarray,
        table_z: float,
        step_rad: float = 0.022,
        dt: float = 0.085,
        min_table_clearance_m: float = 0.010,
        obstacles_xyr: list[tuple[float, float, float, float]] | None = None,
    ) -> dict:
        from x2robot.sdk import JointPositions

        self.check_health(allow_idle=False)
        body = self.read_live_joints_and_body()
        q_start = np.asarray(body["q_left"], dtype=float)
        lift = float(body["lift_m"])
        grip = float(body["grip_left_rad"])
        if self.q_right_hold is None:
            self.q_right_hold = np.asarray(body["q_right"], dtype=float)

        ok, msg, waypoints = validate_joint_path(
            "left", q_start, q_goal, lift, grip, table_z,
            step_rad=step_rad, min_table_clearance_m=min_table_clearance_m,
            obstacles_xyr=obstacles_xyr, head_pitch_yaw_rad=body.get("head_pitch_yaw_rad"),
        )
        if not ok:
            raise RuntimeError(f"Trajectory rejected by safety guard before motion: {msg}")

        hold_cmd = JointPositions(positions=self.q_right_hold.tolist())
        for idx, q_wp in enumerate(waypoints):
            r_hold = self.robot.right_arm.set_joint_positions(hold_cmd, timeout=0.8)
            if not r_hold.is_success:
                raise RuntimeError(f"Right arm hold rejected: {r_hold.error_message}")
            r_left = self.robot.left_arm.set_joint_positions(JointPositions(positions=q_wp.tolist()), timeout=0.8)
            if not r_left.is_success:
                raise RuntimeError(f"Left arm command rejected at step {idx}: {r_left.error_message}")
            time.sleep(dt)
            if (idx + 1) % 6 == 0 or idx == len(waypoints) - 1:
                cur_l = np.asarray(rpc_retry(self.robot.left_arm.get_joint_states, timeout=1.0).position, dtype=float)
                cur_r = np.asarray(rpc_retry(self.robot.right_arm.get_joint_states, timeout=1.0).position, dtype=float)
                if float(np.max(np.abs(cur_r - self.q_right_hold))) > IDLE_DRIFT_LIMIT_RAD:
                    raise RuntimeError("Right arm drifted during left arm motion — halting")
                if float(np.max(np.abs(cur_l - q_wp))) > 0.16:
                    raise RuntimeError(f"Left arm tracking lag too large: max diff {np.max(np.abs(cur_l - q_wp)):.3f} rad")

        time.sleep(0.35)
        final_body = self.read_live_joints_and_body()
        final_err = float(np.max(np.abs(np.asarray(final_body["q_left"]) - q_goal)))
        return {
            "steps_sent": len(waypoints),
            "final_max_joint_err_rad": final_err,
            "left_pinch_xyz_m": final_body["left_pinch_xyz_m"],
            "left_euler_zyx_deg": final_body["left_euler_zyx_deg"],
        }

    def move_left_pose(
        self,
        target_xyz: list[float],
        pitch_deg: float,
        yaw_deg: float,
        table_z: float,
        roll_deg: float = 0.0,
        step_rad: float = 0.022,
        min_table_clearance_m: float = 0.010,
    ) -> dict:
        body = self.read_live_joints_and_body()
        q_cur = np.asarray(body["q_left"], dtype=float)
        lift = float(body["lift_m"])
        q_sol, ik_info = solve_arm_ik(
            "left", np.asarray(target_xyz, dtype=float),
            pitch_deg=pitch_deg, yaw_deg=yaw_deg, lift_m=lift,
            seed_q=q_cur, roll_deg=roll_deg,
        )
        if q_sol is None:
            raise RuntimeError(f"IK failed for target {target_xyz}, pitch={pitch_deg}, yaw={yaw_deg}: {ik_info}")
        exec_res = self.move_left_joints_smooth(
            q_sol, table_z=table_z, step_rad=step_rad, min_table_clearance_m=min_table_clearance_m,
        )
        return {"ik": ik_info, "execution": exec_res}

    def set_gripper_smooth(self, target_rad: float) -> dict:
        from x2robot.sdk import GripperPosition

        self.check_health(allow_idle=False)
        goal = float(np.clip(target_rad, GRIPPER_MIN_RAD, 1.44))
        cur = float(rpc_retry(self.robot.left_gripper.get_position, timeout=1.0).position)
        diff = goal - cur
        steps = max(1, int(np.ceil(abs(diff) / 0.16)))
        for i in range(1, steps + 1):
            val = float(np.clip(cur + (i / steps) * diff, GRIPPER_MIN_RAD, 1.44))
            res = self.robot.left_gripper.set_position(GripperPosition(position=val), timeout=1.0)
            if not res.is_success:
                raise RuntimeError(f"Gripper rejected {val:.3f} rad: {res.error_message}")
            time.sleep(0.24)
        time.sleep(0.25)
        measured = float(rpc_retry(self.robot.left_gripper.get_position, timeout=1.0).position)
        return {"requested_rad": goal, "measured_rad": measured}

    def guarded_close(self, min_rad: float = 0.14, step_rad: float = 0.075, preload_rad: float = 0.055) -> dict:
        from x2robot.sdk import GripperPosition, JointPositions

        self.check_health(allow_idle=False)
        body = self.read_live_joints_and_body()
        q_l_fixed = np.asarray(body["q_left"], dtype=float)
        if self.q_right_hold is None:
            self.q_right_hold = np.asarray(body["q_right"], dtype=float)

        measured = float(body["grip_left_rad"])
        goal = measured
        trace = []
        for _ in range(25):
            prev_measured = measured
            goal = max(0.02, goal - step_rad)
            self.robot.left_arm.set_joint_positions(JointPositions(positions=q_l_fixed.tolist()), timeout=0.8)
            self.robot.right_arm.set_joint_positions(JointPositions(positions=self.q_right_hold.tolist()), timeout=0.8)
            res = self.robot.left_gripper.set_position(GripperPosition(position=float(goal)), timeout=1.0)
            if not res.is_success:
                raise RuntimeError(f"Gripper close rejected {goal:.3f}: {res.error_message}")
            time.sleep(0.36)
            measured = float(rpc_retry(self.robot.left_gripper.get_position, timeout=1.0).position)
            lag = measured - goal
            delta = prev_measured - measured
            trace.append({"goal": round(goal, 4), "measured": round(measured, 4), "lag": round(lag, 4), "delta": round(delta, 4)})
            if measured < min_rad:
                return {"grasped": False, "reason": "closed_below_min_without_bottle", "measured_rad": measured, "trace": trace}
            if (lag >= 0.065 or (measured < 0.72 and delta < 0.012)) and measured >= min_rad:
                hold = float(max(0.05, measured - preload_rad))
                self.robot.left_gripper.set_position(GripperPosition(position=hold), timeout=1.0)
                time.sleep(0.40)
                settled = float(rpc_retry(self.robot.left_gripper.get_position, timeout=1.0).position)
                if settled >= min_rad:
                    return {"grasped": True, "measured_rad": settled, "hold_target_rad": hold, "trace": trace}
        return {"grasped": False, "reason": "max_steps_reached", "measured_rad": measured, "trace": trace}

    def set_lift_smooth(self, target_m: float) -> dict:
        from x2robot.sdk import JointPositions, LiftPosition

        self.check_health(allow_idle=False)
        goal = float(np.clip(target_m, 0.332, MAX_LIFT_M))
        body = self.read_live_joints_and_body()
        cur = float(body["lift_m"])
        q_l = np.asarray(body["q_left"], dtype=float)
        if self.q_right_hold is None:
            self.q_right_hold = np.asarray(body["q_right"], dtype=float)
        diff = goal - cur
        steps = max(1, int(np.ceil(abs(diff) / 0.015)))
        for i in range(1, steps + 1):
            val = float(np.clip(cur + (i / steps) * diff, 0.332, MAX_LIFT_M))
            self.robot.left_arm.set_joint_positions(JointPositions(positions=q_l.tolist()), timeout=0.8)
            self.robot.right_arm.set_joint_positions(JointPositions(positions=self.q_right_hold.tolist()), timeout=0.8)
            res = self.robot.lift.set_lift_position(LiftPosition(position=val), timeout=1.2)
            if not res.is_success:
                raise RuntimeError(f"Lift command rejected {val:.4f}: {res.error_message}")
            time.sleep(0.45)
        time.sleep(0.35)
        measured = float(rpc_retry(self.robot.lift.get_lift_position, timeout=1.0).position)
        return {"requested_m": goal, "measured_m": measured}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", default="192.168.31.124:50051")
    ap.add_argument("--run-dir", type=Path, required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_obs = sub.add_parser("observe")
    p_obs.add_argument("--tag", required=True)
    p_obs.add_argument("--hint", default=None, help="x,y,z target hint for overlay")

    p_en = sub.add_parser("enable")
    p_en.add_argument("--tag", default="00_enabled")

    p_mv = sub.add_parser("move_pose")
    p_mv.add_argument("--tag", required=True)
    p_mv.add_argument("--xyz", required=True, help="x,y,z in chassis_base_link (m)")
    p_mv.add_argument("--pitch", type=float, required=True)
    p_mv.add_argument("--yaw", type=float, required=True)
    p_mv.add_argument("--roll", type=float, default=0.0)
    p_mv.add_argument("--table-z", type=float, default=0.758)
    p_mv.add_argument("--step-rad", type=float, default=0.020)
    p_mv.add_argument("--min-gap", type=float, default=0.010)

    p_gp = sub.add_parser("gripper")
    p_gp.add_argument("--tag", required=True)
    p_gp.add_argument("--rad", type=float, required=True)

    p_cl = sub.add_parser("close")
    p_cl.add_argument("--tag", required=True)
    p_cl.add_argument("--min-rad", type=float, default=0.14)
    p_cl.add_argument("--preload", type=float, default=0.055)

    p_lf = sub.add_parser("lift")
    p_lf.add_argument("--tag", required=True)
    p_lf.add_argument("--m", type=float, required=True)

    p_loc = sub.add_parser("localize")
    p_loc.add_argument("--obs-tag", required=True)
    p_loc.add_argument("--bbox", required=True, help="x0,y0,x1,y1 in 1280x720 head_rgb")
    p_loc.add_argument("--support-z", type=float, required=True)
    p_loc.add_argument("--refine", action="store_true")

    sub.add_parser("dry_run_plan")

    args = ap.parse_args()

    if args.cmd == "dry_run_plan":
        wps = [
            ("1_transit", [0.46, 0.22, 0.960], 35.0, -5.0, 0.380, 1.15),
            ("1_pregrasp_tray", [0.600, 0.128, 0.960], 35.0, -8.0, 0.380, 1.15),
            ("2_grasp_tray", [0.600, 0.128, 0.840], 35.0, -8.0, 0.380, 1.15),
            ("2_lift_tray", [0.600, 0.128, 0.970], 35.0, -8.0, 0.380, 0.42),
            ("3_above_stage", [0.640, 0.340, 0.955], 35.0, -12.0, 0.380, 0.42),
            ("3_place_stage", [0.640, 0.340, 0.835], 35.0, -12.0, 0.380, 0.42),
            ("3_withdraw", [0.520, 0.270, 0.955], 25.0, -10.0, 0.380, 1.00),
            ("4_level_above", [0.640, 0.340, 0.930], 0.0, -14.0, 0.336, 0.80),
            ("5_level_2_5", [0.640, 0.340, 0.810], 0.0, -14.0, 0.336, 0.80),
        ]
        q_prev = np.zeros(6)
        report = []
        for name, xyz, p, y, lf, g in wps:
            q, info = solve_arm_ik("left", np.asarray(xyz), p, y, lf, seed_q=q_prev)
            if q is None:
                raise RuntimeError(f"Dry-run IK failed at {name}: {info}")
            ok_s, msg_s, sf = check_arm_safety("left", q, lf, g, 0.758)
            ok_p, msg_p, path = validate_joint_path("left", q_prev, q, lf, g, 0.758, step_rad=0.020)
            if not ok_s or not ok_p:
                raise RuntimeError(f"Dry-run safety failed at {name}: {msg_s} / {msg_p}")
            report.append({
                "stage": name, "xyz": xyz, "pitch": p, "yaw": y, "lift": lf,
                "pos_err_mm": round(info["pos_err_m"] * 1000, 3),
                "ang_err_deg": round(info["ang_err_deg"], 4),
                "steps": len(path), **sf,
            })
            q_prev = q
        print(json.dumps({"dry_run_passed": True, "waypoints": report}, indent=2))
        return

    if args.cmd == "localize":
        step_dir = args.run_dir / args.obs_tag
        body = json.loads((step_dir / "body_state.json").read_text())
        head_bgr = cv2.imread(str(step_dir / "head_rgb.jpg"), cv2.IMREAD_COLOR)
        depth_mm = cv2.imread(str(step_dir / "head_depth.png"), cv2.IMREAD_UNCHANGED)
        mapper = HeadRGBDMapper()
        lift, (hp, hy) = body["lift_m"], body["head_pitch_yaw_rad"]
        uv_rgb, xyz_base, _ = mapper.depth_cloud_in_base(depth_mm, lift, hp, hy)
        box = tuple(int(v) for v in args.bbox.split(","))
        if args.refine:
            box = refine_yellow_bbox(head_bgr, box)
        fit = fit_bottle_in_bbox(uv_rgb, xyz_base, box, head_bgr, args.support_z)
        x0, y0, x1, y1 = box
        u_mid = 0.5 * (x0 + x1)
        rc = intersect_pixel_with_z_plane(mapper, u_mid, y0 + 0.12 * (y1 - y0), fit["top_z_m"] - 0.006, lift, hp, hy)[:2]
        rb = intersect_pixel_with_z_plane(mapper, u_mid, y1 - 0.06 * (y1 - y0), args.support_z + 0.010, lift, hp, hy)[:2]
        fused = 0.50 * np.asarray(fit["center_xy_m"]) + 0.30 * rc + 0.20 * rb
        fit["rgbd_raw_xy_m"] = fit["center_xy_m"]
        fit["ray_cap_xy_m"] = rc.tolist()
        fit["ray_bottom_xy_m"] = rb.tolist()
        fit["center_xy_m"] = fused.tolist()
        (step_dir / "localized_bottle.json").write_text(json.dumps(fit, indent=2))
        print(json.dumps(fit, indent=2))
        return

    ctrl = X1RealGraspController(args.server, args.run_dir)
    log_path = args.run_dir / "actions_trace.jsonl"
    out = {"cmd": args.cmd, "ts": time.time()}

    if args.cmd == "observe":
        hint = [float(v) for v in args.hint.split(",")] if args.hint else None
        out["obs"] = ctrl.capture_step_observation(args.tag, target_xyz_hint=hint)
    elif args.cmd == "enable":
        out["enable"] = ctrl.enable_joint_sdk()
        out["obs"] = ctrl.capture_step_observation(args.tag)
    elif args.cmd == "move_pose":
        xyz = [float(v) for v in args.xyz.split(",")]
        out["move"] = ctrl.move_left_pose(
            xyz, args.pitch, args.yaw, args.table_z,
            roll_deg=args.roll, step_rad=args.step_rad, min_table_clearance_m=args.min_gap,
        )
        out["obs"] = ctrl.capture_step_observation(args.tag, target_xyz_hint=xyz)
    elif args.cmd == "gripper":
        out["gripper"] = ctrl.set_gripper_smooth(args.rad)
        out["obs"] = ctrl.capture_step_observation(args.tag)
    elif args.cmd == "close":
        out["close"] = ctrl.guarded_close(min_rad=args.min_rad, preload_rad=args.preload)
        out["obs"] = ctrl.capture_step_observation(args.tag)
    elif args.cmd == "lift":
        out["lift"] = ctrl.set_lift_smooth(args.m)
        out["obs"] = ctrl.capture_step_observation(args.tag)

    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()




