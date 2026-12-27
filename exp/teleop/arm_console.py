"""Local X1 Pro camera and arm console. Run with --demo to test without a robot."""

import argparse
import json
import math
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import numpy as np

from .arm_console_recording import Episode, clock, sdk_stamp

from common import connect_robot, decode_image


WEB = Path(__file__).with_name("web")
CAMERAS = {
    "head": ("head_camera", "get_rgb_image"),
    "left": ("left_arm_camera", "get_raw_image"),
    "right": ("right_arm_camera", "get_raw_image"),
    "depth": ("head_camera", "get_depth_image"),
}
CAMERA_STALE = 2.0
LEASE_SECONDS = 1.0
MAX_SEGMENT_M = 0.003
MAX_TARGET_M = 0.10
HOLD_POSITION_TOL_M = 0.003
HOLD_ANGLE_TOL_RAD = math.radians(3)
MIN_LIFT_M = 0.33
MIN_SPEED, MAX_SPEED = 5, 35  # mm/s for setpoint scheduling
GRIPPER_MAX = 1.89  # G-type SDK motor angle (rad)
PITCH_LIMITS, YAW_LIMITS = (-0.06, 0.90), (-1.20, 1.20)
JOG = {
    "w": (1, 0, 0), "s": (-1, 0, 0), "a": (0, 1, 0), "d": (0, -1, 0),
    "e": (0, 0, 1), "q": (0, 0, -1),
}
HEAD_JOG = {"ArrowUp": (1, 0), "ArrowDown": (-1, 0),
            "ArrowLeft": (0, -1), "ArrowRight": (0, 1)}
KEYS = set(JOG) | set(HEAD_JOG) | {"j", "k"}


def vec3(value):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("XYZ 需要三个有限数值")
    return vector


def check_reply(result):
    if not result.is_success:
        raise RuntimeError(result.error_message or "机器人拒绝了指令")


class X1:
    def __init__(self, address):
        self.robot = connect_robot(address)

    def status(self, allow_idle, stationary=False):
        reply = self.robot.get_robot_status(timeout=0.8)
        if not reply.is_success or not isinstance(reply.data, dict):
            raise RuntimeError("无法读取机器人的控制状态")
        data = reply.data
        safety, health, execution = data["safety"], data["health"], data["execution"]
        mode = execution.get("operation_mode")
        if (safety.get("emergency_stop_active") is not False or safety.get("fault_alerts")
                or health.get("active_error_count") != 0):
            raise RuntimeError("机器人有活动故障或处于急停")
        if mode not in (("idle", "sdk") if allow_idle else ("sdk",)):
            raise RuntimeError(f"机器人当前模式为 {mode}，请检查是否有其他控制会话")
        if execution.get("control_owner") not in (None, "sdk"):
            raise RuntimeError("机器人已被其他控制方接管")
        if stationary and any(execution.get(f"arm_state_{side}") != "idle" for side in ("left", "right")):
            raise RuntimeError("请等待双臂停稳后再启用控制")
        lift = self.robot.lift.get_lift_position(timeout=0.8).position
        if not math.isfinite(lift) or lift < MIN_LIFT_M:
            raise RuntimeError("升降读数无效或低于 33 cm")
        return mode

    def enable(self):
        from x2robot.sdk import (
            ManipulatorControlMode, ManipulatorControlModeParam, RobotModeParam, RobotWorkMode,
        )
        if self.status(allow_idle=True, stationary=True) == "idle":
            check_reply(self.robot.system.set_work_mode(RobotModeParam(mode=RobotWorkMode.SDK), timeout=1.5))
        self.status(allow_idle=False, stationary=True)
        mode = ManipulatorControlMode.MANIPULATOR_END_POSE
        if self.robot.robot_control.get_manipulator_control_mode(timeout=1).mode != mode:
            check_reply(self.robot.robot_control.set_manipulator_control_mode(
                ManipulatorControlModeParam(mode=mode), timeout=1.5,
            ))
        if self.robot.robot_control.get_manipulator_control_mode(timeout=1).mode != mode:
            raise RuntimeError("末端位姿模式未生效")

    def pose(self, side, record=None):
        stamped = getattr(self.robot, f"{side}_arm").get_end_pose(timeout=0.8)
        if record is not None:
            record["pose_time"] = {**clock(), "sdk_ns": sdk_stamp(stamped)}
        point, quat = stamped.pose.position, stamped.pose.orientation
        orientation = np.asarray([quat.x, quat.y, quat.z, quat.w], dtype=float)
        if not np.isfinite(orientation).all() or abs(np.linalg.norm(orientation) - 1.0) > 0.02:
            raise RuntimeError("末端姿态回读无效")
        if stamped.header.frame_id != f"{side}_arm_neutral":
            raise RuntimeError(f"未知的末端参考系：{stamped.header.frame_id}")
        return vec3([point.x, point.y, point.z]), orientation, stamped.header.frame_id

    def set_pose(self, side, xyz, quat):
        from x2robot.geometry_msgs import Point, Pose, Quaternion
        p = Point(x=xyz[0], y=xyz[1], z=xyz[2])
        q = Quaternion(x=quat[0], y=quat[1], z=quat[2], w=quat[3])
        check_reply(getattr(self.robot, f"{side}_arm").set_end_pose(Pose(position=p, orientation=q), timeout=0.8))

    def grip(self, side, record=None):
        message = getattr(self.robot, f"{side}_gripper").get_position(timeout=0.8)
        if record is not None:
            record["gripper_time"] = {**clock(), "sdk_ns": sdk_stamp(message)}
        position = message.position
        if not math.isfinite(position):
            raise RuntimeError("夹爪回读无效")
        return position

    def set_grip(self, side, value):
        from x2robot.sdk import GripperPosition
        check_reply(getattr(self.robot, f"{side}_gripper").set_position(GripperPosition(position=value), timeout=0.8))

    def head(self):
        p = self.robot.head.get_pose(timeout=0.8)
        if not all(map(math.isfinite, (p.pitch, p.yaw))):
            raise RuntimeError("头部姿态回读无效")
        return p.pitch, p.yaw

    def set_head(self, pitch, yaw):
        from x2robot.sdk import HeadPose
        check_reply(self.robot.head.set_pose(HeadPose(pitch=pitch, yaw=yaw), timeout=0.8))

    def camera(self, name):
        camera, method = CAMERAS[name]
        message = getattr(getattr(self.robot, camera), method)(timeout=0.8)
        received = {**clock(), "sdk_ns": sdk_stamp(message)}
        return decode_image(message), received

    def joints(self, side):
        message = getattr(self.robot, f"{side}_arm").get_joint_states(timeout=0.8)
        return {"names": list(message.name), "position_rad": list(message.position),
                "velocity_rad_s": list(message.velocity), "effort": list(message.effort),
                "time": {**clock(), "sdk_ns": sdk_stamp(message)}}

    def body(self):
        reading = {}
        try:
            lift = self.robot.lift.get_lift_position(timeout=0.6)
            reading.update(lift_m=lift.position, lift_time=clock())
        except Exception:
            reading["lift_error"] = "lift position unavailable"
        try:
            odom = self.robot.chassis.get_odometry(timeout=0.6)
            reading.update(odometry=odom.to_dict(), odometry_time={**clock(), "sdk_ns": sdk_stamp(odom)})
        except Exception:
            reading["odometry_error"] = "odometry unavailable"
        return reading


class Demo:
    """Uses the same control loop with a simulated connection and readback."""

    def __init__(self):
        self.positions = {"left": np.array([0.16, 0.11, 0.05]), "right": np.array([0.15, -0.12, 0.05])}
        self.grippers = {"left": 0.15, "right": 0.15}
        self.head_angles = (0.25, 0.0)

    def status(self, allow_idle, stationary=False):
        return "sdk"

    def enable(self):
        pass

    def pose(self, side, record=None):
        if record is not None:
            record["pose_time"] = {**clock(), "sdk_ns": None}
        return self.positions[side].copy(), np.array([0., 0., 0., 1.]), f"{side}_arm_neutral"

    def set_pose(self, side, xyz, quat):
        self.positions[side] = xyz.copy()

    def grip(self, side, record=None):
        if record is not None:
            record["gripper_time"] = {**clock(), "sdk_ns": None}
        return self.grippers[side]

    def set_grip(self, side, value):
        self.grippers[side] = value

    def head(self):
        return self.head_angles

    def set_head(self, pitch, yaw):
        self.head_angles = (pitch, yaw)

    def camera(self, name):
        height, width = 360, 640
        x = int(225 + 120 * math.sin(monotonic() / 2))
        if name == "depth":
            frame = np.tile(np.linspace(650, 1800, width, dtype=np.uint16), (height, 1))
            cv2.rectangle(frame, (x, 120), (x + 110, 245), 450, -1)
            return frame, {**clock(), "sdk_ns": None}
        frame = np.full((height, width, 3), (26, 37, 43), np.uint8)
        cv2.line(frame, (0, 254), (width, 254), (63, 90, 97), 2)
        cv2.rectangle(frame, (x, 176), (x + 33, 249), (81, 191, 243), -1)
        cv2.putText(frame, "SIMULATED CAMERA", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, .7, (190, 214, 218), 1)
        return frame, {**clock(), "sdk_ns": None}

    def joints(self, side):
        return {"names": [f"{side}_arm_joint{index}" for index in range(1, 7)],
                "position_rad": [0.0] * 6}

    def body(self):
        return None


class Cancelled(Exception):
    pass


class Console:
    def __init__(self, robot, demo):
        self.robot = robot
        self.demo = demo
        self.quit = Event()
        self.lock = Lock()
        self.frames = {}
        self.telemetry = {}
        self.owner = None
        self.sdk_ready = False
        self.expires = 0.0
        self.pending = None
        self.busy = False
        self.keys = ()
        self.side = "left"
        self.speed = 15.0
        self.message = "只读预览。启用 SDK 时将检查急停、活动故障和双臂姿态"
        self.episode = None
        self.last_episode = None
        self.record_owner = None
        self.workers = [Thread(target=self.camera_worker, args=(name,), daemon=True) for name in CAMERAS]
        self.workers += [Thread(target=self.telemetry_worker, daemon=True), Thread(target=self.control_worker, daemon=True)]
        for worker in self.workers:
            worker.start()

    def camera_worker(self, name):
        while not self.quit.is_set():
            try:
                frame, received = self.robot.camera(name)
                if frame is None:
                    raise RuntimeError("相机未返回图像")
                if name == "depth" and (frame.ndim != 2 or frame.dtype != np.uint16):
                    raise RuntimeError("深度相机未返回原始 16 位深度")
                raw_depth = frame if name == "depth" else None
                if raw_depth is not None:
                    scaled = np.clip(frame.astype(np.float32) * (255 / 2000), 0, 255).astype(np.uint8)
                    color = cv2.applyColorMap(255 - scaled, cv2.COLORMAP_TURBO)
                    color[frame == 0] = 0
                    frame = color
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if not ok:
                    raise RuntimeError("无法编码相机帧")
                encoded = jpeg.tobytes()
                with self.lock:
                    self.frames[name] = (monotonic(), encoded)
                    episode = self.episode
                if episode:
                    episode.image(name, raw_depth, encoded if raw_depth is None else None, received)
                self.quit.wait(.12)
            except Exception:
                with self.lock:
                    self.frames.pop(name, None)
                self.quit.wait(.4)

    def telemetry_worker(self):
        while not self.quit.is_set():
            with self.lock:
                episode = self.episode
            sample = {"started": clock(), "arms": {}}
            readings = {}
            for side in ("left", "right"):
                arm = {}
                try:
                    xyz, quat, frame = self.robot.pose(side, arm if episode else None)
                    arm.update(xyz_m=xyz.tolist(), quat_xyzw=quat.tolist(), frame=frame)
                except Exception:
                    arm["pose_error"] = "pose unavailable"
                try:
                    grip = self.robot.grip(side, arm if episode else None)
                    arm["gripper_rad"] = grip
                except Exception:
                    arm["gripper_error"] = "gripper position unavailable"
                if "xyz_m" in arm and "gripper_rad" in arm:
                    readings[side] = {"xyz": xyz.tolist(), "frame": frame, "grip": grip}
                else:
                    readings[side] = None
                if episode:
                    sample["arms"][side] = arm
            try:
                readings["head"] = self.robot.head()
            except Exception:
                readings["head"] = None
            with self.lock:
                self.telemetry = readings
            if episode:
                sample["head_pitch_yaw_rad"] = readings["head"]
                sample["head_time"] = clock()
                for side in ("left", "right"):
                    try:
                        sample["arms"][side]["joints"] = self.robot.joints(side)
                    except Exception:
                        sample["arms"][side]["joints_error"] = "joint state unavailable"
                try:
                    sample["body"] = self.robot.body()
                except Exception:
                    sample["body_error"] = "lift or odometry unavailable"
                sample["ended"] = clock()
                episode.add("states", sample)
            self.quit.wait(.35)

    def halt(self, message):
        # Caller holds lock. An already accepted waypoint may finish.
        self.owner, self.pending, self.keys = None, None, ()
        self.sdk_ready = False
        self.message = message

    def camera(self, name):
        with self.lock:
            stamp, data = self.frames.get(name, (0, None))
        return data if monotonic() - stamp < CAMERA_STALE else None

    def get_state(self, client):
        with self.lock:
            return {
                "armed": self.sdk_ready and self.owner is not None and self.owner == client and self.expires > monotonic(),
                "busy": self.busy or self.pending is not None,
                "message": self.message,
                "demo": self.demo,
                "motion_available": True,
                "recording": self.episode.state() if self.episode else None,
                "last_recording": self.last_episode.state() if self.last_episode else None,
                "record_owner": self.record_owner == client,
                **self.telemetry,
            }

    def request(self, body):
        client, kind = body["client"], body["kind"]
        if not isinstance(client, str) or not (16 <= len(client) <= 100):
            raise ValueError("无效的页面会话")
        with self.lock:
            now = monotonic()
            if kind == "record_start":
                if self.episode or (self.last_episode and not self.last_episode.state()["finished"]):
                    raise ValueError("已有回合正在录制或保存")
                if self.owner not in (None, client):
                    raise ValueError("请在当前控制机械臂的页面录制")
                if self.busy or self.pending or self.keys:
                    raise ValueError("请等当前操作结束后再开始录制")
                instruction = body["instruction"]
                if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 1000:
                    raise ValueError("请填写任务指令（最多 1000 字）")
                self.episode = Episode(instruction.strip(), self.demo)
                self.record_owner = client
                return
            if kind == "record_end":
                if not self.episode or self.record_owner != client:
                    raise ValueError("这个页面没有正在录制的回合")
                if self.busy or self.pending or self.keys:
                    raise ValueError("请先停止点动并等当前操作结束，再保存回合")
                result = body.get("result")
                if result not in ("success", "failure"):
                    raise ValueError("请选择成功或失败")
                self.episode.finish(result)
                self.last_episode, self.episode = self.episode, None
                self.record_owner = None
                return
            if self.owner and self.expires <= now:
                self.halt("连接超时，已停止发送新指令")
            if kind == "stop":
                if self.owner == client:
                    self.halt("已停止发送新指令")
                return
            if kind == "enable":
                if self.owner or self.busy:
                    raise ValueError("另一个控制操作正在运行")
                if self.record_owner not in (None, client):
                    raise ValueError("请在正在录制的页面启用控制")
                if body.get("confirmed") is not True:
                    raise ValueError("请先确认现场")
                self.owner, self.expires = client, now + LEASE_SECONDS
                self.sdk_ready = False
                self.pending = ("enable",)
                self.message = "正在设置末端位姿模式"
                return
            if self.owner != client:
                raise ValueError("控制未启用")
            if kind == "lease":
                side, speed = self.read_side(body), self.read_speed(body)
                keys = body.get("keys", [])
                if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
                    raise ValueError("无效的按键状态")
                self.keys = tuple(dict.fromkeys(key for key in keys if key in KEYS)) if self.sdk_ready else ()
                self.side, self.speed = side, speed
                self.expires = now + LEASE_SECONDS
            elif kind == "move":
                if not self.sdk_ready:
                    raise ValueError("SDK 控制尚未启用")
                if self.busy or self.pending:
                    raise ValueError("已有动作正在执行")
                self.pending = ("move", self.read_side(body), vec3(body["xyz"]), self.read_speed(body))
                self.message = "正在检查目标"
                if self.episode:
                    self.episode.add("requests", {**clock(), "type": "target", "arm": body["side"],
                                                 "xyz_m": self.pending[2].tolist(), "speed_mm_s": self.pending[3]})
            else:
                raise ValueError("未知操作")

    @staticmethod
    def read_side(body):
        value = body.get("side")
        if value not in ("left", "right"):
            raise ValueError("请选择机械臂")
        return value

    @staticmethod
    def read_speed(body):
        value = float(body["speed"])
        if not math.isfinite(value) or not MIN_SPEED <= value <= MAX_SPEED:
            raise ValueError(f"速度须在 {MIN_SPEED}–{MAX_SPEED} mm/s 内")
        return value

    def check(self, owner, jog=None):
        with self.lock:
            if self.quit.is_set() or self.owner != owner or monotonic() >= self.expires:
                raise Cancelled()
            if jog is not None:
                side, keys = jog
                if self.side != side or not set(keys).issubset(self.keys):
                    raise Cancelled()

    def ensure_live(self, camera):
        if self.camera(camera) is None:
            raise RuntimeError("相关相机画面已断开，请确认现场后重新启用")

    def send(self, command, method, *args):
        with self.lock:
            episode = self.episode
            if episode:
                episode.begin_action()
        if not episode:
            method(*args)
            return None, None
        action = {**command, "action_id": secrets.token_hex(8), "sent": clock(), "accepted": False}
        try:
            method(*args)
            action["accepted"] = True
        except Exception as exc:
            action["error"] = str(exc).splitlines()[0][:240]
            raise
        finally:
            action["returned"] = clock()
            episode.end_action(action)
        return episode, action["action_id"]

    def arm_reference(self, side):
        xyz, quat, frame = self.robot.pose(side)
        joints = self.robot.joints(side)
        angles = np.asarray(joints["position_rad"], dtype=float)
        names = tuple(joints["names"])
        if len(names) != 6 or angles.shape != (6,) or not np.isfinite(angles).all():
            raise RuntimeError(f"无法确认 {side} 臂的关节姿态")
        return side, xyz.copy(), quat.copy(), frame, names, angles.copy()

    def stationary_arm(self, active_side):
        return self.arm_reference("right" if active_side == "left" else "left")

    def check_stationary_arm(self, hold):
        side, xyz, quat, frame, names, angles = hold
        current_xyz, current_quat, current_frame = self.robot.pose(side)
        joints = self.robot.joints(side)
        current_angles = np.asarray(joints["position_rad"], dtype=float)
        if (current_frame != frame or tuple(joints["names"]) != names
                or current_angles.shape != angles.shape or not np.isfinite(current_angles).all()
                or np.linalg.norm(current_xyz - xyz) > HOLD_POSITION_TOL_M
                or abs(float(np.dot(quat, current_quat))) < math.cos(HOLD_ANGLE_TOL_RAD / 2)
                or np.max(np.abs(current_angles - angles)) > HOLD_ANGLE_TOL_RAD):
            raise RuntimeError("另一条臂偏离保持姿态，已停止发送新指令")

    def send_hold(self, owner, hold, jog):
        side, xyz, quat, frame, _, _ = hold
        self.check_stationary_arm(hold)
        self.check(owner, jog)
        self.send({"type": "arm_pose", "arm": side, "frame": frame, "xyz_m": xyz.tolist(),
                   "quat_xyzw": quat.tolist(), "source": "hold"}, self.robot.set_pose, side, xyz, quat)
        self.check_stationary_arm(hold)
        self.check(owner, jog)

    def move(self, owner, side, goal, speed, jog=None, hold=None):
        self.ensure_live(side)
        self.ensure_live("head")
        xyz, quat, frame = self.robot.pose(side)
        total = float(np.linalg.norm(goal - xyz))
        if total > MAX_TARGET_M + 1e-9 or np.max(np.abs(goal)) > 5:
            raise ValueError("单次目标距当前位姿不能超过 100 mm")
        if total <= .001:
            return
        hold = self.stationary_arm(side) if hold is None else hold
        deadline = monotonic() + total / (speed / 1000) + 8
        while np.linalg.norm(goal - xyz) > .001:
            if monotonic() > deadline:
                raise RuntimeError("未在预期时间内到达目标")
            offset = goal - xyz
            step = min(MAX_SEGMENT_M, np.linalg.norm(offset))
            target = xyz + offset * (step / np.linalg.norm(offset))
            sent_at = monotonic()
            self.robot.status(allow_idle=False)
            self.ensure_live(side)
            self.ensure_live("head")
            self.send_hold(owner, hold, jog)
            episode, action_id = self.send(
                {"type": "arm_pose", "arm": side, "frame": frame, "xyz_m": target.tolist(),
                 "quat_xyzw": quat.tolist(), "source": "keyboard" if jog else "target",
                 "speed_mm_s": speed, "keys": jog[1] if jog else []}, self.robot.set_pose, side, target, quat)
            until = monotonic() + 1.2
            while True:
                self.check(owner, jog)
                self.check_stationary_arm(hold)
                times = {} if episode else None
                xyz, measured_quat, current_frame = self.robot.pose(side, times)
                if current_frame != frame or abs(float(np.dot(quat, measured_quat))) < math.cos(math.radians(3) / 2):
                    raise RuntimeError("回读参考系或腕姿发生变化")
                if np.linalg.norm(xyz - target) <= .001:
                    if episode:
                        episode.add("tracking", {"action_id": action_id, "arm": side, "frame": frame,
                                                 "xyz_m": xyz.tolist(), "quat_xyzw": measured_quat.tolist(), **times})
                    break
                if monotonic() > until:
                    raise RuntimeError("实际末端没有跟上目标，已停止发送新指令")
                self.quit.wait(.06)
            while monotonic() - sent_at < step / (speed / 1000):
                self.check(owner, jog)
                self.quit.wait(.03)

    def jog(self, owner, side, keys, speed, hold=None):
        arm_keys = tuple(key for key in keys if key in JOG)
        if arm_keys:
            direction = np.sum([JOG[key] for key in arm_keys], axis=0)
            size = np.linalg.norm(direction)
            if size:
                xyz, _, _ = self.robot.pose(side)
                self.move(owner, side, xyz + direction / size * MAX_SEGMENT_M, speed,
                          (side, arm_keys), hold)
            return
        head_keys = tuple(key for key in keys if key in HEAD_JOG)
        self.robot.status(allow_idle=False)
        if head_keys:
            self.ensure_live("head")
            pitch, yaw = self.robot.head()
            dp, dy = np.clip(np.sum([HEAD_JOG[key] for key in head_keys], axis=0), -1, 1) * .025
            goal = np.clip([pitch + dp, yaw + dy], [PITCH_LIMITS[0], YAW_LIMITS[0]], [PITCH_LIMITS[1], YAW_LIMITS[1]])
            if not np.isfinite(goal).all() or np.max(np.abs(goal - [pitch, yaw])) > .05:
                raise RuntimeError("头部姿态读数不在可点动的范围")
            self.check(owner, (side, head_keys))
            if dp or dy:
                self.send({"type": "head_pose", "pitch_yaw_rad": goal.tolist(), "keys": head_keys},
                          self.robot.set_head, *goal)
        elif ("j" in keys) != ("k" in keys):
            self.ensure_live(side)
            value = self.robot.grip(side)
            if not -.025 <= value <= GRIPPER_MAX + .025:
                raise RuntimeError("夹爪读数超出 G 型范围")
            key = "j" if "j" in keys else "k"
            target = float(np.clip(value + (.05 if key == "j" else -.05), 0, GRIPPER_MAX))
            self.check(owner, (side, (key,)))
            if abs(target - value) > .001:
                hold = self.stationary_arm(side) if hold is None else hold
                self.send_hold(owner, hold, (side, (key,)))
                self.send({"type": "gripper_position", "arm": side, "target_rad": target, "key": key},
                          self.robot.set_grip, side, target)
                self.check_stationary_arm(hold)
        self.quit.wait(.16)

    def control_worker(self):
        jog_hold = None
        jog_owner = None
        jog_side = None
        while not self.quit.is_set():
            with self.lock:
                owner = self.owner
                if owner and monotonic() >= self.expires:
                    self.halt("连接超时，已停止发送新指令")
                    owner = None
                job, self.pending = self.pending, None
                keys, side, speed = self.keys, self.side, self.speed
                self.busy = bool(job)
            if not owner or not (job or keys):
                jog_hold = None
                self.quit.wait(.05)
                continue
            try:
                if job or owner != jog_owner or side != jog_side:
                    jog_hold = None
                if job and job[0] == "enable":
                    self.check(owner)
                    self.robot.status(allow_idle=True, stationary=True)
                    references = [self.arm_reference(arm) for arm in ("left", "right")]
                    self.check(owner)
                    self.robot.enable()
                    for reference in references:
                        self.check_stationary_arm(reference)
                    self.check(owner)
                    with self.lock:
                        if self.owner == owner and monotonic() < self.expires:
                            self.sdk_ready = True
                    message = "控制已启用"
                elif job:
                    with self.lock:
                        if self.owner == owner:
                            self.message = "正在执行位置目标"
                    self.move(owner, *job[1:])
                    message = "末端已到达目标"
                else:
                    if any(key in JOG or key in ("j", "k") for key in keys):
                        self.check(owner, (side, keys))
                        if jog_hold is None:
                            jog_hold = self.stationary_arm(side)
                        jog_owner, jog_side = owner, side
                    else:
                        jog_hold = None
                    self.jog(owner, side, keys, speed, jog_hold)
                    message = "控制已启用"
                with self.lock:
                    if self.owner == owner:
                        self.message = message
            except Cancelled:
                pass
            except Exception as exc:
                with self.lock:
                    if self.owner == owner:
                        self.halt(str(exc).splitlines()[0][:180])
            finally:
                with self.lock:
                    self.busy = False

    def close(self):
        with self.lock:
            self.halt("控制台已关闭")
            episode = self.episode
            if episode:
                episode.finish("aborted")
                self.episode = None
            episode = episode or self.last_episode
        self.quit.set()
        if episode:
            episode.thread.join(timeout=8)


def serve(console, port):
    token = secrets.token_urlsafe(32)
    host = f"127.0.0.1:{port}"
    origin = f"http://{host}"
    static = {"/": ("index.html", "text/html; charset=utf-8"),
              "/style.css": ("style.css", "text/css; charset=utf-8"),
              "/app.js": ("app.js", "text/javascript; charset=utf-8")}

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, data=b"", mime="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if data:
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def output(self, value, code=200):
            self.respond(code, json.dumps(value, ensure_ascii=False, allow_nan=False).encode())

        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.respond(403)
            path = self.path.partition("?")[0]
            if path in static:
                name, mime = static[path]
                data = (WEB / name).read_bytes().replace(b"__TOKEN__", token.encode())
                return self.respond(200, data, mime)
            if path.startswith("/api/camera/"):
                data = console.camera(path.rsplit("/", 1)[1])
                return self.respond(200 if data else 503, data or b"", "image/jpeg")
            if path == "/api/state":
                return self.output(console.get_state(self.headers.get("X-Console-Client")))
            return self.respond(404)

        def do_POST(self):
            if (self.path != "/api/control" or self.headers.get("Host") != host
                    or self.headers.get("Origin") != origin
                    or self.headers.get("X-Console-Token") != token):
                return self.respond(403)
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 4096:
                    raise ValueError("请求大小无效")
                console.request(json.loads(self.rfile.read(length)))
            except (ValueError, TypeError, KeyError, OSError) as exc:
                return self.output({"error": str(exc)}, 400)
            return self.output({"ok": True})

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"在本地电脑的浏览器中打开 {origin}（按 Ctrl+C 退出）", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="192.168.31.124:50051", help="真机 SDK 地址")
    parser.add_argument("--port", type=int, default=8765, help="本地控制台的网页端口")
    parser.add_argument("--demo", action="store_true", help="用模拟数据练习，完全不连接真机")
    args = parser.parse_args()
    console = Console(Demo() if args.demo else X1(args.server), demo=args.demo)
    try:
        serve(console, args.port)
    finally:
        console.close()


if __name__ == "__main__":
    main()
