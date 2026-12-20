"""Read-only settling window for a supervised GPT turn. No SDK writes or lease acquisition."""
import math
from pathlib import Path
import time

import cv2
import numpy as np

from navigation import navigation as nav
from navigation.station_motion import Scene, check_path
from .supervisor import (SettlingTimeout, exceeds_xy, imu_rate_for_log, motion_feedback,
                         near, stamp_ns)

WINDOW_S = 10.
BODY_KEYS = ("q_left", "q_right", "head_pitch_yaw_rad", "lift_m", "grip_left_rad", "grip_right_rad")


def same_body(a, b):
    return all(near(a[k], b[k], .003) for k in BODY_KEYS)


def check_scene(guard, folder, body):
    """Recheck the actual stopped robot without contact exemptions or an old survey."""
    obs = guard.c.capture_step_observation("recovery", output_root=folder)
    if not same_body(body, obs["body"]):
        raise RuntimeError("Body changed during recovery capture")
    path = Path(obs["step_dir"])
    for name in ("head_rgb.jpg", "head_depth.png"):
        frame = path/name
        old = folder/"observation"/name
        if not frame.is_file() or (old.is_file() and old.read_bytes() == frame.read_bytes()):
            raise RuntimeError("Missing or repeated recovery frame")
    image = cv2.imread(str(path/"head_rgb.jpg"))
    mapper = guard.c.mapper
    if image is None or image.shape[:2] != (mapper.rgb_h, mapper.rgb_w):
        raise RuntimeError("Invalid recovery image")
    pose = guard.reference.last.copy()
    points = nav.surface(guard.c, obs, pose, guard.payload, guard.mask, guard.cables)
    laser = nav.lidar(guard.c)
    np.save(path/"lidar.npy", laser)
    for cloud, margin in ((points, guard.site["margin_m"]), (nav.world(laser, pose), guard.margin)):
        scene = Scene(cloud, guard.bounds, guard.cables, fixtures=guard.fixtures)
        check_path(scene, pose, [body], guard.payload, margin, guard.record)


def verify_window(guard, interruption, folder):
    # Keep the original baseline and the pause latch throughout. Even a brief
    # loss of control, invalid reading or drift disqualifies automatic recovery.
    ref = guard.reference
    deadline = time.monotonic()+min(WINDOW_S, guard.site["max_age_s"])
    last_imu = interruption.imu_stamp
    stable = 0
    anchor = None
    scene_checked = False
    while time.monotonic() < deadline:
        time.sleep(.12)
        if guard.cancel_event.is_set():
            raise RuntimeError("Session cancelled")
        status = guard.health()
        state = status["execution"]
        if (state["control_owner"] != interruption.owner or state["operation_mode"] != "sdk"
                or state.get("system_uptime") is None):
            raise RuntimeError("Control or uptime unavailable during recovery")
        moving, _, _ = motion_feedback(status)
        msg = guard.c.robot.chassis.get_odometry(timeout=.5)
        imu = guard.c.robot.imu.get_chassis_imu(timeout=.5)
        stamp, ts = stamp_ns(msg), stamp_ns(imu)
        if min(stamp, ts) <= max(ref.stamp, last_imu) or abs(stamp-ts) > 100_000_000:
            raise RuntimeError("Stale or invalid recovery feedback")
        last_imu = ts
        pose = nav.odom_pose(msg)
        offset, yaw, _, trend = ref.observe(pose, stamp)
        if trend or exceeds_xy(offset, ref.xy) or abs(yaw) > ref.yaw:
            raise RuntimeError("Drift during recovery")
        body = guard.read_body()
        idle = all(state.get("arm_state_"+side) == "idle" for side in ("left", "right"))
        if moving or not idle:
            stable, anchor = 0, None
        elif anchor is None or not same_body(anchor, body):
            stable, anchor = 1, body
        else:
            stable += 1
        guard.record("recovery_sample", stamp_ns=stamp, imu_ns=ts, imu_rate_rad_s=imu_rate_for_log(imu),
                     pose=pose.tolist(), motion=status["motion"], body=body, stable=stable)
        if scene_checked and stable < 6:
            raise RuntimeError("Robot changed during recovery verification")
        if stable == 5:
            check_scene(guard, folder, body)
            scene_checked = True
        if stable >= 7:
            guard.lease.check()
            if time.monotonic() < deadline and not guard.cancel_event.is_set():
                return
            break
    raise RuntimeError("Recovery window expired")


def recover(guard, interruption, action, folder):
    """Only the interrupted turn may recover, once. Never resume its command."""
    if not isinstance(interruption, SettlingTimeout) or guard.recovery_pending is not interruption:
        return False
    guard.recovery_pending = None
    if (not guard.pause_reason or not guard.velocity_enabled or guard.cancel_event.is_set()
            or guard.site.get("operator_present") is not True or guard.holding
            or guard.release_goal is not None or guard.reference.pose is None
            or (guard.payload and not guard.payload["trial_verified"])
            or (action and (action["cmd"] in ("close", "open", "confirm_grip", "hold", "finish")
                            or action.get("set_down")))):
        return False
    guard.record("recovery_started", turn=folder.name, action=action, window_s=WINDOW_S)
    print("停稳复测中，可能自动恢复，请保持工作区无人并继续监护。", flush=True)
    try:
        verify_window(guard, interruption, folder)
    except Exception as exc:
        guard.record("recovery_blocked", error=f"{type(exc).__name__}: {exc}")
        print(f"自动恢复未通过，保持暂停。{exc}", flush=True)
        return False
    guard.invalidate_survey()
    guard.bottle = guard.transport = guard.origin = None
    guard.views = []
    guard.seen = -math.inf
    guard.record("stationary_recovered", turn=folder.name, pose=guard.reference.last.tolist())
    guard.stopped = True
    guard.pause_reason = None
    print("复测通过，将重新采图并请求新规划。", flush=True)
    return True
