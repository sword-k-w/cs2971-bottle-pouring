"""Feedback-controlled single segments with session-local RGB-D and odometry."""
import math
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from safety.official_enclosures import enclosures, frames
from safety.wrist_geometry import fixed_parts, mask_wrist_self
from .plan_exit import angle, swept
from .station_motion import Blocked, Scene, upright


def odom(c):
    o = c.robot.chassis.get_odometry(timeout=1).pose.pose
    p, q = o.position, o.orientation
    at = np.array([p.x, p.y, 2*math.atan2(q.z, q.w)], float)
    if not np.isfinite(at).all() or abs(math.hypot(q.z, q.w)-1) > .02:
        raise RuntimeError("Invalid odometry")
    return at


def world(points, pose):
    co, si = math.cos(pose[2]), math.sin(pose[2])
    out = points.copy()
    out[:, :2] = points[:, :2] @ np.array([[co, si], [-si, co]]) + pose[:2]
    return out


def surface(c, obs, pose, payload, self_mask=.008, cables=None):
    b = obs["body"]
    depth = cv2.imread(str(Path(obs["step_dir"])/"head_depth.png"), -1)
    if depth is None or depth.dtype != np.uint16 or depth.ndim != 2:
        raise Blocked("Missing depth")
    _, points, _ = c.mapper.depth_cloud_in_base(depth, b["lift_m"], *b["head_pitch_yaw_rad"])
    points = points[(points[:, 2] > .09) & (points[:, 2] < 2) &
                    (np.linalg.norm(points[:, :2], axis=1) < 2.6)]
    if not len(points):
        raise Blocked("No usable depth")
    # Self mask measured rigid surfaces and guarded observation-pose wrist/cable returns.
    balls, boxes = enclosures(b, payload)
    fs = frames(b)
    keep = np.ones(len(points), bool)
    tree = cKDTree(points)
    for center, half, _, rotation in boxes:
        ids = tree.query_ball_point(center, np.linalg.norm(half+self_mask))
        if ids:
            local = (points[ids]-center) @ rotation
            keep[ids] &= np.any(abs(local) > half+self_mask, axis=1)
    mask_wrist_self(points, keep, tree, fs, boxes, self_mask)
    # Only guaranteed occupied cores are self. Never mask flexible sweep volumes
    # or the uncertain shell between the measured inner and outer radii.
    if cables and cables.get("fixed"):
        for center, inner, _, _ in fixed_parts(fs, cables):
            keep[tree.query_ball_point(center, inner)] = False
    for center, radius, name in balls:
        if name == "bottle":
            keep[tree.query_ball_point(center, radius)] = False
    if not keep.any():
        raise Blocked("No external surfaces observed")
    return world(points[keep], pose)


def lidar(c):
    scan = c.robot.radar.get_laser_scan(timeout=1)
    rr = np.asarray(scan.ranges)
    aa = scan.angle_min+np.arange(len(rr))*scan.angle_increment
    ok = np.isfinite(rr) & (rr > max(.10, scan.range_min)) & (rr < scan.range_max)
    if not ok.any():
        raise Blocked("No valid laser returns")
    return np.c_[rr[ok]*np.cos(aa[ok])+.235, rr[ok]*np.sin(aa[ok]), np.full(ok.sum(), .24)]


def velocity(c, v, w):
    from x2robot.sdk import ChassisVelocity
    result = c.robot.chassis.set_velocity(ChassisVelocity(vel_x=float(v), vel_y=0., vel_yaw=float(w)), timeout=.7)
    if result.is_success is not True:
        raise RuntimeError("Chassis command rejected")


def drive(guard, scene, action):
    c, margin = guard.c, guard.margin
    kind, amount = action["kind"], action["amount"]
    start = odom(c)
    initial = guard.read()
    guard.transport_check(initial)
    shapes = enclosures(initial, guard.payload, scene.cables)
    worst = swept(scene, shapes, start, kind, amount, margin)
    guard.record("swept_volume_check", minimum=worst, margin=margin, pose=start.tolist(), action=action)
    guard.require_survey()
    # A long sweep check must not leave the lease or starting pose unchecked.
    guard.current()
    t0 = time.monotonic()
    prev = start
    travel = yaw = 0.
    try:
        while True:
            state = guard.read(moving=True)
            guard.require_map_age()
            guard.transport_check(state)
            upright(state, guard.payload)
            now = odom(c)
            forward = np.array([math.cos(start[2]), math.sin(start[2])])
            travel += float((now[:2]-prev[:2]) @ forward)
            yaw += angle(now[2]-prev[2])
            prev = now
            error = amount-(travel if kind == "move" else yaw)
            if abs(error) < (.007 if kind == "move" else .012):
                break
            if error*amount < 0 or time.monotonic()-t0 > abs(amount)/(.018 if kind == "move" else .04)+5:
                raise RuntimeError("Drive overshoot or timeout")
            if any(np.max(np.abs(np.subtract(state["q_"+s], initial["q_"+s]))) > .045
                   for s in ("left", "right")):
                raise RuntimeError("Transport posture changed")
            laser = Scene(world(lidar(c), now), scene.bounds)
            corridor = math.copysign(min(abs(error), .06 if kind == "move" else .12), error)
            swept(laser, shapes, now, kind, corridor, margin)
            swept(scene, shapes, now, kind, corridor, margin)
            if kind == "move" and error < 0:
                for i in (3, 4):
                    distance = getattr(c.robot.ultrasonic, f"get_chassis_ultrasonic_{i}")(timeout=.7).range
                    if not math.isfinite(distance) or distance < .21:
                        raise RuntimeError("Rear clearance unavailable")
            if kind == "move":
                lateral = (now[:2]-start[:2]) @ [-forward[1], forward[0]]
                if abs(lateral) > .025 or abs(yaw) > .07:
                    raise RuntimeError("Departure from checked corridor")
                v, w = np.clip(error*.45, -.035, .035), np.clip(-yaw*.8, -.055, .055)
            else:
                if np.linalg.norm(now[:2]-start[:2]) > .025:
                    raise RuntimeError("Turn centre shifted")
                v, w = 0., np.clip(error*.45, -.085, .085)
            guard.lease.check()
            guard.stopped = False
            velocity(c, v, w)
            guard.record("drive_feedback", pose=now.tolist(), v=float(v), w=float(w), error=error)
            time.sleep(.08)
    except Blocked as exc:
        raise RuntimeError(f"Interlock triggered during drive: {exc}") from exc
    finally:
        guard.stop()
        guard.invalidate_survey()
    return dict(start=start.tolist(), end=odom(c).tolist(), travel=travel, yaw=yaw)
