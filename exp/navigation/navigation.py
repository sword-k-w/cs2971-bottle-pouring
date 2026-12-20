"""Feedback-controlled single segments with session-local RGB-D and odometry."""
import math
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

if __package__.startswith("exp."):
    from ..grasp.x1_real_kinematics import head_optical_tfs
    from ..safety.official_enclosures import enclosures, frames
    from ..safety.wrist_geometry import fixed_parts, mask_wrist_self
else:
    from grasp.x1_real_kinematics import head_optical_tfs
    from safety.official_enclosures import enclosures, frames
    from safety.wrist_geometry import fixed_parts, mask_wrist_self
from .plan_exit import angle, swept
from .station_motion import (Blocked, ObservationMissing, Scene, SPARSE_MAX_POINTS,
                             SPARSE_RADIUS_M, upright)


def odom(c):
    return odom_pose(c.robot.chassis.get_odometry(timeout=1))


def odom_pose(message):
    o = message.pose.pose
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


@dataclass
class DepthView:
    points: np.ndarray
    depth: np.ndarray
    camera: np.ndarray   # depth optical frame in world coordinates

    def sees_background(self, points, mapper, margin):
        local = (points-self.camera[:3, 3]) @ self.camera[:3, :3]
        valid = np.flatnonzero((local[:, 2] > .15) & (local[:, 2] < 2.5))
        clear = np.zeros(len(points), bool)
        if not len(valid):
            return clear
        uv, _ = cv2.projectPoints(local[valid], np.zeros(3), np.zeros(3),
                                  mapper.K_depth, mapper.D_depth)
        u, v = np.rint(uv.reshape(-1, 2)).T
        inside = (u >= 1) & (v >= 1) & (u < self.depth.shape[1]-1) & (v < self.depth.shape[0]-1)
        ids = valid[inside]
        # All nine rays must have valid, farther returns. Holes, edges,
        # occlusion and out-of-view points never count as free space.
        patch = np.lib.stride_tricks.sliding_window_view(self.depth, (3, 3))
        z = patch[v[inside].astype(int)-1, u[inside].astype(int)-1]
        clear[ids] = ((z.max((1, 2)) < 2500) &
                      (z.min((1, 2))*.001 > local[ids, 2]+max(.015, margin)))
        return clear


def fuse_views(views, mapper, margin, record):
    """Only retire sparse, uncorroborated points contradicted by two later frames."""
    parts = []
    trees = [cKDTree(view.points) for view in views]
    frames = [view.depth.tobytes() for view in views]
    for i, view in enumerate(views):
        points = view.points
        if i+2 >= len(views):
            parts.append(points)
            continue
        sparse = trees[i].query_ball_point(points, SPARSE_RADIUS_M, return_length=True) <= SPARSE_MAX_POINTS
        ids = np.flatnonzero(sparse)
        votes = np.zeros(len(ids), int)
        repeated = np.zeros(len(ids), bool)
        seen = {frames[i]}
        for j, other in enumerate(views):
            if i == j or not len(ids):
                continue
            repeated |= trees[j].query(points[ids], distance_upper_bound=SPARSE_RADIUS_M)[0] < np.inf
            if j > i and frames[j] not in seen:
                votes += other.sees_background(points[ids], mapper, margin)
                seen.add(frames[j])
        keep = np.ones(len(points), bool)
        keep[ids[(votes >= 2) & ~repeated]] = False
        if not keep.all():
            record("depth_outliers", view=i, removed=int((~keep).sum()))
        parts.append(points[keep])
    return np.concatenate(parts)


def surface(c, obs, pose, payload, self_mask=.008, cables=None, *, views=None):
    depth = cv2.imread(str(Path(obs["step_dir"])/"head_depth.png"), -1)
    return depth_surface(c.mapper, obs["body"], depth, pose, payload, self_mask, cables, views=views)


def depth_surface(mapper, b, depth, pose, payload, self_mask=.008, cables=None, *, views=None):
    """Same self-filter for file captures and in-memory device observations."""
    if depth is None or depth.dtype != np.uint16 or depth.ndim != 2:
        raise ObservationMissing("Missing depth")
    _, points, _ = mapper.depth_cloud_in_base(depth, b["lift_m"], *b["head_pitch_yaw_rad"])
    points = points[(points[:, 2] > .09) & (points[:, 2] < 2) &
                    (np.linalg.norm(points[:, :2], axis=1) < 2.6)]
    if not len(points):
        raise ObservationMissing("No usable depth")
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
        raise ObservationMissing("No external surfaces observed")
    external = world(points[keep], pose)
    if views is not None:
        _, camera, _ = head_optical_tfs(b["lift_m"], *b["head_pitch_yaw_rad"], mapper.calib_dir)
        co, si = math.cos(pose[2]), math.sin(pose[2])
        base = np.array([[co, -si, 0, pose[0]], [si, co, 0, pose[1]],
                         [0, 0, 1, 0], [0, 0, 0, 1]])
        views.append(DepthView(external, depth, base @ camera))
    return external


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


def corridor_deviation(kind, start, now, forward, yaw):
    if kind == "move":
        lateral = (now[:2]-start[:2]) @ [-forward[1], forward[0]]
        if abs(lateral) > .025 or abs(yaw) > .07:
            return "Departure from checked corridor"
    elif np.linalg.norm(now[:2]-start[:2]) > .025:
        return "Turn centre shifted"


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
    forward = np.array([math.cos(start[2]), math.sin(start[2])])
    tolerance = .007 if kind == "move" else .012
    crossed = False
    try:
        while True:
            state = guard.read(moving=True)
            guard.require_map_age()
            guard.transport_check(state)
            upright(state, guard.payload)
            now = odom(c)
            travel += float((now[:2]-prev[:2]) @ forward)
            yaw += angle(now[2]-prev[2])
            prev = now
            error = amount-(travel if kind == "move" else yaw)
            deviation = corridor_deviation(kind, start, now, forward, yaw)
            if deviation:
                raise RuntimeError(deviation)
            if any(np.max(np.abs(np.subtract(state["q_"+s], initial["q_"+s]))) > .045
                   for s in ("left", "right")):
                raise RuntimeError("Transport posture changed")
            if abs(error) < tolerance:
                break
            if time.monotonic()-t0 > abs(amount)/(.018 if kind == "move" else .04)+5:
                raise RuntimeError("Drive timeout")
            if error*amount < 0:
                # Stop immediately. Never reverse to chase an overshoot reading.
                crossed = True
                break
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
                v, w = np.clip(error*.45, -.035, .035), np.clip(-yaw*.8, -.055, .055)
            else:
                v, w = 0., np.clip(error*.45, -.085, .085)
            guard.lease.check()
            guard.check_cancelled()
            guard.stopped = False
            velocity(c, v, w)
            guard.reference.reset_after_drive()
            guard.record("drive_feedback", pose=now.tolist(), v=float(v), w=float(w), error=error)
            time.sleep(.08)
    except Blocked as exc:
        raise RuntimeError(f"Interlock triggered during drive: {exc}") from exc
    finally:
        try:
            guard.stop()
        finally:
            guard.invalidate_survey()
    # Include the stopping interval in the result. read() requires fresh
    # stationary feedback against the post-drive baseline established by stop().
    final = guard.read()
    end = guard.reference.last.copy()
    travel = float((end[:2]-start[:2]) @ forward)
    yaw += angle(end[2]-prev[2])
    # Once stopped, discrepancies with the previous segment only flag a
    # missed target. Verify the measured footprint before handing off.
    deviation = corridor_deviation(kind, start, end, forward, yaw)
    progress = travel if kind == "move" else yaw
    residual = float(amount-progress)
    result = dict(start=start.tolist(), end=end.tolist(), travel=travel, yaw=yaw, residual=residual)
    if crossed or deviation or abs(residual) >= tolerance or progress*amount < 0:
        guard.record("drive_endpoint_warning", level="warning", last_moving_pose=prev.tolist(),
                     deviation=deviation, **result)
        try:
            guard.transport_check(final)
            stopped = enclosures(final, guard.payload, scene.cables)
            swept(scene, stopped, end, kind, 0., margin)
            swept(Scene(world(lidar(c), end), scene.bounds), stopped, end, kind, 0., margin)
        except Blocked as exc:
            raise RuntimeError(f"Unverified stopped posture: {exc}") from exc
        result["replan_reason"] = "Drive stopped. Recheck measured travel and yaw before a new survey."
    return result
