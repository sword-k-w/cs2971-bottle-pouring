"""Stationary arm and lift path checks against this session's geometry."""
import numpy as np
from scipy.spatial import cKDTree

if __package__.startswith("exp."):
    from ..grasp.x1_real_kinematics import pinch_pose, solve_arm_ik, validate_joint_path
    from ..safety.official_enclosures import enclosures, finger_gap
else:
    from grasp.x1_real_kinematics import pinch_pose, solve_arm_ik, validate_joint_path
    from safety.official_enclosures import enclosures, finger_gap

SPARSE_RADIUS_M = .012
SPARSE_MAX_POINTS = 4


class Blocked(RuntimeError):
    """A rejected candidate before motion, suitable for replanning."""


class ObservationMissing(Blocked):
    """A fresh read, without issuing a command, may resolve this condition."""


class SparseConflict(Blocked):
    """A sparse depth return needs review before a stationary action."""


def support_patch(points, center, radius, tolerance):
    """Require distributed evidence at the surveyed height, in world coordinates."""
    offset = points-center
    patch = ((np.linalg.norm(offset[:, :2], axis=1) < 1.6*radius)
             & (abs(offset[:, 2]) <= min(tolerance, .005)))
    if patch.sum() < 3 or np.linalg.norm(np.ptp(offset[patch, :2], axis=0)) < radius:
        return np.zeros(len(points), bool)
    return patch


def upright(body, payload, *, release_goal=None):
    if not payload:
        return
    arm = payload["arm"]
    _, rot = pinch_pose(arm, body["q_"+arm], body["lift_m"])
    if rot.apply(payload["axis_local"])[2] < np.cos(np.deg2rad(3)):
        raise Blocked("Bottle tilt exceeds 3 degrees")
    opening = body[f"grip_{arm}_rad"]
    if release_goal is not None:
        if not payload["grip"] - .04 <= opening <= release_goal + .045:
            raise RuntimeError("Grip outside commanded release range")
    elif abs(opening-payload["grip"]) > .04:
        raise RuntimeError("Grip changed, check for slip")


class Scene:
    """World-space observed surfaces and the inspected limits of the workspace."""
    def __init__(self, points, bounds, cables=None, *, contact=None, fixtures=()):
        self.cables = cables
        self.fixtures = fixtures
        self.points = np.asarray(points, float)
        self.bounds = np.asarray(bounds, float).reshape(2, 3)
        if (self.points.ndim != 2 or self.points.shape[1] != 3 or not len(self.points)
                or not np.isfinite(self.points).all() or not np.isfinite(self.bounds).all()
                or np.any(self.bounds[0] >= self.bounds[1])):
            raise Blocked("Insufficient scene observations")
        # An observed scene can consist entirely of intentional support contact.
        # Still check workspace bounds and any explicit cylinders in this case.
        if contact is not None:
            self.points = self.points[~contact]
        self.tree = cKDTree(self.points)

    def clearance(self, shapes, pose, margin, *, moving=None, report_conflict=None):
        # Broad phase queries only nearby points, then transform them into each link frame.
        x, y, yaw = pose
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        balls, boxes = shapes
        best = (float("inf"), "", [])
        for center, half, name, orientation in [*boxes, *((p, r, n, None) for p, r, n in balls)]:
            if moving and not moving(name):
                continue
            world = R @ center + [x, y, 0.]
            if orientation is None:
                extent = half
            else:
                extent = np.abs(R @ orientation) @ half
            if np.any(world-extent < self.bounds[0]) or np.any(world+extent > self.bounds[1]):
                raise Blocked(f"Outside verified volume: {name} at {world.tolist()}")
            # Fixed station fixtures remain present even if transparent, occluded
            # or absent in a new depth view. Conservative link AABB vs vertical cylinder.
            for ox, oy, radius, top in self.fixtures:
                delta = np.maximum(np.abs(world[:2]-[ox, oy])-np.broadcast_to(extent, (3,))[:2], 0)
                radial = max(0., np.linalg.norm(delta)-radius)
                vertical = max(0., (world-extent)[2]-top)
                gap = float(np.hypot(radial, vertical))
                if gap < margin:
                    raise Blocked(f"Station fixture at {[ox, oy, top]} near {name}: gap {gap:.4f} < {margin:.4f} m")
                if gap < best[0]:
                    best = gap, name, [ox, oy, top]
            ix = self.tree.query_ball_point(world, float(np.linalg.norm(half))+margin+.05)
            if not ix:
                continue
            local = self.points[ix]-world
            if orientation is None:
                gaps = np.linalg.norm(local, axis=1)-half
            else:
                local = local @ R @ orientation
                d = abs(local)-half
                gaps = np.linalg.norm(np.maximum(d, 0), axis=1)+np.minimum(d.max(axis=1), 0)
                gaps = finger_gap(local, name, gaps)
            if report_conflict is not None:
                for j in np.flatnonzero(gaps < margin):
                    report_conflict(name, self.points[ix[j]].tolist(), float(gaps[j]))
            k = int(gaps.argmin())
            if gaps[k] < best[0]:
                best = float(gaps[k]), name, self.points[ix[k]].tolist()
        return best


def check_path(scene, pose, states, payload, margin, record, moving=None, cylinders=()):
    minimum = float("inf")
    for i, body in enumerate(states):
        upright(body, payload)
        shapes = enclosures(body, payload, scene.cables)
        gap, link, point = scene.clearance(shapes, pose, margin, moving=moving)
        measured = True
        # Supplement depth for transparent objects. These cylinders are expressed
        # in chassis_base_link, as are the sampled bottle spheres.
        for x, y, radius, top in cylinders:
            for center, r, name in shapes[0]:
                if name != "bottle":
                    continue
                radial = max(0., np.linalg.norm(center[:2]-[x, y])-radius)
                distance = float(np.hypot(radial, max(0., center[2]-top))-r)
                if distance < gap:
                    gap, link, point = distance, name, [x, y, top]
                    measured = False
        if gap < minimum:
            minimum = gap
        if gap < margin:
            record("candidate_conflict", link=link, point=point, step=i, gap=gap, margin=margin)
            sparse = measured and scene.tree.query_ball_point(
                point, SPARSE_RADIUS_M, return_length=True) <= SPARSE_MAX_POINTS
            error = SparseConflict if sparse else Blocked
            raise error(f"Candidate conflict: {link} near {point}, gap {gap:.4f} m < {margin:.4f} m")
    record("stationary_path_check", margin=margin, minimum=minimum if np.isfinite(minimum) else None)


def cartesian_path(body, plan, scene, payload):
    """Interpolate from the current grasp, not a saved joint vector."""
    from scipy.spatial.transform import Rotation
    side = plan["arm"]
    seed = np.array(body["q_"+side])
    start, r0 = pinch_pose(side, seed, body["lift_m"])
    delta = np.array(plan["xyz_m"])-start
    rot = (Rotation.from_euler("ZYX", plan["zyx_deg"], degrees=True)*r0.inv()).as_rotvec()
    count = max(1, int(np.ceil(max(np.linalg.norm(delta)/.012, np.linalg.norm(rot)/.035))))
    result = []
    for u in np.linspace(0, 1, count+1)[1:]:
        yaw, pitch, roll = (Rotation.from_rotvec(u*rot)*r0).as_euler("ZYX", degrees=True)
        goal, _ = solve_arm_ik(side, start+u*delta, pitch, yaw, body["lift_m"], seed, roll)
        if goal is None:
            raise Blocked("Cartesian segment IK failed")
        ok, reason, path = validate_joint_path(side, seed, goal, body["lift_m"],
            body[f"grip_{side}_rad"], scene["table_z_m"], step_rad=.004,
            obstacles_xyr=scene["obstacles_xyr_top_m"], head_pitch_yaw_rad=body.get("head_pitch_yaw_rad"))
        if not ok:
            raise Blocked(reason)
        for wp in path:
            upright(dict(body, **{"q_"+side: wp.tolist()}), payload)
        result.extend(path)
        seed = goal
    return result
