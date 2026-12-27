"""Local verification for the Python-owned transfer cycle. No model or SDK calls."""
import math

import numpy as np

if __package__.startswith("exp."):
    from ..grasp.x1_real_kinematics import pinch_pose
    from ..navigation.navigation import world
    from ..navigation.station_motion import Blocked, ObservationMissing, support_patch, upright
    from ..planners.base import vector
else:
    from grasp.x1_real_kinematics import pinch_pose
    from navigation.navigation import world
    from navigation.station_motion import Blocked, ObservationMissing, support_patch, upright
    from planners.base import vector


def validate_transfer(site):
    cfg = site.get("transfer")
    if not isinstance(cfg, dict):
        raise ValueError("GPT execution requires this session's measured transfer geometry")
    if min(vector(cfg["cylinder_odom_m"], 4)[2:]) <= 0:
        raise ValueError("Invalid cylinder rim or radius")
    for key in ("source_edge_m", "destination_edge_m"):
        edge = np.array(vector(cfg[key], 4)).reshape(2, 2)
        if np.linalg.norm(edge[1]-edge[0]) <= 0:
            raise ValueError("Missing measured tray edge")
    if min(vector(cfg["source_size_m"], 2)) <= 0:
        raise ValueError("Invalid source tray dimensions")
    if min(vector([cfg["position_tol_m"], cfg["heading_tol_deg"]], 2)) <= 0:
        raise ValueError("Missing verified transfer tolerances")
    if not str(cfg.get("measurement_basis") or "").strip():
        raise ValueError("Document current survey and tolerance basis")
    return cfg


def local(xy, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return (np.asarray(xy)-[x, y]) @ np.array([[c, -s], [s, c]])


def xyz_world(xyz, pose):
    return world(np.array([xyz], float), pose)[0]


def aligned(cfg, pose, station):
    a, b = local(np.array(cfg[station+"_edge_m"]).reshape(2, 2), pose)
    mid = (a+b)/2
    tangent = b-a
    angle = math.degrees(math.atan2(abs(tangent[0]), abs(tangent[1])))
    if mid[0] <= 0 or abs(mid[1]) > cfg["position_tol_m"] or angle > cfg["heading_tol_deg"]:
        raise Blocked(f"Not aligned to {station} tray")


def tray_coordinates(cfg, xy):
    # Operator records endpoints from left to right as seen from the docking side.
    a, b = np.array(cfg["source_edge_m"]).reshape(2, 2)
    along = (b-a)/np.linalg.norm(b-a)
    inward = np.array([-along[1], along[0]])
    return np.array([along, inward]) @ (xy-(a+b)/2)


def held(body, payload):
    if not payload or not payload["trial_verified"]:
        raise Blocked("Unverified grasp")
    upright(body, payload)
    pos, rot = pinch_pose(payload["arm"], body["q_"+payload["arm"]], body["lift_m"])
    axis = rot.apply(payload["axis_local"])
    bottom = pos-payload["offset"]*axis
    return bottom, bottom+payload["height"]*axis


def cylinder(cfg, pose):
    x, y, z, r = cfg["cylinder_odom_m"]
    return [*local([x, y], pose).tolist(), z, r]


def verify_handoff(guard, context):
    cfg = guard.site["transfer"]
    payload = guard.payload
    body = guard.current()
    bottom, mouth = held(body, payload)
    return handoff_geometry(cfg, context, payload, bottom, mouth, guard.points)


def handoff_geometry(cfg, context, payload, bottom, mouth, points):
    pose = context["scene"]["odom"]
    aligned(cfg, pose, "destination")
    tol = cfg["position_tol_m"]
    task = context["task"]
    axis = np.asarray(payload["axis_local"])
    if (abs(payload["offset"]-payload["height"]*context["regrasp_ratio"]) > tol
            or abs(axis[2]) < math.cos(math.radians(3))):
        raise Blocked("Horizontal regrasp not verified")
    x, y, rim, radius = cylinder(cfg, pose)
    gap = min(np.linalg.norm(p[:2]-[x, y]) for p in (bottom, mouth))-radius-payload["radius"]
    if (gap <= 0 or abs(gap-task["cylinder_gap_m"]) > tol or
            abs(mouth[2]-rim-task["mouth_height_diff_m"]) > tol):
        raise Blocked("Measured handoff geometry outside task tolerance")
    # Only a lack of depth evidence is eligible for a read-only retry.
    delta = points[:, :2]-cfg["cylinder_odom_m"][:2]
    mask = (abs(np.linalg.norm(delta, axis=1)-radius) <= tol) & (abs(points[:, 2]-rim) <= tol)
    if mask.sum() < 3 or np.linalg.norm(np.ptp(delta[mask], axis=0)) < radius:
        raise ObservationMissing("Cylinder rim not confirmed by current depth")
    return tuple(mouth.tolist()), (x, y, rim), radius


def verify_placement(guard, context, xy, returning, slot):
    return placement_geometry(guard.site, context, xy, returning, slot, guard.placement_z,
                              guard.payload["radius"], guard.points)


def placement_geometry(site, context, xy, returning, slot, z, radius, points):
    cfg = site["transfer"]
    pose = context["scene"]["odom"]
    p = xyz_world([*xy, z], pose)
    tol = cfg["position_tol_m"]
    along, depth = tray_coordinates(cfg, p[:2])
    width, length = cfg["source_size_m"]
    if returning:
        aligned(cfg, pose, "source")
        if (slot is None or np.linalg.norm(p[:2]-slot[:2]) > tol or
                min(width/2-abs(along), depth, length-depth) < radius+site["margin_m"]):
            raise Blocked("Return requires the original slot inside the source tray")
    else:
        gap = math.hypot(max(abs(along)-width/2, 0), max(-depth, depth-length, 0))-radius
        if gap < context["task"]["placement_clearance_m"]:
            raise Blocked("Staging location too close to tray")
    # Sample the visible support around the footprint, including after descent.
    if not support_patch(points, p, radius, tol).any():
        raise ObservationMissing("Insufficient current support evidence")
    return p.tolist()
