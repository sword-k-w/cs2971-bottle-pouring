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


def validate_transfer(site, *, empty_tray=False, source_only=False):
    cfg = site.get("transfer")
    if not isinstance(cfg, dict):
        raise ValueError("GPT execution requires this session's measured transfer geometry")
    if source_only and (empty_tray or site.get("stationary_front_limit_m") is None):
        raise ValueError("Source-only survey requires a stationary workspace limit")
    if empty_tray:
        rim, distance = vector([cfg.get("destination_rim_z_m"), cfg.get("dock_distance_m")], 2)
        if rim <= site["table_z_m"] or distance <= 0:
            raise ValueError("Missing measured tray rim or docking distance")
        if vector([cfg.get("dock_position_tol_m", cfg["position_tol_m"])], 1)[0] <= 0:
            raise ValueError("Invalid dock_position_tol_m")
    if (not (empty_tray or source_only) or cfg.get("cylinder_odom_m") is not None) and min(vector(cfg.get("cylinder_odom_m"), 4)[2:]) <= 0:
        raise ValueError("Invalid cylinder rim or radius")
    for key in (("source_edge_m",) if source_only else ("source_edge_m", "destination_edge_m")):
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


def aligned(cfg, pose, station, *, position_tol=None):
    a, b = local(np.array(cfg[station+"_edge_m"]).reshape(2, 2), pose)
    mid = (a+b)/2
    tangent = b-a
    angle = math.degrees(math.atan2(abs(tangent[0]), abs(tangent[1])))
    tol = cfg["position_tol_m"] if position_tol is None else position_tol
    if mid[0] <= 0 or abs(mid[1]) > tol or angle > cfg["heading_tol_deg"]:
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
    verify_regrasp(payload, context, tol)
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


def verify_regrasp(payload, context, tol):
    if (abs(payload["offset"]-payload["height"]*context["regrasp_ratio"]) > tol
            or abs(payload["axis_local"][2]) < math.cos(math.radians(3))):
        raise Blocked("Horizontal regrasp not verified")


def verify_regrasp_hold(guard, context):
    """Verify the second trial at the source without requiring transport posture."""
    cfg = guard.site["transfer"]
    body, p = guard.current(), guard.payload
    bottom, mouth = held(body, p)
    aligned(cfg, context["scene"]["odom"], "source")
    verify_regrasp(p, context, cfg["position_tol_m"])
    if not guard.stopped or abs(body["lift_m"]-.40) > .005:
        raise Blocked("Stationary source height required")
    pinch, _ = pinch_pose(p["arm"], body["q_"+p["arm"]], body["lift_m"])
    rise = float(pinch[2]-p["start_z"])
    if not .01 <= rise <= .06 or bottom[2] <= guard.site["table_z_m"]:
        raise Blocked("Second trial lift above tabletop not confirmed")
    return dict(arm=p["arm"], trial_lift_m=rise, lift_m=body["lift_m"], stopped=True,
                bottom_m=bottom.tolist(), mouth_m=mouth.tolist(), grasp_ratio=p["offset"]/p["height"],
                observation_id=context["observation_id"])


def verify_tray_hold(guard, context):
    """Check odometry and independent current depth at both ends of the near rim."""
    cfg = guard.site["transfer"]
    pose = context["scene"]["odom"]
    body, p = guard.current(), guard.payload
    bottom, mouth = held(body, p)
    tol = cfg["position_tol_m"]
    verify_regrasp(p, context, tol)
    if not guard.stopped or abs(body["lift_m"]-.50) > .005:
        raise Blocked("Stationary transport height required")
    if "auto_site_run" in guard.site:
        guard.check_docked_base()
    dock_tol = cfg.get("dock_position_tol_m", tol)
    aligned(cfg, pose, "destination", position_tol=dock_tol)
    a, b = local(np.array(cfg["destination_edge_m"]).reshape(2, 2), pose)
    mid = (a+b)/2
    if a[1] <= b[1] or math.hypot(mid[0]-cfg["dock_distance_m"], mid[1]) > dock_tol:
        raise Blocked("Wrong side or distance to tray")
    points = guard.points
    xy = local(points[:, :2], pose)
    # Exclude the tabletop, including when the position budget exceeds the rim height.
    rim = cfg["destination_rim_z_m"]
    near = xy[abs(points[:, 2]-rim) <= min(tol, (rim-guard.site["table_z_m"])/2)]
    ends = []
    for end in (a, b):
        patch = near[np.linalg.norm(near-end, axis=1) <= tol]
        if len(patch) < 3:
            raise ObservationMissing("Tray rim endpoints not confirmed by depth")
        ends.append(np.median(patch, axis=0))
    left, right = ends
    center = (left+right)/2
    heading = math.degrees(math.atan2(right[0]-left[0], left[1]-right[1]))
    if (math.hypot(center[0]-cfg["dock_distance_m"], center[1]) > dock_tol
            or abs(heading) > cfg["heading_tol_deg"]):
        raise Blocked("Observed tray outside docking tolerance")
    return dict(arm=p["arm"], lift_m=body["lift_m"], mouth_m=mouth.tolist(),
                bottom_m=bottom.tolist(), grasp_ratio=p["offset"]/p["height"],
                grasp_offset_m=p["offset"], distance_m=float(center[0]),
                lateral_m=float(center[1]), heading_deg=heading, stopped=True,
                observation_id=context["observation_id"])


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
