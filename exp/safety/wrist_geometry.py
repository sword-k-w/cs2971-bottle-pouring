"""Compile measured wrist geometry once per session. All dimensions in metres."""
import numpy as np

SIDES = ("left", "right")
PINCH_LOCAL = np.array([0.150, 0.0, -0.010])

# Articulated link-local wrist cable & camera-arch collision spheres (metres),
# calibrated across multi-pose X1 RGB-D observations (link4 -> link5 -> gripper_base).
DEFAULT_WRIST_CABLES = (
    ("arm_gripper_base_link", (0.026, -0.030, 0.076), 0.056),
    ("arm_gripper_base_link", (0.026, 0.030, 0.076), 0.056),
    ("arm_link5", (0.046, 0.0, 0.005), 0.066),
    ("arm_link4", (0.096, 0.0, 0.086), 0.056),
)

# Observation-pose dorsal wrist cable & connector boxes in link-local coordinates.
DORSAL_WRIST_MASKS = (
    ("arm_link4", (0.097, 0.0, 0.090), (0.056, 0.070, 0.032)),
    ("arm_link5", (0.056, 0.0, 0.005), (0.032, 0.072, 0.026)),
    ("arm_gripper_base_link", (0.030, 0.0, 0.080), (0.038, 0.086, 0.040)),
)


def _positive(value):
    v = float(value)
    if not np.isfinite(v) or v <= 0:
        raise ValueError("Invalid wrist radius")
    return v


def _tube(spec):
    # The measured excursion includes sag at every pose and fitting uncertainty.
    points = np.asarray(spec["points"], float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
            or not np.isfinite(points).all()):
        raise ValueError("Expected a measured cable polyline")
    radius = _positive(spec["radius_m"]) + _positive(spec["excursion_m"])
    for a, b in zip(points, points[1:]):
        length = np.linalg.norm(b-a)
        if not 0 < length <= 2:
            raise ValueError("Check cable segment length and units")
        count = int(np.ceil(length/.01))
        # Include both endpoints. The nearest sampled centre is at most
        # half a step away along the segment, even at a bend.
        cover = np.hypot(radius, length/(2*count)) + 1e-9  # outward rounding
        for p in np.linspace(a, b, count+1):
            yield [*p, cover]


def wrist_model(site):
    """Preserve legacy measured spheres, or use measured swept tubes."""
    if "cables" in site and "cable_routes" in site:
        raise ValueError("Choose one cable representation")
    model = {}
    if "cables" in site or "cable_routes" in site:
        if not str(site.get("cable_measurement") or "").strip():
            raise ValueError("Document measured cable envelopes")
        for side in SIDES:
            if "cable_routes" in site:
                balls = [ball for route in site["cable_routes"][side] for ball in _tube(route)]
            else:
                balls = site["cables"][side]
            values = np.asarray(balls, float)
            if (values.ndim != 2 or values.shape[1] != 4 or not len(values)
                    or not np.isfinite(values).all() or np.any(values[:, 3] <= 0)):
                raise ValueError("Invalid cable geometry")
            model[side] = values.tolist()
    if "fixed_wrist_parts" in site:
        if not str(site.get("fixed_part_measurement") or "").strip():
            raise ValueError("Document measured rigid wrist parts")
        fixed = {}
        allowed = {s+"_arm_"+n for s in SIDES for n in
                   ("link5", "gripper_base_link", "gripper_left_link", "gripper_right_link")}
        for link, rows in site["fixed_wrist_parts"].items():
            a = np.asarray(rows, float)
            if (link not in allowed or a.ndim != 2 or a.shape[1] != 5 or not len(a)
                    or not np.isfinite(a).all() or np.any(a[:, 3] <= 0)
                    or np.any(a[:, 4] < a[:, 3])):
                raise ValueError("Expected measured link-local solid core and outer radius")
            fixed[link] = a.tolist()
        model["fixed"] = fixed
    return model or None


def fixed_parts(transforms, model):
    for link, rows in (model or {}).get("fixed", {}).items():
        t = transforms[link]
        for x, y, z, inner, outer in rows:
            yield t[:3, :3] @ [x, y, z] + t[:3, 3], inner, outer, link+"_fixed"


def cable_balls(transforms, side, model=None):
    flange = transforms[side+"_arm_gripper_base_link"]
    if model and side in model:
        for x, y, z, radius in model[side]:
            yield flange[:3, :3] @ [x, y, z] + flange[:3, 3], radius, side+"_wrist_cable"
        return
    for suffix, offset, radius in DEFAULT_WRIST_CABLES:
        t = transforms[f"{side}_{suffix}"]
        yield t[:3, :3] @ offset + t[:3, 3], radius, side+"_wrist_cable"


def mask_wrist_self(points, keep, tree, transforms, boxes, self_mask=0.008, support_floor_z=0.82):
    """Remove peripheral wrist-housing registration skin and elevated dorsal cable returns."""
    if self_mask > 0:
        finger_tol = min(0.035, max(self_mask, 0.014))
        housing_tol = min(0.035, max(self_mask, 0.0165))
        for center, half, name, rotation in boxes:
            if "_arm_gripper_" in name and "_base_" not in name:
                ids = tree.query_ball_point(center, float(np.linalg.norm(half + finger_tol)))
                if ids:
                    pts = points[ids]
                    local = (pts - center) @ rotation
                    elevated_skin = (pts[:, 2] > support_floor_z) & np.all(np.abs(local) <= half + finger_tol, axis=1)
                    keep[np.asarray(ids)[elevated_skin]] = False
            elif any(k in name for k in ("_arm_link4_", "_arm_link5_", "_arm_gripper_base_")):
                extra = 0.065 if "_arm_gripper_base_" in name else housing_tol
                ids = tree.query_ball_point(center, float(np.linalg.norm(half + extra)))
                if ids:
                    pts = points[ids]
                    inside = np.all(np.abs((pts - center) @ rotation) <= half + housing_tol, axis=1)
                    if "_arm_gripper_base_" in name:
                        side = name.split("_")[0]
                        t_gb = transforms[side + "_arm_gripper_base_link"]
                        loc_gb = (pts - t_gb[:3, 3]) @ t_gb[:3, :3]
                        # Include elevated parallel-jaw 4-bar outer linkage bars when closed,
                        # while never masking inside the central finger pinch corridor (|y| < 30mm).
                        inside = (loc_gb[:, 0] >= -0.014) & (loc_gb[:, 0] <= 0.105)
                        inside &= (np.abs(loc_gb[:, 1]) <= 0.064) & (loc_gb[:, 2] >= -0.046) & (loc_gb[:, 2] <= 0.072)
                        knuckle = (pts[:, 2] > support_floor_z) & (loc_gb[:, 0] > 0.075) & (loc_gb[:, 0] <= 0.165)
                        knuckle &= (np.abs(loc_gb[:, 1]) >= 0.024) & (np.abs(loc_gb[:, 1]) <= 0.062)
                        knuckle &= (loc_gb[:, 2] >= -0.046) & (loc_gb[:, 2] <= 0.028)
                        inside |= knuckle
                    keep[np.asarray(ids)[inside]] = False
    for side in SIDES:
        t_gb = transforms[side + "_arm_gripper_base_link"]
        pinch = t_gb[:3, 3] + t_gb[:3, :3] @ PINCH_LOCAL
        for suffix, offset, half in DORSAL_WRIST_MASKS:
            t = transforms[f"{side}_{suffix}"]
            half_arr = np.asarray(half, float)
            world_c = t[:3, :3] @ offset + t[:3, 3]
            ids = tree.query_ball_point(world_c, float(np.linalg.norm(half_arr)))
            if not ids:
                continue
            pts = points[ids]
            local = (pts - world_c) @ t[:3, :3]
            safe = (pts[:, 2] > support_floor_z) & (np.linalg.norm(pts - pinch, axis=1) > 0.095)
            hit = safe & np.all(np.abs(local) <= half_arr, axis=1)
            if hit.any():
                keep[np.asarray(ids)[hit]] = False
