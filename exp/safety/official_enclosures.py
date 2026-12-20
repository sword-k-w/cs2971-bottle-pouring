"""X1 link-local bounds exported from the robot colliders, without world geometry."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .wrist_geometry import cable_balls, fixed_parts
if __package__.startswith("exp."):
    from ..grasp.x1_real_kinematics import jaw_angle_from_motor, pinch_pose
else:
    from grasp.x1_real_kinematics import jaw_angle_from_motor, pinch_pose

MODEL = json.loads(Path(__file__).with_name("x1-bounds.json").read_text())
LIMITS = {j["name"]: np.deg2rad([j["low"], j["high"]])
          for j in MODEL["joints"] if j["name"] in ("head_pitch_joint", "head_yaw_joint")}


def tf(p, q):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(np.roll(q, -1)).as_matrix()
    t[:3, 3] = p
    return t


JOINTS = [(j, tf(j["p0"], j["r0"]), np.linalg.inv(tf(j["p1"], j["r1"])))
          for j in MODEL["joints"]]
COLLIDERS = [(o["link"], tf(o["center"], o["rotation"]), np.asarray(o["half"]))
             for o in MODEL["colliders"]]


def _lift_boxes():
    """EX001 lift in link coordinates. Keep the original collider indices intact."""
    (link, offset, half), = [c for c in COLLIDERS if c[0] == "lift_link"]
    if not np.allclose(offset[:3, :3], np.eye(3)):
        raise ValueError("Expected axis-aligned EX001 lift geometry")
    lo, hi = offset[:3, 3] - half, offset[:3, 3] + half
    # Beyond |y| = 160 mm the export has x >= 128 mm and z <= 75 mm.
    # The beam overlaps the column. Keep the two boxes separate throughout.
    for part, lower, upper in (
        ("column", [lo[0], -.160, lo[2]], [hi[0], .160, hi[2]]),
        ("beam", [.080, lo[1], lo[2]], [hi[0], hi[1], .080]),
    ):
        lower, upper = np.array(lower), np.array(upper)
        if np.any(lower < lo) or np.any(upper > hi) or np.any(lower >= upper):
            raise ValueError("Incompatible EX001 lift dimensions")
        yield f"{link}_{part}", (lower + upper) / 2, (upper - lower) / 2


LIFT_BOXES = tuple(_lift_boxes())


def finger_gap(local, name, box_gap):
    """Lower bound from additional EX001 supporting planes, in box coordinates.

    Both fingers taper in Z and on the outer jaw edge. Each plane contains
    every mesh vertex (and hence every triangle) on its inner side. Keep
    the original box for point masking and workspace bounds.
    """
    if name in ("left_arm_gripper_left_link_35", "right_arm_gripper_left_link_44"):
        sign = 1
    elif name in ("left_arm_gripper_right_link_36", "right_arm_gripper_right_link_45"):
        sign = -1
    else:
        return box_gap
    x, y, z = local.T
    taper = (.158*x + abs(z) - .01904) / np.hypot(1., .158)
    edge = (.16*x + sign*.45*y + abs(z) - .02370) / np.sqrt(1 + .16**2 + .45**2)
    return np.maximum(box_gap, np.maximum(taper, edge))


def frames(body):
    pitch, yaw = body["head_pitch_yaw_rad"]
    values = dict(lift_joint=body["lift_m"], head_pitch_joint=pitch, head_yaw_joint=yaw)
    for side in ("left", "right"):
        for i, v in enumerate(body["q_"+side], 1):
            values[f"{side}_arm_joint{i}"] = v
        jaw = jaw_angle_from_motor(body[f"grip_{side}_rad"])
        values[f"{side}_arm_gripper_left_joint"] = jaw
        values[f"{side}_arm_gripper_right_joint"] = -jaw
    result = {"base_link": np.eye(4)}
    for j, before, after in JOINTS:
        motion = np.eye(4)
        angle = values.get(j["name"], 0.)
        if "Revolute" in j["type"]:
            motion[:3, :3] = Rotation.from_euler(j["axis"].lower(), angle).as_matrix()
        elif "Prismatic" in j["type"]:
            motion["XYZ".index(j["axis"]), 3] = angle
        result[j["child"]] = result[j["parent"]] @ before @ motion @ after
    return result


def enclosures(body, payload=None, cables=None):
    """Oriented boxes for rigid links, wrist cable envelopes and current bottle."""
    fs = frames(body)
    boxes = []
    for i, (link, offset, half) in enumerate(COLLIDERS):
        if link == "lift_link":
            rot, pos = fs[link][:3, :3], fs[link][:3, 3]
            boxes.extend((rot @ center + pos, size, name, rot)
                         for name, center, size in LIFT_BOXES)
            continue
        t = fs[link] @ offset
        boxes.append((t[:3, 3], half, f"{link}_{i}", t[:3, :3]))
    balls = [(p, outer, name) for p, _, outer, name in fixed_parts(fs, cables)]
    for side in ("left", "right"):
        balls.extend(cable_balls(fs, side, cables))
    if payload:
        arm = payload["arm"]
        pos, rotation = pinch_pose(arm, body["q_"+arm], body["lift_m"])
        axis = rotation.apply(payload["axis_local"])
        h, r = payload["height"], payload["radius"]
        count = max(2, int(np.ceil(h/.02)))
        for z in (np.arange(count)+.5)*h/count:
            balls.append((pos+axis*(z-payload["offset"]), np.hypot(r, h/(2*count)), "bottle"))
    return balls, boxes
