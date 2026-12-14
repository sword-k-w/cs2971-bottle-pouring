"""Check a parked EX001 grasp with official collision geometry and CPU kinematics.

Run with a geometry JSON from export_ex001_grasp_geometry.py, MuJoCo and SciPy.
"""
import argparse
import json
import sys
from xml.etree import ElementTree as Xml

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


MIN_LIFT_M = .33
# EX001 flange-local target for the inner middle of the jaws (meters).
GRASP_CENTER_M = np.array([.150, 0., -.010])


class InnerPadContacts:
    """Approximate the rubber zone by the middle third of each jaw's inward face."""

    def __init__(self, model, arm, bottle_name):
        self.model = model
        self.bottle = model.geom(bottle_name).id
        self.mount = model.body(f"{arm}_arm_gripper_base_link").id
        self.jaw_geoms = {}
        for side in ("left", "right"):
            link = model.body(f"{arm}_arm_gripper_{side}_link").id
            for geom in np.flatnonzero(model.geom_bodyid == link):
                if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                    raise ValueError("Expected an EX001 finger collision mesh")
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                self.jaw_geoms[int(geom)] = (side, model.mesh_vert[start:start+model.mesh_vertnum[mesh]])

    def measure(self, data):
        # Positions run root-to-tip along the flange's forward axis. A positive
        # side-facing normal points from the bottle out toward that jaw.
        axes = data.xmat[self.mount].reshape(3, 3)
        values = {"left": [], "right": []}
        for c in data.contact:
            if c.dist >= -1e-6 or self.bottle not in (c.geom1, c.geom2):
                continue
            geom = c.geom2 if c.geom1 == self.bottle else c.geom1
            if geom not in self.jaw_geoms:
                continue
            side, vertices = self.jaw_geoms[geom]
            forward = data.geom_xmat[geom].reshape(3,3).T @ axes[:,0]
            ends = vertices @ forward
            x = (c.pos - data.geom_xpos[geom]) @ axes[:,0]
            fraction = (x - ends.min()) / np.ptp(ends)
            normal = c.frame[:3] if c.geom1 == self.bottle else -c.frame[:3]
            inward_face = normal @ axes[:,1] * (1 if side == "left" else -1)
            values[side].append((float(fraction), float(inward_face)))
        return {side: {"range": [min(v[0] for v in rows), max(v[0] for v in rows)],
                       "min_face_cosine": min(v[1] for v in rows)}
                for side, rows in values.items() if rows}

    @staticmethod
    def valid(measured):
        return len(measured) == 2 and all(1/3 <= v["range"][0] <= v["range"][1] <= 2/3
                                         and v["min_face_cosine"] >= .7 for v in measured.values())


def values(numbers):
    return " ".join(map(str, numbers))


def rotation(quaternion):
    return Rotation.from_quat(np.roll(quaternion, -1))


def build_model(description, base_position, target_name, cameras=False, *, xml_only=False):
    xml = Xml.fromstring('<mujoco><compiler angle="radian"/><asset/><worldbody/></mujoco>')
    world, assets = xml.find("worldbody"), xml.find("asset")
    visual = Xml.SubElement(xml, "visual")
    Xml.SubElement(visual, "global", offwidth="1280", offheight="720")
    Xml.SubElement(world, "light", directional="true", pos="-1 2 3", dir=".2 -.4 -1")
    Xml.SubElement(world, "geom", name="ground", type="plane", size="0 0 .1",
                   rgba=".22 .28 .34 1", contype="0", conaffinity="0")
    # The EX001 faces +X, toward the table from its left short end.
    base = Xml.SubElement(world, "body", name="base_link", pos=values(base_position))
    links = {"base_link": base}
    for joint in description["joints"]:
        parent = links[joint["parent"]]
        r0, r1 = rotation(joint["r0"]), rotation(joint["r1"])
        relative = r0 * r1.inv()
        center = joint["p0"] - relative.apply(joint["p1"])
        link = Xml.SubElement(parent, "body", name=joint["child"], pos=values(center),
                              quat=values(np.roll(relative.as_quat(), 1)))
        links[joint["child"]] = link
        if not joint["axis"] or joint["type"] == "PhysicsFixedJoint":
            continue
        if joint["name"].endswith("_wheel_joint"):
            continue  # Wheels parked for this kinematic run.
        prismatic = joint["type"] == "PhysicsPrismaticJoint"
        axis = r1.apply(np.eye(3)["XYZ".index(joint["axis"])])
        low, high = joint["low"], joint["high"]
        if joint["name"] == "lift_joint":
            low = max(low, MIN_LIFT_M)
        if not prismatic:
            low, high = np.deg2rad([low, high])
        Xml.SubElement(link, "joint", name=joint["name"], type="slide" if prismatic else "hinge",
                       axis=values(axis), pos=values(joint["p1"]),
                       limited="true", range=values([low, high]))
        Xml.SubElement(link, "inertial", pos="0 0 0", mass="1", diaginertia=".01 .01 .01")

    if cameras:
        # The three authored USD cameras have the same OpenCV-to-renderer rotation.
        for name, link, fovy in (
            ("camera_front", "camera_head_front_color_optical_frame", "53"),
            ("camera_left", "left_arm_gripper_camera_color_frame", "88"),
            ("camera_right", "right_arm_gripper_camera_color_frame", "88"),
        ):
            Xml.SubElement(links[link], "camera", name=name, xyaxes="1 0 0 0 -1 0", fovy=fovy)

    for index, shape in enumerate(description["colliders"]):
        link = shape["link"]
        name = f"robot_{link}_{index}"
        elbow = link.endswith(("_arm_link3", "_arm_link4"))
        core = link in {"chassis_base_link", "lift_link", "head_yaw_link", "head_pitch_link"}
        # Extra bits enable elbow–chassis/lift/head contacts without reporting
        # overlapping adjacent links. MuJoCo may filter parent/child pairs.
        masks = {"contype": str(1 | (8 if elbow else 0)),
                 "conaffinity": str(2 | (8 if core else 0))}
        if "points" in shape:
            points = np.unique(np.asarray(shape["points"]).round(7), axis=0)
            points = points[ConvexHull(points).vertices]
            Xml.SubElement(assets, "mesh", name=name, vertex=values(points.ravel()))
            Xml.SubElement(links[link], "geom", name=name, type="mesh", mesh=name, **masks)
        else:
            Xml.SubElement(links[link], "geom", name=name, type="cylinder",
                           size=values(shape["size"]), pos=values(shape["position"]),
                           quat=values(shape["rotation"]), **masks)
    objects = description["objects"]
    target_position = next(shape["position"] for shape in objects if shape["name"] == target_name)
    target_body = Xml.SubElement(world, "body", name="target", pos=values(target_position))
    Xml.SubElement(target_body, "freejoint", name="target_free")
    for shape in objects:
        position = shape["position"]
        moving = shape["name"] == target_name or shape.get("bottle") == target_name
        parent = target_body if moving else world
        if moving:
            position = np.asarray(position) - target_position
        half = np.asarray(shape["size"]) / 2
        if shape["cylinder"]:
            half = half[[0, 2]]
        colors = {"BlueBottle": ".08 .29 .91 1", "GreenBottle": ".08 .55 .32 1",
                  "YellowBottle": ".93 .76 .08 1", "RedBottle": ".84 .13 .12 1"}
        rgba = values(shape["rgba"]) if "rgba" in shape else colors.get(shape["name"], ".79 .80 .76 1")
        Xml.SubElement(parent, "geom", name=shape["name"], pos=values(position),
                       type="cylinder" if shape["cylinder"] else "box", size=values(half),
                       quat=values(shape.get("rotation", (1, 0, 0, 0))), rgba=rgba,
                       contype="6" if moving else "2", conaffinity="1" if moving else "5")
    if xml_only:
        return xml
    model = mujoco.MjModel.from_xml_string(Xml.tostring(xml, encoding="unicode"))
    if cameras:
        # The asset specifies a 1 cm near plane, independent of room dimensions.
        model.vis.map.znear = .01 / model.stat.extent
    return model


def check(description, target_name, arm, base_position, opening, pitch, video_path,
          *, target_estimate=None, reset_pose=None, base_start=None, trajectory_path=None,
          overhead_entry=False, pinch_goal=None, yaw_deg=0., roll_deg=0.):
    model = build_model(description, base_position, target_name)
    data = mujoco.MjData(model)
    arm_ids = [model.joint(f"{arm}_arm_joint{i}").id for i in range(1, 7)]
    ids = [model.joint("lift_joint").id, *arm_ids]
    indices = model.jnt_qposadr[ids]
    low, high = model.jnt_range[ids].T
    fingers = [model.joint(f"{arm}_arm_gripper_{side}_joint") for side in ("left", "right")]
    finger_indices = [model.jnt_qposadr[joint.id] for joint in fingers]
    open_position = opening * np.array(
        [model.jnt_range[fingers[0].id, 1], model.jnt_range[fingers[1].id, 0]]
    )
    mount = model.body(f"{arm}_arm_gripper_base_link").id
    bottle = model.geom(target_name).id
    target_index = model.jnt_qposadr[model.joint("target_free").id]
    mujoco.mj_forward(model, data)
    target = data.geom_xpos[bottle].copy()
    aim = target if target_estimate is None else np.asarray(target_estimate, dtype=float)
    # Approach from the left short edge with the gripper pointing along the table.
    desired = Rotation.from_euler("ZYX", [yaw_deg, pitch, roll_deg], degrees=True)
    offset = GRASP_CENTER_M
    pads = InnerPadContacts(model, arm, target_name)
    data.qpos[finger_indices] = open_position
    frames = []
    idle = "right" if arm == "left" else "left"
    idle_ids = [model.joint(f"{idle}_arm_joint{i}").id for i in range(1, 7)]
    idle_indices = model.jnt_qposadr[idle_ids]
    idle_low, idle_high = model.jnt_range[idle_ids].T

    def transform(q):
        data.qpos[indices] = q
        mujoco.mj_forward(model, data)
        orientation = Rotation.from_matrix(data.xmat[mount].reshape(3, 3))
        point = data.xpos[mount] + orientation.apply(offset)
        return point, orientation

    def solve(position, seed):
        def residual(q):
            point, orientation = transform(q)
            # Keep the residual dimension fixed as contact pairs appear or disappear.
            penetration = np.zeros(model.ngeom)
            for contact in data.contact:
                if contact.dist >= 0:
                    continue
                pair = [model.geom(i).name for i in (contact.geom1, contact.geom2)]
                if target_name in pair and any(f"robot_{arm}_arm_gripper" in name for name in pair):
                    continue
                index = max(contact.geom1, contact.geom2)
                penetration[index] = max(penetration[index], -contact.dist)
            return np.r_[point - position, .13 * (desired.inv() * orientation).as_rotvec(),
                         2 * penetration, .0005 * (q - seed)]
        return least_squares(residual, np.clip(seed, low + 1e-7, high - 1e-7),
                             bounds=(low, high), diff_step=1e-4, max_nfev=85,
                             ftol=1e-7, gtol=1e-7, xtol=1e-7)

    def contacts():
        touched, blocked = set(), set()
        for contact in data.contact:
            if contact.dist >= -1e-6:
                continue
            first, second = (model.geom(i).name for i in (contact.geom1, contact.geom2))
            if not first.startswith("robot_") and not second.startswith("robot_"):
                blocked.add((first, second))
                continue
            robot, item = (first, second) if first.startswith("robot_") else (second, first)
            for side in ("left", "right"):
                if item == target_name and robot.startswith(f"robot_{arm}_arm_gripper_{side}_link_"):
                    touched.add(side)
                    break
            else:
                blocked.add((robot, item))
        return touched, blocked

    goal = aim + [0, 0, .04 if target_name == "YellowBottle" else .025]
    if pinch_goal is not None:
        goal = np.asarray(pinch_goal, dtype=float)
    pregrasp = goal + [-.16, 0, .12 if pitch else 0]
    above = goal + [0, 0, .12]
    if overhead_entry:
        approach = np.linspace(above, goal, 21)
    elif pitch:
        approach = np.vstack((np.linspace(pregrasp, above, 21), np.linspace(above, goal, 21)[1:]))
    else:
        approach = np.linspace(pregrasp, goal, 21)
    seed = np.array([.379, .65 if arm == "left" else -.65, 1.1, -1.2, .3, 0, 0])
    base_approach = None
    if reset_pose is not None:
        if reset_pose[indices[0]] < low[0]:
            return {"target": target_name, "arm": arm, "failure": "reset lift below minimum",
                    "minimum_allowed_lift_m": MIN_LIFT_M}
        data.qpos[:] = reset_pose
        mujoco.mj_forward(model, data)
        _, blocked = contacts()
        if blocked:
            return {"target": target_name, "arm": arm, "reset_collisions": sorted(blocked)}
        if base_start is not None:
            base_id = model.body("base_link").id
            base_travel_m = float(np.linalg.norm(np.asarray(base_start) - base_position))
            sample_count = max(2, int(np.ceil(base_travel_m / .002)) + 1)
            base_approach = np.linspace(base_start, base_position, sample_count)
            base_collisions = set()
            for position in base_approach:
                model.body_pos[base_id] = position
                mujoco.mj_forward(model, data)
                base_collisions.update(contacts()[1])
            if base_collisions:
                return {"target": target_name, "arm": arm, "base_collisions": sorted(base_collisions)}
        frames.append(("Ready", data.qpos.copy()))
        data.qpos[finger_indices] = open_position
    else:
        data.qpos[indices] = seed
        rng = np.random.default_rng(23)
        for pose in rng.uniform(idle_low, idle_high, (300, 6)):
            data.qpos[idle_indices] = pose
            mujoco.mj_forward(model, data)
            _, blocked = contacts()
            if not any(any(f"robot_{idle}_" in name for name in pair) for pair in blocked):
                break
        else:
            return {"target": target_name, "arm": arm, "failure": "no collision-free parked arm found"}
    trials = []
    early_finger_contacts = set()
    for position in approach:
        result = solve(position, seed)
        seed = result.x
        point, _ = transform(seed)
        touched, blocked = contacts()
        early_finger_contacts.update(touched)
        trials.append((np.linalg.norm(point - position), blocked))
        frames.append(("Approach", data.qpos.copy()))
    approach_error = max(error for error, _ in trials)
    approach_contacts = set().union(*(blocked for _, blocked in trials))
    record = {"target": target_name, "arm": arm, "base_position_m": list(base_position),
              "opening_fraction": opening, "pitch_degrees": pitch,
              "target_estimate_m": aim.tolist(),
              "approach_max_error_m": approach_error, "approach_collisions": sorted(approach_contacts)}
    if base_approach is not None:
        record.update({"base_start_m": base_approach[0].tolist(), "base_travel_m": base_travel_m,
                       "base_samples": len(base_approach), "base_collisions": []})

    jaw_hits = set()
    closure_contacts = set()
    for step, fraction in enumerate(np.linspace(1, 0, 101)):
        data.qpos[finger_indices] = fraction * open_position
        mujoco.mj_forward(model, data)
        jaw_hits, blocked = contacts()
        closure_contacts.update(blocked)
        if step % 5 == 0 or len(jaw_hits) == 2:
            frames.append(("Close", data.qpos.copy()))
        if len(jaw_hits) == 2:
            break
    record.update({"jaw_contacts": sorted(jaw_hits), "closure_collisions": sorted(closure_contacts)})
    pad_contacts = pads.measure(data)
    record.update({"inner_pad_contacts": pad_contacts, "grasp_reference_m": offset.tolist(),
                   "preclosure_finger_contacts": sorted(early_finger_contacts)})
    if (approach_error > .008 or approach_contacts or early_finger_contacts or closure_contacts
            or not pads.valid(pad_contacts)):
        return record

    # Preserve the bottle pose in the gripper frame after bilateral contact.
    _, orientation = transform(seed)
    relative_position = orientation.inv().apply(target - data.xpos[mount])
    relative_rotation = orientation.inv()
    lift_contacts = set()
    heights = []
    maintained_pad_contacts = True
    for height in np.linspace(0, .12, 25):
        position = goal + [0, 0, height]
        result = solve(position, seed)
        seed = result.x
        _, orientation = transform(seed)
        carried = data.xpos[mount] + orientation.apply(relative_position)
        data.qpos[target_index:target_index + 3] = carried
        data.qpos[target_index + 3:target_index + 7] = np.roll((orientation * relative_rotation).as_quat(), 1)
        mujoco.mj_forward(model, data)
        lift_contacts.update(contacts()[1])
        maintained_pad_contacts &= pads.valid(pads.measure(data))
        heights.append(float(carried[2] - target[2]))
        frames.append(("Lift", data.qpos.copy()))
    record.update({"lift_m": heights[-1], "lift_collisions": sorted(lift_contacts),
                   "minimum_allowed_lift_m": MIN_LIFT_M,
                   "minimum_lift_joint_m": min(float(q[indices[0]]) for _, q in frames),
                   "maintained_inner_pad_contacts_on_lift": maintained_pad_contacts,
                   "passed": heights[-1] >= .10 and not lift_contacts and maintained_pad_contacts})
    if record["passed"]:
        sampled_collisions = set()
        sample_count = 0
        data.qpos[:] = frames[0][1]
        mujoco.mj_forward(model, data)
        last_tip = data.xpos[mount] + data.xmat[mount].reshape(3, 3) @ offset
        path_length = 0.
        for (_, previous), (_, following) in zip(frames, frames[1:]):
            # Check intermediate joint configurations as well as the IK goals.
            steps = max(4, int(np.ceil(np.max(np.abs(following - previous)) / .008)))
            for fraction in np.linspace(0, 1, steps + 1)[1:]:
                data.qpos[:] = previous + fraction * (following - previous)
                mujoco.mj_normalizeQuat(model, data.qpos)
                mujoco.mj_forward(model, data)
                tip = data.xpos[mount] + data.xmat[mount].reshape(3, 3) @ offset
                path_length += np.linalg.norm(tip - last_tip)
                last_tip = tip
                sampled_collisions.update(contacts()[1])
                sample_count += 1
        record.update({"intermediate_samples": sample_count,
                       "grasp_center_path_m_after_parking": float(path_length),
                       "intermediate_collisions": sorted(sampled_collisions),
                       "passed": not sampled_collisions})
    if record["passed"] and trajectory_path:
        np.savez(trajectory_path, stages=[stage for stage, _ in frames],
                 qpos=[q for _, q in frames])
    if record["passed"] and video_path:
        render_video(model, data, frames, target_name, video_path, base_approach)
    return record


def render_video(model, data, frames, target_name, path, base_approach=None):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    renderer = mujoco.Renderer(model, height=720, width=1280)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [-.37, 0, .68]
    camera.distance = 2.75
    camera.azimuth = 240
    camera.elevation = -32
    held_pose = frames[-1][1]
    playback = frames
    if frames[0][0] == "Ready":
        ready, pregrasp = frames[0][1], frames[1][1]
        transit = [("Move to pregrasp", ready + alpha * (pregrasp - ready))
                   for alpha in np.linspace(0, 1, 37)[1:-1]]
        playback = [frames[0]] * 12 + transit + frames[1:]
    base_id = model.body("base_link").id
    goal_position = model.body_pos[base_id].copy()
    sequence = []
    if base_approach is not None:
        ready = frames[0][1]
        sequence.extend(("Base ready", ready, base_approach[0]) for _ in range(12))
        sequence.extend(("Base approach", ready, position) for position in base_approach[::4])
    sequence.extend((stage, pose, goal_position) for stage, pose in playback + [("Held", held_pose)] * 24)
    with imageio.get_writer(path, fps=24, codec="libx264", ffmpeg_log_level="error") as writer:
        for stage, pose, base_position in sequence:
            model.body_pos[base_id] = base_position
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            image = Image.fromarray(renderer.render())
            banner = ImageDraw.Draw(image)
            banner.rectangle((0, 0, 1280, 32), fill=(22, 30, 39))
            banner.text((14, 10), f"EX001  /  {target_name}  /  {stage}  /  CPU kinematic test", fill="white")
            writer.append_data(np.asarray(image))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry")
    parser.add_argument("--target", choices=("BlueBottle", "GreenBottle", "YellowBottle", "RedBottle"),
                        default="BlueBottle")
    parser.add_argument("--video", help="Save the first successful trajectory as an MP4")
    args = parser.parse_args()
    with open(args.geometry, encoding="utf-8") as source:
        description = json.load(source)
    target = next(shape["position"] for shape in description["objects"] if shape["name"] == args.target)
    blue = next(shape["position"] for shape in description["objects"] if shape["name"] == "BlueBottle")
    table = next(shape for shape in description["objects"] if shape["name"] == "_PouringTabletop_Table")
    short_edge_x = table["position"][0] - table["size"][0] / 2
    pitches = (45, 55, 30) if args.target == "YellowBottle" else (0, 30, 45)
    for pitch in pitches:
        for arm in ("left", "right"):
            offset = -.266 if arm == "left" else .266
            for y in dict.fromkeys((blue[1] - .266, target[1] + offset)):
                base = (short_edge_x - .35, y, 0)
                result = check(description, args.target, arm, base, .58, pitch, args.video)
                print(json.dumps(result), flush=True)
                if result.get("passed"):
                    return
    sys.exit(1)


if __name__ == "__main__":
    main()
