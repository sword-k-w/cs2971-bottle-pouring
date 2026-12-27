"""Run the local WALL-X EX001 policy on the CPU kinematic simulation.

The deployed checkpoint consumes three RGB views and robot state. A synchronized
head depth map is recorded in millimeters. Blue-bottle depth, when visible, is
reported as text because this checkpoint has no separate depth input.
"""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from check_ex001_grasp import GRASP_CENTER_M, build_model
from sim_camera import CAMERAS, SensorNoise, depth_mm, image_from


INSTRUCTION = "Pick up the blue bottle from the tray and lift it."


def pose(data, body):
    return data.xpos[body].copy(), Rotation.from_matrix(data.xmat[body].reshape(3, 3))


def local_pose(data, body, lift):
    position, orientation = pose(data, body)
    origin, frame = pose(data, lift)
    return frame.inv().apply(position - origin), frame.inv() * orientation


def fit_blue_bottle(sim, rgb, depth):
    radius, half_height = sim.model.geom("BlueBottle").size[:2]
    tray_floor = sim.model.geom("_PouringTabletop_TrayA_Floor")
    floor_z = tray_floor.pos[2] + tray_floor.size[2]
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    mask = np.isfinite(depth) & (depth > 0) & (blue > 1.8 * red + 20) & (blue > 1.5 * green + 16)
    row, col = np.nonzero(mask)
    height, width = depth.shape
    head = sim.model.camera("camera_front").id
    camera_pos = sim.data.cam_xpos[head]
    camera_rot = sim.data.cam_xmat[head].reshape(3, 3)
    focal = height / (2 * np.tan(np.deg2rad(sim.model.cam_fovy[head]) / 2))
    z = depth[row, col]
    optical = np.column_stack(((col + .5 - width / 2) * z / focal,
                               (height / 2 - row - .5) * z / focal, -z))
    points = optical @ camera_rot.T + camera_pos
    side = points[(points[:, 2] > floor_z + .006)
                  & (points[:, 2] < floor_z + 2 * half_height - .008), :2]
    if len(side) < 50:
        raise ValueError("not enough synchronized blue depth pixels")
    median = np.median(side, axis=0)
    ray = median - camera_pos[:2]
    seed = median + radius * ray / np.linalg.norm(ray)
    result = least_squares(lambda center: np.linalg.norm(side - center, axis=1) - radius,
                           seed, loss="soft_l1", f_scale=.002)
    residual = float(np.median(np.abs(result.fun)))
    if not result.success or residual > .008:
        raise ValueError(f"blue cylinder fit residual too large: {residual:.4f} m")
    center = [*result.x, floor_z + half_height]
    return center, {"side_pixels": len(side), "median_fit_residual_m": residual}


class Rollout:
    def __init__(self, geometry, output, base_standoff=.35, *, initial_base=None, target_name="BlueBottle", sensor_noise=None):
        self.sensor_noise = SensorNoise() if sensor_noise is None else sensor_noise
        self.output = output
        self.target_name = target_name
        if initial_base is None:
            table = next(item for item in geometry["objects"] if item["name"] == "_PouringTabletop_Table")
            short_edge = table["position"][0] - table["size"][0] / 2
            initial_base = (short_edge - base_standoff, -.176, 0)
        self.model = build_model(geometry, initial_base, target_name, cameras=True)
        self.data = mujoco.MjData(self.model)
        self.base = self.model.body("base_link").id
        self.lift = self.model.body("lift_link").id
        self.lift_pos = self.joint_address("lift_joint")
        self.head_ids = [self.model.joint(f"head_{axis}_joint").id for axis in ("yaw", "pitch")]
        self.head = self.model.jnt_qposadr[self.head_ids]
        self.body_limits = self.model.jnt_range[[self.model.joint("lift_joint").id, *self.head_ids]]
        self.arms = ("left", "right")
        self.mounts = [self.model.body(f"{arm}_arm_gripper_base_link").id for arm in self.arms]
        self.arm_ids = [[self.model.joint(f"{arm}_arm_joint{i}").id for i in range(1, 7)] for arm in self.arms]
        self.finger_ids = [[self.model.joint(f"{arm}_arm_gripper_{side}_joint").id
                            for side in ("left", "right")] for arm in self.arms]
        self.grip = np.ones(2)
        self.odometry = np.zeros(3)
        self.yaw = 0.
        self.target_free = self.joint_address("target_free")
        self.target = self.model.body("target").id
        self.held = None
        self.data.qpos[self.lift_pos] = .379
        self.data.qpos[self.head] = [0., .25]
        rng = np.random.default_rng(23)
        mujoco.mj_forward(self.model, self.data)
        for index, (arm, ids) in enumerate(zip(self.arms, self.arm_ids)):
            ids = np.asarray(ids)
            low, high = self.model.jnt_range[ids].T
            candidates = rng.uniform(low, high, (600, 6))
            for joints in sorted(candidates, key=lambda q: np.linalg.norm(q)):
                self.data.qpos[self.model.jnt_qposadr[ids]] = joints
                self.set_gripper(index, 1.)
                mujoco.mj_forward(self.model, self.data)
                _, blocked = self.contacts()
                if not any(any(f"robot_{arm}_" in label for label in pair) for pair in blocked):
                    break
            else:
                raise RuntimeError(f"could not find a collision-free reset for the {arm} arm")
        _, blocked = self.contacts()
        if blocked:
            raise RuntimeError(f"reset intersects the scene: {sorted(blocked)}")
        self.home = [local_pose(self.data, mount, self.lift) for mount in self.mounts]
        self.initial_height = float(self.data.xpos[self.target, 2])
        self.renderer = mujoco.Renderer(self.model, height=360, width=640)

    def joint_address(self, name):
        return int(self.model.jnt_qposadr[self.model.joint(name).id])

    def set_gripper(self, arm, value):
        ids = self.finger_ids[arm]
        maximum = (self.model.jnt_range[ids[0], 1], self.model.jnt_range[ids[1], 0])
        self.data.qpos[self.model.jnt_qposadr[ids]] = np.asarray(maximum) * value

    def contacts(self):
        fingers = [set(), set()]
        blocked = set()
        for contact in self.data.contact:
            if contact.dist >= -1e-6:
                continue
            names = [self.model.geom(index).name for index in (contact.geom1, contact.geom2)]
            if self.target_name in names:
                other = next(name for name in names if name != self.target_name)
                for index, arm in enumerate(self.arms):
                    for side in ("left", "right"):
                        if other.startswith(f"robot_{arm}_arm_gripper_{side}_link_"):
                            fingers[index].add(side)
                            break
                    else:
                        continue
                    break
                else:
                    blocked.add(tuple(names))
            else:
                blocked.add(tuple(names))
        return fingers, blocked

    def observation(self, cycle, task_instruction=INSTRUCTION, include_target_position=False):
        views = {}
        for camera in CAMERAS:
            pixels = image_from(self, camera, frame=cycle)
            if camera == "camera_front":
                front_rgb = pixels.copy()
            image = Image.fromarray(pixels)
            path = self.output / f"{cycle:02d}-{camera}.jpg"
            with path.open("xb") as handle:
                image.save(handle, format="JPEG", quality=95)
            views[camera] = base64.b64encode(path.read_bytes()).decode("ascii")
        depth = image_from(self, CAMERAS[0], depth=True, frame=cycle)
        encoded_depth = depth_mm(depth)
        valid = encoded_depth > 0
        with (self.output / f"{cycle:02d}-head-depth-mm.png").open("xb") as handle:
            Image.fromarray(encoded_depth).save(handle, format="PNG")
        red, green, blue = front_rgb.astype(np.int16).transpose(2, 0, 1)
        blue_pixels = valid & (blue > 1.8 * red + 16) & (blue > 1.5 * green + 12)
        depth_sample_count = int(blue_pixels.sum())
        blue_depth = float(np.median(depth[blue_pixels])) if depth_sample_count >= 40 else None
        instruction = task_instruction
        if blue_depth is not None:
            instruction += f" The blue bottle surface is at about {blue_depth:.2f} m in the head depth image."
        target_position = None
        if include_target_position:
            try:
                center, fit = fit_blue_bottle(self, front_rgb, depth)
                lift_origin, lift_rotation = pose(self.data, self.lift)
                center_lift = lift_rotation.inv().apply(center - lift_origin)
                wrist_origin, wrist_rotation = pose(self.data, self.mounts[0])
                pinch = wrist_origin + wrist_rotation.apply(GRASP_CENTER_M)
                relative = lift_rotation.inv().apply(center - pinch)
                direction = ("ahead" if relative[0] >= 0 else "behind",
                             "left" if relative[1] >= 0 else "right",
                             "above" if relative[2] >= 0 else "below")
                instruction += (
                    " RGB-D estimate: blue bottle center in the robot lift frame "
                    f"(x forward, y left, z up, meters): ({center_lift[0]:.3f}, "
                    f"{center_lift[1]:.3f}, {center_lift[2]:.3f})."
                    " Relative to the left gripper's grasp center it is "
                    f"{abs(relative[0])*100:.1f} cm {direction[0]}, "
                    f"{abs(relative[1])*100:.1f} cm to the {direction[1]}, and "
                    f"{abs(relative[2])*100:.1f} cm {direction[2]}."
                )
                target_position = {"center_lift_m": center_lift.tolist(), "world_m": center,
                                   "relative_to_left_gripper_m": relative.tolist(), **fit}
            except ValueError as exc:
                target_position = {"unavailable": str(exc)}
        state = {
            "velocity_decomposed_odom": self.odometry.tolist(),
            "lift": [float(self.data.qpos[self.lift_pos])],
            "head_pos": self.data.qpos[self.head].tolist(),
        }
        for index, (mount, (home_pos, home_rot)) in enumerate(zip(self.mounts, self.home)):
            position, orientation = local_pose(self.data, mount, self.lift)
            state[f"follow{index + 1}_pos"] = [
                *(position - home_pos), *((orientation * home_rot.inv()).as_euler("xyz")), self.grip[index],
            ]
        metadata = {"sensor_noise": self.sensor_noise.settings(), "instruction": instruction, "state": state, "rgb": list(views),
                    "head_depth": {"width": encoded_depth.shape[1], "height": encoded_depth.shape[0],
                                   "valid_pixels": int(valid.sum()), "units": "mm",
                                   "blue_surface_depth_m": blue_depth,
                                   "blue_depth_pixels": depth_sample_count}}
        if include_target_position:
            metadata["target_position"] = target_position
        (self.output / f"{cycle:02d}-observation.json").write_text(json.dumps(metadata, indent=2))
        return {"views": views, "state": state, "instruction": instruction}

    def step(self, row):
        # The validated 20-D wire stores lift-local EE targets relative to reset home.
        if np.any(row[17:20] < self.body_limits[:, 0]) or np.any(row[17:20] > self.body_limits[:, 1]):
            return {"rejected": "lift or head command outside joint limits", "requested": row[17:20].tolist()}
        previous = self.data.qpos.copy()
        origin = self.model.body_pos[self.base].copy()
        old_base_quat = self.model.body_quat[self.base].copy()
        old_yaw = self.yaw
        dt = .05
        # EX001 uses differential drive; the native reference integration drops vy.
        self.yaw += row[16] * dt
        self.model.body_pos[self.base, :2] += row[14] * dt * np.array([np.cos(self.yaw), np.sin(self.yaw)])
        self.model.body_quat[self.base] = np.roll(Rotation.from_euler("z", self.yaw).as_quat(), 1)
        self.data.qpos[self.lift_pos] = row[17]
        self.data.qpos[self.head] = row[18:20]
        for index, ids in enumerate(self.arm_ids):
            q_indices = self.model.jnt_qposadr[ids]
            lower, upper = self.model.jnt_range[ids].T
            begin = index * 7
            home_pos, home_rot = self.home[index]
            goal_pos = home_pos + row[begin:begin + 3]
            goal_rot = Rotation.from_euler("xyz", row[begin + 3:begin + 6]) * home_rot

            def residual(q):
                self.data.qpos[q_indices] = q
                mujoco.mj_forward(self.model, self.data)
                position, orientation = local_pose(self.data, self.mounts[index], self.lift)
                return np.r_[position - goal_pos, .15 * (goal_rot.inv() * orientation).as_rotvec()]

            result = least_squares(residual, np.clip(previous[q_indices], lower + 1e-7, upper - 1e-7),
                                   bounds=(lower, upper), diff_step=1e-4, max_nfev=45)
            self.data.qpos[q_indices] = result.x
            if np.linalg.norm(residual(result.x)) > .02:
                self.restore(previous, origin, old_base_quat, old_yaw)
                return {"rejected": "end-effector target outside IK tolerance", "arm": self.arms[index]}
            self.set_gripper(index, row[begin + 6])
        requested = self.data.qpos.copy()
        requested_origin = self.model.body_pos[self.base].copy()
        grasp = self.held
        for fraction in np.linspace(0., 1., 11)[1:]:
            self.data.qpos[:] = previous + fraction * (requested - previous)
            self.model.body_pos[self.base] = origin + fraction * (requested_origin - origin)
            self.model.body_quat[self.base] = np.roll(
                Rotation.from_euler("z", old_yaw + fraction * (self.yaw - old_yaw)).as_quat(), 1
            )
            mujoco.mj_forward(self.model, self.data)
            if grasp:
                index, relative_position, relative_orientation = grasp
                mount_pos, mount_rot = pose(self.data, self.mounts[index])
                self.data.qpos[self.target_free:self.target_free + 3] = mount_pos + mount_rot.apply(relative_position)
                self.data.qpos[self.target_free + 3:self.target_free + 7] = np.roll(
                    (mount_rot * relative_orientation).as_quat(), 1
                )
                mujoco.mj_forward(self.model, self.data)
            fingers, blocked = self.contacts()
            if blocked:
                self.restore(previous, origin, old_base_quat, old_yaw)
                return {"rejected": "collision", "pairs": sorted(blocked)}
            if not grasp:
                for index, touched in enumerate(fingers):
                    if len(touched) == 2 and row[index * 7 + 6] < self.grip[index]:
                        mount_pos, mount_rot = pose(self.data, self.mounts[index])
                        target_pos, target_rot = pose(self.data, self.target)
                        grasp = (index, mount_rot.inv().apply(target_pos - mount_pos), mount_rot.inv() * target_rot)
                        break
        if grasp and row[grasp[0] * 7 + 6] > .85:
            grasp = None
        self.held = grasp
        self.grip = row[[6, 13]]
        self.odometry = np.array([row[14], 0, row[16]])
        return {"base_xy_m": self.model.body_pos[self.base, :2].tolist(),
                "lifted_m": float(self.data.xpos[self.target, 2]) - self.initial_height,
                "grasp": self.arms[grasp[0]] if grasp else None}

    def step_with_backtracking(self, row):
        status = self.step(row)
        if "rejected" not in status:
            return status
        current = np.zeros(20)
        current[17] = self.data.qpos[self.lift_pos]
        current[18:20] = self.data.qpos[self.head]
        for i, mount in enumerate(self.mounts):
            offset = i * 7
            position, orientation = local_pose(self.data, mount, self.lift)
            home_pos, home_rot = self.home[i]
            current[offset:offset + 3] = position - home_pos
            current[offset + 3:offset + 6] = (orientation * home_rot.inv()).as_euler("xyz")
            current[offset + 6] = self.grip[i]
        for scale in (.5, .25, .125):
            candidate = current + scale * (row - current)
            for start in (3, 10):
                origin = Rotation.from_euler("xyz", current[start:start + 3])
                target = Rotation.from_euler("xyz", row[start:start + 3])
                candidate[start:start + 3] = (
                    Rotation.from_rotvec(scale * (target * origin.inv()).as_rotvec()) * origin
                ).as_euler("xyz")
            result = self.step(candidate)
            if "rejected" not in result:
                return {**result, "action_scale": scale, "full_action_rejection": status}
        return status

    def restore(self, qpos, base_position, base_quat, yaw):
        self.data.qpos[:] = qpos
        self.model.body_pos[self.base] = base_position
        self.model.body_quat[self.base] = base_quat
        self.yaw = yaw
        mujoco.mj_forward(self.model, self.data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    SensorNoise.add_arguments(parser)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--client-python")
    parser.add_argument("--instruction", default=INSTRUCTION)
    parser.add_argument("--include-target-position", action="store_true",
                        help="Add the measured 3-D blue bottle center to the policy prompt")
    parser.add_argument("--base-standoff", type=float, default=.35,
                        help="Initial base-center distance from the table's short edge, in meters")
    parser.add_argument("--backtrack", action="store_true",
                        help="Try scaled versions of an action when the full action is rejected")
    parser.add_argument("--cycles", type=int, default=4, help="Total number of policy queries")
    parser.add_argument("--steps-per-chunk", type=int, default=8)
    parser.add_argument("--seed", type=int, help="Base seed for paired tests with a seed-aware policy server")
    parser.add_argument("--resume-from", type=Path, help="Recover the simulated state from a logged run")
    args = parser.parse_args()
    if args.endpoint and not args.client_python:
        parser.error("--endpoint requires --client-python")
    if args.cycles < 1 or args.steps_per_chunk < 1:
        parser.error("cycles and steps per chunk must be positive")
    if not np.isfinite(args.base_standoff) or args.base_standoff <= 0:
        parser.error("base standoff must be finite and positive")
    simulator = Rollout(json.loads(args.geometry.read_text()), args.output, args.base_standoff,
                        sensor_noise=SensorNoise.from_args(args))
    first_cycle = 0
    if args.resume_from:
        for action_file in sorted(args.resume_from.glob("*-wallx-actions.npy")):
            prefix = action_file.name.split("-", 1)[0]
            expected = json.loads((args.resume_from / f"{prefix}-execution.json").read_text())
            actions = np.load(action_file, allow_pickle=False)
            replayed = [simulator.step(row) for row in actions[:len(expected)]]
            if replayed != expected or any("rejected" in step for step in replayed):
                raise RuntimeError(f"could not reproduce the recorded state in cycle {prefix}")
            first_cycle += 1
        print(f"Restored {first_cycle} recorded action chunks", flush=True)
    for cycle in range(first_cycle, args.cycles if args.endpoint else first_cycle + 1):
        request = simulator.observation(cycle, args.instruction, args.include_target_position)
        if args.seed is not None:
            request["_eval_seed"] = args.seed + cycle
        if not args.endpoint:
            print("Saved three RGB views and head depth.")
            return
        client = Path(__file__).with_name("wallx_ex001_client.py")
        reply = subprocess.run(
            [args.client_python, str(client), args.endpoint], input=json.dumps(request),
            capture_output=True, text=True, timeout=210, check=False,
        )
        (args.output / f"{cycle:02d}-inference.stderr").write_text(reply.stderr)
        if reply.returncode:
            raise RuntimeError(f"WALL-X inference failed; see {cycle:02d}-inference.stderr")
        actions = np.asarray(json.loads(reply.stdout), dtype=float)
        if actions.ndim != 2 or actions.shape[1] != 20 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("expected a finite WALL-X [T, 20] action chunk")
        np.save(args.output / f"{cycle:02d}-wallx-actions.npy", actions)
        report = []
        for row in actions[:args.steps_per_chunk]:
            status = simulator.step_with_backtracking(row) if args.backtrack else simulator.step(row)
            report.append(status)
            if "rejected" in status:
                break
        (args.output / f"{cycle:02d}-execution.json").write_text(json.dumps(report, indent=2))
        print(f"Cycle {cycle}: {report[-1]}", flush=True)
        if "rejected" in report[-1] or (report[-1]["grasp"] and report[-1]["lifted_m"] >= .10):
            break


if __name__ == "__main__":
    main()
