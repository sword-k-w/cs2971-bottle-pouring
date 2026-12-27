"""Carry a grasped upright bottle from a saved EX001 grasp to a measured cylinder rim."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from check_ex001_grasp import InnerPadContacts
from run_wallx_ex001 import CAMERAS, Rollout, pose
from sim_camera import SensorNoise, depth_gray, depth_mm, image_from


def measure_rim(sim, output, tray, radius, tube_height):
    """Back-project registered head RGB-D and fit the known-diameter tube inside its tray."""
    rgb = image_from(sim, CAMERAS[0])
    depth = image_from(sim, CAMERAS[0], depth=True)
    Image.fromarray(rgb).save(output / "dock-head.png")
    Image.fromarray(depth_mm(depth)).save(output / "dock-depth-mm.png")
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    rows, cols = np.nonzero((depth > 0) & (depth < 3) & (b > r + 7) & (g > r + 3))
    h, w = depth.shape
    cam = sim.model.camera(CAMERAS[0]).id
    focal = h / (2 * np.tan(np.deg2rad(sim.model.cam_fovy[cam]) / 2))
    z = depth[rows, cols]
    xyz = np.column_stack(((cols + .5 - w/2)*z/focal, (h/2 - rows - .5)*z/focal, -z))
    origin = sim.data.cam_xpos[cam]
    points = xyz @ sim.data.cam_xmat[cam].reshape(3, 3).T + origin
    floor = tray.pos[2] + tray.size[2]
    roi = ((np.abs(points[:, :2] - tray.pos[:2]) < tray.size[:2]).all(axis=1)
           & (points[:, 2] > floor + .055) & (points[:, 2] < floor + tube_height + .005))
    wall = points[roi]
    if len(wall) < 20:
        raise ValueError(f"Only {len(wall)} cylinder color/depth samples in tray")
    seed = np.median(wall[:, :2], axis=0)
    ray = seed - origin[:2]
    seed += radius * ray / np.linalg.norm(ray)
    fit = least_squares(lambda center: np.linalg.norm(wall[:, :2] - center, axis=1) - radius,
                        seed, loss="soft_l1", f_scale=.001)
    inliers = np.abs(fit.fun) < .002
    good = wall[inliers]
    if len(good) < 20 or np.ptp(good[:, 2]) < .035 or np.max(good[:, 2]) < floor + tube_height - .015:
        raise ValueError(f"Unsupported rim estimate: {len(good)} inliers of {len(wall)}")
    marked = rgb.copy()
    marked[rows[roi][inliers], cols[roi][inliers]] = [255, 50, 20]
    Image.fromarray(marked).save(output / "cylinder-fit.png")
    return np.r_[fit.x, floor + tube_height], {"inliers": len(good), "points": len(wall),
        "surface_residual_m": float(np.median(np.abs(fit.fun[inliers]))),
        "highest_observed_z_m": float(np.max(good[:, 2]))}


class Carry:
    def __init__(self, sim, initial, *, require_inner_pad=False, arm_index=0, on_sample=None):
        self.s, self.m, self.d = sim, sim.model, sim.data
        self.arm_index = arm_index
        self.on_sample = on_sample
        self.d.qpos[:] = initial
        self.base = np.r_[self.m.body_pos[sim.base, :2], 0.]
        self.arm = self.m.jnt_qposadr[sim.arm_ids[arm_index]]
        self.control = np.r_[sim.lift_pos, self.arm]
        self.limits = self.m.jnt_range[[self.m.joint("lift_joint").id, *sim.arm_ids[arm_index]]].T
        self.mount = sim.mounts[arm_index]
        mujoco.mj_forward(self.m, self.d)
        wrist, wr = pose(self.d, self.mount)
        bottle, br = pose(self.d, sim.target)
        self.relative = wr.inv().apply(bottle - wrist)
        self.twist = wr.inv() * br
        self.initial = initial.copy()
        self.robot = [i for i in range(self.m.ngeom) if self.m.geom(i).name.startswith("robot_")]
        self.core = [i for i in self.robot if not "_arm_" in self.m.geom(i).name]
        self.table = self.m.geom("_PouringTabletop_Table").id
        # Transform the collision meshes themselves. A gap between their world
        # bounding boxes is a conservative lower bound on the physical separation.
        self.meshes = {}
        for i in self.robot:
            if self.m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = self.m.geom_dataid[i]
                start = self.m.mesh_vertadr[mesh]
                self.meshes[i] = self.m.mesh_vert[start:start+self.m.mesh_vertnum[mesh]]
            elif self.m.geom_type[i] != mujoco.mjtGeom.mjGEOM_CYLINDER:
                raise ValueError(f"Unsupported collision shape {self.m.geom(i).name}")
        self.samples = []
        self.room_walls = {}
        for axis, name in enumerate(("LeftWall", "FrontWall")):
            gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "_PouringTabletop_" + name)
            if gid >= 0:
                if not np.allclose(self.d.geom_xmat[gid].reshape(3, 3), np.eye(3)):
                    raise ValueError(f"Expected an axis-aligned {name}")
                self.room_walls[name] = (axis, self.d.geom_xpos[gid, axis] + self.m.geom_size[gid, axis])
        self.cargo = np.flatnonzero(self.m.geom_bodyid == sim.target).tolist()
        self.min_walls = {name: np.inf for name in self.room_walls}
        self.pads = InnerPadContacts(self.m, sim.arms[arm_index], sim.target_name) if require_inner_pad else None
        self.pad_ranges = {side: [np.inf, -np.inf] for side in ("left", "right")}
        self.min_core = self.min_robot = 10.
        self.max_tilt = 0.
        self.record("Held at start")

    def forward(self):
        mujoco.mj_forward(self.m, self.d)
        wrist, wr = pose(self.d, self.mount)
        addr = self.s.target_free
        self.d.qpos[addr:addr+3] = wrist + wr.apply(self.relative)
        self.d.qpos[addr+3:addr+7] = np.roll((wr * self.twist).as_quat(), 1)
        mujoco.mj_forward(self.m, self.d)

    def clearance(self):
        table_pos = self.d.geom_xpos[self.table]
        half = self.m.geom_size[self.table]
        distances = {}
        lower_bound = np.full(3, np.inf)
        for i in self.robot + self.cargo:
            rot = self.d.geom_xmat[i].reshape(3, 3)
            delta = self.d.geom_xpos[i] - table_pos
            if i in self.meshes:
                vertices = self.meshes[i] @ rot.T + delta
                low = vertices.min(axis=0)
                gaps = np.maximum(low - half, -half - vertices.max(axis=0))
            else:
                radius, height = self.m.geom_size[i, :2]
                extent = radius*np.linalg.norm(rot[:, :2], axis=1) + height*np.abs(rot[:, 2])
                low = delta - extent
                gaps = np.abs(delta) - extent - half
            distances[i] = float(np.linalg.norm(np.maximum(gaps, 0)))
            lower_bound = np.minimum(lower_bound, low + table_pos)
        core = min(distances[i] for i in self.core)
        robot = min(distances[i] for i in self.robot)
        walls = {name: float(lower_bound[axis] - face) for name, (axis, face) in self.room_walls.items()}
        return core, robot, walls

    def record(self, stage):
        if self.on_sample is not None:
            self.on_sample()
        fingers, blocked = self.s.contacts()
        if blocked or len(fingers[self.arm_index]) != 2 or fingers[1-self.arm_index]:
            raise ValueError(f"{stage}: base {self.base}, collision={blocked}, fingers={fingers}")
        if self.pads is not None:
            measured = self.pads.measure(self.d)
            if not self.pads.valid(measured):
                raise ValueError(f"{stage}: bottle left the inner middle of a finger: {measured}")
            for side, reading in measured.items():
                low, high = reading["range"]
                self.pad_ranges[side][0] = min(self.pad_ranges[side][0], low)
                self.pad_ranges[side][1] = max(self.pad_ranges[side][1], high)
        core, robot, walls = self.clearance()
        for name, gap in walls.items():
            if gap <= 0:
                raise ValueError(f"{stage}: crossed {name}")
            self.min_walls[name] = min(self.min_walls[name], gap)
        if min(core, robot) <= 0:
            raise ValueError(f"{stage}: table clearance is nonpositive: {core}, {robot}")
        self.min_core, self.min_robot = min(self.min_core, core), min(self.min_robot, robot)
        self.max_tilt = max(self.max_tilt, float(np.degrees(np.arccos(np.clip(self.d.xmat[self.s.target, 8], -1, 1)))))
        self.samples.append((stage, self.base.copy(), self.d.qpos.copy(), core))

    def set_base(self, base):
        self.base = np.array(base)
        self.m.body_pos[self.s.base, :2] = self.base[:2]
        self.m.body_quat[self.s.base] = np.roll(Rotation.from_euler("z", self.base[2]).as_quat(), 1)

    def drive(self, goal, stage):
        start = self.base.copy()
        goal = np.array(goal)
        delta = goal - start
        # Differential drive: every segment is a turn in place or a signed longitudinal move.
        lateral = np.dot(delta[:2], [-np.sin(start[2]), np.cos(start[2])])
        if abs(lateral) > 1e-7 or (np.linalg.norm(delta[:2]) > 1e-8 and abs(delta[2]) > 1e-8):
            raise ValueError("Base segment requires lateral slip")
        n = max(1, int(np.ceil(max(np.linalg.norm(delta[:2])/.003, abs(delta[2])/.006))))
        for t in np.linspace(0, 1, n+1)[1:]:
            self.set_base(start + t*delta)
            self.forward()
            self.record(stage)

    def joints(self, goal, stage):
        start = self.d.qpos[self.control].copy()
        delta = goal - start
        n = max(1, int(np.ceil(max(abs(delta[0])/.002, np.max(np.abs(delta[1:]))/.005))))
        for t in np.linspace(0, 1, n+1)[1:]:
            self.d.qpos[self.control] = start + t*delta
            self.forward()
            self.record(stage)

    def align(self, goal):
        start, orientation = pose(self.d, self.s.target)
        for t in np.linspace(0, 1, 21)[1:]:
            center = start + t*(goal-start)
            seed = self.d.qpos[self.control].copy()
            def error(q):
                self.d.qpos[self.control] = q
                mujoco.mj_forward(self.m, self.d)
                pos, rot = pose(self.d, self.mount)
                return np.r_[pos + rot.apply(self.relative) - center,
                             .25 * ((rot * self.twist) * orientation.inv()).as_rotvec(), .0001*(q-seed)]
            sol = least_squares(error, np.clip(seed, *self.limits), bounds=self.limits,
                                ftol=1e-11, xtol=1e-11, gtol=1e-11)
            if np.linalg.norm(error(sol.x)[:6]) > .001:
                raise ValueError("Unreachable alignment waypoint")
            self.d.qpos[self.control] = seed
            self.joints(sol.x, "Align above rim")


def select_room_route(carry, dock_x, dock_y):
    """Test reversible straight drives and in-place turns before executing a route."""
    x0, y0, _ = carry.base
    initial_base, initial_q = carry.base.copy(), carry.d.qpos.copy()
    quarter = np.pi / 2
    attempts = 0
    try:
        for aisle in (-.96, -.90, -1.02, -.85, -1.08):
            for backoff in (.15, .20, .10, .25, .05):
                for heading in (quarter, -quarter):
                    side = x0 - backoff
                    route = [((side, y0, 0), "Back away from short edge"),
                             ((side, y0, heading), "Turn at short edge"),
                             ((side, aisle, heading), "Pass table corner"),
                             ((side, aisle, 0), "Turn along long edge"),
                             ((dock_x, aisle, 0), "Carry alongside table"),
                             ((dock_x, aisle, quarter), "Face receiving tray"),
                             ((dock_x, dock_y, quarter), "Approach receiving tray")]
                    attempts += 1
                    previous = initial_base
                    viable = True
                    for target, stage in route:
                        delta = np.asarray(target) - previous
                        n = max(1, int(np.ceil(max(np.linalg.norm(delta[:2])/.025, abs(delta[2])/.036))))
                        for t in np.linspace(0, 1, n + 1)[1:]:
                            carry.set_base(previous + t * delta)
                            carry.forward()
                            _, robot, walls = carry.clearance()
                            if min(robot, *walls.values()) < .035 or carry.s.contacts()[1]:
                                viable = False
                                break
                        if not viable:
                            break
                        previous = np.asarray(target)
                    if viable:
                        print(f"Room route {attempts}: turn {heading:.2f} rad, aisle y={aisle:.2f}", flush=True)
                        return route
        raise ValueError("No clear short-edge to long-edge route within the room search grid")
    finally:
        carry.set_base(initial_base)
        carry.d.qpos[:] = initial_q
        mujoco.mj_forward(carry.m, carry.d)


def inspect_grasp(carry, poses, labels):
    """Check the approach and grasp in the same room, including interpolated poses."""
    right = carry.m.jnt_qposadr[carry.s.arm_ids[1] + carry.s.finger_ids[1]]
    if not np.array_equal(poses[-1], carry.initial) or not np.all(poses[:,right] == poses[0,right]):
        raise ValueError("Grasp trajectory is discontinuous or the parked arm moved")
    gaps = dict.fromkeys(carry.room_walls, np.inf)
    table = np.inf
    count = 0
    for a, b in zip(poses, poses[1:]):
        steps = max(4, int(np.ceil(np.max(np.abs(b-a)) / .008)))
        for t in np.linspace(0, 1, steps+1):
            carry.d.qpos[:] = a + t*(b-a)
            mujoco.mj_normalizeQuat(carry.m, carry.d.qpos)
            mujoco.mj_forward(carry.m, carry.d)
            core, _, walls = carry.clearance()
            if carry.s.contacts()[1] or min(core, *walls.values()) <= 0:
                raise ValueError("Blocked initial grasp")
            table = min(table, core)
            gaps = {name: min(gaps[name], value) for name, value in walls.items()}
            count += 1
    carry.d.qpos[:] = carry.initial
    mujoco.mj_forward(carry.m, carry.d)
    return {"samples": count, "min_core_table_m": table, "min_wall_m": gaps,
            "min_lift_m": float(np.min(poses[:,carry.s.lift_pos]))}


def render(carry, out, rim, grasp=None):
    sim = carry.s
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-.10, -.33, .65]
    cam.distance, cam.azimuth, cam.elevation = 3.5, 230, -40
    close = mujoco.MjvCamera()
    close.lookat[:] = rim + [0, 0, .035]
    close.distance, close.azimuth, close.elevation = .52, 212, -10
    samples = carry.samples
    # Downsample the checked trajectory for playback; always show both endpoints.
    frames = [samples[0]]*6 + samples[::10] + [samples[-1]]*20
    if grasp is not None:
        poses, labels = grasp
        base = samples[0][1]
        lead = [(labels[0], poses[0])] * 5
        lead += [("Move above bottle", poses[0] + t*(poses[1]-poses[0]))
                 for t in np.linspace(0, 1, 22)[1:-1]]
        lead += list(zip(labels[1:], poses[1:]))
        frames = [(stage, base, q, None) for stage, q in lead] + frames
        cam.lookat[:] = [-.30, -.25, .65]
        cam.distance, cam.azimuth, cam.elevation = 3.7, 225, -56
    with imageio.get_writer(out / "carry.mp4", fps=15, codec="libx264", ffmpeg_log_level="error") as writer:
        for stage, base, q, clearance in frames:
            carry.set_base(base)
            sim.data.qpos[:] = q
            mujoco.mj_forward(sim.model, sim.data)
            canvas = Image.new("RGB", (1152, 720), "#182129")
            draw = ImageDraw.Draw(canvas)
            def tile(camera, loc, size, label, depth=False):
                pixels = image_from(sim, camera, depth, preview=True)
                if depth:
                    pixels = depth_gray(pixels,.2,1.7)
                canvas.paste(Image.fromarray(pixels).resize(size), loc)
                draw.text((loc[0]+6, loc[1]+6), label, fill="white", stroke_width=2, stroke_fill="black")
            tile(cam, (0,40), (736,414), "Overview")
            tile(close, (738,40), (414,233), "Cylinder rim")
            tile(CAMERAS[0], (738,276), (414,233), "Head RGB")
            tile(CAMERAS[1], (0,508), (376,211), "Left wrist")
            tile(CAMERAS[2], (382,508), (376,211), "Right wrist")
            tile(CAMERAS[0], (765,508), (382,211), "Head depth", True)
            title = f"Blue bottle   /   {stage}"
            if clearance is not None:
                title += f"   /   chassis & torso to table: {clearance*100:.1f} cm"
            draw.text((14,13), title, fill="white")
            writer.append_data(np.asarray(canvas))
        canvas.save(out / "final.jpg")


def run(args):
    geometry = json.loads(args.geometry.read_text())
    previous = json.loads(args.grasp.with_name("report.json").read_text())
    if not previous["passed"]:
        raise ValueError("Input grasp did not pass")
    with np.load(args.grasp, allow_pickle=False) as f:
        if f["stages"][-1] != "Lift":
            raise ValueError("Expected the end of the previous lift")
        grasp = f["qpos"].copy(), f["stages"].copy()
        initial = grasp[0][-1]
    args.output.mkdir(exist_ok=False)
    sim = Rollout(geometry, args.output, .40, sensor_noise=SensorNoise.from_args(args))
    try:
        if not np.allclose(sim.model.body_pos[sim.base], previous["plan"]["base_grasp_stop_m"]):
            raise ValueError("Base pose differs from input grasp")
        use_pads = previous["trials"][-1].get("maintained_inner_pad_contacts_on_lift", False)
        c = Carry(sim, initial, require_inner_pad=use_pads)
        grasp_checks = inspect_grasp(c, *grasp) if c.room_walls else None
        tray = sim.model.geom("_PouringTabletop_TrayB_Floor")
        bottle_half = sim.model.geom("BlueBottle").size[1]
        q = sim.data.qpos[c.control].copy()
        q[0] += .15
        c.joints(q, "Raise bottle for travel")
        start_x, start_y, _ = c.base
        side_x, aisle_y = start_x - .25, -1.22
        # Use the known receiving tray to choose the observation station.
        # The actual cylinder center is fitted only after imaging from that station.
        dock_x, dock_y = tray.pos[:2] + [.20, -.70]
        route = [
                ((side_x,start_y,0), "Back away from short edge"),
                ((side_x,start_y,-np.pi/2), "Turn toward aisle"),
                ((side_x,aisle_y,-np.pi/2), "Pass table corner"),
                ((side_x,aisle_y,0), "Turn along long edge"),
                ((dock_x,aisle_y,0), "Carry alongside table"),
                ((dock_x,aisle_y,np.pi/2), "Face receiving tray"),
                ((dock_x,dock_y,np.pi/2), "Approach receiving tray")]
        if c.room_walls:
            route = select_room_route(c, dock_x, dock_y)
        for goal, stage in route:
            c.drive(goal, stage)
        rim, fit = measure_rim(sim, args.output, tray, .0125, .18)
        print("RGB-D rim",rim,fit,flush=True)
        raised = sim.data.xpos[sim.target].copy()
        c.align(np.r_[rim[:2], raised[2]])
        c.align(rim + [0, 0, bottle_half + .05])
        walls = [i for i in range(sim.model.ngeom) if "MeasuringCylinder_Wall_" in sim.model.geom(i).name]
        truth = np.mean(sim.data.geom_xpos[walls],axis=0)
        truth[2] = max(sim.data.geom_xpos[i,2]+sim.model.geom_size[i,2] for i in walls)
        held = sim.data.xpos[sim.target].copy()
        error = np.linalg.norm(held[:2]-truth[:2])
        gap = held[2]-bottle_half-truth[2]
        poses = np.array([s[2] for s in c.samples])
        right = sim.model.jnt_qposadr[sim.arm_ids[1] + sim.finger_ids[1]]
        left_jaws = sim.model.jnt_qposadr[sim.finger_ids[0]]
        passed = (error < .005 and .045 < gap < .055 and c.max_tilt < 1.
                  and poses[:,sim.lift_pos].min() >= .33 and np.all(poses[:,right]==initial[right])
                  and np.all(poses[:,left_jaws]==initial[left_jaws]) and np.array_equal(poses[0],initial))
        result = dict(passed=bool(passed), rim_estimate_m=rim.tolist(), rim_truth_m=truth.tolist(), fit=fit,
                      horizontal_error_m=float(error), bottom_gap_m=float(gap), both_jaws_in_contact_all_samples=True,
                      checked_samples=len(poses), min_core_table_m=c.min_core, min_any_robot_table_m=c.min_robot,
                      min_lift_m=float(poses[:,sim.lift_pos].min()), max_bottle_tilt_deg=c.max_tilt,
                      base_path_m=float(np.linalg.norm(np.diff([s[1][:2] for s in c.samples],axis=0),axis=1).sum()))
        if c.room_walls:
            result.update(grasp=grasp_checks, carry_min_wall_m=c.min_walls, base_waypoints=route)
        if c.pads is not None:
            result["carried_contact_range_root_to_tip"] = c.pad_ranges
        (args.output/"report.json").write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
        if not passed:
            raise ValueError("Final placement verification failed")
        np.savez_compressed(args.output/"trajectory.npz",qpos=poses, base=[s[1] for s in c.samples],
                            stage=[s[0] for s in c.samples])
        render(c,args.output,rim, grasp if c.room_walls else None)
    finally:
        sim.renderer.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    SensorNoise.add_arguments(parser)
    for name in ("geometry","grasp","output"):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
