"""Continue a recorded WALL-X simulation with RGB-D/IK and render a synchronized replay."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from check_ex001_grasp import check
from run_wallx_ex001 import CAMERAS, Rollout, fit_blue_bottle
from sim_camera import SensorNoise, depth_gray, image_from


def replay_video(sim, policy, solution, path):
    # One visual frame per policy sample; geometric waypoints are shown at 30 fps.
    stages = [("WALL-X API", q) for q in policy]
    if solution is not None:
        qs, labels = solution["qpos"], solution["stages"]
        if len(policy) and not np.allclose(policy[-1], qs[0]):
            raise ValueError("Discontinuous handoff")
        if not len(policy):
            stages.append(("RGB-D + IK / Ready", qs[0]))
        stages += [("RGB-D + IK / Move to pregrasp", qs[0] + t * (qs[1] - qs[0]))
                   for t in np.linspace(0, 1, 37)[1:-1]]
        stages += [("RGB-D + IK / " + label, q) for label, q in zip(labels[1:], qs[1:])]
        stages += [("RGB-D + IK / Held", qs[-1])] * 30
    else:
        stages += [("WALL-X API / Stopped", policy[-1])] * 30
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [-.43, .015, .77]
    camera.distance, camera.azimuth, camera.elevation = 2.05, 225, -30
    with imageio.get_writer(path, fps=30, codec="libx264", ffmpeg_log_level="error") as writer:
        for phase, q in stages:
            sim.data.qpos[:] = q
            mujoco.mj_normalizeQuat(sim.model, sim.data.qpos)
            mujoco.mj_forward(sim.model, sim.data)
            renderer = sim.renderer
            canvas = Image.new("RGB", (1280, 720), "#182129")
            renderer.update_scene(sim.data, camera=camera)
            canvas.paste(Image.fromarray(renderer.render()).resize((840, 472)), (0, 36))
            tiles = (("Head RGB", (848, 36), (416, 234)), ("Left wrist", (0, 514), (352, 198)),
                     ("Right wrist", (364, 514), (352, 198)))
            draw = ImageDraw.Draw(canvas)
            for camera_name, (label, position, size) in zip(CAMERAS, tiles):
                pixels = image_from(sim, camera_name, preview=True)
                canvas.paste(Image.fromarray(pixels).resize(size), position)
                draw.text((position[0] + 5, position[1] + 3), label, fill="white", stroke_width=2, stroke_fill="black")
            depth = image_from(sim, CAMERAS[0], depth=True, preview=True)
            gray = depth_gray(depth,.20,1.30)
            canvas.paste(Image.fromarray(gray).resize((416, 234)), (848, 274))
            draw.text((854, 277), "Head depth | bright = near, 0.2 to 1.5 m", fill="white", stroke_width=2, stroke_fill="black")
            lift = sim.data.xpos[sim.target, 2] - sim.initial_height
            draw.text((14, 12), f"BLUE BOTTLE   /   {phase}   /   bottle lift {100 * lift:.1f} cm", fill="white")
            writer.append_data(np.asarray(canvas))


def run(args):
    geometry = json.loads(args.geometry.read_text())
    report = json.loads((args.cloud / "report.json").read_text())
    policy = np.load(args.cloud / "sim-qpos.npy", allow_pickle=False)
    if report["source"] != "official WALL-X API" or len(policy) != report["executed_rows"] + 1 or len(policy) < 2:
        raise ValueError("Expected an executed official policy rollout")
    args.output.mkdir(exist_ok=False)
    sim = Rollout(geometry, args.output, base_standoff=args.standoff, sensor_noise=SensorNoise.from_args(args))
    right = sim.model.jnt_qposadr[sim.arm_ids[1]]
    if not np.allclose(sim.data.qpos, policy[0]) or not np.allclose(policy[:, right], policy[0, right]):
        raise ValueError("Initial pose or right-arm hold differs from the recorded run")
    result = {"cloud_result": report, "passed": False, "attempts": []}
    try:
        replay_video(sim, policy, None, args.output / "wallx-direct.mp4")
        for k in dict.fromkeys([len(policy)-1, *range(len(policy)-1 - 12, 0, -12)]):
            sim.data.qpos[:] = policy[k]
            mujoco.mj_forward(sim.model, sim.data)
            # A fresh render estimates the blue center at the actual handoff posture.
            sim.observation(k)
            with Image.open(args.output / f"{k:02d}-camera_front.jpg") as rgb, \
                    Image.open(args.output / f"{k:02d}-head-depth-mm.png") as depth:
                try:
                    target, fit = fit_blue_bottle(sim, np.asarray(rgb), np.asarray(depth) / 1000.)
                except ValueError as error:
                    result["attempts"].append({"policy_rows": k, "vision": str(error)})
                    continue
            for pitch in (20, 30, 10, 40, 0):
                candidate = check(geometry, "BlueBottle", "left", sim.model.body_pos[sim.base].copy(),
                                  .58, pitch, None, target_estimate=target, reset_pose=policy[k],
                                  trajectory_path=args.output / "ik-trajectory.npz")
                result["attempts"].append({"policy_rows": k, **candidate})
                if not candidate.get("passed"):
                    continue
                with np.load(args.output / "ik-trajectory.npz", allow_pickle=False) as solution:
                    if not np.allclose(solution["qpos"][:, right], policy[0, right]):
                        raise ValueError("Right-arm joints moved during correction")
                    replay_video(sim, policy[:k+1], solution, args.output / "wallx-rgbd-ik.mp4")
                result.update(passed=True, handoff_after_policy_rows=k, geometry_result=candidate,
                              rgbd_fit=fit, right_arm_joints_held=True)
                return result
        return result
    finally:
        sim.renderer.close()
        (args.output / "report.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    SensorNoise.add_arguments(parser)
    for item in ("geometry", "cloud", "output"):
        parser.add_argument(item, type=Path)
    parser.add_argument("--standoff", type=float, default=.40)
    args = parser.parse_args()
    print("Combined grasp passed:", run(args)["passed"])
