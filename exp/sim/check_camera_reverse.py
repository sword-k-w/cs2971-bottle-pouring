"""Compare three onboard camera views with and without a change behind the chassis."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from sim_camera import SensorNoise, depth_gray, image_from
from run_wallx_ex001 import CAMERAS, Rollout


def capture(sim):
    # Paired visibility comparisons use identical sensor noise in both worlds.
    images = {camera: image_from(sim, camera, frame=0) for camera in CAMERAS}
    images["head_depth"] = image_from(sim, CAMERAS[0], depth=True, frame=0)
    return images


def difference(reference, frames):
    counts = {}
    for key, frame in frames.items():
        if key == "head_depth":
            changed = (np.abs(reference[key] - frame) > .005) | (np.isfinite(reference[key]) != np.isfinite(frame))
        else:
            changed = np.any(reference[key] != frame, axis=2)
        counts[key] = int(changed.sum())
    return counts


def save_views(frames, output):
    canvas = Image.new("RGB", (960, 596), "#192128")
    draw = ImageDraw.Draw(canvas)
    for i, (key, frame) in enumerate(frames.items()):
        if key == "head_depth":
            frame = depth_gray(frame,.2,2.)
        x, y = (i % 2)*480, (i // 2)*298
        canvas.paste(Image.fromarray(frame).resize((480, 270)), (x, y+26))
        draw.text((x+10, y+7), key.replace("_", " "), fill="white")
    canvas.save(output)


def run(geometry, recorded, output, sensor_noise=None):
    scene = json.loads(geometry.read_text())
    with np.load(recorded) as trajectory:
        base = trajectory["base"]
        start = base[0]
        at_start = np.all(base == start, axis=1)
        last = np.flatnonzero(~at_start)[0] - 1
        held = trajectory["qpos"][last].copy()
    # A paired-scene visibility probe. Hide it from the baseline by placing it
    # below the floor; both worlds then use identical model and camera calibration.
    scene["objects"].append(dict(name="blind_spot_probe", position=[start[0]-.50, start[1], -.5],
                                 size=[.12, .35, .26], cylinder=False, rgba=[1., .1, .04, 1.]))
    output.mkdir(exist_ok=False)
    sim = Rollout(scene, output, .4, sensor_noise=sensor_noise)
    try:
        m, d = sim.model, sim.data
        probe = m.geom("blind_spot_probe").id
        wall = m.geom("_PouringTabletop_LeftWall").id
        wall_x = m.geom_pos[wall, 0]
        d.qpos[:] = held
        raw_head = d.qpos[sim.head].copy()
        limits = m.jnt_range[sim.head_ids]
        yaws = np.linspace(*limits[0], 7)
        pitches = np.unique([*limits[1], raw_head[1]])
        poses = [("holding", raw_head)]
        poses.extend(("head_scan", [y, p]) for y in yaws for p in pitches)
        results = []
        for label, head in poses:
            d.qpos[sim.head] = head
            m.geom_pos[wall, 0] = wall_x
            m.geom_pos[probe, 2] = -.5
            mujoco.mj_forward(m, d)
            reference = capture(sim)
            if label == "holding":
                save_views(reference, output/"holding.jpg")
            m.geom_pos[wall, 0] = wall_x+.12
            mujoco.mj_forward(m, d)
            if not np.isclose(d.geom_xpos[wall, 0], wall_x+.12):
                raise RuntimeError("Wall perturbation did not reach renderer geometry")
            wall_changes = difference(reference, capture(sim))
            m.geom_pos[wall, 0] = wall_x
            m.geom_pos[probe, 2] = .13
            mujoco.mj_forward(m, d)
            if not np.isclose(d.geom_xpos[probe, 2], .13):
                raise RuntimeError("Probe perturbation did not reach renderer geometry")
            probe_changes = difference(reference, capture(sim))
            results.append(dict(pose=label, head_deg=np.rad2deg(head).tolist(),
                                moved_wall=wall_changes, added_box=probe_changes))
        # Independent replay of the old reverse segment against the probe:
        # this counterfactual measures danger and is never sent to the controller.
        d.qpos[:] = held
        first_contact = None
        robot = [i for i in range(m.ngeom) if m.geom(i).name.startswith("robot_")]
        for position in base[last:]:
            if abs(position[2]-start[2])>1e-8:
                break
            m.body_pos[sim.base, :2] = position[:2]
            mujoco.mj_forward(m, d)
            if any(mujoco.mj_geomDistance(m,d,probe,i,.02,None)<=0 for i in robot):
                first_contact = float(start[0]-position[0])
                break
        report = dict(camera_inputs=[*CAMERAS,"head_depth"], comparison=results,
                      obstacle_dimensions_m=[.12,.35,.26], prior_reverse_first_contact_m=first_contact)
        (output/"report.json").write_text(json.dumps(report, indent=2))
        for experiment in ("moved_wall","added_box"):
            print(experiment, "holding", results[0][experiment], "scan maxima",
                  {k:max(r[experiment][k] for r in results[1:]) for k in report["camera_inputs"]})
        print("first box contact on previous path:",first_contact)
    finally:
        sim.renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    SensorNoise.add_arguments(parser)
    for arg in ("geometry", "recorded", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.geometry, args.recorded, args.output, SensorNoise.from_args(args))
