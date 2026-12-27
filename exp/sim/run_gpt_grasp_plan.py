"""Execute the GPT-selected blue-bottle grasp plan in the EX001 simulation.

The robot can drive to the short-edge work position with the arms held still.
The left arm then approaches the RGB-D target, closes until bilateral contact,
and lifts 12 cm under the no-slip grasp assumption.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from check_ex001_grasp import check
from sim_camera import SensorNoise
from run_wallx_ex001 import Rollout, fit_blue_bottle


def estimate_bottle(sim):
    with Image.open(sim.output / "00-camera_front.jpg") as image:
        rgb = np.asarray(image, dtype=np.int16)
    with Image.open(sim.output / "00-head-depth-mm.png") as image:
        depth = np.asarray(image) / 1000
    return fit_blue_bottle(sim, rgb, depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    SensorNoise.add_arguments(parser)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--move-base", action="store_true", help="Drive in from the short edge first")
    parser.add_argument("--overhead-entry", action="store_true",
                        help="Approach from above the bottle without the rear staging waypoint")
    parser.add_argument("--stop-distance", type=float, default=.35,
                        help="Base center to short-edge distance at the grasp stop, in meters")
    args = parser.parse_args()
    if not .30 <= args.stop_distance < .55:
        parser.error("stop distance must be in [0.30, 0.55) meters")
    geometry = json.loads(args.geometry.read_text())
    simulator = Rollout(geometry, args.output, base_standoff=args.stop_distance, sensor_noise=SensorNoise.from_args(args))
    simulator.observation(0)
    estimate, fit = estimate_bottle(simulator)
    reset_pose = simulator.data.qpos.copy()
    base_position = simulator.model.body_pos[simulator.base].copy()
    base_start = base_position + [args.stop_distance - .55, 0, 0] if args.move_base else None
    plan = {"strategy": "park right arm; left-arm approach, bilateral closure, vertical lift",
            "base_start_m": base_start.tolist() if base_start is not None else base_position.tolist(),
            "base_grasp_stop_m": base_position.tolist(),
            "target_estimate_m": estimate, "rgbd_fit": fit,
            "requested_lift_m": .12, "no_slip_after_bilateral_contact": True}
    if args.overhead_entry:
        plan["entry"] = "directly above the RGB-D bottle estimate"
    print(json.dumps(plan), flush=True)
    truth = simulator.data.xpos[simulator.target].copy()
    trials = []
    for pitch, opening in ((20, .58), (0, .58), (35, .58), (45, .58), (0, .66), (30, .66)):
        outcome = check(geometry, "BlueBottle", "left", base_position, opening, pitch,
                        str(args.output / "gpt-blue-grasp.mp4"), target_estimate=estimate,
                        reset_pose=reset_pose, base_start=base_start, overhead_entry=args.overhead_entry,
                        trajectory_path=args.output / "overhead-trajectory.npz" if args.overhead_entry else None)
        trials.append(outcome)
        print(json.dumps(outcome), flush=True)
        if outcome.get("passed"):
            break
    summary = {"plan": plan, "rgbd_center_error_m": float(np.linalg.norm(truth - estimate)),
               "trials": trials, "passed": bool(trials[-1].get("passed"))}
    (args.output / "report.json").write_text(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
