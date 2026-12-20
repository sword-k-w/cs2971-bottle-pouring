"""Recheck Dec 8 and Dec 14 saved green-bottle approaches without hardware."""
import json
from pathlib import Path

import numpy as np
import yaml

from diagnostics.legacy_arm_20261208 import validate_joint_path as legacy_path
from grasp.x1_real_kinematics import solve_arm_ik, validate_joint_path as current_path

DATA = Path(__file__).resolve().parents[1]/"data"


def load(path):
    return json.loads(path.read_text())


def compare(body, tag, side, goal, table, obstacles, grip):
    args = side, body["q_"+side], goal, body["lift_m"], grip, table
    kw = dict(step_rad=.006, obstacles_xyr=obstacles)
    old, reason, path = legacy_path(*args, **kw)
    new, message, _ = current_path(*args, **kw, head_pitch_yaw_rad=body["head_pitch_yaw_rad"])
    return dict(tag=tag, legacy=old, legacy_reason=reason, legacy_accepted_samples=len(path),
                current=new, current_reason=message)


def december8(folder):
    # live.py read joints immediately before IK. Only the preceding observation
    # is archived, so measure and report the IK residual against the logged FK.
    previous = None
    with (folder/"execution.jsonl").open() as log:
        for event in map(json.loads, log):
            if event["event"] == "complete":
                previous = Path(event["observation"]["step_dir"]).name
            if event["event"] != "path_check":
                continue
            a = event["command"]
            b = load(folder/previous/"body_state.json")
            goal, info = solve_arm_ik("left", np.asarray(a["xyz"]), a["pitch"], a["yaw"],
                                      b["lift_m"], np.array(b["q_left"]), a.get("roll", 0))
            if goal is None:
                raise ValueError(f"Cannot reconstruct IK for {a['tag']}")
            row = compare(b, a["tag"], "left", goal, a.get("table", .758),
                          a.get("obstacles", []), max(b["grip_left_rad"], 0))
            delta = np.subtract(info["pinch_xyz_m"], event["ik"]["pinch_xyz_m"])
            yield dict(row, previous=previous, recorded=event["accepted"],
                       ik_position_difference_mm=float(np.linalg.norm(delta)*1000))


def december14(folder):
    b = load(folder/"preflight.json")["body"]
    bottles = load(folder/"measurements.json")["frames"][0]["bottles"]
    obstacles = [[*v["center_xy_m"], v["radius_m"], v["top_z_m"]]
                 for k, v in bottles.items() if k != "green"]
    table = yaml.safe_load((folder/"site.yaml").read_text())["table_z_m"]
    for tag, plan in load(folder/"refinement.json")["approaches"].items():
        side = tag.split("_")[0]
        yield compare(b, tag, side, plan["q_goal"], table, obstacles, b["grip_"+side+"_rad"])


def summarize(rows):
    paths = list(rows)
    return dict(total=len(paths), legacy_passed=sum(r["legacy"] for r in paths),
                current_passed=sum(r["current"] for r in paths), paths=paths)


if __name__ == "__main__":
    print(json.dumps(dict(
        scope="Offline single-arm path checks only. Dec 8 IK seeded from preceding saved observations.",
        december8=summarize(december8(DATA/"green-real-20261208")),
        december14=summarize(december14(DATA/"experiments/20261214-142535-green")),
    ), indent=2, allow_nan=False))
