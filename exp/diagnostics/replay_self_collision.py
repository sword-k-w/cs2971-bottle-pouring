"""Replay recorded approach joint targets, without SDK or motion commands."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from grasp.x1_real_kinematics import validate_joint_path
from scipy.optimize import linprog
from safety.official_enclosures import COLLIDERS, frames
from safety.self_collision import clearance, HULLS, REQUIRED, lift_parts


def intersect(body, side, q):
    """Independent link3 intersection test against either part of the lift."""
    transforms = frames({**body, "q_"+side: q})

    def world(name):
        i, = [i for i in HULLS if COLLIDERS[i][0] == name]
        t = transforms[name]
        return HULLS[i] @ t[:3, :3].T + t[:3, 3]

    a = world(side+"_arm_link3")
    return any(_overlap(a, b) for _, b in lift_parts(transforms))


def _overlap(a, b):
    matrix = np.vstack((np.c_[a.T, -b.T], np.repeat(np.eye(2), [len(a), len(b)], axis=1)))
    result = linprog(np.zeros(matrix.shape[1]), A_eq=matrix, b_eq=[0, 0, 0, 1, 1], method="highs")
    if result.status not in (0, 2):
        raise RuntimeError(result.message)
    return bool(result.success)


def replay(folder):
    def read(name):
        return json.loads((folder/name).read_text())

    body = read("preflight/body_state.json")
    preview = read("ik-preview.json")
    step = read("start-geometry.json")["step_rad"]
    table = yaml.safe_load((folder/"site.yaml").read_text())["table_z_m"]
    obstacles = [[*b["center_xy_m"], b["radius_m"], b["top_z_m"]]
                 for color, b in preview["bottles"].items() if color != "green"]
    rows = {}
    for tag, record in preview["results"].items():
        side = tag.split("_")[0]
        old = record["approach_check"]
        start = np.array(body["q_"+side])
        goal = np.array(old["q_goal"])
        n = int(np.ceil(np.max(np.abs(goal-start))/step))
        if not old["reason"].startswith(f"Step 1/{n}:"):
            raise ValueError(f"Recorded sample count mismatch: {tag}")
        lift, head = body["lift_m"], body["head_pitch_yaw_rad"]
        ok, reason, _ = validate_joint_path(side, start, goal, lift, body["grip_"+side+"_rad"],
                                            table, step_rad=step, obstacles_xyr=obstacles,
                                            head_pitch_yaw_rad=head)
        # Keep analysing the rest even after the normal first rejection.
        failures = []
        for i in range(1, n+1):
            q = start + (i/n)*(goal-start)
            gap, a, b, upper = clearance(side, q, lift, head)
            if gap < REQUIRED:
                failures.append(dict(step=i, pair=[a,b], lower_m=gap, upper_m=upper))
        rows[tag] = dict(samples=n, old_reason=old["reason"], passed=ok, reason=reason,
                         first_link3_lift_intersection_lp=intersect(body, side, start+(goal-start)/n),
                         self_blocked_samples=len(failures), first=failures[0] if failures else None,
                         last=failures[-1] if failures else None)
        print(tag, len(failures), '/', n, reason, flush=True)
    return dict(source=folder.name, step_rad=step, required_m=REQUIRED, results=rows,
                scope="Offline approach only. Other bottle cylinders reconstructed from preview. "
                      "Distances use link enclosures and separate column and beam boxes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.folder), indent=2)+"\n")
