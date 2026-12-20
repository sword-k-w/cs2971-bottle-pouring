"""Offline depth and gripper clearance regression. No SDK, motion, or writes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from execution.supervisor import sample
from grasp.x1_real_kinematics import HeadRGBDMapper, solve_arm_ik
from navigation.navigation import surface
from navigation.station_motion import Blocked, Scene, check_path
from safety.official_enclosures import enclosures


ORIGIN = np.zeros(3)
# Isolate point-to-model distances from the unrelated odometry limits of old runs.
BOUNDS = [-5, -5, -5, 5, 5, 5]


def frame(folder, controller):
    body = json.loads((folder/"body_state.json").read_text())
    points = surface(controller, dict(step_dir=folder, body=body), ORIGIN, None)
    return body, Scene(points, BOUNDS)


def frames(root, controller, margin):
    counts, seen, conflicts = Counter(), set(), []
    for path in sorted(root.rglob("head_depth.png")):
        folder = path.parent
        if not (folder/"body_state.json").is_file():
            continue
        signature = hashlib.sha256(path.read_bytes()).digest()
        if signature in seen:
            continue
        seen.add(signature)
        body, scene = frame(folder, controller)
        shapes = enclosures(body)
        for label, selected, limit in (
                ("wrist_cable", lambda name: name.endswith("_wrist_cable"), margin),
                ("arm", lambda name: "_arm_" in name, margin),
                ("whole_body_40mm", None, .04)):
            gap, _, _ = scene.clearance(shapes, ORIGIN, limit, moving=selected)
            counts[label] += int(gap < limit)
        # Counterfactual opening from each recorded pose. Do not manufacture
        # extra camera frames where a recheck would be needed on the robot.
        if body["grip_right_rad"] >= 1.:
            continue
        counts["opening_trials"] += 1
        try:
            check_path(scene, ORIGIN, sample(body, "grip_right_rad", 1., .05), None,
                       margin, lambda *args, **kwargs: None, lambda n: n.startswith("right_arm_gripper"))
        except Blocked as exc:
            conflicts.append(dict(frame=str(folder.relative_to(root)), reason=str(exc)))
    if not seen:
        raise ValueError("No RGB-D frames with body state")
    return dict(unique_depth_frames=len(seen), opening_trials=counts.pop("opening_trials", 0),
                below_margin=dict(counts),
                opening_conflicts=conflicts)


def approach(report, controller, margin):
    """Use the targets and step counts in an archived preview, without overwriting it."""
    body, scene = frame(report.parent/"preflight", controller)
    old = json.loads(report.read_text())
    results = {}
    for tag, row in old["results"].items():
        if "steps" not in row:
            continue
        side, yaw, pitch = tag.split("_")
        start = np.asarray(body["q_"+side])
        goal, _ = solve_arm_ik(side, old["target"], float(pitch), float(yaw), body["lift_m"], start, 0)
        if goal is None:
            raise ValueError(f"No IK for recorded approach {tag}")
        gaps = []
        for q in np.linspace(start, goal, row["steps"]+1):
            shapes = enclosures(dict(body, **{"q_"+side: q}))
            gap, _, _ = scene.clearance(shapes, ORIGIN, margin,
                                        moving=lambda n: n == side+"_wrist_cable")
            gaps.append(gap)
        results[tag] = min(gaps) < margin
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("data/experiments"))
    parser.add_argument("--preview", type=Path, help="Archived environment-recheck.json")
    parser.add_argument("--margin", type=float, default=.015)
    args = parser.parse_args()
    controller = SimpleNamespace(mapper=HeadRGBDMapper())
    result = frames(args.root, controller, args.margin)
    result["margin_m"] = args.margin
    if args.preview:
        result["approach_cable_conflict"] = approach(args.preview, controller, args.margin)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
