"""Compare the in-memory staged RGB-D decoder against saved preflight fits."""
from dataclasses import replace
import json
from math import dist
from pathlib import Path

import cv2
import numpy as np

from robot.feedback import Observation, SensorFrame
from robot.fixtures import sample_feedback
from robot.types import Pose
from ..grasp.x1_real_kinematics import pinch_pose
from ..staged.observations import X1Perception, inside_source


def recorded(folder):
    body = json.loads((folder/"body_state.json").read_text())
    s = sample_feedback(folder.parent.name)
    arms, grips = {}, {}
    for side in s.arms:
        q = body["q_"+side]
        pos, rot = pinch_pose(side, q, body["lift_m"])
        arms[side] = replace(s.arms[side], positions_rad=tuple(q),
                             tcp_pose=Pose(tuple(pos.tolist()), tuple(rot.as_quat().tolist())))
        grips[side] = replace(s.grippers[side], opening_rad=body[f"grip_{side}_rad"])
    pitch, yaw = body["head_pitch_yaw_rad"]
    s = replace(s, arms=arms, grippers=grips, lift=replace(s.lift, height_m=body["lift_m"]),
                head=replace(s.head, pitch_rad=pitch, yaw_rad=yaw))
    rgb = cv2.cvtColor(cv2.imread(str(folder/"head_rgb.jpg")), cv2.COLOR_BGR2RGB)
    depth = cv2.imread(str(folder/"head_depth.png"), -1).astype("<f4")/1000
    frames = {src: SensorFrame(src, src+"_optical", 0., "host_receive", "archive",
                               enc, data.shape, data.tobytes())
              for src, enc, data in [("head_rgb", "rgb8", rgb), ("head_depth", "depth_f32le_m", depth)]}
    return Observation(s.session_id, folder.parent.name, 1, 0., s, frames, "archive")


def main():
    perceive = X1Perception("archive")
    errors = []
    root = Path(__file__).parents[1]/"data/experiments"
    for path in sorted(root.glob("*/localization.json")):
        reference = json.loads(path.read_text())
        obs = recorded(path.parent/"preflight")
        corners = np.array(reference["approx_tray_corners_z_assumed_080"])[:, :2]
        cfg = dict(source_edge_m=corners[:2].ravel(), source_size_m=[
            dist(corners[0], corners[1]), dist(corners[0], corners[2])])
        for color, expected in reference["fits"].items():
            scene = perceive(obs, color, reference["support"], None,
                             accept=lambda b: inside_source(cfg, obs.state.base.odometry, b))
            b = scene.bottle
            errors.append(max(dist(b["center_xy_m"], expected["center_xy_m"]),
                              abs(b["height_m"]-expected["height_m"]),
                              abs(b["radius_m"]-expected["radius_m"])))
    if not errors:
        raise ValueError("Missing preflight records")
    print(f"fits={len(errors)} max_difference_mm={max(errors)*1000:.6f}")
    if max(errors) > .005:
        raise ValueError("Localization changed by more than 5 mm")


if __name__ == "__main__":
    main()
