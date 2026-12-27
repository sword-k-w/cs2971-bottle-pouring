"""Compare articulated, flange-only and chassis-fixed wrist predictions. No mask output."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from diagnostics.wrist_cloud import SIDES, fuse, observe, training_frames
from grasp.x1_real_kinematics import HeadRGBDMapper, head_optical_tfs
from safety.official_enclosures import enclosures, frames

NEAR = .005


def transform(xyz, old, new):
    return ((xyz-old[:3, 3]) @ old[:3, :3]) @ new[:3, :3].T + new[:3, 3]


def attach(cloud, side, body):
    """Nearest rigid box is a motion hypothesis only, including on flexible parts."""
    base = side+"_arm_gripper_base_link"
    old = frames(body)
    points = cloud["xyz"] @ old[base][:3, :3].T + old[base][:3, 3]
    distances = {}
    for c, half, label, rot in enclosures(body)[1]:
        if label.startswith((side+"_arm_gripper", side+"_arm_link5_")):
            distances[label.rsplit("_", 1)[0]] = np.linalg.norm(
                np.maximum(np.abs((points-c) @ rot)-half, 0.), axis=1)
    d = np.stack(list(distances.values()))
    owners = np.array(list(distances))[np.argmin(d, axis=0)]
    return dict(old=old, xyz=points, base=base, owners=owners, residual=cloud["residual"],
                ambiguous=np.diff(np.sort(d, axis=0)[:2], axis=0)[0] <= NEAR)


def predict(model, current):
    xyz, old, base = model["xyz"], model["old"], model["base"]
    rigid = transform(xyz, old[base], current[base])
    moved = np.empty_like(xyz)
    for link in np.unique(model["owners"]):
        selected = model["owners"] == link
        moved[selected] = transform(xyz[selected], old[link], current[link])
    return moved, rigid


def depth_evidence(points, obs, mapper):
    """Nearest depth pixel along each predicted ray. Foreground can hide the wrist."""
    b, depth = obs["body"], obs["depth"]
    _, t, _ = head_optical_tfs(b["lift_m"], *b["head_pitch_yaw_rad"], mapper.calib_dir)
    p = (points-t[:3, 3]) @ t[:3, :3]
    p = p[(p[:, 2] > .15) & (p[:, 2] < 2.5)]
    if not len(p):
        return dict(n=len(points), outside=len(points))
    uv, _ = cv2.projectPoints(p, np.zeros(3), np.zeros(3), mapper.K_depth, mapper.D_depth)
    u, v = np.rint(uv.reshape(-1, 2)).astype(int).T
    keep = (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
    z = depth[v[keep], u[keep]] * .001
    valid = (z > .15) & (z < 2.5)
    err = z[valid]-p[keep, 2][valid]
    return dict(n=len(points), outside=len(points)-len(z), missing=len(z)-len(err),
                nearer=int((err < -NEAR).sum()), consistent=int((abs(err) <= NEAR).sum()),
                farther=int((err > NEAR).sum()))


def compare(model, current, tree, overlap):
    fixed = model["xyz"]
    moved, rigid = predict(model, current)
    matches = {k: tree.query(p)[0] <= NEAR for k, p in
               (("articulated", moved), ("flange_only", rigid), ("chassis_fixed", fixed))}

    def counts(mask):
        return dict(n=int(mask.sum()), **{k: int(v[mask].sum()) for k, v in matches.items()})

    # No inferred visibility. Missing returns and occlusions count as unsupported.
    separated = np.linalg.norm(moved-fixed, axis=1) > 2*NEAR
    fingers = (np.linalg.norm(moved-rigid, axis=1) > 2*NEAR) & ~model["ambiguous"]
    fingers &= np.char.find(model["owners"], "_gripper_") >= 0
    reverse = {"n": len(overlap)}
    if len(overlap):
        for key, points in (("articulated", moved), ("chassis_fixed", fixed)):
            reverse[key] = int((cKDTree(points).query(overlap)[0] <= NEAR).sum())
    base = model["base"]
    return moved[model["residual"]], dict(flange_shift_mm=round(float(np.linalg.norm(
                    current[base][:3, 3]-model["old"][base][:3, 3])*1000), 2),
                all_points=counts(np.ones(len(moved), bool)), residual=counts(model["residual"]),
                separated_residual=counts(separated & model["residual"]),
                separated_fingers=counts(fingers), observed_overlap=reverse)


def audit(manifest, folders, mapper):
    _, source = training_frames(manifest, mapper)
    seen = {row["depth_id"] for row in source}
    models = {side: attach(fuse([r[side] for r in source]), side, source[0]["body"]) for side in SIDES}
    result = dict(scope="Diagnostics only. Any depth return within 5 mm can match, including clutter. "
                        "No match can mean occlusion. No self identity, mask or motion authorization.",
                  manifest=str(manifest), source_grip_rad={s: source[0][s]["grip"] for s in SIDES},
                  source_depth_ids=sorted(seen), observations=[])
    for folder in folders:
        obs = observe(folder, mapper)
        if obs["depth_id"] in seen:
            raise ValueError(f"Duplicate or training depth frame: {folder}")
        seen.add(obs["depth_id"])
        if not len(obs["xyz"]):
            raise ValueError(f"No valid depth: {folder}")
        current, tree = frames(obs["body"]), cKDTree(obs["xyz"])
        row = dict(folder=str(folder), depth_id=obs["depth_id"])
        for side in SIDES:
            residual, row[side] = compare(models[side], current, tree, obs["overlap"][side])
            row[side]["residual_depth"] = depth_evidence(residual, obs, mapper)
            row[side]["grip_rad"] = obs["body"]["grip_"+side+"_rad"]
        result["observations"].append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.manifest, args.folders, HeadRGBDMapper())
    with args.output.open("x") as out:
        print(json.dumps(report, indent=2, allow_nan=False), file=out)
