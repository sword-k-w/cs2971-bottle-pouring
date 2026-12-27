"""Offline wrist surface candidates from reviewed RGB polygons and registered depth.

All positions are in the corresponding gripper base frame, in metres. A PLY
represents visible surfaces at one jaw opening, never a solid or a live mask.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from grasp.x1_real_kinematics import HeadRGBDMapper
from safety.official_enclosures import enclosures, frames

SIDES = ("left", "right")


def observe(folder, mapper):
    body = json.loads((folder/"body_state.json").read_text())
    color = cv2.imread(str(folder/"head_rgb.jpg"))
    depth = cv2.imread(str(folder/"head_depth.png"), cv2.IMREAD_UNCHANGED)
    info = json.loads((mapper.calib_dir/"depth-info.json").read_text())
    if (depth is None or depth.dtype != np.uint16 or depth.shape != (info["height"], info["width"])
            or color is None or color.shape[:2] != (mapper.rgb_h, mapper.rgb_w)):
        raise ValueError(f"Missing or uncalibrated RGB-D in {folder}")
    uv, xyz, _ = mapper.depth_cloud_in_base(depth, body["lift_m"], *body["head_pitch_yaw_rad"])
    u, v = np.rint(uv).astype(int).T
    u, v = u.clip(0, mapper.rgb_w-1), v.clip(0, mapper.rgb_h-1)
    balls, boxes = enclosures(body)
    # Reproduce the default rigid self mask only for labelling and evaluation.
    inside = np.zeros(len(xyz), bool)
    for c, half, _, rot in boxes:
        inside |= np.all(np.abs((xyz-c) @ rot) <= half+.008, axis=1)
    overlap = {}
    for side in SIDES:
        in_cable = np.zeros(len(xyz), bool)
        for center, radius, name in balls:
            if name == side+"_wrist_cable":
                in_cable |= np.linalg.norm(xyz-center, axis=1) < radius
        overlap[side] = xyz[~inside & in_cable]
    return dict(depth_id=hashlib.sha256(depth.tobytes()).hexdigest(), body=body, xyz=xyz,
                inside=inside, overlap=overlap, boxes=boxes, color=color, depth=depth, u=u, v=v)


def read_frame(folder, regions, mapper):
    obs = observe(folder, mapper)
    body, xyz, color = obs["body"], obs["xyz"], obs["color"]
    u, v = obs["u"], obs["v"]
    transforms = frames(body)
    frame = dict(depth_id=obs["depth_id"], body=body)
    for side in SIDES:
        poly = np.asarray(regions[side], dtype=np.int32)
        if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or np.any(poly < 0) or np.any(
                poly >= [mapper.rgb_w, mapper.rgb_h]):
            raise ValueError(f"Invalid {side} image polygon")
        mask = cv2.fillPoly(np.zeros(color.shape[:2], np.uint8), [poly], 1)
        t = transforms[side+"_arm_gripper_base_link"]
        local = (xyz-t[:3, 3]) @ t[:3, :3]
        near = np.zeros(len(xyz), bool)
        # Broad search region only. Exclude the tabletop behind the silhouette.
        for c, half, link, rot in obs["boxes"]:
            if link.startswith((side+"_arm_gripper", side+"_arm_link5_")):
                delta = np.maximum(np.abs((xyz-c) @ rot)-half, 0.)
                near |= np.linalg.norm(delta, axis=1) <= .050
        selected = (mask[v, u] == 1) & near
        if not selected.any():
            raise ValueError(f"No {side} wrist samples in {folder}")
        overlap = (obs["overlap"][side]-t[:3, 3]) @ t[:3, :3]
        frame[side] = dict(points=local[selected], rgb=color[v[selected], u[selected], ::-1],
                           residual=~obs["inside"][selected], overlap=overlap, transform=t,
                           grip=body["grip_"+side+"_rad"])
    return frame


def fuse(rows, voxel=.003, agreement=.005):
    """One vote per distinct input frame, irrespective of pixel density."""
    if len(rows) < 2 or np.ptp([r["grip"] for r in rows]) > .01:
        raise ValueError("Need repeated observations at a matching jaw opening")
    points = np.vstack([r["points"] for r in rows])
    trees = [cKDTree(r["points"]) for r in rows]
    supported = np.sum([tree.query(points)[0] <= agreement for tree in trees], axis=0)
    keep = supported >= len(rows)//2+1
    if not keep.any():
        raise ValueError("No repeatable wrist surface")
    # Preserve original samples rather than averaging across depth discontinuities.
    cells = np.floor(points[keep]/voxel).astype(int)
    order = np.argsort(-supported[keep], kind="stable")
    _, index = np.unique(cells[order], axis=0, return_index=True)
    pick = np.flatnonzero(keep)[order[index]]
    return dict(xyz=points[pick], rgb=np.vstack([r["rgb"] for r in rows])[pick],
                votes=supported[pick], residual=np.concatenate([r["residual"] for r in rows])[pick])


def evaluate(cloud, row, reference):
    if abs(row["grip"]-reference["grip"]) > .01:
        raise ValueError("Validation requires a matching jaw opening")

    def metrics(distances):
        if not len(distances):
            return dict(n=0)
        return dict(n=len(distances), within_5mm=int(np.sum(distances <= .005)),
                    median_mm=round(float(np.median(distances)*1000), 3),
                    p95_mm=round(float(np.percentile(distances, 95)*1000), 3))
    tree = cKDTree(cloud["xyz"])
    t, old = row["transform"], reference["transform"]
    world = row["overlap"] @ t[:3, :3].T+t[:3, 3]
    fixed = (world-old[:3, 3]) @ old[:3, :3]
    return dict(visible=metrics(tree.query(row["points"])[0]),
                overlap=metrics(tree.query(row["overlap"])[0]),
                overlap_without_pose_update=metrics(tree.query(fixed)[0]),
                flange_displacement_mm=round(float(np.linalg.norm(t[:3, 3]-old[:3, 3])*1000), 2))


def write_ply(path, cloud):
    with path.open("w") as file:
        print("ply\nformat ascii 1.0\ncomment offline observed surface only; metres", file=file)
        print("element vertex", len(cloud["xyz"]), file=file)
        for prop in ("float x", "float y", "float z", "uchar red", "uchar green", "uchar blue",
                     "int votes", "uchar residual"):
            print("property", prop, file=file)
        print("end_header", file=file)
        np.savetxt(file, np.c_[cloud["xyz"], cloud["rgb"], cloud["votes"], cloud["residual"]],
                   fmt="%.6f %.6f %.6f %d %d %d %d %d")


def training_frames(manifest, mapper):
    spec = json.loads(manifest.read_text())
    observations = [read_frame(manifest.parent/name, spec["regions"], mapper) for name in spec["build"]]
    if len(observations) < 3:
        raise ValueError("At least three distinct frames needed for holdout evaluation")
    if len({r["depth_id"] for r in observations}) != len(observations):
        raise ValueError("Duplicate depth frame")
    return spec, observations


def build(manifest, output):
    mapper = HeadRGBDMapper()
    spec, observations = training_frames(manifest, mapper)
    check = spec.get("validation")
    extra = read_frame(manifest.parent/check["folder"], check["regions"], mapper) if check else None
    if extra and extra["depth_id"] in {r["depth_id"] for r in observations}:
        raise ValueError("Duplicate depth frame")
    report = dict(scope="Offline wrist surface candidates only. Distances measure repeatability, not self identity or safe clearance.",
                  frame_count=len(observations), voxel_mm=3, agreement_mm=5,
                  residual="Point outside default rigid mask. May include cables, accessories, registration errors or clutter.")
    clouds = {}
    for side in SIDES:
        rows = [frame[side] for frame in observations]
        clouds[side] = cloud = fuse(rows)
        result = report[side] = dict(frame=side+"_arm_gripper_base_link", vertices=len(cloud["xyz"]),
            residual=int(cloud["residual"].sum()), grip_rad=rows[0]["grip"],
            last_frame_held_out=evaluate(fuse(rows[:-1]), rows[-1], rows[0]))
        if extra:
            result["independent_frame"] = evaluate(cloud, extra[side], rows[0])
    output.mkdir(parents=True, exist_ok=False)
    for side, cloud in clouds.items():
        write_ply(output/(side+".ply"), cloud)
    (output/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.manifest, args.output), indent=2))
