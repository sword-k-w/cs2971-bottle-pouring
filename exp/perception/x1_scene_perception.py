"""Scene perception and 3D localization for real Quantum X1 Pro bottle grasping."""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares

if __package__.startswith("exp."):
    from ..grasp.x1_real_kinematics import (
        HeadRGBDMapper, head_optical_tfs,
        check_arm_safety,
        gripper_keypoints_in_base,
        pinch_pose,
        solve_arm_ik,
    )
else:
    from grasp.x1_real_kinematics import (
        HeadRGBDMapper, head_optical_tfs,
        check_arm_safety,
        gripper_keypoints_in_base,
        pinch_pose,
        solve_arm_ik,
    )


def fit_bottle_in_bbox(
    uv_rgb: np.ndarray,
    xyz_base: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    head_bgr: np.ndarray,
    support_z: float,
    nominal_radius: float = 0.0305,
    camera_xy_base: np.ndarray | None = None,
) -> dict:
    """Estimate 3D upright bottle center (x, y), bottom_z, top_z, height_m from a 2D RGB bounding box + RGB-D cloud."""
    x0, y0, x1, y1 = bbox_xyxy
    in_box = (
        (uv_rgb[:, 0] >= x0 - 4)
        & (uv_rgb[:, 0] <= x1 + 4)
        & (uv_rgb[:, 1] >= y0 - 4)
        & (uv_rgb[:, 1] <= y1 + 4)
    )
    pts = xyz_base[in_box]
    uvs = uv_rgb[in_box]
    # Keep points above support floor and within reasonable bottle height (+155mm)
    above = (pts[:, 2] > support_z + 0.014) & (pts[:, 2] < support_z + 0.155) & (pts[:, 0] > 0.30) & (pts[:, 0] < 1.15)
    pts = pts[above]
    uvs = uvs[above]
    if len(pts) < 6:
        raise ValueError(f"Insufficient RGB-D points ({len(pts)}) inside bbox {bbox_xyxy}")

    # Upper cap/rim points (top 35% of bbox) have translucent white plastic with much less depth penetration than clear wall!
    cap_band = uvs[:, 1] <= (y0 + 0.36 * (y1 - y0))
    cap_pts = pts[cap_band] if np.count_nonzero(cap_band) >= 4 else pts[pts[:, 2] >= np.percentile(pts[:, 2], 70)]

    # Use camera viewing ray to offset front-surface reflection to cylinder axis
    cam_xy = np.array([0.16, 0.0]) if camera_xy_base is None else np.asarray(camera_xy_base[:2], dtype=float)
    front_xy = np.median(cap_pts[:, :2], axis=0)
    ray = front_xy - cam_xy
    ray_unit = ray / max(1e-6, float(np.linalg.norm(ray)))

    # Cap radius is ~22.5mm, body radius is ~30.5mm. Note top surface of flat cap is already centered near axis,
    # whereas front wall of cap is ~22mm closer. Check Z spread of cap_pts:
    top_z = float(np.percentile(pts[:, 2], 96))
    near_top = cap_pts[cap_pts[:, 2] >= top_z - 0.012]
    if len(near_top) >= 4:
        # Flat top of screw cap directly samples around the bottle centerline!
        # Account for front-biased visibility by adding a small +8mm ray correction.
        center_xy = np.median(near_top[:, :2], axis=0) + 0.008 * ray_unit
        method = "cap_top_surface"
    else:
        center_xy = front_xy + 0.022 * ray_unit
        method = "cap_front_offset"

    # Cross-check lateral (Y) coordinate using precise 2D RGB bbox horizontal center + depth!
    u_mid = 0.5 * (x0 + x1)
    v_mid = 0.5 * (y0 + y1)
    dist_m = float(np.linalg.norm(center_xy - cam_xy))
    height_m = float(np.clip(top_z - support_z, 0.115, 0.138))

    return {
        "center_xy_m": center_xy.tolist(),
        "support_z_m": float(support_z),
        "top_z_m": top_z,
        "height_m": height_m,
        "two_fifths_z_m": float(support_z + 0.40 * height_m),
        "upper_grasp_z_m": float(support_z + 0.62 * height_m),
        "radius_m": nominal_radius,
        "rgbd_samples": int(len(pts)),
        "cap_samples": int(len(cap_pts)),
        "method": method,
        "bbox_xyxy": list(bbox_xyxy),
        "bbox_center_uv": [u_mid, v_mid],
        "cam_horizontal_dist_m": dist_m,
    }


def intersect_pixel_with_z_plane(
    mapper: HeadRGBDMapper,
    u: float,
    v: float,
    target_z_base: float,
    lift_m: float,
    head_pitch_rad: float,
    head_yaw_rad: float,
) -> np.ndarray:
    uv = np.array([[[float(u), float(v)]]], dtype=float)
    xy_norm = cv2.undistortPoints(uv, mapper.K_rgb, mapper.D_rgb).reshape(2)
    ray_opt = np.array([xy_norm[0], xy_norm[1], 1.0], dtype=float)
    T_bc, _, _ = head_optical_tfs(lift_m, head_pitch_rad, head_yaw_rad, mapper.calib_dir)
    cam_origin = T_bc[:3, 3]
    ray_base = T_bc[:3, :3] @ ray_opt
    if abs(ray_base[2]) < 1e-6:
        raise ValueError("Ray nearly parallel to plane")
    s = (target_z_base - cam_origin[2]) / ray_base[2]
    if s <= 0:
        raise ValueError("Intersection behind camera")
    return cam_origin + s * ray_base


def analyze_tabletop_and_staging(
    mapper: HeadRGBDMapper,
    head_bgr: np.ndarray,
    depth_mm: np.ndarray,
    state: dict,
    yellow_bbox_xyxy: tuple[int, int, int, int],
    other_bboxes: dict[str, tuple[int, int, int, int]] | None = None,
) -> dict:
    lift_m = float(state["lift"]["position"])
    hp = float(state["head"]["pitch"])
    hy = float(state["head"]["yaw"])
    q_left = np.asarray(state["left_arm"]["joint_states"]["position"], dtype=float)
    q_right = np.asarray(state["right_arm"]["joint_states"]["position"], dtype=float)
    g_left = float(state["left_gripper"]["position"])
    g_right = float(state["right_gripper"]["position"])

    uv_rgb, xyz_base, _ = mapper.depth_cloud_in_base(depth_mm, lift_m, hp, hy)

    u_int = np.clip(np.rint(uv_rgb[:, 0]).astype(int), 0, mapper.rgb_w - 1)
    v_int = np.clip(np.rint(uv_rgb[:, 1]).astype(int), 0, mapper.rgb_h - 1)
    colors = head_bgr[v_int, u_int].astype(int)
    white_mask = (colors.min(axis=1) > 135) & ((colors.max(axis=1) - colors.min(axis=1)) < 35)
    near_table = white_mask & (xyz_base[:, 0] > 0.38) & (xyz_base[:, 0] < 0.85) & (xyz_base[:, 2] > 0.70) & (xyz_base[:, 2] < 0.82)
    front_bare = near_table & (xyz_base[:, 0] < 0.50) & (np.abs(xyz_base[:, 1]) < 0.22)
    if np.count_nonzero(front_bare) >= 20:
        table_z = float(np.median(xyz_base[front_bare, 2]))
    else:
        table_z = float(np.percentile(xyz_base[near_table, 2], 25))

    tray_in = white_mask & (xyz_base[:, 0] > 0.55) & (xyz_base[:, 0] < 0.78) & (np.abs(xyz_base[:, 1]) < 0.14) & (xyz_base[:, 2] > table_z - 0.005) & (xyz_base[:, 2] < table_z + 0.020)
    tray_floor_z = float(np.median(xyz_base[tray_in, 2])) if np.count_nonzero(tray_in) >= 15 else table_z + 0.004

    yellow = fit_bottle_in_bbox(uv_rgb, xyz_base, yellow_bbox_xyxy, head_bgr, tray_floor_z)
    x0, y0, x1, y1 = yellow_bbox_xyxy
    u_mid = 0.5 * (x0 + x1)
    ray_cap_xy = intersect_pixel_with_z_plane(mapper, u_mid, y0 + 0.12 * (y1 - y0), yellow["top_z_m"] - 0.006, lift_m, hp, hy)[:2]
    ray_bot_xy = intersect_pixel_with_z_plane(mapper, u_mid, y1 - 0.06 * (y1 - y0), tray_floor_z + 0.010, lift_m, hp, hy)[:2]
    fused_xy = 0.50 * np.asarray(yellow["center_xy_m"]) + 0.30 * ray_cap_xy + 0.20 * ray_bot_xy
    yellow["rgbd_raw_xy_m"] = yellow["center_xy_m"]
    yellow["ray_cap_xy_m"] = ray_cap_xy.tolist()
    yellow["ray_bottom_xy_m"] = ray_bot_xy.tolist()
    yellow["center_xy_m"] = fused_xy.tolist()

    others_3d = {}
    if other_bboxes:
        for name, box in other_bboxes.items():
            try:
                info = fit_bottle_in_bbox(uv_rgb, xyz_base, box, head_bgr, tray_floor_z)
                bx0, by0, bx1, by1 = box
                rc = intersect_pixel_with_z_plane(mapper, 0.5 * (bx0 + bx1), by0 + 0.12 * (by1 - by0), info["top_z_m"] - 0.006, lift_m, hp, hy)[:2]
                info["center_xy_m"] = (0.5 * np.asarray(info["center_xy_m"]) + 0.5 * rc).tolist()
                others_3d[name] = info
            except Exception as exc:
                others_3d[name] = {"error": str(exc), "bbox_xyxy": list(box)}

    H = yellow["height_m"]
    two_fifths_offset = 0.40 * H
    # Mask out the robot's own parked left and right grippers from the static obstacle depth cloud
    k_l = gripper_keypoints_in_base("left", q_left, lift_m, g_left)["pinch"]
    k_r = gripper_keypoints_in_base("right", q_right, lift_m, g_right)["pinch"]
    not_self = (np.linalg.norm(xyz_base - k_l, axis=1) > 0.14) & (np.linalg.norm(xyz_base - k_r, axis=1) > 0.14)
    scene_xyz = xyz_base[not_self]

    staging_candidates = []
    grid_xy = [
        (sx, sy)
        for sx in (0.55, 0.58, 0.61, 0.64, 0.67)
        for sy in (0.28, 0.30, 0.32, 0.34)
    ]
    for sx, sy in grid_xy:
        cand_xy = np.array([sx, sy])
        d_xy = np.linalg.norm(scene_xyz[:, :2] - cand_xy, axis=1)
        support_pts = np.count_nonzero((d_xy < 0.055) & (np.abs(scene_xyz[:, 2] - table_z) < 0.016))
        raised_pts = np.count_nonzero((d_xy < 0.070) & (scene_xyz[:, 2] > table_z + 0.020))
        if support_pts < 5 or raised_pts > 4:
            continue
        goal_2_5 = np.array([sx, sy, table_z + two_fifths_offset])
        found = False
        for lift_reg in (lift_m, 0.355, 0.340):
            if found:
                break
            for yaw_deg in (-15.0, -25.0, 0.0, -35.0, 12.0, -45.0):
                q_low, _ = solve_arm_ik("left", goal_2_5, pitch_deg=0.0, yaw_deg=yaw_deg, lift_m=lift_reg, roll_deg=0.0)
                if q_low is None:
                    continue
                ok_low, _, safety_low = check_arm_safety("left", q_low, lift_reg, 1.35, table_z, min_table_clearance_m=0.010)
                if not ok_low:
                    continue
                q_high, _ = solve_arm_ik("left", goal_2_5 + [0, 0, 0.12], pitch_deg=0.0, yaw_deg=yaw_deg, lift_m=lift_reg, seed_q=q_low, roll_deg=0.0)
                if q_high is None:
                    continue
                ok_high, _, _ = check_arm_safety("left", q_high, lift_reg, 1.35, table_z, min_table_clearance_m=0.015)
                if not ok_high:
                    continue
                q_place, _ = solve_arm_ik("left", np.array([sx, sy, table_z + 0.62 * H]), pitch_deg=32.0, yaw_deg=-10.0, lift_m=lift_m)
                if q_place is None:
                    continue
                ok_place, _, _ = check_arm_safety("left", q_place, lift_m, 0.45, table_z, min_table_clearance_m=0.010)
                if not ok_place:
                    continue
                staging_candidates.append({
                    "xy_m": [sx, sy],
                    "surface_z_m": table_z,
                    "regrasp_lift_m": round(float(lift_reg), 4),
                    "two_fifths_grasp_z_m": float(goal_2_5[2]),
                    "two_fifths_above_bottom_m": float(two_fifths_offset),
                    "level_yaw_deg": yaw_deg,
                    "support_pts": int(support_pts),
                    "raised_pts": int(raised_pts),
                    "hand_table_gap_m": safety_low["min_table_gap_m"],
                    "body_gap_m": safety_low["min_body_gap_m"],
                    "q_level_grasp": np.round(q_low, 5).tolist(),
                    "q_level_above": np.round(q_high, 5).tolist(),
                })
                found = True
                break

    staging_candidates.sort(
        key=lambda c: (-min(c["hand_table_gap_m"], 0.030), -min(c["body_gap_m"], 0.055), abs(c["xy_m"][0] - 0.50) + abs(c["xy_m"][1] - 0.20))
    )

    vis = head_bgr.copy()
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 230, 255), 2)
    p_bot_uv = mapper.project_base_to_rgb(np.array([[*fused_xy, tray_floor_z]]), lift_m, hp, hy)[0].astype(int)
    p_top_uv = mapper.project_base_to_rgb(np.array([[*fused_xy, yellow["top_z_m"]]]), lift_m, hp, hy)[0].astype(int)
    cv2.drawMarker(vis, tuple(p_bot_uv), (0, 165, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.drawMarker(vis, tuple(p_top_uv), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 16, 2)

    for side, q_arm, g_arm, col in (("left", q_left, g_left, (255, 200, 50)), ("right", q_right, g_right, (200, 120, 255))):
        kpts = gripper_keypoints_in_base(side, q_arm, lift_m, g_arm)
        for kname in ("flange", "pinch", "left_tip", "right_tip"):
            uv_k = mapper.project_base_to_rgb(kpts[kname], lift_m, hp, hy)[0].astype(int)
            if 0 <= uv_k[0] < mapper.rgb_w and 0 <= uv_k[1] < mapper.rgb_h:
                cv2.circle(vis, tuple(uv_k), 5, col, -1)
                cv2.putText(vis, f"{side[0]}_{kname}", (uv_k[0] + 6, uv_k[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

    if staging_candidates:
        best_st = staging_candidates[0]
        sx, sy = best_st["xy_m"]
        ring = np.array([[sx + 0.032 * np.cos(a), sy + 0.032 * np.sin(a), table_z] for a in np.linspace(0, 2 * np.pi, 25)])
        ring_uv = mapper.project_base_to_rgb(ring, lift_m, hp, hy).astype(np.int32)
        cv2.polylines(vis, [ring_uv], True, (50, 240, 80), 2, cv2.LINE_AA)
        st_uv = mapper.project_base_to_rgb(np.array([[sx, sy, best_st["two_fifths_grasp_z_m"]]]), lift_m, hp, hy)[0].astype(int)
        cv2.drawMarker(vis, tuple(st_uv), (50, 255, 50), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(vis, f"STAGE ({sx:.2f},{sy:.2f})", (st_uv[0] - 45, st_uv[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 255, 50), 2)

    return {
        "lift_m": lift_m,
        "head_pitch_yaw_rad": [hp, hy],
        "table_z_m": table_z,
        "tray_floor_z_m": tray_floor_z,
        "yellow_bottle": yellow,
        "other_bottles": others_3d,
        "staging_candidates": staging_candidates[:6],
        "annotated_bgr": vis,
    }


def refine_yellow_bbox(head_bgr: np.ndarray, fallback_xyxy: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    try:
        from .detect_yellow_bottle import detect_bottle
        det = detect_bottle(head_bgr)
        if det is not None:
            contour, _ = det
            x, y, w, h = cv2.boundingRect(contour)
            return (int(x), int(y), int(x + w), int(y + h))
    except Exception:
        pass
    return fallback_xyxy


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--yellow-bbox", default="445,402,536,560")
    args = ap.parse_args()
    folder = args.folder
    state = json.loads((folder / "state.json").read_text())
    rgb_path = folder / "cams" / "head_rgb_001.jpg"
    depth_path = folder / "cams" / "head_depth_001.png"
    if not rgb_path.exists():
        rgb_path = folder / "head_rgb.jpg"
        depth_path = folder / "head_depth.png"
    head_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth_mm = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    raw_box = tuple(int(v) for v in args.yellow_bbox.split(","))
    ybox = refine_yellow_bbox(head_bgr, raw_box)
    others = {
        "green": (472, 312, 548, 446),
        "red": (726, 396, 814, 554),
        "blue": (708, 300, 778, 434),
    }
    mapper = HeadRGBDMapper()
    res = analyze_tabletop_and_staging(mapper, head_bgr, depth_mm, state, ybox, others)
    vis = res.pop("annotated_bgr")
    cv2.imwrite(str(folder / "scene_plan.jpg"), vis)
    (folder / "scene_plan.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))

