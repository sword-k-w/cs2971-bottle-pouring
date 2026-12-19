"""Select an upright bottle in registered RGB-D. Pixels are xyxy, upper bound exclusive."""
import json

import cv2
import numpy as np

if __package__.startswith("exp."):
    from ..grasp.x1_real_kinematics import HeadRGBDMapper
else:
    from grasp.x1_real_kinematics import HeadRGBDMapper
from .x1_scene_perception import fit_bottle_in_bbox, intersect_pixel_with_z_plane

HUES = {"green": [(39, 89)], "yellow": [(18, 38)], "blue": [(90, 135)],
        "red": [(0, 11), (168, 179)]}


def proposals(image, color):
    """Propose boxes around liquid regions, extending upwards for the clear neck."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(image.shape[:2], np.uint8)
    for lo, hi in HUES[color]:
        mask |= cv2.inRange(hsv, (lo, 64, 55), (hi, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if w < 20 or not .32 < h/w < 2 or area < .32*w*h:
            continue
        width = max(w, .8*h)
        cx = x + w/2
        # Leave room for the clear cap above the liquid. Cropping its top
        # biases the depth fit toward the front wall of the bottle.
        top = round(y+h-2.16*width)
        box = [round(cx-.58*width), top, round(cx+.58*width), round(y+h+.09*width)]
        if box[0] >= 0 and top >= 0 and box[2] <= image.shape[1] and box[3] <= image.shape[0]:
            yield box


def localize(image, depth, state, support, color, bbox=None, calibration=None, *, accept=None):
    mapper = HeadRGBDMapper(calibration) if calibration else HeadRGBDMapper()
    depth_info = json.loads((mapper.calib_dir/"depth-info.json").read_text())
    if depth.shape != (depth_info["height"], depth_info["width"]):
        raise ValueError("Depth dimensions do not match calibration")
    if image.shape[:2] != (mapper.rgb_h, mapper.rgb_w) or depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError("Expected calibrated head RGB and uint16 millimetre depth")
    uv, xyz, _ = mapper.depth_cloud_in_base(depth, state["lift_m"], *state["head_pitch_yaw_rad"])
    if color == "manual":
        if not bbox or len(bbox) != 4 or not all(type(n) is int for n in bbox):
            raise ValueError("Manual selection requires four integer pixels")
        x, y, r, b = bbox
        if not (0 <= x < r <= mapper.rgb_w and 0 <= y < b <= mapper.rgb_h):
            raise ValueError("Box outside head RGB")
        boxes = [bbox]
    else:
        if bbox is not None:
            raise ValueError("Use target=manual for a pixel box")
        boxes = proposals(image, color)
    fits = []
    for box in boxes:
        try:
            if color != "manual":
                # Partial fills can underestimate width. Include the projected neck
                # using the same nominal height range as fit_bottle_in_bbox.
                pose = (state["lift_m"], *state["head_pitch_yaw_rad"])
                floor = intersect_pixel_with_z_plane(mapper, (box[0]+box[2])/2, box[3],
                                                     support, *pose)
                cap = mapper.project_base_to_rgb(floor + [0, 0, .138], *pose)[0]
                box[1] = max(0, min(box[1], round(cap[1] - .18*(box[2]-box[0]))))
            fit = fit_bottle_in_bbox(uv, xyz, box, image, support)
        except ValueError:
            continue
        # A background patch can overlap unrelated points. The projected bottle
        # foot must lie inside the observed box (allow perspective at its edges).
        foot = mapper.project_base_to_rgb([*fit["center_xy_m"], support],
                                          state["lift_m"], *state["head_pitch_yaw_rad"])[0]
        if not (box[0] <= foot[0] <= box[2] and box[1] <= foot[1] <= box[3]):
            continue
        if (.09 <= fit["top_z_m"] - support <= .155
                and (accept is None or accept(fit))):
            fits.append(fit)
    if len(fits) != 1:
        raise ValueError(f"{len(fits)} plausible {color} bottles. Select one with --target manual --bbox.")
    fit = fits[0]
    return {k: fit[k] for k in ("center_xy_m", "support_z_m", "height_m", "radius_m",
                                "bbox_xyxy", "rgbd_samples", "top_z_m")}
