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


def color_mask(image, color):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(image.shape[:2], np.uint8)
    for lo, hi in HUES[color]:
        mask |= cv2.inRange(hsv, (lo, 64, 55), (hi, 255, 255))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def proposals(image, color):
    """Propose boxes around liquid regions, extending upwards for the clear neck."""
    mask = color_mask(image, color)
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


def partial_neighbors(image, uv, xyz, mapper, pose, support, color):
    """Match a narrow liquid strip to a distinct rear cap in this frame only."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    _, labels, stats, _ = cv2.connectedComponentsWithStats(color_mask(image, color))
    strips = [(i, w, h, area) for i, (_, _, w, h, area) in enumerate(stats) if i
              and w >= 12 and 2*w <= h <= 4*w and area >= max(200, .32*w*h)]
    if not strips:
        return
    x, y, z = xyz.T
    high = ((x > .4) & (x < 1.) & (abs(y) < .19) &
            (z > support+.104) & (z < support+.155))
    points, pixels = xyz[high], uv[high]
    if len(points) < 24:
        return
    tree = cKDTree(points)
    count, groups = connected_components(tree.sparse_distance_matrix(tree, .019), directed=False)
    caps = []
    for i in range(count):
        pts, pix = points[groups == i], pixels[groups == i]
        if len(pts) < 12:
            continue
        span = np.ptp(pts, axis=0)
        if not (.020 <= span[1] <= .061 and span[0] <= .061 and span[2] <= .045):
            continue
        # Fit the cap alone. The front bottle in the same RGB box must not
        # contribute to the height or the axis of the bottle behind it.
        top = np.percentile(pts[:, 2], 96)
        surface = pts[pts[:, 2] >= top-.012]
        if not .115 <= top-support <= .138 or len(surface) < 8:
            continue
        center = surface[:, :2].mean(axis=0)
        ray = center - [.16, 0.]
        center += .008 * ray / np.linalg.norm(ray)  # Same visible-cap correction as fit_bottle_in_bbox.
        caps.append((center, top, len(pts), pix))

    # Project the lower body, allowing one measured depth sample at its edge.
    angles = np.linspace(0, 2*np.pi, 32, endpoint=False)
    circle = .0305*np.column_stack((np.cos(angles), np.sin(angles)))
    for center, top, samples, pix in caps:
        u = np.median(pix[:, 0])
        if not any(center[0]-other[0] > .08 and abs(np.median(front[:, 0])-u) < np.ptp(pix[:, 0])
                   for other, _, _, front in caps):
            continue
        cylinder = np.vstack([np.c_[center+circle, np.full(len(circle), h)]
                              for h in (support, support+.65*(top-support))])
        projected = mapper.project_base_to_rgb(cylinder, *pose)
        hull = cv2.convexHull(np.rint(projected).astype(np.int32))
        area_mask = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(area_mask, hull, 1)
        pitch = max(1, round(mapper.K_rgb[0,0]/mapper.K_depth[0,0]))
        area_mask = cv2.dilate(area_mask, np.ones((2*pitch+1, 2*pitch+1), np.uint8))
        box = [int(projected[:,0].min()), int(pix[:,1].min()),
               int(projected[:,0].max())+1, int(projected[:,1].max())+1]
        for i, w, h, area in strips:
            if (h < .3*(box[3]-box[1]) or w > .65*(box[2]-box[0])
                    or np.count_nonzero(area_mask[labels == i]) < .75*area):
                continue
            yield dict(center_xy_m=center.tolist(), support_z_m=float(support), top_z_m=float(top),
                       height_m=float(top-support), radius_m=.0305, rgbd_samples=samples,
                       bbox_xyxy=box, partial_neighbor=True)


def registered_cloud(image, depth, state, mapper):
    depth_info = json.loads((mapper.calib_dir/"depth-info.json").read_text())
    if depth.shape != (depth_info["height"], depth_info["width"]):
        raise ValueError("Depth dimensions do not match calibration")
    if image.shape[:2] != (mapper.rgb_h, mapper.rgb_w) or depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError("Expected calibrated head RGB and uint16 millimetre depth")
    pose = (state["lift_m"], *state["head_pitch_yaw_rad"])
    uv, xyz, _ = mapper.depth_cloud_in_base(depth, *pose)
    return pose, uv, xyz


def localize(image, depth, state, support, color, bbox=None, calibration=None, *, accept=None,
             partial_neighbor=False):
    mapper = HeadRGBDMapper(calibration) if calibration else HeadRGBDMapper()
    pose, uv, xyz = registered_cloud(image, depth, state, mapper)
    return localize_registered(image, mapper, pose, uv, xyz, support, color, bbox,
                               accept=accept, partial_neighbor=partial_neighbor)


def localize_registered(image, mapper, pose, uv, xyz, support, color, bbox=None, *, accept=None,
                        partial_neighbor=False):
    """Share the registration of one RGB-D capture across same-frame color fits."""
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
                floor = intersect_pixel_with_z_plane(mapper, (box[0]+box[2])/2, box[3],
                                                     support, *pose)
                cap = mapper.project_base_to_rgb(floor + [0, 0, .138], *pose)[0]
                box[1] = max(0, min(box[1], round(cap[1] - .18*(box[2]-box[0]))))
            fit = fit_bottle_in_bbox(uv, xyz, box, image, support)
        except ValueError:
            continue
        # A background patch can overlap unrelated points. The projected bottle
        # foot must lie inside the observed box (allow perspective at its edges).
        foot = mapper.project_base_to_rgb([*fit["center_xy_m"], support], *pose)[0]
        if not (box[0] <= foot[0] <= box[2] and box[1] <= foot[1] <= box[3]):
            continue
        if (.09 <= fit["top_z_m"] - support <= .155
                and (accept is None or accept(fit))):
            fits.append(fit)
    if not fits and partial_neighbor and color in ("yellow", "blue", "red"):
        for fit in partial_neighbors(image, uv, xyz, mapper, pose, support, color):
            if accept is None or accept(fit):
                fits.append(fit)
    if len(fits) != 1:
        raise ValueError(f"{len(fits)} plausible {color} bottles. Select one with --target manual --bbox.")
    fit = fits[0]
    return {k: fit[k] for k in ("center_xy_m", "support_z_m", "height_m", "radius_m",
                                "bbox_xyxy", "rgbd_samples", "top_z_m", "partial_neighbor") if k in fit}
