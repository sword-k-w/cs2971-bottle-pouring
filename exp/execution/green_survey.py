"""Read-only RGB-D geometry for the four-bottle X1 station, in chassis metres.

Search windows describe the supported layout. No result falls back to a nominal
position. This module has no access to an SDK controller or an API client.
"""
import math
from pathlib import Path

import cv2
import numpy as np

from navigation import navigation as nav
from perception.target_selector import localize_registered, registered_cloud

POSITION = .010
DOCK = .020
BRAKE = .020
VISION = .020
HEADING = 2.2
LENGTH, WIDTH = .40, .30
CYLINDER_HEIGHT = .18
ZONE_RADIUS = .10


def require(ok, reason):
    if not ok:
        raise ValueError("Auto-site: "+reason)


def band(values, count, spread, label):
    require(len(values) >= count, f"{label}: {len(values)} samples, need {count}")
    require(np.isfinite(values).all(), f"invalid {label} samples")
    width = np.ptp(np.percentile(values, [5, 95]))
    require(width <= spread, f"{label}: 5–95% range {width*1000:.1f} mm exceeds {spread*1000:g} mm")
    return float(np.median(values))


def table_height(x, y, z, white, *, stationary=False):
    front = white & (x > .38) & (x < .50) & (abs(y) < .20)
    if not stationary or front.any():
        return band(z[front], 100, .015, "table (front 0.38–0.50 m)")
    # A distant table can leave the entire front window in free space.
    # Use two independent strips outside the source tray, never a single plane
    # from the tray floor. A noisy or partially visible front is not bypassed.
    sides = white & (x > .55) & (x < .78) & (abs(y) > .24) & (abs(y) < .28)
    heights = []
    for name, sign in (("left", 1), ("right", -1)):
        q = sides & (y*sign > 0)
        heights.append(band(z[q], 100, .015, "table "+name))
        require(np.ptp(np.percentile(x[q], [5, 95])) >= .10, "short table patch: "+name)
    require(abs(heights[0]-heights[1]) <= POSITION, "table side heights disagree")
    return band(z[sides], 200, .015, "table sides")


def fit_line(u, v, span, label):
    require(len(u) >= 50 and np.ptp(u) >= span, "short rim: "+label)
    # Require distributed inliers, including both ends of the observed segment.
    k, b = np.polyfit(u, v, 1)
    residual = np.abs(k*u+b-v)
    counts = np.histogram(u[residual <= VISION], bins=5, range=(u.min(), u.max()))[0]
    p95 = np.percentile(residual, 95)
    require(abs(k) < .20 and p95 <= VISION and counts.min() >= 3,
            f"unreliable rim: {label}, slope={k:.3f}, residual95={1000*p95:.1f} mm, samples={counts.tolist()}")
    return k, b


def far_rim(x, y, rim, cx, slope, intercept):
    # Keep the 30 mm corner exclusion relative to the measured outer lip.
    # The nominal y=-0.60 line can truncate a rotated tray's visible short
    # edge. Only use measured rim points in the existing outer search range.
    return (rim & (y < -.31) & (y > -.65) & (abs(x-cx-LENGTH/2) < .05)
            & (y > slope*x+intercept+.03*math.hypot(1., slope)))


COLORS = ("green", "blue", "red", "yellow")


def bottle_layout(centers):
    require(set(centers) == set(COLORS), "need four distinct bottle colors")
    cx = float(np.mean(list(centers.values()), axis=0)[0])
    slots = {}
    for color, (u, v) in centers.items():
        slot = (u > cx, v < 0)
        require(.04 < abs(cx-u) < .12 and .05 < abs(v) < .16 and slot not in slots,
                "check four-bottle layout: "+color)
        slots[slot] = color
    return cx, [slots[i, j] for i in (False, True) for j in (False, True)]


def measure(pre, mapper, *, stationary=False, rear_tray=False):
    require(not rear_tray or stationary, "rear tray requires stationary operation")
    folder = Path(pre["observation"])
    image = cv2.imread(str(folder/"head_rgb.jpg"))
    depth = cv2.imread(str(folder/"head_depth.png"), -1)
    require(image is not None and depth is not None and depth.dtype == np.uint16
            and depth.ndim == 2 and image.shape[:2] == (mapper.rgb_h, mapper.rgb_w), "invalid RGB-D")
    body = pre["body"]
    camera, uv, points = registered_cloud(image, depth, body, mapper)
    x, y, z = points.T
    rgb = image[uv[:, 1].astype(int), uv[:, 0].astype(int)].astype(float)
    white = (rgb.min(axis=1) > 135) & (np.ptp(rgb, axis=1) < 35)
    table = table_height(x, y, z, white, stationary=stationary)
    # Background bottles must not supply slots. Keep global uniqueness for the
    # green target, just as for the live planner's subsequent observations.
    def bottle(color, height, occupied=()):
        def plausible(fit):
            u, v = fit["center_xy_m"]
            if color == "green":
                return True
            # A reflection on a different, already located bottle cannot be a
            # second bottle occupying the same physical space.
            return abs(v) < .16 and .4 < u < 1. and all(
                math.dist((u, v), other["center_xy_m"]) >= fit["radius_m"]+other["radius_m"]
                for other in occupied)
        return localize_registered(image, mapper, camera, uv, points, height, color, accept=plausible,
                                   partial_neighbor=bool(occupied) and color != "green")

    green = bottle("green", table)
    initial = [green["center_xy_m"][0]]
    for color in COLORS[1:]:
        try:
            initial.append(bottle(color, table)["center_xy_m"][0])
        except ValueError:
            # Preliminary estimate only. All four are required on the measured floor.
            continue
    require(len(initial) >= 3 and .08 < np.ptp(initial) < .24, "两排瓶子定位不足，请检查遮挡")
    seed = (min(initial)+max(initial))/2
    # Exclude the walls of closely spaced bottles from the tray floor estimate.
    support = band(z[white & (abs(x-seed) < .065) & (abs(y) < .035)], 100, .015, "source support")
    require(table < support < table+.025, "unexpected tray floor")
    rim = white & (z > table+.04) & (z < table+.07)
    if stationary:
        front = rim & (abs(x-seed+.15) < .034) & (abs(y) < .14)
        k0, b0 = fit_line(y[front], x[front], .21, "source front")
        angle = abs(math.degrees(math.atan(k0)))
        print(f"桌面 {table*1000:.1f} mm，源盘支撑面 {support*1000:.1f} mm，"
              f"前沿距底盘中心约 {b0*1000:.1f} mm，航向偏差约 {angle:.2f}°，"
              f"绿瓶在画面{'左' if green['center_xy_m'][1] > 0 else '右'}侧", flush=True)
        require(angle <= HEADING, f"源盘前沿偏角 {angle:.2f}° 超过 {HEADING}°，请核对源托盘与底盘对齐")
    fits = {"green": bottle("green", support)}
    for color in COLORS[1:]:
        try:
            fits[color] = bottle(color, support)
        except ValueError:
            continue
    for color in COLORS[1:]:
        if color in fits:
            continue
        try:
            fits[color] = bottle(color, support, fits.values())
        except ValueError as exc:
            raise ValueError(f"Auto-site: {color} 无法唯一定位，请检查瓶间遮挡或同色干扰") from exc
    centers = {c: f["center_xy_m"] for c, f in fits.items()}
    cx, order = bottle_layout(centers)

    near = rim & (abs(x-cx+.15) < .034) & (abs(y) < .14)
    k, b = fit_line(y[near], x[near], .21, "source front")
    sides = [band(y[rim & (abs(y-side) < .026) & (abs(x-cx) < .10)], 50, .035, "source side")
             for side in (.20, -.20)]
    src = np.array([[k*v+b, v] for v in sides])
    if not stationary:
        print(f"源盘前沿距底盘中心 {b*1000:.1f} mm，中点横向 {src[:,1].mean()*1000:+.1f} mm（左正），"
              f"偏角 {math.degrees(math.atan(k)):+.2f}°（左远为正），"
              f"限制 ±{POSITION*1000:g} mm、±{HEADING}°。", flush=True)
    back = band(x[rim & (abs(x-cx-.15) < .035) & (abs(y) < .085)], 50, .035, "source back")
    size = [float(np.linalg.norm(src[1]-src[0])), float(back-b)]
    require(abs(size[0]-LENGTH) <= VISION and abs(size[1]-WIDTH) <= VISION, "unexpected source footprint")

    def project(xy, h):
        return np.rint(mapper.project_base_to_rgb(np.c_[xy, np.full(len(xy), h)], *camera)).astype(np.int32)

    canvas = image.copy()
    cv2.polylines(canvas, [project(src, np.median(z[near]))], False, (0,255,0), 2, cv2.LINE_AA)
    partial = [color for color, fit in fits.items() if fit.get("partial_neighbor")]
    for color in partial:
        fit = fits[color]
        print(f"邻瓶 {color} 局部遮挡，已匹配可见液体和 {fit['rgbd_samples']} 个瓶盖深度点，"
              "请核对橙框。", flush=True)
        cv2.rectangle(canvas, *np.array(fit["bbox_xyxy"]).reshape(2,2), (0,140,255), 2)
    cv2.rectangle(canvas, *np.array(fits["green"]["bbox_xyxy"]).reshape(2,2), (0,255,0), 2)
    result = dict(table=table, support=support, centers=centers, order=order, partial_neighbors=partial,
                  green=fits["green"],
                  source=src.tolist(), size=size, rear_tray=rear_tray)
    if rear_tray:
        # Do not infer a cylinder position from missing transparent depth.
        # Exclude the entire far side, including cables, at every height.
        require(not np.any(rim & (abs(y) > .25) & (x > .4) & (x < back)),
                "侧面检测到疑似托盘或外物，请核对后置工位")
        fence = float(back - VISION)
        line = project(np.array([[fence, -2.], [fence, 2.]]), table)
        cv2.polylines(canvas, [line], False, (0,0,255), 2, cv2.LINE_AA)
        require(cv2.imwrite(str(folder.parent/"review.jpg"), canvas), "cannot save review")
        return dict(result, fence=fence, region=[0, 0, mapper.rgb_w, mapper.rgb_h])

    # Fit the visible portion of the outer long edge directly. The near corner
    # is occluded. Check against the short edge and an independent inner lip.
    outer = rim & (abs(y+.60) < .05) & (abs(x-cx) < .155)
    slope, intercept = fit_line(x[outer], y[outer], .16, "destination long")
    far = far_rim(x, y, rim, cx, slope, intercept)
    far_slope, far_bias = fit_line(y[far], x[far], .21, "destination far")
    tangent = np.array([1., slope])/math.hypot(1., slope)
    inward = np.array([-tangent[1], tangent[0]])
    end_x = (far_bias+far_slope*intercept)/(1-far_slope*slope)
    end = np.array([end_x, slope*end_x+intercept])
    dst = np.array([end-LENGTH*tangent, end])
    inner = rim & (abs(y+.30) < .04) & (abs(x-cx) < .13)
    offsets = (points[inner, :2]-end) @ inward
    band(offsets, 6, .025, "destination inner lip")
    offset = np.percentile(offsets, 90)  # outside of the lip, not the trough
    width_error = abs(offset-WIDTH)
    square_error = abs(float((end+inward*WIDTH) @ [1., -far_slope])-far_bias)
    corner_gap = np.min(np.linalg.norm(points[rim, :2]-end, axis=1))
    residual = max(width_error, square_error)
    require(residual <= VISION and corner_gap < VISION,
            f"右盘宽度误差 {width_error*1000:.1f} mm、垂直度偏差 {square_error*1000:.1f} mm"
            f"（均须 ≤{VISION*1000:g} mm），角点最近采样距离 {corner_gap*1000:.1f} mm"
            f"（须 <{VISION*1000:g} mm）")
    height = band(z[far | outer], 100, .028, "destination rim")
    zone = dst.mean(axis=0)+(WIDTH-ZONE_RADIUS)*inward
    # Protect an entire area, including transparent equipment with invalid depth.
    # Its containment is a mandatory visual check, never claimed as a detection.
    circle = np.linspace(0, 2*np.pi, 81)
    ring = zone+ZONE_RADIUS*np.column_stack((np.cos(circle), np.sin(circle)))
    corners = np.vstack([dst, dst[::-1]+WIDTH*inward])
    pixels = np.vstack([project(corners, table), project(corners, height+CYLINDER_HEIGHT)])
    region = [max(0, int(pixels[:, 0].min())), max(0, int(pixels[:, 1].min())),
              mapper.rgb_w, min(mapper.rgb_h, int(pixels[:, 1].max())+1)]
    for poly, color, closed in ((project(corners, height), (255,200,0), True),
                                (project(dst, height), (0,255,255), False),
                                (project(ring, support), (0,0,255), True)):
        cv2.polylines(canvas, [poly], closed, color, 2, cv2.LINE_AA)
    require(cv2.imwrite(str(folder.parent/"review.jpg"), canvas), "cannot save review")
    return dict(result, rim=height, destination=dst.tolist(), zone=zone.tolist(),
                residual=float(residual), region=region)


def consistent(ref, obs):
    rear = ref.get("rear_tray", False)
    require(rear == obs.get("rear_tray", False), "tray mode changed")
    for key in ("table", "support", "size") + (("fence",) if rear else ("rim", "zone")):
        require(np.linalg.norm(np.subtract(ref[key], obs[key])) <= POSITION, key+" changed")
    for key in (("source",) if rear else ("source", "destination")):
        a, b = np.array(ref[key]), np.array(obs[key])
        require(np.linalg.norm(a-b, axis=1).max() <= POSITION, key+" moved")
        u, v = a[1]-a[0], b[1]-b[0]
        require(abs(math.degrees(math.atan2(np.linalg.det([u, v]), u@v))) <= HEADING,
                key+" heading changed")
    for c, xy in ref["centers"].items():
        require(math.dist(xy, obs["centers"][c]) <= POSITION, c+" moved")


def fixtures(obs, pose, ceiling):
    # Red zone above the tray. Supplement live depth with a full-height
    # exclusion across the back of both trays for the cable run and power brick.
    x, y = nav.world(np.array([obs["zone"]]), pose)[0]
    result = [[float(x), float(y), ZONE_RADIUS, obs["rim"]+CYLINDER_HEIGHT]]
    far = obs["destination"][1]
    rear = np.array([[far[0]+LENGTH, v] for v in np.arange(far[1]+WIDTH, obs["source"][0][1]+WIDTH, WIDTH)])
    result.extend([[*xy.tolist(), LENGTH, ceiling] for xy in nav.world(rear, pose)])
    return result


def make_geometry(pre, frames, scans, rear, record, *, mobile_session=False):
    """Assemble a draft only. Hardware authorization is outside this module."""
    from .live import region_change
    from .transfer import aligned, validate_transfer
    from .supervisor import sample
    from navigation.station_motion import Scene, check_path
    from safety.official_enclosures import LIMITS, enclosures

    require(len(pre) == len(frames) == len(scans) == 4, "need four surveys")
    ref, body, pose = frames[-1], pre[-1]["body"], np.array(pre[-1]["pose"])
    for frame in frames[:-1]:
        consistent(ref, frame)
    source = np.array(ref["source"])
    rear_tray = ref.get("rear_tray", False)
    pitch, yaw = body["head_pitch_yaw_rad"]
    transfer = dict(source_edge_m=nav.world(source, pose).ravel().tolist(),
                    source_size_m=ref["size"], position_tol_m=POSITION, heading_tol_deg=HEADING,
                    measurement_basis="Four RGB-D source rim fits. Stationary regrasp only.")
    if rear_tray:
        views = [[yaw, pitch]]
    else:
        destination = np.array(ref["destination"])
        views = [[math.atan2(y, x), pitch] for x, y in (source[0], destination[0])] + [[yaw, pitch]]
        transfer.update(destination_edge_m=nav.world(destination, pose).ravel().tolist(),
                        destination_rim_z_m=ref["rim"], cylinder_odom_m=None,
                        dock_distance_m=.521, dock_position_tol_m=DOCK,
                        measurement_basis="Four RGB-D rim fits. Right tray flush with edge, 400 x 300 mm. "
                        "Near corner inferred from length. Operator docking profile.")
    require(not (rear_tray and mobile_session), "rear tray requires fixed base")
    if not mobile_session:
        aligned(transfer, pose, "source")
    # Link lengths including payload at the midpoint of a 0.006 rad joint sample.
    tip = max(f["green"]["height_m"]+f["green"]["radius_m"] for f in frames)
    links = [math.hypot(.025, .0542), .260, math.hypot(.2315, .075), math.hypot(.0825, .085),
             math.hypot(.0395, .0945), math.hypot(.15, .01)+tip]
    spacing = max(.006, float(np.cumsum(links[::-1]).sum())*.003)
    margin = max(.043, math.ceil(1000*(VISION+POSITION+spacing))/1000)
    limit = min(f["fence"] for f in frames)-margin if rear_tray else None
    bounds, strip = workspace(body, pose, scans, rear, front_limit=limit)
    fixed = [] if rear_tray else fixtures(ref, pose, bounds[-1])
    images = [Path(p["observation"])/"head_rgb.jpg" for p in pre]
    image = cv2.imread(str(images[-1]))
    change = max(region_change(image, cv2.imread(str(path)), ref["region"]) for path in images[:-1])
    require(change <= 15, "unstable work area image")
    start = dict(odom=pose.tolist(), bottle_xy_m=ref["centers"], tray_reference=str(images[-1].resolve()),
                 partial_neighbors=sorted({c for f in frames for c in f.get("partial_neighbors", [])}),
                 tray_region_xyxy=ref["region"], tray_change_limit=change, right_strip_m=strip)
    site = dict(table_z_m=ref["table"], support_z_m=ref["support"], verified_bounds_m=bounds,
                views_rad=views, margin_m=margin, braking_margin_m=BRAKE, max_age_s=60,
                margin_basis=f"20 mm vision allocation + 10 mm tracking + {spacing:.6f} m half sample, "
                "43 mm minimum. Additional 20 mm braking allocation, not measured stopping distance.",
                fixtures_odom_xyr_top_m=fixed, fixture_basis="Operator-verified equipment zone and "
                "rear cable exclusion columns relative to measured trays.", start_check=start, transfer=transfer)
    if rear_tray:
        site.update(stationary_front_limit_m=limit, fixture_basis="All equipment behind the marked line. "
                    "Workspace clipped before the nearest measured source back rim by vision and motion margins.")
    validate_transfer(site, empty_tray=not rear_tray, source_only=rear_tray)
    laser = Scene(np.vstack([nav.world(scan, pose) for scan in scans]), bounds, fixtures=fixed)
    for yaw, pitch in views:
        for joint, angle in (("head_pitch_joint", pitch), ("head_yaw_joint", yaw)):
            low, high = LIMITS[joint]
            require(low <= angle <= high, "head survey outside joint limits")
    if mobile_session:
        # The actual approach, lift, head sweeps and drives are checked against
        # fresh observations by Supervisor. Never use a predicted pose as clearance.
        check_path(laser, pose, [body], None, margin+BRAKE, record)
        record("mobile_start_checked", pose=pose.tolist(), margin=margin+BRAKE)
        return site
    for height in ((body["lift_m"],) if rear_tray else (body["lift_m"], .50)):
        start_body = dict(body, lift_m=height)
        check_path(laser, pose, [start_body], None, margin+BRAKE, record)
        for yaw, pitch in views:
            states = list(sample(start_body, "head_pitch_yaw_rad", [pitch, yaw], .03))
            check_path(laser, pose, states, None, margin, record, lambda n: n.startswith("head_"))
            start_body = states[-1]
    if rear_tray:
        return site
    along = np.diff(np.array(transfer["destination_edge_m"]).reshape(2, 2), axis=0)[0]/LENGTH
    center = nav.world(destination, pose).mean(0)+transfer["dock_distance_m"]*np.array([along[1], -along[0]])
    dock = [*center, math.atan2(along[0], -along[1])]
    check_path(laser, dock, [body], None, margin+BRAKE, record, lambda n: n.startswith("chassis_base_link"))
    return site


def workspace(body, pose, scans, rear, *, front_limit=None):
    """Inscribe an odometry box in observed cross sections, never certify its interior."""
    from itertools import product
    from safety.official_enclosures import enclosures
    from .transfer import local

    base = [(p, abs(rot) @ half) for p, half, name, rot in enclosures(body)[1]
            if name.startswith("chassis_base_link")]
    tail = min(p[0]-h[0] for p, h in base)
    width = min(max(p[1]+h[1] for p, h in base), -min(p[1]-h[1] for p, h in base))
    ceiling = max(p[2]+h[2] for p, h in base)
    require(len(rear) and np.shape(rear) == (len(rear), 2) and np.isfinite(rear).all()
            and np.min(rear) > 0, "invalid rear ultrasonic readings")
    limits = []
    for scan in scans:
        require(np.isfinite(scan).all(), "invalid lidar")
        x, y, _ = scan.T
        side = abs(x) <= abs(tail)
        rays = (x[(x > 0) & (abs(y) <= width)], y[side & (y > 0)], -y[side & (y < 0)])
        require(all(len(r) for r in rays), "missing lidar cross section")
        limits.append([r.min() for r in rays])
    front, left, right = np.min(limits, axis=0)
    if front_limit is not None:
        require(np.isfinite(front_limit) and front_limit > 0, "invalid stationary front limit")
        front = min(front, front_limit)
    lo = np.array([tail-min(.30, np.min(rear)), -min(2.5, right)])+BRAKE
    hi = np.array([front, left])-BRAKE
    center = nav.world(((lo+hi)/2)[None, :], pose)[0]
    c, s = abs(math.cos(pose[2])), abs(math.sin(pose[2]))
    require(abs(c-s) > 1e-6, "ambiguous workspace rotation")
    extent = np.linalg.solve([[c, s], [s, c]], (hi-lo)/2)
    xy = np.array([center-extent, center+extent])
    corners = local(np.array(list(product(*xy.T))), pose)
    require(np.all(extent > 0) and np.all(corners >= lo-1e-9) and np.all(corners <= hi+1e-9),
            "cannot inscribe workspace")
    return [*xy[0].tolist(), 0., *xy[1].tolist(), float(ceiling)], [float(abs(tail)), float(-lo[1])]
