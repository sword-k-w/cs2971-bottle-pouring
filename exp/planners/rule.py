"""Geometric candidates in the observation frame. Offsets describe measured geometry."""
from math import atan2, degrees, hypot
from .base import vector


def candidates(c):
    scene, stage, task = c["scene"], c["stage"], c["task"]
    if stage == "dock":
        ax, ay, bx, by = vector(scene["tray_edge_xy_m"], 4)
        length = hypot(bx-ax, by-ay)
        distance, = vector([scene["standoff_m"]], 1)
        if length <= 0 or distance <= 0:
            raise ValueError("Invalid tray edge or standoff")
        # Endpoints ordered so the right normal points out of the tray.
        nx, ny = (by-ay)/length, (ax-bx)/length
        yield {"base_xy_yaw_deg": [(ax+bx)/2+distance*nx, (ay+by)/2+distance*ny,
                                    degrees(atan2(-ny, -nx))]}
        return
    bottle = c["bottle"]
    x, y = bottle["center_xy_m"]
    h, z = bottle["height_m"], bottle["support_z_m"]
    if stage in ("grasp", "regrasp"):
        level = stage == "regrasp"
        ratio = c["regrasp_ratio"] if level else .62
        for pitch in ([0] if level else [35, 25, 45, 20]):
            for yaw in ([-35, 35] if pitch == 20 else [0, -15, 15]):
                yield dict(arm=c["arm"], xyz_m=[x, y, z+ratio*h], zyx_deg=[yaw, pitch, 0])
        return
    # Measured from bottle base to pinch centre, in the observation frame.
    dx, dy, dz = vector(scene["pinch_offset_m"], 3)
    angles = vector(scene["held_zyx_deg"], 3)
    if stage == "place":
        lo, bottom, hi, top = vector(scene["tray_bounds_xy_m"], 4)
        if lo >= hi or bottom >= top:
            raise ValueError("Invalid tray bounds")
        for spot in scene["free_table_xyz_m"]:
            x, y, z = vector(spot, 3)
            gap = hypot(max(lo-x, 0, x-hi), max(bottom-y, 0, y-top)) - bottle["radius_m"]
            if gap >= task["placement_clearance_m"]:
                yield dict(arm=c["arm"], xyz_m=[x+dx, y+dy, z+dz], zyx_deg=angles)
    elif stage == "hover":
        x, y, rim, radius = vector(scene["cylinder_xy_rim_radius_m"], 4)
        if radius <= 0:
            raise ValueError("Invalid cylinder radius")
        d = radius + bottle["radius_m"] + task["cylinder_gap_m"]
        for sx, sy in [(0, 1), (0, -1), (-1, 0), (1, 0)]:
            yield dict(arm=c["arm"], xyz_m=[x+sx*d+dx, y+sy*d+dy,
                       rim+task["mouth_height_diff_m"]-h+dz], zyx_deg=angles)
