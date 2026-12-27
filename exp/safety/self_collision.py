"""EX001 single-arm link3/4/5 clearance against chassis, lift and head.

Only a separating projection proves clearance. Overlap of outer hulls does
not prove contact with the underlying nonconvex hardware.
"""
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .official_enclosures import COLLIDERS, LIFT_BOXES, frames

REQUIRED = .020
CORNERS = np.array(list(product((-1., 1.), repeat=3)))
with np.load(Path(__file__).with_name("x1-hulls.npz"), allow_pickle=False) as archive:
    HULLS = {int(k): archive[k] for k in archive.files}
if set(HULLS) != {2, 25, 31, 32, 33, 40, 41, 42}:
    raise ValueError("Incomplete EX001 self-collision geometry")


def lift_parts(transforms):
    """Yield each T component separately. A combined support map fills the recesses."""
    t = transforms["lift_link"]
    for name, center, half in LIFT_BOXES:
        yield name, (center + CORNERS * half) @ t[:3, :3].T + t[:3, 3]


def _closest(simplex):
    """Closest point to zero on a GJK simplex, including degenerate faces."""
    best = np.inf
    for size in range(1, min(4, len(simplex)) + 1):
        for indices in combinations(range(len(simplex)), size):
            face = simplex[list(indices)]
            point = face[0]
            if size > 1:
                basis = face[1:] - point
                weights = np.linalg.lstsq(basis.T, -point, rcond=None)[0]
                if weights.min() < 0 or weights.sum() > 1:
                    continue
                point = point + weights @ basis
            distance = point @ point
            if distance < best:
                best, closest, active = distance, point, face
    return closest, active


def bounds(a, b, required=REQUIRED):
    """Lower/upper bounds on convex distance. Stop as soon as decided."""
    direction = a.mean(0) - b.mean(0)
    if np.linalg.norm(direction) < 1e-12:
        direction = np.array([1., 0., 0.])
    simplex = np.empty((0, 3))
    lower, upper = 0., np.inf
    for _ in range(32):
        axis = direction / np.linalg.norm(direction)
        support = a[np.argmin(a @ axis)] - b[np.argmax(b @ axis)]
        lower = max(lower, float(support @ axis) - 1e-10)
        upper = min(upper, float(np.linalg.norm(support)))
        if lower >= required or upper - lower < 1e-9:
            break
        direction, simplex = _closest(np.vstack((simplex, support)))
        upper = float(np.linalg.norm(direction))
        if upper < required or upper < 1e-10:
            break
    return lower, upper


def clearance(side, q, lift, head=None):
    if side not in ("left", "right") or not np.isfinite([*q, lift, *(head if head is not None else [])]).all():
        raise ValueError("Invalid self-collision state")
    # The inactive arm and fingers are not used in these pairs.
    body = dict(lift_m=lift, head_pitch_yaw_rad=(0., 0.) if head is None else head,
                q_left=q, q_right=q, grip_left_rad=0., grip_right_rad=0.)
    transforms = frames(body)
    arm = []
    core = [(name, p, p.min(0), p.max(0)) for name, p in lift_parts(transforms)]
    for i, (name, offset, half) in enumerate(COLLIDERS):
        moving = name in (side+"_arm_link3", side+"_arm_link4", side+"_arm_link5")
        if not moving and name not in ("chassis_base_link", "head_yaw_link", "head_pitch_link"):
            continue
        t = transforms[name]
        if i in HULLS:
            vertices = HULLS[i]
        else:
            t = t @ offset
            vertices = CORNERS * half
        points = vertices @ t[:3, :3].T + t[:3, 3]
        if head is None and name.startswith("head_"):
            # Enclose all head angles for callers without head feedback.
            origin = transforms["head_yaw_link"][:3, 3]
            pivot = transforms[name][:3, 3]
            radius = np.linalg.norm(pivot-origin) + np.linalg.norm(points-pivot, axis=1).max()
            points = origin + CORNERS * radius
        (arm if moving else core).append((name, points, points.min(0), points.max(0)))
    best = (np.inf, "", "")
    for name, points, lo, hi in arm:
        for other, vertices, lower, upper in core:
            gap = float(np.linalg.norm(np.maximum(0., np.maximum(lo-upper, lower-hi))))
            if gap < REQUIRED:
                gap, ub = bounds(points, vertices)
                if gap < REQUIRED:
                    return gap, name, other, ub
            best = min(best, (gap, name, other))
    return (*best, None)
