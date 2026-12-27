"""Bounded SE(2) search. Always recheck the next segment before driving."""
import heapq
import math
import numpy as np

from .station_motion import Blocked


def angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def sample_segment(start, kind, amount):
    if kind == "move":
        delta = np.array([math.cos(start[2]), math.sin(start[2]), 0.])*amount
        step = .012
    elif kind == "turn":
        delta = np.array([0., 0., amount])
        step = .012
    else:
        raise ValueError("Expected move or turn")
    return np.linspace(start, start+delta, max(3, 1+math.ceil(abs(amount)/step)))


def swept(scene, shapes, start, kind, amount, margin):
    worst = (float("inf"), "", [])
    for pose in sample_segment(start, kind, amount):
        gap = scene.clearance(shapes, pose, margin)
        if gap[0] < worst[0]:
            worst = gap
        if gap[0] < margin:
            raise Blocked(f"{kind} at {pose.tolist()}: {gap[1]} near {gap[2]}, "
                          f"gap {gap[0]:.4f} < {margin:.4f} m")
    return worst if math.isfinite(worst[0]) else None


def plan_exit(scene, shapes, start, goal, margin, limit=500):
    """Search towards an observed odometry goal, including its heading. No SDK writes."""
    def key(p):
        return round(p[0]/.035), round(p[1]/.035), round(p[2]/(math.pi/12)) % 24

    def score(p):
        return np.linalg.norm(p[:2]-goal[:2])+.12*abs(angle(p[2]-goal[2]))

    queue = [(score(start), 0, 0., start, [])]
    costs = {key(start): 0.}
    serial = 0
    for _ in range(limit):
        if not queue:
            break
        _, _, cost, pose, route = heapq.heappop(queue)
        if cost > costs[key(pose)]:
            continue
        if np.linalg.norm(pose[:2]-goal[:2]) < .05 and abs(angle(pose[2]-goal[2])) < math.pi/24+.001:
            return dict(found=True, route=route)
        for kind, amount, extra in (("move", .06, .06), ("move", -.06, .085),
                                    ("turn", math.pi/12, .045), ("turn", -math.pi/12, .045)):
            end = sample_segment(pose, kind, amount)[-1]
            if costs.get(key(end), math.inf) <= cost+extra:
                continue
            try:
                swept(scene, shapes, pose, kind, amount, margin)
            except Blocked:
                continue
            serial += 1
            costs[key(end)] = cost+extra
            step = dict(kind=kind, amount=amount, pose=end.tolist())
            heapq.heappush(queue, (cost+extra+score(end), serial, cost+extra, end, route+[step]))
    return dict(found=False, route=[])
