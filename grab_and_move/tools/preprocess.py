"""从托盘间的全局定位示范提取三个转向和两段行驶，仅做离线处理。"""

from dataclasses import dataclass
from math import atan2, dist, radians
from typing import Literal

from grab_and_move.routes import angle, waypoints


Pose = tuple[float, float, float]  # map x (m), y (m), yaw (rad)
TURN_RADIUS_M = 0.08
REFERENCE_STEP_M = 0.05


@dataclass(frozen=True)
class Stage:
    kind: Literal["ROTATE", "DRIVE"]
    first_frame: int
    last_frame: int
    start: Pose
    goal: Pose
    delta_yaw_rad: float
    reference: tuple[Pose, ...]  # 行驶参考点，转向只需目标位姿

    @property
    def length_m(self) -> float:
        return sum(dist(a[:2], b[:2]) for a, b in zip(self.reference, self.reference[1:]))


def _turns(samples, yaw):
    """在同一地点合并多次转动，包括操作者停顿后做的补转。"""
    groups = []
    anchor = None
    for i, (a, b) in enumerate(zip(samples, samples[1:])):
        if anchor is not None and dist(anchor, b[1:3]) > TURN_RADIUS_M:
            anchor = None
        dt = b[0] - a[0]
        if dist(a[1:3], b[1:3]) > 0.035 * dt or abs(yaw[i+1] - yaw[i]) < radians(2) * dt:
            continue
        if anchor is None:
            anchor = a[1:3]
            groups.append([i, i+1])
        else:
            groups[-1][1] = i+1
    return [(i, j) for i, j in groups if abs(yaw[j] - yaw[i]) >= radians(45)]


def _reference(poses: list[Pose]) -> tuple[Pose, ...]:
    """先滤去静止时的毫米级抖动，再沿折线按弧长采样。"""
    points = [poses[0]]
    for p in poses[1:-1]:
        if dist(points[-1][:2], p[:2]) >= 0.01:
            points.append(p)
    points.append(poses[-1])
    result = [points[0]]
    remaining = REFERENCE_STEP_M
    for a, b in zip(points, points[1:]):
        length = dist(a[:2], b[:2])
        while remaining < length:
            f = remaining / length
            result.append((a[0] + f*(b[0]-a[0]), a[1] + f*(b[1]-a[1]),
                           angle(a[2] + f*angle(b[2]-a[2]))))
            remaining += REFERENCE_STEP_M
        remaining -= length
    if len(result) > 1 and dist(result[-1][:2], points[-1][:2]) < 0.005:
        result.pop()
    result.append(points[-1])
    return tuple(result)


def split_stages(map_samples: list) -> list[Stage]:
    """输入完整的 map_samples，返回共享边界帧的五阶段，全程保留地图坐标。"""
    waypoints(map_samples)  # 复用帧格式、时间间隔、跳变和有效位移校验
    poses = [(x, y, a) for _, x, y, a in map_samples]
    yaw = [poses[0][2]]
    for a, b in zip(poses, poses[1:]):
        yaw.append(yaw[-1] + angle(b[2] - a[2]))

    turns = _turns(map_samples, yaw)
    if len(turns) != 3:
        raise ValueError(f"识别到 {len(turns)} 次主转向，预期 3 次")
    # 保留首尾静止帧的实测位姿，等待时间不写入行驶参考点。
    cuts = [0, turns[0][1], *turns[1], turns[2][0], len(poses)-1]
    stages = []
    for k, (i, j) in enumerate(zip(cuts, cuts[1:])):
        start, goal = poses[i], poses[j]
        delta = yaw[j] - yaw[i]
        if k % 2 == 0:
            if (not radians(45) <= abs(delta) <= radians(135)
                    or any(dist(start[:2], p[:2]) > TURN_RADIUS_M for p in poses[i:j+1])):
                raise ValueError(f"阶段 {k+1} 不符合原地转向特征")
            stages.append(Stage("ROTATE", i, j, start, goal, delta, ()))
        else:
            heading = atan2(goal[1] - start[1], goal[0] - start[0])
            if (dist(start[:2], goal[:2]) < 0.20
                    or any(abs(angle(p[2] - heading)) > radians(30) for p in poses[i:j+1])):
                raise ValueError(f"阶段 {k+1} 不符合向前直行特征")
            stages.append(Stage("DRIVE", i, j, start, goal, delta, _reference(poses[i:j+1])))
    return stages
