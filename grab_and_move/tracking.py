"""基于地图位姿的单周期跟踪计算。只返回速度建议，不连接或控制硬件。"""

from dataclasses import dataclass
from math import atan2, isfinite, radians

from .routes import BaseGoal, Stage, angle


class TrackingError(ValueError):
    """当前状态不允许继续跟踪，执行层应中止并停车。"""


@dataclass(frozen=True)
class ControlOutput:
    v: float  # m/s
    w: float  # rad/s，逆时针为正
    reached: bool  # 本帧满足容差，停车后仍需复核


# 首轮离线模型的初值，尚待真机标定。
MAX_V = .10
MAX_W = .20
LOOKAHEAD_M = .18
MAX_DEVIATION_M = .08
POSITION_TOL_M = .02
DRIVE_STOP_M = .008
ROTATION_TOL_RAD = radians(1)
DRIVE_TOL_RAD = radians(3)


def pose_error(current: BaseGoal, goal: BaseGoal) -> tuple[float, float]:
    """返回平面距离和从当前朝向转到目标朝向的最短有符号角差。"""
    if not all(isfinite(x) for p in (current, goal) for x in (p.x_m, p.y_m, p.yaw_rad)):
        raise TrackingError("位姿不是有限值")
    return current.distance(goal), angle(goal.yaw_rad - current.yaw_rad)


def _turn(error: float, tolerance: float) -> ControlOutput:
    if abs(error) <= tolerance * .5:
        return ControlOutput(0., 0., True)
    return ControlOutput(0., max(-MAX_W, min(MAX_W, 1.6 * error)), False)


def track_rotation(current: BaseGoal, goal: BaseGoal) -> ControlOutput:
    """转向只按航向误差控制，位置由执行层在停稳后验收。"""
    _, error = pose_error(current, goal)
    return _turn(error, ROTATION_TOL_RAD)


def _project(current: BaseGoal, stage: Stage, progress: float | None) -> float:
    """恢复时搜索整个当前段，连续行驶时只搜索上次进度附近。"""
    along = 0.
    best = float("inf")
    result = 0.
    for a, b in zip(stage.reference, stage.reference[1:]):
        dx, dy = b.x_m-a.x_m, b.y_m-a.y_m
        length = a.distance(b)
        if length <= 0:
            raise TrackingError("重复路点")
        f = ((current.x_m-a.x_m)*dx + (current.y_m-a.y_m)*dy) / length**2
        f = min(1., max(0., f))
        s = along + f*length
        along += length
        if progress is not None and not progress-MAX_DEVIATION_M <= s <= progress+LOOKAHEAD_M:
            continue
        d = current.distance(BaseGoal(a.x_m+f*dx, a.y_m+f*dy, 0.))
        if d < best:
            best, result = d, s if progress is None else max(progress, s)
    if best > MAX_DEVIATION_M:
        raise TrackingError("偏离参考轨迹或进度跳变")
    return result


def _ahead(stage: Stage, s: float) -> BaseGoal:
    for a, b in zip(stage.reference, stage.reference[1:]):
        length = a.distance(b)
        if s <= length:
            f = s/length
            return BaseGoal(a.x_m+f*(b.x_m-a.x_m), a.y_m+f*(b.y_m-a.y_m),
                            angle(a.yaw_rad+f*angle(b.yaw_rad-a.yaw_rad)))
        s -= length
    return stage.goal


def track_drive(current: BaseGoal, stage: Stage, progress: float | None) -> tuple[ControlOutput, float]:
    """进度单位为米。新阶段从零开始，停车恢复传 None 从地图位姿重新投影。"""
    if stage.kind != "DRIVE" or (progress is not None and not 0 <= progress <= stage.length_m):
        raise TrackingError("行驶阶段或进度无效")
    distance, yaw_error = pose_error(current, stage.goal)
    progress = _project(current, stage, progress)
    # 目标留出定位噪声余量。已越过停车平面时不再继续向前追点。
    passed = current.relative_to(stage.goal).x_m >= 0
    if distance <= DRIVE_STOP_M or (passed and distance <= POSITION_TOL_M):
        return _turn(yaw_error, DRIVE_TOL_RAD), progress

    if passed:
        raise TrackingError("越过终点仍未到位")
    ahead = _ahead(stage, progress+LOOKAHEAD_M).relative_to(current)
    if ahead.x_m <= 0 or abs(atan2(ahead.y_m, ahead.x_m)) > radians(60):
        raise TrackingError("前视点超出前向跟踪范围")
    # 短于最后一个参考点间距时限制曲率对定位噪声的放大。
    curvature = 2*ahead.y_m / max(.055**2, ahead.x_m**2 + ahead.y_m**2)
    v = min(MAX_V, .85*distance)
    if abs(v*curvature) > MAX_W:
        return ControlOutput(MAX_W/abs(curvature), MAX_W if curvature > 0 else -MAX_W, False), progress
    return ControlOutput(v, v*curvature, False), progress
