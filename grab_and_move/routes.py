"""路线目录、位姿计算和五阶段地图路线与旧版里程计示范读取。"""

from dataclasses import dataclass
import json
from math import atan2, cos, hypot, isfinite, radians, sin
from pathlib import Path
from typing import Literal, get_args


Route = Literal["to_tray_2", "return_home"]
ROUTES = get_args(Route)
ROUTE_DIR = Path(__file__).with_name("routes")
ODOMETRY_DIR = ROUTE_DIR / "odometry"  # 旧版相对回放与全局地图路线分开存放


def angle(a: float) -> float:
    return atan2(sin(a), cos(a))


@dataclass(frozen=True)
class BaseGoal:
    x_m: float
    y_m: float
    yaw_rad: float

    def relative_to(self, start: "BaseGoal") -> "BaseGoal":
        dx, dy = self.x_m - start.x_m, self.y_m - start.y_m
        c, s = cos(start.yaw_rad), sin(start.yaw_rad)
        return BaseGoal(c*dx + s*dy, -s*dx + c*dy, angle(self.yaw_rad - start.yaw_rad))

    def distance(self, other: "BaseGoal") -> float:
        return hypot(self.x_m - other.x_m, self.y_m - other.y_m)


def route_path(directory: Path, route: Route) -> Path:
    if route not in ROUTES:
        raise ValueError(f"未知路线 {route}")
    return directory / f"{route}.json"


def waypoints(samples: list) -> list[BaseGoal]:
    """Validate the entire recording before dispatch. Preserve turns at fixed XY."""
    if not isinstance(samples, list) or len(samples) < 2:
        raise ValueError("示教记录不完整")
    points = []
    for i, row in enumerate(samples):
        if (not isinstance(row, list) or len(row) != 4
                or not all(type(v) in (float, int) and isfinite(v) for v in row)):
            raise ValueError(f"第 {i+1} 帧格式错误")
        t, x, y, yaw = row
        pose = BaseGoal(x, y, yaw)
        if i == 0:
            origin = pose
        else:
            dt = t - previous_t
            if not 0 < dt <= 0.5:
                raise ValueError(f"第 {i+1} 帧时间戳异常或采样中断")
            if (pose.distance(previous) > 0.03 + dt*1.5
                    or abs(angle(yaw - previous.yaw_rad)) > 0.08 + dt*3):
                raise ValueError(f"第 {i+1} 帧里程计跳变")
        previous_t, previous = t, pose
        local = pose.relative_to(origin)
        if (not points or local.distance(points[-1]) >= 0.04
                or abs(angle(local.yaw_rad - points[-1].yaw_rad)) >= radians(4)):
            points.append(local)
    if len(points) < 2 or local.distance(points[0]) < 0.04:
        raise ValueError("没有录到有效的托盘间位移")
    if local.distance(points[-1]) < 0.005 and abs(angle(local.yaw_rad - points[-1].yaw_rad)) < radians(0.5):
        points[-1] = local
    else:
        points.append(local)
    return points


def load_route(route: Route, directory: Path = ODOMETRY_DIR) -> list[BaseGoal]:
    path = route_path(directory, route)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("version") == 2 and data.get("frame") == "map":
        raise ValueError(f"五阶段地图路线不能用于里程计回放 {path}")
    if not isinstance(data, dict) or data.get("route") != route or data.get("version") != 1:
        raise ValueError(f"示教文件的路线或版本不匹配 {path}")
    return waypoints(data.get("samples"))


@dataclass(frozen=True)
class Stage:
    kind: Literal["ROTATE", "DRIVE"]
    start: BaseGoal
    goal: BaseGoal
    reference: tuple[BaseGoal, ...]
    delta_yaw_rad: float
    length_m: float  # 原地转向记为 0，直行取实算的参考折线长度


@dataclass(frozen=True)
class StandardRoute:
    name: Route
    map_name: str
    start: BaseGoal
    goal: BaseGoal
    stages: tuple[Stage, ...]


def _number(value) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _map_pose(row) -> BaseGoal:
    if not isinstance(row, list) or len(row) != 3 or not all(map(_number, row)):
        raise ValueError("地图位姿需要三个有限数值")
    return BaseGoal(*row)


def _read_stage(raw, number: int, previous: BaseGoal) -> Stage:
    turning = number % 2 == 1
    if (not isinstance(raw, dict) or type(raw.get("stage")) is not int
            or raw["stage"] != number or raw.get("kind") != ("ROTATE" if turning else "DRIVE")
            or not isinstance(raw.get("reference"), list)):
        raise ValueError(f"阶段 {number} 类型或顺序错误")
    start, goal = _map_pose(raw.get("start")), _map_pose(raw.get("goal"))
    delta = angle(goal.yaw_rad - start.yaw_rad)
    if (start != previous or not _number(raw.get("delta_yaw_rad"))
            or abs(delta - raw["delta_yaw_rad"]) > 1e-6):
        raise ValueError(f"阶段 {number} 位姿不连续或转角不符")
    points = tuple(_map_pose(p) for p in raw["reference"])
    stage = _make_stage(number, start, goal, points)
    if turning:
        if raw.get("length_m") is not None:
            raise ValueError(f"阶段 {number} 不是原地转向")
    elif not _number(raw.get("length_m")) or abs(stage.length_m - raw["length_m"]) > 1e-6:
        raise ValueError(f"阶段 {number} 长度不符")
    return stage


def _make_stage(number: int, start: BaseGoal, goal: BaseGoal, points: tuple[BaseGoal, ...]) -> Stage:
    """Validate both the recorded path and any adjusted dock segment."""
    delta = angle(goal.yaw_rad - start.yaw_rad)
    if number % 2:
        if points or start.distance(goal) > 1e-6 or not radians(45) <= abs(delta) <= radians(135):
            raise ValueError(f"阶段 {number} 不是原地转向")
        return Stage("ROTATE", start, goal, (), delta, 0.)
    if len(points) < 2 or points[0] != start or points[-1] != goal:
        raise ValueError(f"阶段 {number} 参考点首尾与目标不符")
    length = 0.
    for a, b in zip(points, points[1:]):
        step = a.distance(b)
        bearing = atan2(b.y_m - a.y_m, b.x_m - a.x_m)
        if (not 0 < step <= .10 or abs(angle(bearing - a.yaw_rad)) > radians(30)
                or abs(angle(b.yaw_rad - a.yaw_rad)) > radians(30)):
            raise ValueError(f"阶段 {number} 参考点间距或方向异常")
        length += step
    return Stage("DRIVE", start, goal, points, delta, length)


# Mean of 60 stationary map samples on tray_map_01, 2027-01-02 21:23 CST.
RIGHT_TRAY_2 = BaseGoal(1.07121081, -1.11048459, 1.63848309)


def _right_dock(route: StandardRoute) -> StandardRoute:
    """Keep each corner fixed and distribute the dock offset along its adjoining drive."""
    if route.map_name != "tray_map_01":
        raise ValueError("右手倒液停靠点仅标定于 tray_map_01")
    outbound = route.name == "to_tray_2"
    old = route.goal if outbound else route.start
    dock = RIGHT_TRAY_2
    drive = route.stages[3 if outbound else 1]
    points = drive.reference if outbound else drive.reference[::-1]
    along = 0.
    ref = [points[0]]
    for a, b in zip(points, points[1:]):
        along += a.distance(b)
        f = along / drive.length_m
        ref.append(BaseGoal(b.x_m + f*(dock.x_m-old.x_m), b.y_m + f*(dock.y_m-old.y_m), b.yaw_rad))
    ref[-1] = BaseGoal(dock.x_m, dock.y_m, points[-1].yaw_rad)
    if not outbound:
        ref.reverse()
    straight = _make_stage(4 if outbound else 2, ref[0], ref[-1], tuple(ref))
    if outbound:
        turn = _make_stage(5, straight.goal, dock, ())
        return StandardRoute(route.name, route.map_name, route.start, dock, (*route.stages[:3], straight, turn))
    turn = _make_stage(1, dock, straight.start, ())
    return StandardRoute(route.name, route.map_name, dock, route.goal, (turn, straight, *route.stages[2:]))


def load_standard_route(name: Route, directory: Path = ROUTE_DIR, *,
                        map_name: str = "tray_map_01", arm: Literal["left", "right"] | None = None) -> StandardRoute:
    """读取版本 2 全局地图路线，不转换为相对里程计轨迹。"""
    path = route_path(directory, name)
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("version") != 2 or data.get("route") != name
            or data.get("frame") != "map" or not map_name or data.get("map_name") != map_name
            or data.get("pose_columns") != ["x_m", "y_m", "yaw_rad"]
            or not isinstance(data.get("stages"), list) or len(data["stages"]) != 5):
        raise ValueError(f"地图、路线、版本或阶段数不匹配 {path}")
    start, goal = _map_pose(data.get("start")), _map_pose(data.get("goal"))
    stages = []
    previous = start
    for i, raw in enumerate(data["stages"], 1):
        stage = _read_stage(raw, i, previous)
        stages.append(stage)
        previous = stage.goal
    if previous != goal:
        raise ValueError("最后阶段与路线终点不符")
    route = StandardRoute(name, map_name, start, goal, tuple(stages))
    if arm == "right":
        return _right_dock(route)
    if arm not in (None, "left"):
        raise ValueError("未知持瓶侧")
    return route
