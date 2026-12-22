"""路线目录、位姿计算和旧版里程计示范读取。"""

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
