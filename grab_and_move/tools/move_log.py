"""分别汇总手动驾驶或空爪回放记录，区分里程计和地面标记实测误差。"""

import argparse
from datetime import datetime
import json
from math import degrees, hypot, isfinite
from pathlib import Path
from statistics import mean
from time import monotonic

from grab_and_move.routes import ROUTES, BaseGoal, angle, load_route, waypoints
from grab_and_move.tools import RUNS
from robot.feedback import RobotFeedback

MANUAL_RUNS = RUNS / "manual"
MAP_RUNS = RUNS / "manual_map"


def preview_route(route, directory):
    """打印已有示教路线的概要，返回日志用于比较的相对终点。"""
    points = load_route(route, directory)
    length = sum(a.distance(b) for a, b in zip(points, points[1:]))
    end = points[-1]
    print(f"{route}  {len(points)} 个路点，路程 {length:.2f} m，"
          f"相对终点 ({end.x_m:.3f} m, {end.y_m:.3f} m, {degrees(end.yaw_rad):.1f}°)", flush=True)
    return end


def _error(pose: BaseGoal, target: BaseGoal):
    return [100 * (pose.x_m - target.x_m), 100 * (pose.y_m - target.y_m),
            degrees(angle(pose.yaw_rad - target.yaw_rad))]


class MoveLog:
    def __init__(self, directory, number, route, target: BaseGoal | None):
        directory.mkdir(parents=True, exist_ok=True)
        now = datetime.now().astimezone()
        self.path = directory / f"{now:%Y%m%d_%H%M%S_%f}_{number or 0}_{route}.json"
        self.target = target
        self.samples = []
        self.start = monotonic()
        self.data = dict(time=now.isoformat(), round=number, route=route,
                         reached=None if target is None else False,
                         target=None if target is None else [target.x_m, target.y_m, target.yaw_rad],
                         columns=["time_s", "x_m", "y_m", "yaw_rad", "moving", "navigating"],
                         samples=self.samples, odom_error=None, ground_error=None,
                         error_units=["cm", "cm", "deg"])

    def sample(self, state: RobotFeedback):
        base = state.base
        if base.odometry is not None:
            self.samples.append([monotonic() - self.start, *base.odometry,
                                 base.is_moving, base.is_navigating])

    def save_manual(self, samples, *, with_map=False):
        self.data["mode"] = "manual"
        if with_map:
            # Keep the original six-column odom format for existing analysis tools.
            origin = samples[0][4]
            if samples[0][5] is None or samples[-1][5] is None:
                raise ValueError("缺少起点或终点的地图位姿")
            self.data.update(map_columns=["time_s", "x_m", "y_m", "yaw_rad"],
                             map_samples=[], stamp_columns=["odom_ns", "map_ns"], stamps=[])
        # capture() checks both flags only at the two endpoints.
        for i, row in enumerate(samples):
            flags = (False, False) if i in (0, len(samples) - 1) else (None, None)
            if with_map:
                odom_ns, map_ns, x, y, yaw = row[4:]
                self.data["stamps"].append([odom_ns, map_ns])
                self.data["map_samples"].append(
                    None if map_ns is None else [(map_ns-origin)/1e9, x, y, yaw])
                row = [(odom_ns-origin)/1e9, *row[1:4]]
            self.samples.append([*row, *flags])
        self.save()
        if with_map:
            mapped = self.data["map_samples"]
            skew = max(abs(b-a) for a, b in self.data["stamps"] if b is not None)
            gap = max(b[0]-a[0] for a, b in zip(self.samples, self.samples[1:]))
            _, x, y, yaw = mapped[-1]
            print(f"map 终点 ({x:.3f} m, {y:.3f} m, {degrees(yaw):.2f}°)，"
                  f"有效配对 {len(mapped)-mapped.count(None)}/{len(mapped)}，最大时间差 {skew/1e6:.1f} ms")
            if gap > .5:
                print(f"注意，里程计最大采样间隔 {gap:.2f} 秒，轨迹存在间断。")

    def export_demo(self, path):
        """Keep the raw log intact and only publish a continuous, single-leg route."""
        odom = [row[:4] for row in self.samples]
        mapped = self.data["map_samples"]
        if None in mapped:
            raise ValueError(f"map 缺少 {mapped.count(None)} 帧")
        odom_points = waypoints(odom)
        map_points = waypoints(mapped)
        # A combined out-and-back recording can have a nonzero residual.
        # A single leg must finish farther from the start than halfway to its farthest point.
        distances = [p.distance(map_points[0]) for p in map_points]
        if distances[-1] < max(distances) / 2:
            raise ValueError("终点接近出发点，请检查是否合录了往返两段")
        data = dict(version=1, route=self.data["route"], round=self.data["round"],
                    source=self.path.name, columns=self.data["columns"][:4], samples=odom,
                    map_columns=self.data["map_columns"], map_samples=mapped)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, allow_nan=False)
        print(f"示教校验通过，odom {len(odom_points)} 个路点，map {len(map_points)} 个路点。"
              f"已保存 {path}", flush=True)

    def save(self, error=None):
        manual = self.data.get("mode") == "manual"
        self.data["error"] = error
        if len(self.samples) >= 2:
            start = BaseGoal(*self.samples[0][1:4])
            end = BaseGoal(*self.samples[-1][1:4]).relative_to(start)
            if self.target is None:
                print(f"本段相对终点 ({end.x_m:.3f} m, {end.y_m:.3f} m, {degrees(end.yaw_rad):.1f}°)")
            else:
                self.data["odom_error"] = _error(end, self.target)
            if manual and self.target is not None:
                x, y, yaw = self.data["odom_error"]
                self.data["reached"] = hypot(x, y) <= 3 and abs(yaw) <= 3
        with self.path.open("x", encoding="utf-8") as out:
            json.dump(self.data, out, ensure_ascii=False, allow_nan=False)
        print(f"记录已保存 {self.path}", flush=True)
        if self.target is not None and (manual or self.data["reached"]):
            print("本段里程计误差", describe(self.data["odom_error"]), flush=True)

    def measure(self):
        values = read_ground_error()
        if values is None:
            return
        self.data["ground_error"] = values
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temp.replace(self.path)
        print("已记录地面误差", describe(values))


def read_ground_error():
    while True:
        try:
            text = input("现场确认已停稳后，输入相对地面标记的前偏cm 左偏cm 左转°，回车跳过 > ")
        except (EOFError, KeyboardInterrupt):
            return
        if not text.strip():
            return
        try:
            values = list(map(float, text.split()))
            if len(values) == 3 and all(map(isfinite, values)):
                return values
        except ValueError:
            pass
        print("请用空格分隔三个数字，后、右、右转填负数。")


def describe(error):
    if error is None:
        return "未记录"
    x, y, yaw = error
    return f"{hypot(x, y):.2f} cm / {yaw:+.2f}°"


def _round_trip(outbound, inbound):
    a, b, c, d = [BaseGoal(*s[1:4]) for s in (outbound[0], outbound[-1], inbound[0], inbound[-1])]
    return _error(d, a), _error(c, b)


def report(directory, *, manual=False, with_map=False):
    manual = manual or with_map
    records = (json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("*.json")))
    runs = [r for r in records if (r.get("mode") == "manual") == manual
            and ("map_samples" in r) == with_map]
    if not runs:
        print("尚无真机记录。")
        return
    if manual:
        print("手动驾驶，有示教时按相对终点判断到位（位置 ≤ 3 cm，朝向 ≤ 3°），无示教时跳过判断。")
    print("轮次  路线         到位     里程计误差           地面实测误差")
    previous = None
    trips = []
    for r in runs:
        if r["reached"] is None:
            status = "无参考"
        else:
            status = "通过" if r["reached"] else ("超差" if manual else "失败")
        print(f'{r["round"] or "-":>3}   {r["route"]:<12} {status}   '
              f'{describe(r["odom_error"]):<20} {describe(r["ground_error"])}')
        if r["error"]:
            print("    ", r["error"])
        if with_map and None in r["map_samples"]:
            print(f'    map 缺帧 {r["map_samples"].count(None)}/{len(r["samples"])}')
        if (previous and r["round"] and previous["round"] == r["round"]
                and previous["route"] == "to_tray_2" and r["route"] == "return_home"
                and (manual or (previous["reached"] and r["reached"]))):
            odom, join = _round_trip(previous["samples"], r["samples"])
            print("    往返首尾里程计偏差", describe(odom), "，两段交接偏差", describe(join))
            if with_map:
                mapped, join = _round_trip(previous["map_samples"], r["map_samples"])
                print("    往返首尾地图偏差", describe(mapped), "，两段交接偏差", describe(join))
                trips.append((odom, mapped))
        previous = r
    if with_map:
        print(f"完整往返 {len(trips)} 轮")
        for name, values in zip(("odom", "map"), zip(*trips)):
            position = mean(hypot(x, y) for x, y, _ in values)
            yaw = mean(abs(v[2]) for v in values)
            print(f"  {name} 首尾距离平均 {position:.2f} cm，朝向绝对偏差平均 {yaw:.2f}°")
    for route in ROUTES:
        legs = [r for r in runs if r["route"] == route]
        if not legs:
            continue
        passed = [r for r in legs if r["reached"]]
        included = legs if manual else passed
        assessed = sum(r["reached"] is not None for r in legs)
        if manual:
            result = f"到位 {len(passed)}/{assessed}" if assessed else "无示教参考"
            print(f"{route} 共 {len(legs)} 次，{result}")
        else:
            print(f"{route} 到位 {len(passed)}/{len(legs)}，以下统计只含到位记录")
        for field, name in (("odom_error", "里程计"), ("ground_error", "地面实测")):
            errors = [r[field] for r in included if r[field] is not None]
            if errors:
                pos = [hypot(x, y) for x, y, _ in errors]
                yaw = [abs(e[2]) for e in errors]
                print(f"  {name} {len(errors)} 次，位置平均 {mean(pos):.2f} cm，最大 {max(pos):.2f} cm，"
                      f"朝向绝对误差平均 {mean(yaw):.2f}°，最大 {max(yaw):.2f}°")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual", action="store_true", help="只汇总网页手动驾驶记录")
    parser.add_argument("--with-map", action="store_true", help="汇总手动驾驶的 odom 和 map 对照记录")
    parser.add_argument("--log-dir", type=Path)
    args = parser.parse_args()
    directory = MAP_RUNS if args.with_map else MANUAL_RUNS if args.manual else RUNS
    report(args.log_dir or directory, manual=args.manual, with_map=args.with_map)
