"""通过 8088 控制台验证一次手动去程，默认只做离线校验。"""

import argparse
import json
from math import atan2, degrees, hypot, isfinite, radians
from pathlib import Path
from time import monotonic, sleep

from grab_and_move.console_feedback import TelemetryUnavailable
from grab_and_move.pour_console import PourConsole
from grab_and_move.route_execution import wait_stationary
from grab_and_move.routes import BaseGoal, angle, waypoints
from grab_and_move.tools import RUNS
from grab_and_move.tools.move_log import MoveLog
from robot.errors import RobotError


def read_route(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data.get("mode") != "manual" or data.get("route") != "to_tray_2" or data.get("error")
            or data.get("columns", [])[:4] != ["time_s", "x_m", "y_m", "yaw_rad"]):
        raise ValueError("需要完整的手动去程记录")
    samples = data["samples"]
    if any(row[4:] != [False, False] for row in (samples[0], samples[-1])):
        raise ValueError("起终点未确认停稳")
    return waypoints([row[:4] for row in samples])


class ReplayConsole(PourConsole):
    def rpc(self, key, *, timeout_s=1., **data):
        return self._call("rpc", {"key": key, "data": data}, timeout_s=timeout_s)

    def command(self, key, **data):
        if not self._token:
            raise RobotError("未接管")
        reply = self.rpc(key, **data)
        print(key, reply, flush=True)
        if reply.get("is_success") is not True:
            raise RobotError(f"{key} 未确认成功")

    def check_load(self, execution):
        if execution["is_holding_object"] is True:
            raise RobotError("空爪模式检测到持物")

    def motion_flags(self):
        state = json.loads(self.rpc("RobotStatus/GetRobotStatus")["json"])
        safety, motion, execution = state["safety"], state["motion"], state["execution"]
        components = safety["component_health"]
        # Same EX001 component policy as live_move. Live faults always abort.
        if (safety["emergency_stop_active"] is not False or safety["fault_alerts"]
                or state["health"]["active_error_count"] != 0
                or any(components.get(k) != "ok" for k in ("chassis", "head", "left_arm", "right_arm"))
                or state["energy"]["has_power_fault"] is not False
                or state["energy"]["is_charging"] is not False
                or any(execution["arm_state_" + side] != "idle" for side in ("left", "right"))
                or motion.get("is_path_blocked") or motion.get("blocked_reason")):
            raise RobotError("底盘、负载、健康或避障检查未通过")
        flags = motion["is_moving"], motion["is_navigating"]
        if any(type(f) is not bool for f in flags):
            raise RobotError("运动状态未知")
        self.check_load(execution)
        return flags

    def feedback(self):
        status = self.status()
        if (status.get("connected") is not True or status.get("telemetry_paused")
                or status["drive"].get("enabled") is not False
                or (status.get("job") or {}).get("state") in ("running", "pending")):
            raise RobotError("控制台不就绪")
        flags = self.motion_flags()
        odom = self.rpc("ChassisController/GetOdometry")
        try:
            stamp = odom["header"]["stamp"]
            ts = stamp["sec"] + stamp["nanosec"] * 1e-9
            pose = odom["pose"]["pose"]
            x, y = pose["position"]["x"], pose["position"]["y"]
            a, b, c, d = (pose["orientation"][k] for k in "xyzw")
            age = status["time"] - ts
        except (KeyError, TypeError) as exc:
            raise TelemetryUnavailable("里程计反馈缺失") from exc
        if (odom["header"].get("frame_id") != "odom" or not all(map(isfinite, (x, y, age)))
                or not .98 <= hypot(a, b, c, d) <= 1.02):
            raise RobotError("里程计坐标系或位姿无效")
        if abs(age) > .5:
            raise TelemetryUnavailable(f"里程计反馈过期（帧龄 {age:.3f} 秒）")
        yaw = atan2(2*(d*c+a*b), 1-2*(b*b+c*c))
        return ts, BaseGoal(x, y, yaw), flags

    def stationary(self):
        """定位启动前和断流时也能用里程计独立确认停稳。"""
        stamp = None

        def read():
            nonlocal stamp
            ts, pose, (moving, navigating) = self.feedback()
            if navigating:
                raise RobotError("底盘已有导航任务")
            if stamp is not None and not 0 < ts-stamp < 1:
                raise RobotError("停稳检查期间里程计时间戳未递增或断帧")
            stamp = ts
            return pose, moving

        end = wait_stationary(read)
        return stamp, end


def monitor(console, points, start, stamp, log):
    begin = progress = last_print = monotonic()
    anchor = points[0]
    stable = None
    while True:
        ts, pose, flags = console.feedback()
        here = pose.relative_to(start)
        now = monotonic()
        log.samples.append([now-log.start, pose.x_m, pose.y_m, pose.yaw_rad, *flags])
        if not 0 < ts-stamp <= 1:
            raise RobotError("反馈中断")
        stamp = ts
        if now-last_print >= 1:
            print(f"{now-begin:.1f}s x={here.x_m:.3f} y={here.y_m:.3f} "
                  f"yaw={degrees(here.yaw_rad):.1f}° motion={flags}", flush=True)
            last_print = now
        if not any(here.distance(p) <= .12 and abs(angle(here.yaw_rad-p.yaw_rad)) <= radians(25)
                   for p in points):
            raise RobotError("偏离示教路线")
        if here.distance(anchor) > .01 or abs(angle(here.yaw_rad-anchor.yaw_rad)) > radians(1):
            anchor, progress = here, now
        if now-progress > 8 or now-begin > 180:
            raise RobotError("导航无进展或超时")
        if not any(flags) and here.distance(points[-1]) <= .03 and abs(
                angle(here.yaw_rad-points[-1].yaw_rad)) <= radians(3):
            if stable is None:
                stable = now
            if now-stable >= .5:
                return
        else:
            stable = None
        sleep(.08)


def replay(console, points, log):
    positions = [dict(x=p.x_m, y=p.y_m, yaw=p.yaw_rad) for p in points]
    console.ready()
    console.stationary()
    with console.control():
        console.stationary()
        console._call("mode", {"kind": "navigation", "value": 0})
        console._call("mode", {"kind": "chassis", "value": 1})
        if console.rpc("ChassisController/GetControlMode").get("mode") != 1:
            raise RobotError("未进入相对位置模式")
        console.command("ChassisController/SetTrajectoryCoordSystemMode", coordinate_system_mode=1)
        console.command("ChassisController/ResetNavigationChunkId")
        stamp, start = console.stationary()
        log.samples.append([monotonic()-log.start, start.x_m, start.y_m, start.yaw_rad, False, False])
        try:
            console.command("ChassisController/SendRelativePoseBasedRobotToNavigation",
                            chunk_id=0, positions=positions)
            monitor(console, points, start, stamp, log)
            _, end = console.stationary()
            actual = end.relative_to(start)
            if (actual.distance(points[-1]) > .03
                    or abs(angle(actual.yaw_rad-points[-1].yaw_rad)) > radians(3)):
                raise RobotError("停稳后终点偏差超限")
            log.samples.append([monotonic()-log.start, end.x_m, end.y_m, end.yaw_rad, False, False])
            log.data["reached"] = True
        except BaseException:
            # The control context additionally requests /api/stop before release.
            try:
                console.command("Navigation/CancelNavigation")
            except Exception as exc:
                print("未确认取消导航", exc, flush=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("record", type=Path)
    parser.add_argument("--server", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只读检查服务和停稳状态")
    mode.add_argument("--execute-empty", action="store_true",
                      help="确认示教起点、双爪空载、路线净空、有人全程值守实体急停，执行一次去程")
    args = parser.parse_args()
    points = read_route(args.record)
    print(len(points), "个路点，目标", points[-1], flush=True)
    console = ReplayConsole(args.server)
    if args.check:
        state = console.ready()
        print("owned", state["owned"], "mode", console.rpc("ChassisController/GetControlMode"))
        print("stationary", console.stationary())
    elif args.execute_empty:
        log = MoveLog(RUNS / "console", None, "to_tray_2", points[-1])
        log.data.update(mode="console", source=args.record.name)
        try:
            replay(console, points, log)
        except BaseException as exc:
            log.save(f"{type(exc).__name__} {exc}")
            raise
        log.save()


if __name__ == "__main__":
    main()
