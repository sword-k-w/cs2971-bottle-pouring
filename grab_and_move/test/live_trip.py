"""单向联测。outbound 抓瓶并准备倾倒，carry 左爪已持瓶，仅行驶到托盘 2，return 返回托盘 1。默认离线预览。"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from http.client import IncompleteRead
import json
import logging
import os
from pathlib import Path
import sys
from time import monotonic, sleep
from typing import get_args

from controller.types import Color
from grab_and_move import ConfirmationFree, load_standard_route
from grab_and_move.console_feedback import RETRY_DELAYS, fresh_stamp, holding_opening
from grab_and_move.pick_gpt import gpt_pose_planner
from grab_and_move.pour_console import ConsoleHTTPError
from grab_and_move.test import live_compare, live_pick, live_round_trip as trip
from grab_and_move.test.console_replay import ReplayConsole
from grab_and_move.test.pick_console import PickHTTP, SITE_WARNINGS, check_calibration, opening, stationary
from grab_and_move.tools import RUNS
from robot.errors import RobotError, TransientReadError


def retry_feedback(read):
    """停稳检查按整组重读，避免把超时前的状态与后来的里程计配对。"""
    for delay in (*RETRY_DELAYS, None):
        try:
            return read()
        except TransientReadError as exc:
            if delay is None:
                raise
            print(f"控制台反馈中断，{exc}，{delay} 秒后重新读取。", flush=True)
            sleep(delay)


class TripConsole(ReplayConsole):
    """姿态与底盘分段接管，持续检查左爪开度和持物信号。"""

    def __init__(self, server):
        super().__init__(server)
        self.baseline = None
        self.contact_seen = False
        self._guard = None
        self._checking_stop = False

    @contextmanager
    def drive_feedback(self, guard):
        self._guard = guard
        try:
            yield
        finally:
            self._guard = None

    def _request_once(self, path, body, *, timeout_s):
        return super()._call(path, body, timeout_s=timeout_s)

    def _call(self, path, body=None, *, timeout_s=1.):
        key = body.get("key") if path == "rpc" and isinstance(body, dict) else None
        feedback = (body is None and path in ("status", "status?page=arms", "status?page=lift-head")
                    or key in ("RobotStatus/GetRobotStatus", "ChassisController/GetOdometry",
                               "Navigation/GetMapList"))
        if not feedback:
            return self._request_once(path, body, timeout_s=timeout_s)

        # 非零速度下只读一次，给零速应答预留时间。超时后由路线层先停车。
        if self._guard is not None:
            timeout_s = min(timeout_s, self._guard.deadline - monotonic() - .04)
            if timeout_s <= 0:
                raise TransientReadError(f"{key or path} 读取时间不足，先停车")

        def read():
            try:
                return self._request_once(path, body, timeout_s=timeout_s)
            except ConsoleHTTPError as exc:
                if exc.status not in (502, 503, 504):
                    raise
                raise TransientReadError(str(exc)) from exc
            except (TimeoutError, ConnectionError, IncompleteRead) as exc:
                raise TransientReadError(f"{key or path} {type(exc).__name__} {exc}") from exc

        if key == "Navigation/GetMapList":
            return retry_feedback(read)
        return read()

    def stationary(self):
        self._checking_stop = True
        try:
            return retry_feedback(super().stationary)
        finally:
            self._checking_stop = False

    def start_carry(self, bottle=None):
        status = self.ready(required=("health", "left_grip"))
        baseline = opening(status, "left") if bottle is None else bottle.opening_rad
        if not holding_opening(baseline, "left", status):
            raise RobotError(f"左爪开度 {baseline} 不满足持瓶移动条件")
        self.baseline = baseline
        self._check_carry(status)
        print(f"左爪持瓶初始开度 {baseline:.3f} rad，跨阶段监测开度。", flush=True)
        if not self.contact_seen:
            print("整机持物标志未知，无法通过开度识别开度不变的滑脱。", flush=True)

    def _contact(self, value):
        if value is False or (self.contact_seen and value is not True):
            raise RobotError("持物反馈丢失")
        self.contact_seen = self.contact_seen or value is True

    def _check_carry(self, status):
        fresh_stamp(status, "health")
        self._contact(status["readings"]["health"]["execution"].get("is_holding_object"))
        value = opening(status, "left")
        if not holding_opening(value, "left", status):
            raise RobotError(f"左爪开度异常 {self.baseline:.3f} → {value:.3f} rad")

    def status(self, *, lift=False):
        fetch = super().status

        def read():
            status = fetch(lift=lift)
            if self.baseline is not None:
                self._check_carry(status)
            else:
                fresh_stamp(status, "health")
            if lift:
                fresh_stamp(status, "lift")
            return status

        # 行驶时由路线层先停车，停稳检查由 stationary 整组复读，避免多层重试。
        if self._guard is not None or self._checking_stop:
            return read()
        return retry_feedback(read)

    def check_load(self, execution):
        if self.baseline is None:
            return super().check_load(execution)
        self._contact(execution.get("is_holding_object"))
        # 行驶中只读取夹持反馈，保留当前控制权和读超时限制。
        status = self._call("status?page=arms", timeout_s=.2)
        if (status.get("connected") is not True or status.get("telemetry_paused")
                or (self._token and status.get("mine") is not True)):
            raise RobotError("持瓶监测失去遥测或控制权")
        self._check_carry(status)


def check_pick(http, directory):
    cal = live_pick.load_calibration(directory / "common.json")
    check_calibration(cal)
    _, _, status = http.capture(1)
    stationary(status, cal, warnings=SITE_WARNINGS, before_control=True)
    if (status.get("owned") is not False
            or status["readings"]["health"]["execution"].get("is_holding_object") is True):
        raise RobotError("抓瓶前须释放控制权且双爪空载")
    print("四路相机及公共标定检查通过，具体瓶位标定在识别后加载。", flush=True)
    return cal


def pick(console, http, args, cal, step):
    from openai import OpenAI

    print(f"[1/5] 抓取 {args.color}，向 {args.model} 发送四路图像，产生 API 费用。", flush=True)
    with OpenAI(max_retries=0, timeout=35.) as client:
        bottle = live_pick.run_pick(http, args.color, cal, args.calibration_dir,
                                    gpt_pose_planner(client, args.model), confirmation=ConfirmationFree())
    if bottle.arm != "left" or bottle.color != args.color or bottle.initial_detection is None:
        raise RobotError("抓取结果与目标颜色或持瓶臂不符")
    step.update(color=bottle.color, position=bottle.initial_detection.position, opening_rad=bottle.opening_rad)
    if bottle.handoff_quality is not None:
        step.update(handoff_quality=asdict(bottle.handoff_quality),
                    table_regrasp=not bottle.handoff_quality.acceptable)
    console.start_carry(bottle)
    step["pose"] = trip.check_pose(console, held="left", height=cal["lift_m"])
    step.update(ok=True, duration_s=monotonic()-step["start"])


def check_carry_pose(console):
    # 独立启动时没有本次回零任务，按最新实测值核对移动姿态。
    pose = trip.check_pose(console, held="left", height=.50)
    for side, angles in pose["joints_deg"].items():
        error = max(map(abs, angles))
        if error > trip.JOINT_TOL_DEG:
            raise RobotError(f"{side} 臂未回零，最大关节偏差 {error:.2f}°，不能直接持瓶行驶")
    return pose


def run(args):
    outbound = args.direction == "outbound"
    carry = args.direction == "carry"
    steps = {"outbound": trip.OUTBOUND, "carry": trip.CARRY, "return": trip.RETURN}[args.direction]
    route = load_standard_route("return_home" if args.direction == "return" else "to_tray_2")
    labels = ([f"抓取 {args.color}（ConfirmationFree）"] if outbound else []) + [label for _, label in steps]
    print(route.map_name, "sdk", " → ".join(labels))
    print("回程空爪" if args.empty else "左爪持瓶移动", flush=True)
    if not (args.execute or args.check):
        print("仅预览，未连接设备。")
        return
    live_compare.require_sdk()
    console = TripConsole(args.server)
    server = f"{console.host}:50051"
    held = None if args.empty else "left"
    if outbound:
        http = PickHTTP(args.server)
        cal = check_pick(http, args.calibration_dir)
        console.stationary()
    elif carry:
        console.start_carry()
        start_pose = check_carry_pose(console)
    else:
        if not args.empty:
            console.start_carry()
        trip.check_pose(console, held=held)
    trip.check_start(console, server, route.start, auto_localize=args.execute)
    if args.check:
        print("只读检查通过，未申请控制权，未调用 GPT。")
        return
    now = datetime.now().astimezone()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    path = args.log_dir / f"{args.direction}_{now:%Y%m%d_%H%M%S_%f}.json"
    log = dict(time=now.isoformat(), direction=args.direction, server=server, map_name=route.map_name,
               backend="sdk", color=args.color, steps=[], ok=False)
    if carry:
        log["start_pose"] = start_pose
    with path.open("x", encoding="utf-8") as dest:
        try:
            if outbound:
                step = dict(trial="pick", confirmation="free", start=monotonic(), ok=False)
                log["steps"].append(step)
                pick(console, http, args, cal, step)
            log["left_opening_rad"] = console.baseline
            trip.run(console, server, log, steps=steps, held=held, auto_localize=True)
            log["ok"] = True
        except BaseException as exc:
            log["error"] = describe_error(exc)
            raise
        finally:
            print("联测记录", path, flush=True)
            json.dump(log, dest, ensure_ascii=False, allow_nan=False, indent=2)
    if carry:
        print("已到托盘 2，底盘已停稳并释放控制权。保持移动姿态，未操作夹爪。")
    elif outbound:
        print("已到托盘 2 并完成倾倒姿态准备，仍由左爪持瓶，未倾倒。")
    else:
        print("已回到托盘 1 并完成移动结束动作，未操作夹爪。")


def describe_error(exc):
    if type(exc).__module__.startswith("openai"):
        return type(exc).__name__
    return f"{type(exc).__name__} {exc}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("direction", nargs="?", choices=("outbound", "carry", "return"), help="仅启动定位时可省略")
    parser.add_argument("--server", help="机器人 HOST、HOST:50051 或 HOST:8088，底盘 SDK 固定使用 50051")
    parser.add_argument("--backend", choices=("sdk",), help="底盘固定通过 SDK 执行")
    parser.add_argument("--color", choices=get_args(Color), help="去程抓取颜色")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument("--calibration-dir", type=Path, default=live_pick.DEFAULT_CALIBRATION_DIR)
    parser.add_argument("--empty", action="store_true", help="仅回程，现场已确认双爪空载")
    parser.add_argument("--log-dir", type=Path, default=RUNS/"trip")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--start-localization", action="store_true",
                      help="仅通过控制台启动 tray_map_01 定位，释放控制权后验证位姿流")
    mode.add_argument("--check", action="store_true", help="只读检查，不接管、不调用 GPT")
    mode.add_argument("--execute", action="store_true", help="已确认负载、起点、路径净空和急停值守，连续执行并自动恢复地图定位")
    args = parser.parse_args(argv)
    if (args.check or args.execute or args.start_localization) and not args.server:
        parser.error("启动定位、只读检查或执行需要 --server")
    if not args.start_localization and not args.direction:
        parser.error("请指定 outbound、carry 或 return")
    if args.start_localization:
        # 允许直接把去程、回程命令末尾的 --check 换成 --start-localization。
        try:
            live_compare.start_localization(TripConsole(args.server))
            return 0
        except (Exception, KeyboardInterrupt) as exc:
            print("定位启动或验证中止", describe_error(exc), file=sys.stderr)
            return 130 if isinstance(exc, KeyboardInterrupt) else 1
    if args.direction == "outbound":
        if args.empty or not args.color:
            parser.error("去程必须指定 --color，不能使用 --empty")
        if args.execute and (not args.model or not os.getenv("OPENAI_API_KEY", "").strip()):
            parser.error("去程执行需要 OPENAI_API_KEY 及 --model 或 OPENAI_MODEL")
    elif args.direction == "carry":
        if args.empty or args.color:
            parser.error("carry 仅用于左爪已持瓶、已准备移动的去程，不接受 --empty 或 --color")
    elif args.color:
        parser.error("回程不抓瓶，请移除 --color")
    try:
        run(args)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print("联测中止", describe_error(exc), file=sys.stderr)
        if args.execute:
            print("请现场核实停稳、持瓶及控制权状态。不会自动松爪或继续下一步。", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    raise SystemExit(main())
