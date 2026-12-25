"""单向连续联测。去程抓瓶并准备倾倒，回程仅移动。默认离线预览。"""

import argparse
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import sys
from time import monotonic
from typing import get_args

from controller.types import Color
from grab_and_move import ConfirmationFree, load_standard_route
from grab_and_move.console_feedback import finite_number, fresh_stamp
from grab_and_move.pick_gpt import gpt_pose_planner
from grab_and_move.test import live_compare, live_pick, live_round_trip as trip
from grab_and_move.test.console_replay import ReplayConsole
from grab_and_move.test.pick_console import PickHTTP, SITE_WARNINGS, check_calibration, opening, stationary
from grab_and_move.tools import RUNS
from robot.errors import RobotError


class TripConsole(ReplayConsole):
    """姿态与底盘分段接管，跨租约沿用同一个左爪夹持基准。"""

    def __init__(self, server):
        super().__init__(server)
        self.baseline = None
        self.contact_seen = False

    def start_carry(self, bottle=None):
        status = self.ready(required=("health", "left_grip"))
        baseline = opening(status, "left") if bottle is None else bottle.opening_rad
        if not finite_number(baseline) or not .15 < baseline < .72:
            raise RobotError(f"左爪开度 {baseline} 不满足持瓶移动条件")
        self.baseline = baseline
        self._check_carry(status)
        print(f"左爪持瓶基准 {baseline:.3f} rad，跨阶段监测开度。", flush=True)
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
        if not .15 < value < .72 or abs(value - self.baseline) > .04:
            raise RobotError(f"左爪开度异常 {self.baseline:.3f} → {value:.3f} rad")

    def status(self, *, lift=False):
        status = super().status(lift=lift)
        if self.baseline is not None:
            self._check_carry(status)
        return status

    def check_load(self, execution):
        if self.baseline is None:
            return super().check_load(execution)
        self._contact(execution.get("is_holding_object"))
        # 底盘速度模式下不能使用会拒绝 drive.active 的静止姿态接口。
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
    console.start_carry(bottle)
    step["pose"] = trip.check_pose(console, held="left", height=cal["lift_m"])
    step.update(ok=True, duration_s=monotonic()-step["start"])


def run(args):
    outbound = args.direction == "outbound"
    steps = trip.OUTBOUND if outbound else trip.RETURN
    route = load_standard_route("to_tray_2" if outbound else "return_home")
    labels = ([f"抓取 {args.color}（ConfirmationFree）"] if outbound else []) + [label for _, label in steps]
    print(route.map_name, args.backend, " → ".join(labels))
    print("回程空爪" if args.empty else "左爪持瓶移动", flush=True)
    if not (args.execute or args.check):
        print("仅预览，未连接设备。")
        return
    console = TripConsole(args.server)
    server = f"{console.host}:50051" if args.backend == "sdk" else f"{console.host}:{console.port}"
    held = None if args.empty else "left"
    if outbound:
        http = PickHTTP(args.server)
        cal = check_pick(http, args.calibration_dir)
        console.stationary()
    else:
        if not args.empty:
            console.start_carry()
        trip.check_pose(console, held=held)
    trip.check_start(console, server, route.start, args.backend)
    if args.check:
        print("只读检查通过，未申请控制权，未调用 GPT。")
        return
    now = datetime.now().astimezone()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    path = args.log_dir / f"{args.direction}_{now:%Y%m%d_%H%M%S_%f}.json"
    log = dict(time=now.isoformat(), direction=args.direction, server=server, map_name=route.map_name,
               backend=args.backend, color=args.color, steps=[], ok=False)
    with path.open("x", encoding="utf-8") as dest:
        try:
            if outbound:
                step = dict(trial="pick", confirmation="free", start=monotonic(), ok=False)
                log["steps"].append(step)
                pick(console, http, args, cal, step)
            log["left_opening_rad"] = console.baseline
            trip.run(console, server, log, steps=steps, backend=args.backend, held=held)
            log["ok"] = True
        except BaseException as exc:
            log["error"] = describe_error(exc)
            raise
        finally:
            print("联测记录", path, flush=True)
            json.dump(log, dest, ensure_ascii=False, allow_nan=False, indent=2)
    print("已到托盘 2 并完成倾倒姿态准备，仍由左爪持瓶，未倾倒。" if outbound else
          "已回到托盘 1 并完成移动结束动作，未操作夹爪。")


def describe_error(exc):
    if type(exc).__module__.startswith("openai"):
        return type(exc).__name__
    return f"{type(exc).__name__} {exc}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("direction", choices=("outbound", "return"))
    parser.add_argument("--server", help="控制台 HOST 或 HOST:8088，SDK 使用同机 50051 端口")
    parser.add_argument("--backend", choices=live_compare.BACKENDS, default="console")
    parser.add_argument("--color", choices=get_args(Color), help="去程抓取颜色")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument("--calibration-dir", type=Path, default=live_pick.DEFAULT_CALIBRATION_DIR)
    parser.add_argument("--empty", action="store_true", help="仅回程，现场已确认双爪空载")
    parser.add_argument("--log-dir", type=Path, default=RUNS/"trip")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只读检查，不接管、不调用 GPT")
    mode.add_argument("--execute", action="store_true", help="已确认负载、定位、路径净空和急停值守，立即连续执行")
    args = parser.parse_args(argv)
    if (args.check or args.execute) and not args.server:
        parser.error("只读检查或执行需要 --server")
    if args.direction == "outbound":
        if args.empty or not args.color:
            parser.error("去程必须指定 --color，不能使用 --empty")
        if args.execute and (not args.model or not os.getenv("OPENAI_API_KEY", "").strip()):
            parser.error("去程执行需要 OPENAI_API_KEY 及 --model 或 OPENAI_MODEL")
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
