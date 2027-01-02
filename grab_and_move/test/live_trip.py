"""单向联测。outbound 抓瓶并准备倾倒，carry 原侧夹爪已持瓶，仅行驶到托盘 2，return 返回托盘 1。默认离线预览。"""

import argparse
from contextlib import contextmanager
from datetime import datetime
from functools import partial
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
from grab_and_move.console_feedback import (RETRY_DELAYS, TelemetryUnavailable, check_contact, finite_number,
                                            fresh_stamp, holding_opening)
from grab_and_move.pick_gpt import gpt_pose_planner
from grab_and_move.pour_console import ConsoleHTTPError
from grab_and_move.test import live_compare, live_pick, live_round_trip as trip
from grab_and_move.test.chassis_console import ChassisConsole
from grab_and_move.pick_gpt import POSITION_SIDES
from grab_and_move.test.route_recovery import read_drive_checkpoint, remaining_motion, resume_position
from grab_and_move.test.pick_console import (PickHTTP, SIDES, SITE_WARNINGS, check_calibration, check_resume,
                                             opening, stationary)
from grab_and_move.tools import RUNS
from robot.errors import RobotError, TransientReadError


# 仅延长联测控制台只读重试。行驶中的停车和断点恢复仍由路线层处理。
FEEDBACK_RETRY_DELAYS = RETRY_DELAYS + (1.,) * 7 + (2.,) * 20


def retry_feedback(read):
    """停稳检查按整组重读，避免把超时前的状态与后来的里程计配对。"""
    for attempt, delay in enumerate((*FEEDBACK_RETRY_DELAYS, None), 1):
        try:
            return read()
        except TransientReadError as exc:
            if delay is None:
                raise
            print(f"控制台反馈中断，{exc}，{delay:g} 秒后重新读取"
                  f"（第 {attempt}/{len(FEEDBACK_RETRY_DELAYS)} 次重试）。", flush=True)
            sleep(delay)


class TripConsole(ChassisConsole):
    """姿态与底盘分段接管，持续检查原侧夹爪开度和持物信号。"""

    def __init__(self, server):
        super().__init__(server)
        self.arm = "left"
        self.baseline = None
        self.resume_opening = None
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

    def stationary(self, *, for_drive=True, retry=True):
        self._checking_stop = True
        try:
            read = partial(super().stationary, for_drive=for_drive)
            return retry_feedback(read) if retry else read()
        finally:
            self._checking_stop = False

    def start_carry(self, bottle=None, *, detect_arm=False):
        if bottle is not None:
            self.arm = bottle.arm
        if detect_arm:
            # 回程只在启动时判侧，后续不能在夹持丢失时切换到另一爪。
            status = self.ready(required=("health", "left_grip", "right_grip"))
            candidates = [side for side in SIDES if holding_opening(opening(status, side), side, status)]
            if len(candidates) != 1:
                raise RobotError("无法唯一判断回程持瓶侧，请核实双爪开度及夹持状态")
            self.arm = candidates[0]
        else:
            status = self.ready(required=("health", self.arm+"_grip"))
        baseline = opening(status, self.arm) if bottle is None else bottle.opening_rad
        if not holding_opening(baseline, self.arm, status):
            raise RobotError(f"{self.arm} 爪开度 {baseline} 不满足持瓶移动条件")
        self.baseline = baseline
        self._check_carry(status)
        print(f"{self.arm} 爪持瓶初始开度 {baseline:.3f} rad，跨阶段监测开度。", flush=True)
        if not self.contact_seen:
            print("整机持物标志未知，无法通过开度识别开度不变的滑脱。", flush=True)

    def _contact(self, value):
        self.contact_seen = check_contact(self.contact_seen, value)

    def _check_carry(self, status):
        fresh_stamp(status, "health")
        self._contact(status["readings"]["health"]["execution"].get("is_holding_object"))
        value = opening(status, self.arm)
        if not holding_opening(value, self.arm, status):
            raise RobotError(f"{self.arm} 爪开度异常 {self.baseline:.3f} → {value:.3f} rad")
        if self.resume_opening is not None and abs(value-self.resume_opening) > .04:
            raise RobotError(f"{self.arm} 爪开度偏离断点 {self.resume_opening:.3f} → {value:.3f} rad")

    def status(self, *, lift=False):
        fetch = super().status
        single_read = self._guard is not None or self._checking_stop

        def read():
            status = fetch(lift=lift)
            if self.baseline is not None:
                try:
                    self._check_carry(status)
                except TelemetryUnavailable:
                    # lift-head 不一定会唤醒夹爪。若在这里原页重试，ready 就无法切到 arms。
                    if not lift or single_read:
                        raise
                    status = fetch(lift=False)
                    self._check_carry(status)
            else:
                fresh_stamp(status, "health")
            if lift:
                # 即使切过页面，也只接受同一份快照中同时有效的升降和持瓶反馈。
                fresh_stamp(status, "lift")
            return status

        # 行驶时由路线层先停车，停稳检查由 stationary 整组复读，避免多层重试。
        if single_read:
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


def check_pick(http, directory, *, resume=None):
    cal = live_pick.load_calibration(directory / "common.json")
    check_calibration(cal)
    if resume is not None:
        cal = live_pick.position_calibration(directory, cal, resume["position"])
    _, _, status = http.capture(1)
    stationary(status, cal, warnings=SITE_WARNINGS, before_control=True)
    if resume is not None:
        if status.get("owned") is not False:
            raise RobotError("恢复前须释放控制权")
        check_resume(status, resume, cal)
        print("四路相机、原侧夹爪持瓶断点及原瓶位标定检查通过。", flush=True)
        return cal
    if (status.get("owned") is not False
            or status["readings"]["health"]["execution"].get("is_holding_object") is True):
        raise RobotError("抓瓶前须释放控制权且双爪空载")
    print("四路相机及公共标定检查通过，具体瓶位标定在识别后加载。", flush=True)
    return cal


def pick(console, http, args, cal, step, *, resume=None):
    from openai import OpenAI

    label = "继续原侧夹爪持瓶平移" if resume else "抓取"
    print(f"[1/5] {label} {args.color}，向 {args.model} 发送四路图像，产生 API 费用。", flush=True)
    if resume:
        step.update(resume_job=resume["job"]["id"], position=resume["position"])
    with OpenAI(max_retries=0, timeout=35.) as client:
        bottle = live_pick.run_pick(http, args.color, cal, args.calibration_dir,
                                    gpt_pose_planner(client, args.model), confirmation=ConfirmationFree(),
                                    resume=resume, expected_position=args.position)
    if (bottle.color != args.color or bottle.initial_detection is None
            or bottle.arm != POSITION_SIDES.get(bottle.initial_detection.position)
            or bottle.arm != bottle.initial_detection.side):
        raise RobotError("抓取结果与目标颜色或持瓶臂不符")
    step.update(color=bottle.color, position=bottle.initial_detection.position, opening_rad=bottle.opening_rad)
    step.update(arm=bottle.arm, table_regrasp=True)
    console.start_carry(bottle)
    step["pose"] = trip.check_pose(console, held=bottle.arm, height=cal["lift_m"])
    step.update(ok=True, duration_s=monotonic()-step["start"])


def check_carry_pose(console, *, for_drive=False, mode_server=None):
    # 独立启动时没有本次回零任务，按最新实测值核对移动姿态。
    pose = trip.check_pose(console, held=console.arm, height=.50, for_drive=for_drive, mode_server=mode_server)
    for side, angles in pose["joints_deg"].items():
        error = max(map(abs, angles))
        if error > trip.JOINT_TOL_DEG:
            raise RobotError(f"{side} 臂未回零，最大关节偏差 {error:.2f}°，不能直接持瓶行驶")
    return pose


def check_prepared(console, args, server, route):
    """旧版在移动准备释放时中止的日志没有任务编号，用原始时间窗核对最后的关节任务。"""
    path = args.resume_prepared
    log = json.loads(path.read_text(encoding="utf-8"))
    steps = log["steps"]
    if (log["server"] != server or log["backend"] != "sdk" or log["map_name"] != route.map_name
            or log["direction"] != "outbound" or log["ok"] is not False
            or log.get("error") != "ConsoleHTTPError 控制台 control/release HTTP 403"
            or [s["trial"] for s in steps] != ["pick", "prepare"]
            or steps[0]["ok"] is not True or steps[1]["ok"] is not False):
        raise RobotError("需要同机同地图、抓瓶成功且移动准备释放控制权时返回 403 的原始去程日志")
    pick_step, prepare = steps
    arm = POSITION_SIDES.get(pick_step["position"])
    if (not arm or log["arm"] != arm or pick_step["arm"] != arm
            or log["color"] != args.color or pick_step["color"] != args.color
            or args.position and args.position != pick_step["position"]
            or not holding_opening(log[arm+"_opening_rad"], arm)
            or pick_step["opening_rad"] != log[arm+"_opening_rad"]):
        raise RobotError("移动准备断点的瓶色、原瓶位、持瓶侧或开度不符")
    console.arm = arm
    console.resume_opening = pick_step["opening_rad"]
    console.start_carry()
    job = console.ready().get("job") or {}
    start = datetime.fromisoformat(log["time"]).timestamp() + prepare["start"] - pick_step["start"]
    if (not job.get("id") or not finite_number(job.get("started")) or not finite_number(job.get("finished"))
            or not start <= job["started"] <= job["finished"] <= path.stat().st_mtime):
        raise RobotError("最后任务与移动准备日志时间不符，禁止续跑")
    pose = trip.check_pose(console, height=.50, targets=trip.HOME_DEG, held=arm, for_drive=True,
                           release_job_id=job["id"])
    print(f"已核实 {arm} 爪开度及移动准备姿态，最大关节偏差 {pose['max_error_deg']:.2f}°。", flush=True)
    return [pick_step, dict(trial="prepare", ok=True, pose=pose, verified_job_id=job["id"])]


def run(args):
    outbound = args.direction == "outbound"
    carry = args.direction == "carry"
    steps = {"outbound": trip.OUTBOUND, "carry": trip.CARRY, "return": trip.RETURN}[args.direction]
    if args.resume_drive and args.direction == "return":
        steps = trip.RETURN[1:]  # 原日志的准备动作已完成，当前高度及关节仍须复核。
    route = load_standard_route("return_home" if args.direction == "return" else "to_tray_2",
                                arm=None if args.empty else args.arm)
    label = "续跑原侧夹爪持瓶平移" if args.resume_carry else "抓取"
    labels = ([f"{label} {args.color}（ConfirmationFree）"] if outbound else []) + [label for _, label in steps]
    if args.resume_prepared:
        steps = trip.OUTBOUND[1:]
        labels = [f"复核 {args.color} 移动准备断点"] + [name for _, name in steps]
    print(route.map_name, "sdk", " → ".join(labels))
    if args.direction == "return" and not args.empty and args.arm is None:
        print("回程启动时根据双爪开度判断持瓶侧。", flush=True)
    else:
        print("回程空爪" if args.empty else "原侧夹爪持瓶移动", flush=True)
    drive_resume = None
    if args.resume_drive:
        console = TripConsole(args.server)
        server = f"{console.host}:50051"
        drive_resume, console.resume_opening, color = read_drive_checkpoint(
            args.resume_drive, server, arm=args.arm, returning=args.direction == "return")
        stage = route.stages[drive_resume.stage-1]
        print(f"{server}，瓶色 {color or '未记录'}，原侧夹爪记录开度 {console.resume_opening:.3f} rad，"
              f"断点阶段 {drive_resume.stage}，{stage.kind}，进度 {drive_resume.progress_m:.3f} m。")
        if carry:
            print("只继续底盘行驶，到托盘 2 后停稳。不会抓瓶、升降、调整双臂或松爪。", flush=True)
        else:
            print("跳过移动准备，续跑到托盘 1，停稳验收后降至 40 cm。不会回零双臂或松爪。", flush=True)
    if not (args.execute or args.check):
        print("仅预览，未连接设备。")
        return
    live_compare.require_sdk()
    if not drive_resume:
        console = TripConsole(args.server)
        server = f"{console.host}:50051"
    if args.arm is not None:
        console.arm = args.arm
    held = None if args.empty else console.arm
    resume = None
    if args.resume_prepared:
        verified_steps = check_prepared(console, args, server, route)
        held = console.arm
    elif outbound:
        http = PickHTTP(args.server)
        if args.resume_carry:
            resume = json.loads(args.resume_carry.read_text(encoding="utf-8"))
            if (not isinstance(resume, dict) or resume.get("action") != "carry"
                    or resume.get("server") != f"{http.host}:{http.port}" or resume.get("color") != args.color
                    or resume.get("position") not in POSITION_SIDES
                    or args.position and resume["position"] != args.position):
                raise RobotError("恢复记录的操作、设备、目标颜色或原瓶位不符")
        cal = check_pick(http, args.calibration_dir, resume=resume)
        if resume:
            console.arm = POSITION_SIDES[resume["position"]]
            console.start_carry()
        console.stationary(for_drive=args.check)
    elif carry or drive_resume:
        console.start_carry()
        start_pose = check_carry_pose(console, for_drive=True)
    else:
        if not args.empty:
            console.start_carry(detect_arm=args.arm is None)
            held = console.arm
            route = load_standard_route("return_home", arm=held)
        trip.check_pose(console, held=held, for_drive=args.check)
    if drive_resume:
        precheck = dict(start=monotonic(), samples=[])
        with live_compare.sdk_transport(console, lambda: None, server=server) as base:
            live_compare.route_probe(console, base, precheck)
        current = resume_position(route, drive_resume, precheck["samples"])
        delta = current.pose.relative_to(drive_resume.pose)
        detail = remaining_motion(route.stages[current.stage-1], current.pose, current.progress_m)
        print(f"连续 3 帧符合当前阶段要求。相对最后记录前移 {100*delta.x_m:.2f} cm，"
              f"左移 {100*delta.y_m:.2f} cm，{detail}。")
    elif not args.resume_prepared or args.check:
        trip.check_start(console, server, route.start, auto_localize=args.execute)
    if args.check:
        print("只读检查通过，未申请控制权，未调用 GPT。")
        return
    if not drive_resume:
        print("行驶中看门狗超时或零速应答丢失会请求独立停车，原控制权下复核通过后将自动续跑。"
              "全程保持净空并值守急停，Ctrl+C 中止。", flush=True)
    if args.resume_prepared:
        print("将跳过抓瓶和移动准备，继续至托盘 2 倾倒准备位。请核实原瓶直立夹稳、路径净空且有人值守急停。")
        if input("输入 RESUME 确认续跑，其他输入取消 > ").strip() != "RESUME":
            raise RobotError("取消续跑，未申请控制权")
        # 确认前不启动定位，也不接管。确认后再按当前路线检查地图和持瓶姿态。
        trip.check_start(console, server, route.start, auto_localize=True)
        rechecked = check_prepared(console, args, server, route)
        if (verified_steps[0] != rechecked[0]
                or verified_steps[1]["verified_job_id"] != rechecked[1]["verified_job_id"]):
            raise RobotError("确认期间抓瓶记录或关节任务发生变化，禁止续跑")
        verified_steps = rechecked
        console.resume_opening = None
    if drive_resume:
        print("请确认原故障已排除、独立停车通道可用、定位稳定、停稳后未被移车、原侧夹爪仍夹稳原瓶、"
              "当前定位地图为 tray_map_01、内置规划已关闭、余程和转身范围净空，现场有人值守实体急停。")
        print("本次确认覆盖剩余行程。途中短暂断流会先停车，必要时重启定位并重新接管，"
              "复核通过后自动续跑，不再询问。要终止请按 Ctrl+C。", flush=True)
        if input("确认后将接管、试发停车并复核，通过后立即续行。输入 RESUME，其他输入取消 > ").strip() != "RESUME":
            raise RobotError("取消恢复，未接管")
        start_pose = check_carry_pose(console, for_drive=True)
    now = datetime.now().astimezone()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    path = args.log_dir / f"{args.direction}_{now:%Y%m%d_%H%M%S_%f}.json"
    log = dict(time=now.isoformat(), direction=args.direction, server=server, map_name=route.map_name,
               backend="sdk", color=args.color, steps=[], ok=False)
    if carry or drive_resume:
        log["start_pose"] = start_pose
    if drive_resume:
        log.update(resume_drive=str(args.resume_drive), color=color,
                   original_opening_rad=console.resume_opening, operator_confirmed=True)
    with path.open("x", encoding="utf-8") as dest:
        try:
            if args.resume_prepared:
                log.update(resume_prepared=str(args.resume_prepared), steps=verified_steps, operator_confirmed=True)
            elif outbound:
                step = dict(trial="pick", confirmation="free", start=monotonic(), ok=False)
                log["steps"].append(step)
                pick(console, http, args, cal, step, resume=resume)
                held = console.arm
            log["arm"] = held
            if held:
                log[held+"_opening_rad"] = console.baseline
            trip.run(console, server, log, steps=steps, held=held, auto_localize=True, drive_resume=drive_resume)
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
        print(f"已到托盘 2 并完成倾倒姿态准备，仍由 {held} 爪持瓶，未倾倒。")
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
    parser.add_argument("--arm", choices=("left", "right"), help="指定持瓶侧，carry 默认 left，return 默认按双爪开度判断")
    parser.add_argument("--position", choices=POSITION_SIDES, help="去程抓取前核对指定原瓶位")
    parser.add_argument("--color", choices=get_args(Color), help="去程抓取颜色")
    parser.add_argument("--resume-carry", type=Path, help="去程从原侧夹爪已抬升、水平移瓶尚未完成的记录续跑")
    parser.add_argument("--resume-prepared", type=Path, help="从移动准备释放 403 的原始去程日志续跑到倾倒准备位")
    parser.add_argument("--resume-drive", type=Path, help="从持瓶行驶故障日志人工恢复，回程须指定 --arm")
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
    if args.resume_prepared and (args.direction != "outbound" or args.resume_carry or args.resume_drive
                                 or not (args.check or args.execute)):
        parser.error("--resume-prepared 仅适用于 outbound --check 或 --execute，不可与其他恢复入口混用")
    if args.resume_drive and (args.direction not in ("carry", "return") or not args.server
                              or args.start_localization or args.resume_carry or args.empty):
        parser.error("--resume-drive 仅搭配持瓶 carry 或 return 和 --server，不能与定位启动或抓瓶恢复混用")
    if args.resume_drive and args.direction == "return" and not args.arm:
        parser.error("回程断点恢复须用 --arm 指定原持瓶侧")
    if args.resume_carry and (args.direction != "outbound" or not (args.check or args.execute)):
        parser.error("--resume-carry 只适用于 outbound --check 或 --execute")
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
    if args.position and args.direction != "outbound":
        parser.error("--position 仅用于 outbound，carry 和 return 请用 --arm 指定持瓶侧")
    if args.direction == "outbound" and args.arm:
        parser.error("outbound 按识别瓶位选择手臂，请用 --position 核对原瓶位")
    if args.direction != "return":
        args.arm = args.arm or "left"
    if args.direction == "outbound":
        if args.empty or not args.color:
            parser.error("去程必须指定 --color，不能使用 --empty")
        if args.execute and not args.resume_prepared and (not args.model or not os.getenv("OPENAI_API_KEY", "").strip()):
            parser.error("去程执行需要 OPENAI_API_KEY 及 --model 或 OPENAI_MODEL")
    elif args.direction == "carry":
        if args.empty or args.color:
            parser.error("carry 仅用于原侧夹爪已持瓶、已准备移动的去程，不接受 --empty 或 --color")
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
