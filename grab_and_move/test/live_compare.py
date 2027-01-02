"""SDK 底盘测试及双通道只读定位对比。默认离线，启动定位、只读检查与空爪运动为独立操作。"""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime
from functools import partial
import json
from math import ceil, cos, degrees, hypot, radians, sin
from pathlib import Path
from statistics import median
import sys
from threading import Thread
from time import monotonic, sleep

from grab_and_move.routes import BaseGoal, ROUTES, Stage, angle, load_standard_route
from grab_and_move.test.chassis_console import ChassisConsole
from grab_and_move.test.route_recovery import (MAX_RECOVERY_ATTEMPTS, READ_RECOVERY_S, RouteRecovery, read_checkpoint,
                                                recover_feedback, remaining_motion, resume_position)
from grab_and_move.tools import RUNS
from grab_and_move.tools.move_log import read_ground_error
from grab_and_move.route_execution import (MAX_GAP, Checkpoint, ZeroAckLost, as_goal, follow_stages, point, request_zero,
                                           stable_pose, transport_error_name, verify_start, wait_period,
                                           within_stop_tolerance)
from robot.base_velocity import LatestPoseStream, SdkVelocityBase, VelocityGuard, _parse_pose
from robot.errors import MapStreamUnavailable, RobotError, StopUnconfirmed, TransientReadError

BACKENDS = ("sdk", "console")
TRIALS = ("zero", "turn", "drive", *ROUTES)


def require_sdk():
    try:
        import grpc
        import x2robot.sdk as sdk
    except ImportError as exc:
        raise RobotError(f"无法加载底盘 SDK，请检查当前 Python 环境的 x2robot 和 grpcio。{exc}") from exc
    return grpc, sdk


def read_manipulator_mode(server):
    """One read-only SDK query. No robot initialization, lease or mode switch."""
    grpc, sdk = require_sdk()
    options = (("grpc.enable_http_proxy", 0), ("grpc.enable_retries", 0),
               ("grpc.use_local_subchannel_pool", 1))
    try:
        with grpc.insecure_channel(server.removeprefix("x2://"), options=options) as channel:
            mode = sdk.RobotControlStub(channel).get_manipulator_control_mode(timeout=1.).mode
    except Exception as exc:
        raise RobotError(f"SDK 只读复核机械臂模式失败，{type(exc).__name__}，未切换模式") from exc
    if not isinstance(mode, int) or isinstance(mode, bool):
        raise RobotError("SDK 机械臂模式读数无效")
    return int(mode)


class _RouteBase(SdkVelocityBase):
    """Keep one pose subscription for the lifetime of each route channel."""

    def __init__(self, request, check, *, open_chassis, sdk):
        self._open_chassis = open_chassis
        chassis, self._poses = open_chassis()
        super().__init__(request, check, chassis=chassis, sdk=sdk)

    def _read_message(self):
        return self._poses.read(self.pose_timeout_s)

    def _send(self, v, w):
        super()._send(v, w)
        self.discard_pose()

    def discard_pose(self):
        # Never use frames buffered before a lease change or a velocity acknowledgement.
        self._valid_until = None
        self._poses.discard()

    def reset_channel(self):
        self._valid_until = None
        self._chassis, self._poses = self._open_chassis()

    def recover_zero_channel(self, guard, event, deadline):
        # 独立停车已确认。优先让原通道自动重连，至少留 2 秒给零速和双路停稳复核。
        start = monotonic()
        rebuild_at, end = start+2., deadline-2.
        info = event["sdk_reconnect"] = dict(rebuilt=False, probes=0, ready=False)
        try:
            while monotonic() < end:
                guard.health()  # 等待期间继续心跳和持瓶、避障监测。
                if monotonic() >= end:
                    break
                if not info["rebuilt"] and monotonic() >= rebuild_at:
                    guard.console.report("SDK 原通道尚未恢复，保持停车，重建底盘通道并只读复核速度模式。")
                    self.reset_channel()
                    info["rebuilt"] = True
                info["probes"] += 1
                try:
                    self.verify_velocity_mode()
                except Exception as exc:
                    reason = transport_error_name(exc)
                    if not reason:
                        raise
                    info["last_error"] = reason
                    until = end if info["rebuilt"] else min(rebuild_at, end)
                    sleep(max(0., min(.25, until-monotonic())))
                    continue
                if monotonic() >= end:
                    break
                info["ready"] = True
                return
            raise StopUnconfirmed("SDK 通道恢复超时")
        finally:
            info["elapsed_ms"] = 1000*(monotonic()-start)


@contextmanager
def sdk_transport(console, check, *, server, log=None):
    """只共享 HTTP 租约与安全检查。SDK 测试仅建立底盘通道，不初始化双臂。"""
    def request(path, body, timeout):
        start = monotonic()
        try:
            return console._call(path, body, timeout_s=timeout)
        except Exception as exc:
            if log is not None:
                log.setdefault("request_errors", []).append(dict(
                    path=path, elapsed_ms=1000*(monotonic()-start), error=str(exc)))
            raise

    grpc, sdk = require_sdk()

    @contextmanager
    def channel():
        options = (("grpc.enable_http_proxy", 0), ("grpc.enable_retries", 0),
                   ("grpc.use_local_subchannel_pool", 1))
        poses = None
        try:
            with grpc.insecure_channel(server.removeprefix("x2://"), options=options) as ch:
                chassis = sdk.ChassisControllerStub(ch)
                poses = LatestPoseStream(chassis)
                try:
                    yield chassis, poses
                finally:
                    poses.stop()
        finally:
            if poses is not None:
                poses.join()  # channel shutdown cancels a blocked SDK read

    with ExitStack() as channels:
        def open_chassis():
            # 同一时刻只保留一个通道，重建时也不复用旧的底层连接。
            channels.close()
            return channels.enter_context(channel())

        yield _RouteBase(request, check, open_chassis=open_chassis, sdk=sdk)


def start_localization(console, *, read_pose=None):
    """经控制台启动定位。联测通过 SDK 验证恢复，单独启动时仅使用控制台。"""
    name = load_standard_route("to_tray_2").map_name
    state = console.ready()
    if state.get("owned") is not False or (state.get("drive") or {}).get("enabled") is not False:
        raise RobotError("请先退出速度遥控并让当前会话释放控制权")
    maps = console.rpc("Navigation/GetMapList", timeout_s=3.)
    if (maps.get("header", {}).get("is_success") is not True
            or not isinstance(maps.get("map_list"), list)):
        raise RobotError("无法确认机器人上的地图列表")
    if name not in maps["map_list"]:
        raise RobotError(f"机器人中没有地图 {name}")
    console.stationary()
    result = None
    attempted = False
    try:
        with console.control(motion=False):
            console.stationary()
            attempted = True
            try:
                result = console.rpc("Navigation/StartLocalization", timeout_s=8.,
                                     map_name=name, use_init_pose=False)
            except OSError as exc:
                print(f"启动定位应答未收到，{exc}。未重发，将只读检查位姿流。", file=sys.stderr)
    except TimeoutError as exc:
        if not attempted:
            raise RobotError(f"尚未发送定位请求，{exc}") from exc
        # A slow release may hide a successful or timed-out StartLocalization.
        print(f"释放控制权应答超时，{exc}。正在只读核实。", file=sys.stderr)
        try:
            released = console.ready().get("owned") is False
        except (OSError, RobotError):
            released = False
        if not released:
            raise RobotError("控制权释放未确认，请核实控制台状态，勿重复启动定位") from exc
    if result is not None and result.get("is_success") is not True:
        raise RobotError(f"启动定位未成功，{result.get('error_message') or '请检查定位状态'}")

    print(f"已释放控制权，等待 {name} 地图位姿更新。", flush=True)
    deadline = monotonic()+12.
    last = valid = 0
    reason = "未收到连续位姿"
    while monotonic() < deadline:
        t = monotonic()
        try:
            raw = read_pose() if read_pose else console.rpc("ChassisController/GetPoseStream")
        except Exception as exc:
            if not isinstance(exc, (OSError, RobotError)) and "DEADLINE_EXCEEDED" not in str(exc):
                raise
            valid = 0
            reason = str(exc)
        else:
            # 夹持、控制台状态等异常不属于定位启动延迟。
            now = console.status()["time"]
            try:
                p = _parse_pose(raw, now, last)
            except MapStreamUnavailable as exc:
                valid = 0
                reason = str(exc)
                wait_period(t)
                continue
            last = p.stamp_ns
            valid += 1
            if valid == 3:
                print(f"连续收到 3 帧有效 map 位姿，当前 ({p.x_m:.3f} m, {p.y_m:.3f} m, "
                      f"{degrees(p.yaw_rad):.1f}°)。")
                if result is None:
                    raise RobotError(f"定位流已可用，但启动应答缺失，无法确认当前地图为 {name}。请勿重复启动")
                if read_pose is None:
                    print("请用 --check 核对定位。")
                return
        wait_period(t)
    raise RobotError(f"未确认位姿流持续更新，{reason}。请稍后运行 --check")


def probe(console, read_pose, log, count=30, *, retry_slow_feedback=False):
    """仅采样，无租约、无模式切换。坏帧单独计数，不将其复用于运动。"""
    console.ready()
    last = 0
    for _ in range(count):
        t = monotonic()
        row = {"t": t-log["start"]}
        phase = "GetPoseStream"
        try:
            raw = read_pose()
            row["pose_ms"] = 1000*(monotonic()-t)
            phase = "控制台状态"
            now = console._call("status", timeout_s=.2)["time"]
            phase = "地图位姿校验"
            p = _parse_pose(raw, now, last)
            if monotonic()-t >= .2:
                if retry_slow_feedback:
                    raise TransientReadError("slow_map_feedback")
                raise RobotError("slow_map_feedback")
            last = p.stamp_ns
            row.update(pose=point(p), stamp_ns=last, age_ms=1000*now-last/1e6)
        except Exception as exc:
            row["failed_at"] = phase
            row["timeout"] = isinstance(exc, TimeoutError) or "DEADLINE_EXCEEDED" in str(exc)
            row["map_unavailable"] = (isinstance(exc, MapStreamUnavailable)
                                      or (phase == "GetPoseStream" and row["timeout"]))
            row["transient_read"] = isinstance(exc, TransientReadError)
            row["error"] = f"{type(exc).__name__} {exc}"
        row["read_ms"] = 1000*(monotonic()-t)
        log["samples"].append(row)
        wait_period(t)
    bad = [s for s in log["samples"] if "error" in s]
    if bad:
        if len(bad) == count and all(s["failed_at"] == "GetPoseStream" and s["timeout"] for s in bad):
            raise MapStreamUnavailable(
                f"GetPoseStream 全部 {count} 次超时，未收到地图位姿。"
                "请确认 tray_map_01 定位已开启，未启动时可单独运行 --start-localization，"
                "待定位稳定后重试 --check。")
        first = bad[0]
        reason = "超时" if first["timeout"] else first["error"]
        failure = RobotError
        if all(s["map_unavailable"] for s in bad):
            failure = MapStreamUnavailable
        elif all(s["map_unavailable"] or s["transient_read"] for s in bad):
            failure = TransientReadError
        raise failure(f"{len(bad)}/{count} 帧无效，首个错误发生在{first['failed_at']}，{reason}")


def route_probe(console, base, log, *, auto_localize=False, recovering=False):
    """只在联测执行模式、速度模式外恢复定位。失败帧不用于起点或断点校验。"""
    # 初次检查本身不算重试。行驶已中断时，第一组读数就是第 1 次恢复复核。
    attempt = int(recovering)
    missing_map = 0
    while True:
        try:
            probe(console, base._read, log, count=3, retry_slow_feedback=auto_localize and recovering)
            return
        except (MapStreamUnavailable, TransientReadError) as exc:
            if not auto_localize:
                raise
            if attempt >= MAX_RECOVERY_ATTEMPTS:
                label = "定位" if isinstance(exc, MapStreamUnavailable) else "控制台反馈"
                raise RobotError(f"{label}连续 {attempt} 次复核失败，停止联测。{exc}") from exc
            attempt += 1
            no_pose = isinstance(exc, MapStreamUnavailable) and not any("pose" in row for row in log["samples"])
            missing_map = missing_map + 1 if no_pose else 0
            log.setdefault("failed_probes", []).append(log["samples"])
            log["samples"] = []
            if missing_map == 2 and not log.get("localization_restart"):
                console.report("持续未收到新位姿，自动启动 tray_map_01 定位。")
                log["localization_restart"] = True
                base.reset_channel()  # discard the old subscription before restarting localization
                start_localization(console, read_pose=base._read)
            else:
                console.report(f"恢复 {attempt}/{MAX_RECOVERY_ATTEMPTS}，停稳后重新读取 3 帧。{exc}")
            console.stationary()


def _stop_confirmed(reply, elapsed):
    flags = [reply[key] for key in ("ok", "success", "is_success") if key in reply]
    return (elapsed < .25 and not reply.get("error") and reply.get("errors", []) == []
            and all(flag is True for flag in flags)
            and (bool(flags) or reply.get("errors") == []))


class Guard(VelocityGuard):
    def __init__(self, console):
        self.next_heartbeat = 0.
        self.console = console
        self.stop_ack = False
        self.stop_ms = None
        self.stop_error = None
        self.rechecking = False
        super().__init__(stop=self._independent_stop, read_motion=self._motion, clock=monotonic)

    def _independent_stop(self):
        start = monotonic()
        try:
            reply = self.console._call("stop", {}, timeout_s=.25)
        except Exception as exc:
            self.stop_error = type(exc).__name__
            raise
        finally:
            elapsed = monotonic()-start
            self.stop_ms = elapsed*1000
        self.stop_ack = _stop_confirmed(reply, elapsed)

    def arm(self, timeout_s):
        if self.rechecking or (not self.worker.is_alive() and not self.fault):
            raise StopUnconfirmed("复核未通过或速度监测未运行")
        super().arm(timeout_s)

    def begin_watchdog_recheck(self, base, event, *, deadline):
        if event.get("zero_errors"):
            # 零速可能先于 250 ms 截止时间超时。只唤起原线程，避免与它重复请求独立停车。
            self.deadline = min(self.deadline, monotonic())
        # 主循环可能先于监测线程发现超时。等原线程发完停车指令，不能与它并发续跑。
        self.worker.join(timeout=.35)
        event.update(stop_ms=self.stop_ms, stop_ack=self.stop_ack)
        if self.stop_error:
            event["stop_error"] = self.stop_error
        if self.worker.is_alive() or self.quit.is_set() or not self.fault or not self.stop_ack:
            if self.fault and self.stop_ms is not None and not self.stop_error:
                self.fault = "看门狗独立停车应答未确认，禁止续跑"
            raise StopUnconfirmed("看门狗独立停车应答未确认，禁止续跑")
        # 此时同步 SDK 写入均已返回。即使上条速度指令迟于独立停车才应答，也要再确认零速。
        self.rechecking = True
        self.recheck_deadline = deadline
        # 已确认旧线程停车，开放只读复核。arm() 仍禁止运动，直至全部复核通过。
        self.deadline = float("inf")
        self.fault = None
        self.next_heartbeat = 0.
        # 同一事件最多容忍一次零速丢包，包括进入此函数前已经丢失的零速应答。
        for _ in range(2):
            if event.get("zero_errors"):
                try:
                    base.recover_zero_channel(self, event, deadline)
                except Exception as exc:
                    self.fault = f"零速补发前 SDK 通道或控制状态复核失败，禁止续跑。{exc}"
                    event["zero_failure"] = self.fault
                    raise StopUnconfirmed(self.fault) from exc
            started = monotonic()
            try:
                request_zero(base, "watchdog")
            except ZeroAckLost as exc:
                errors = event.setdefault("zero_errors", [])
                errors.append(exc.record)
                if len(errors) == 1:
                    continue
                self.fault = "SDK 零速应答连续丢失，禁止续跑"
                raise StopUnconfirmed(self.fault) from exc
            except Exception as exc:
                event["zero_failure"] = str(exc)
                self.fault = "看门狗停车后 SDK 零速应答未确认，禁止续跑"
                raise StopUnconfirmed(self.fault) from exc
            event.update(zero_ack=True, zero_ms=1000*(monotonic()-started))
            break
        self.stop_ack, self.stop_ms = False, None
        replacement = Thread(target=self._watch, daemon=True)
        replacement.start()
        self.worker = replacement

    def finish_watchdog_recheck(self):
        self.check()
        if not self.worker.is_alive():
            raise RobotError("新的速度监测线程未运行，禁止续跑")
        self.rechecking = False

    def check(self):
        super().check()
        if self.rechecking and monotonic() >= self.recheck_deadline:
            raise StopUnconfirmed("看门狗停车复核超限，保持停车并退出")
        self.console.authorize_drive()

    def heartbeat(self):
        self.check()
        self.console.heartbeat(timeout_s=.2)
        self.next_heartbeat = monotonic()+1.

    def _motion(self):
        if monotonic() >= self.next_heartbeat:
            self.heartbeat()
        return self.console.motion_flags()

    def wait_resume(self, base, index, anchor, observed, moving, *, log):
        """已应答零速后，原地等待地图和里程计共同稳定。全程沿用原租约。"""
        start = monotonic()
        event = dict(stage=index, t=start-log["start"], anchor=point(anchor),
                     observed=point(observed), moving=moving, verified=False, reads=0)
        log.setdefault("resume_waits", []).append(event)
        report_at = start
        count = 0
        reason = "底盘报告移动" if moving else "停稳后地图位姿跳变"
        while True:
            t = monotonic()
            self.check()
            if t >= report_at:
                self.console.report(f"阶段 {index} 恢复前{reason}，保持零速等待地图和里程计停稳。"
                                    "复核通过后自动续跑，按 Ctrl+C 中止。")
                report_at = t + READ_RECOVERY_S
            if t >= self.next_heartbeat:
                self.heartbeat()
            event["reads"] += 1
            try:
                base.verify_velocity_mode()
                stamp, odom, (moving, navigating) = self.console.feedback()
                if navigating is not False or type(moving) is not bool:
                    raise RobotError("运动状态未知或底盘已有导航任务")
                frame = base.get_map_pose()
            except (TransientReadError, MapStreamUnavailable) as exc:
                count = 0
                reason = "反馈中断"
                event["last_error"] = str(exc)
                wait_period(t)
                continue
            self.check()
            pose = as_goal(frame)
            now = monotonic()
            if moving or not within_stop_tolerance(pose, anchor):
                count = 0
                reason = "底盘报告移动" if moving else "停稳后地图位姿跳变"
            else:
                if (not count or not 0 < frame.stamp_ns-last_ns <= MAX_GAP*1e9
                        or not 0 < stamp-last_stamp < 1 or not stable_pose(pose, first_pose)
                        or not stable_pose(odom, first_odom)):
                    first_pose, first_odom, since = pose, odom, now
                    count = 0
                count += 1
                last_ns, last_stamp = frame.stamp_ns, stamp
                reason = "停稳尚未确认"
                if count >= 4 and now-since >= .35:
                    event.update(verified=True, stopped_pose=point(pose), pause_s=now-start)
                    self.console.report(f"阶段 {index} 地图和里程计连续停稳，重新核对发车条件。")
                    return
            wait_period(t)


def stages_for(trial, origin):
    x, y, a = point(origin)
    if trial == "turn":
        goal = BaseGoal(x, y, angle(a+radians(12)))
        return (Stage("ROTATE", origin, goal, (), radians(12), 0.),)
    if trial == "drive":
        ref = tuple(BaseGoal(x+d*cos(a), y+d*sin(a), a) for d in (0., .05, .10, .15))
        return (Stage("DRIVE", origin, ref[-1], ref, 0., .15),)
    if trial == "zero":
        return ()
    raise ValueError(trial)


@contextmanager
def trial_control(console, log):
    """保留试验异常，单独记录归还控制权时的异常。故障后只读复核。"""
    acquired = False
    trial_error = None
    try:
        with console.control(lease_timeout_s=5.):
            acquired = True
            try:
                yield
            except BaseException as exc:
                trial_error = exc
                log["trial_error"] = f"{type(exc).__name__} {exc}"
                raise
    except BaseException as exc:
        if not acquired:
            raise
        if exc is not trial_error:
            log["release_error"] = f"{type(exc).__name__} {exc}"
        try:
            status = console.ready()
            log["released"] = status.get("owned") is False
            if not log["released"]:
                raise RobotError("控制台仍被占用或归还状态未知")
            console.stationary()
            log["stopped"] = True
            print("故障后只读复核通过，控制权已释放，底盘已停稳。", file=sys.stderr)
        except Exception as check_error:
            log["recheck_error"] = str(check_error)
            print("故障后复核失败，请立即现场核实。", check_error, file=sys.stderr)
        if trial_error is not None and exc is not trial_error:
            print("释放控制权时另有异常，", exc, file=sys.stderr)
            raise trial_error
        raise
    log["released"] = True


def execute(console, server, log, *, resume=None, auto_localize=False, manual_resume=False):
    if manual_resume:
        if resume is None or log["trial"] not in ROUTES:
            raise ValueError("人工恢复仅用于已校验的持瓶标准路线")
        auto_localize = True
    if auto_localize and log["trial"] not in ROUTES:
        raise ValueError("仅标准路线可自动恢复定位")
    # stages 只包含本进程验收的阶段。重新接管时不能把更新后的断点再次计入偏移。
    first_stage = resume.stage if resume else 1
    recovery = RouteRecovery(log)
    while True:
        interruption = _drive_once(console, server, log, resume, auto_localize, recovery,
                                   manual_resume=manual_resume)
        if interruption is None:
            return
        # follow_stages 已成功退出速度模式。只有停稳、释放均确认才会返回中断。
        index = first_stage + len(log["stages"])
        last = log["samples"][-1] if log["samples"] else None
        if last and last["stage"] == index:
            if "write_ms" not in last:
                raise RobotError("未确认最后的底盘指令，禁止续跑")
            resume = Checkpoint(index, BaseGoal(*last["pose"]), last["progress_m"],
                                settle_only=not (last["v"] or last["w"]))
        elif log["stages"]:
            resume = Checkpoint(index, BaseGoal(*log["stages"][-1]["actual"]), 0.)
        lost_map = isinstance(interruption, MapStreamUnavailable)
        label = "定位" if lost_map else "控制台反馈"
        events = log.setdefault("map_interruptions" if lost_map else "read_interruptions", [])
        event = dict(
            stage=index, error=str(interruption), precheck=log["precheck"], t=monotonic()-log["start"],
            reference=point(resume.pose) if resume else None,
            progress_m=resume.progress_m if resume else 0.)
        events.append(event)
        event["attempt"] = recovery.retry(interruption)
        console.report(f"阶段 {index} {label}中断，{interruption}。已停稳并释放控制权，"
                       f"恢复 {event['attempt']}/{MAX_RECOVERY_ATTEMPTS}，复核通过后继续。")


def verify_stop_channel(console, log):
    """在新租约下验证独立停车应答，再独立核实里程计和运动标志。"""
    log["stop_probe_ok"] = False
    console.stationary()
    start = monotonic()
    reply = console._call("stop", {}, timeout_s=.25)
    elapsed = monotonic() - start
    log["stop_probe_ms"] = elapsed * 1000
    if not _stop_confirmed(reply, elapsed):
        raise RobotError("独立停车请求未明确成功，禁止续跑")
    console.stationary()
    log["stop_probe_ok"] = True
    print("独立停车请求应答及里程计停稳检查通过，复核地图断点。", flush=True)


def _drive_once(console, server, log, resume, auto_localize, recovery, *, manual_resume=False):
    console.ready()
    console.stationary()
    guard = Guard(console)
    interruption = None
    recover = None
    route = load_standard_route(log["trial"], arm=log.get("arm")) if log["trial"] in ROUTES else None
    if route:
        recover = partial(recover_feedback, console, log, route=route, recovery=recovery,
                          auto_localize=auto_localize)
        log["map_name"] = route.map_name
    with sdk_transport(console, guard.check, server=server, log=log) as base:
        # Keep these samples separate from motion metrics and never use them to drive.
        precheck = log["precheck"] = {"start": log["start"], "samples": []}
        try:
            route_probe(console, base, precheck, auto_localize=auto_localize,
                        recovering=bool(recovery and recovery.attempts))
            if resume:
                # 阶段交界处尚未发送下一段指令，仍按新阶段起点验收。
                at_start = bool(log["stages"] and
                                (not log["samples"] or log["samples"][-1]["stage"] < resume.stage))
                resume = resume_position(route, resume, precheck["samples"], at_start=at_start)
                log.update(resume_pose=point(resume.pose), projected_progress_m=resume.progress_m)
            elif auto_localize:
                for sample in precheck["samples"]:
                    verify_start(BaseGoal(*sample["pose"]), route.start, stage_index=1)
        except (OSError, RobotError) as exc:
            prefix = "行驶前定位检查失败。" if auto_localize else "接管前定位检查失败，未申请控制权，未发送运动指令。"
            raise RobotError(prefix + str(exc)) from exc
        if auto_localize:
            # 持瓶联测还需要为夹持反馈及停车留出时间。
            base.pose_timeout_s = .10
        if resume and auto_localize:
            detail = ("仅复核到点停稳" if resume.settle_only else
                      remaining_motion(route.stages[resume.stage-1], resume.pose, resume.progress_m))
            console.report(f"断点复核通过，续跑阶段 {resume.stage}，{detail}。")
        log.update(stopped=False, released=False)
        with trial_control(console, log):
            try:
                if manual_resume:
                    verify_stop_channel(console, log)
                base.discard_pose()
                with guard:
                    try:
                        with console.drive_feedback(guard) if auto_localize else nullcontext():
                            plan_for = (lambda _: route.stages) if route else partial(stages_for, log["trial"])
                            follow_stages(base, guard, plan_for,
                                          log=log, recover=recover, resume=resume,
                                          wait_resume=partial(guard.wait_resume, log=log),
                                          recover_watchdog=recover if auto_localize else None)
                    except (MapStreamUnavailable, TransientReadError) as exc:
                        if not auto_localize:
                            raise
                        # velocity_mode 已完成零速、退出模式。看门狗或清理故障仍须中止。
                        guard.check()
                        interruption = exc
                    console.stationary()
                    log["stopped"] = True
            except BaseException:
                try:
                    console._call("stop", {}, timeout_s=.25)
                    console.stationary()
                    log["stopped"] = True
                except Exception as exc:
                    log["stop_error"] = str(exc)
                    print("停车未确认，立即在现场核实并准备急停。", file=sys.stderr, flush=True)
                raise
    return interruption


def metrics(log):
    rows = log["samples"]
    good = [r for r in rows if "stamp_ns" in r]
    out = {"samples": len(rows), "valid": len(good)}
    intervals = [b["t"]-a["t"] for a, b in zip(good, good[1:]) if a.get("stage") == b.get("stage")]
    if intervals and sum(intervals) > 0:
        out["hz"] = len(intervals)/sum(intervals)
    for key in ("read_ms", "write_ms"):
        values = sorted(r[key] for r in rows if key in r and not r.get("error"))
        if values:
            out[key+"_p50"] = median(values)
            out[key+"_p95"] = values[ceil(.95*len(values))-1]
    if log["stages"]:
        out["settle_ms"] = max(s["settle_ms"] for s in log["stages"])
        out["distance_cm"] = log["stages"][-1]["distance_cm"]
        out["abs_yaw_deg"] = abs(log["stages"][-1]["yaw_deg"])
        out["duration_s"] = sum(s["duration_s"] for s in log["stages"])
    if log.get("ground_error") is not None:
        x, y, yaw = log["ground_error"]
        out.update(ground_cm=hypot(x, y), ground_deg=abs(yaw))
    return out


def report(logs):
    print("同项成功试验的中位数，耗时单位 ms，缺测用 - 表示")
    print("项目 通道 成功/总数 有效帧/总帧 采样Hz 读取P50/P95 指令P50/P95 最慢停稳 地图cm/° 地面cm/° 用时s")
    for trial in ("check", *TRIALS, *(f"{name}续跑" for name in ROUTES)):
        for backend in BACKENDS:
            group = [r for r in logs if r["trial"]+("续跑" if r.get("resume_from") else "") == trial
                     and r["backend"] == backend]
            if not group:
                continue
            ok = [r["metrics"] for r in group if r["ok"]]
            def value(key):
                values = [m[key] for m in ok if key in m]
                return f"{median(values):.2f}" if values else "-"
            good = sum(r["metrics"]["valid"] for r in group)
            total = sum(r["metrics"]["samples"] for r in group)
            print(trial, backend, f"{len(ok)}/{len(group)}", f"{good}/{total}", value("hz"),
                  value("read_ms_p50")+"/"+value("read_ms_p95"),
                  value("write_ms_p50")+"/"+value("write_ms_p95"),
                  value("settle_ms"), value("distance_cm")+"/"+value("abs_yaw_deg"),
                  value("ground_cm")+"/"+value("ground_deg"), value("duration_s"))


def run(args, kind):
    now = datetime.now().astimezone()
    trial = args.trial or "check"
    log = dict(time=now.isoformat(), backend=kind, trial=trial, server=args.server,
               start=monotonic(), samples=[], stages=[], stopped=None, ok=False)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    path = args.log_dir / f"compare_{now:%Y%m%d_%H%M%S_%f}_{trial}_{kind}.json"
    # 在任何连接或动作之前确认日志可新建。
    with path.open("x", encoding="utf-8") as f:
        try:
            console = ChassisConsole(args.server, args.console_port)
            if args.check and kind == "console":
                probe(console, lambda: console.rpc("ChassisController/GetPoseStream", timeout_s=.2), log)
            elif args.check:
                with sdk_transport(console, lambda: None, server=args.server) as base:
                    probe(console, base._read, log)
            else:
                if args.resume_from:
                    log["resume_from"] = str(args.resume_from)
                execute(console, args.server, log, resume=args.checkpoint)
                if args.measure:
                    log["ground_error"] = read_ground_error()
            log["ok"] = True
        except KeyboardInterrupt:
            log["error"] = "用户中断"
            raise
        except Exception as exc:
            log["error"] = f"{type(exc).__name__} {exc}"
            print(kind, log["error"], file=sys.stderr)
        finally:
            log["metrics"] = metrics(log)
            json.dump(log, f, ensure_ascii=False, allow_nan=False, indent=2)
            print("记录", path)
    return log


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--server", help="HOST:50051，控制台与 SDK 使用相同主机")
    parser.add_argument("--console-port", type=int, default=8088)
    parser.add_argument("--backend", choices=BACKENDS, help="定位只读时默认依次测两种，执行仅支持 sdk")
    parser.add_argument("--trial", choices=TRIALS, help="零速、左转 12°、前进 15 cm 或指定五阶段路线")
    parser.add_argument("--log-dir", type=Path, default=RUNS/"compare")
    parser.add_argument("--measure", action="store_true", help="执行完成并释放控制权后录入地面偏差")
    parser.add_argument("--resume-from", type=Path, help="从已停稳并释放的 SDK 标准路线故障日志续跑，默认仅离线校验")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--start-localization", action="store_true",
                      help="通过控制台服务临时接管，启动 tray_map_01 定位并验证位姿流")
    mode.add_argument("--check", action="store_true", help="每通道只读采样 30 帧，不接管")
    mode.add_argument("--summary", action="store_true", help="离线比较同目录下的试验记录")
    mode.add_argument("--execute-empty", action="store_true", help="申请控制权，仅执行选定的空爪测试")
    args = parser.parse_args(argv)
    args.checkpoint = None
    if args.resume_from:
        if (args.backend != "sdk" or args.trial not in ROUTES or not args.server
                or args.check or args.summary or args.start_localization):
            parser.error("--resume-from 仅用于指定 --server、--backend sdk 和标准路线 --trial 的试验")
        try:
            args.checkpoint = read_checkpoint(args.resume_from, args.server, args.trial)
        except (OSError, ValueError, KeyError, IndexError, TypeError, RobotError) as exc:
            parser.error(f"断点校验失败，{exc}")
        cp = args.checkpoint
        print(f"{args.trial} 将从阶段 {cp.stage} 继续，最后记录位置 "
              f"({cp.pose.x_m:.3f} m, {cp.pose.y_m:.3f} m, {degrees(cp.pose.yaw_rad):.1f}°)")
    if args.measure and not args.execute_empty:
        parser.error("--measure 仅用于 --execute-empty")
    if args.start_localization:
        if not args.server or args.backend or args.trial:
            parser.error("--start-localization 需要 --server，不指定 --backend 或 --trial")
        try:
            start_localization(ChassisConsole(args.server, args.console_port))
        except (RobotError, OSError, ValueError, KeyError) as exc:
            print("定位启动或验证失败，", exc, file=sys.stderr)
            return 1
        return 0
    if args.summary:
        paths = sorted(args.log_dir.glob("compare_*.json"))
        logs = []
        for path in paths:
            try:
                logs.append(json.loads(path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                print("跳过不完整日志", path, file=sys.stderr)
        if not logs:
            print("暂无对比日志", args.log_dir)
        else:
            report(logs)
        return 0
    if not args.check and not args.execute_empty:
        for name in ROUTES:
            route = load_standard_route(name)
            print(name, route.map_name, len(route.stages), "阶段")
        print("离线校验完成，未连接真机。使用 --check --server HOST:50051 只读对比定位。")
        return 0
    if not args.server:
        parser.error("现场测试需要 --server HOST:50051")
    if args.check and args.trial:
        parser.error("--check 只读，不指定 --trial")
    if args.execute_empty:
        if args.backend != "sdk" or not args.trial:
            parser.error("移动测试只支持 --backend sdk，须指定 --trial")
        detail = {"zero": "进入速度模式，持续发送零速 1 s", "turn": "原地左转 12°",
                  "drive": "沿当前朝向前进 15 cm", "to_tray_2": "执行完整去程 1→2",
                  "return_home": "执行完整回程 2→1"}
        if args.trial in ROUTES:
            load_standard_route(args.trial)
        action = f"从阶段 {args.checkpoint.stage} 续跑 {args.trial}" if args.checkpoint else detail[args.trial]
        print(args.server, args.backend, action)
        if args.trial in ROUTES:
            print("短暂读数故障时会发零速，复核通过后会自动续跑。需要终止时请按 Ctrl+C。")
        if args.checkpoint:
            print("请确认仍在原中断位置、地图与示教路线未变，将跳过已完成的阶段。")
        print("请确认 tray_map_01 定位正常、起点正确、空爪且双臂收好、内置位置规划已停用、"
              "网页已释放控制权，整个运动范围净空，现场有人值守实体急停。")
        if input("全部满足时输入 GO，其他输入取消：").strip() != "GO":
            print("已取消，未连接真机。")
            return 1
    logs = [run(args, k) for k in ((args.backend,) if args.backend else BACKENDS)]
    report(logs)
    return 0 if all(r["ok"] for r in logs) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        sys.exit("试验中断。如已开始运动，请现场核实停车。")
