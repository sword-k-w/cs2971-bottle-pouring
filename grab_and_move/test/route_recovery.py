"""标准路线的断流恢复和已退出试验的断点校验。"""

import json
import re
from math import degrees, isfinite, radians
from pathlib import Path
from time import monotonic, sleep

from grab_and_move.console_feedback import RETRY_DELAYS, finite_number, holding_opening
from grab_and_move.route_execution import (MAX_GAP, Checkpoint, RecoveryPoseGap, ZeroAckLost, map_frame_gap,
                                            point, stage_command, stationary, verify_end, verify_start, verify_still)
from grab_and_move.routes import BaseGoal, angle, load_standard_route
from grab_and_move.test.chassis_console import HeartbeatTimeout
from grab_and_move.tracking import pose_error, track_drive
from robot.base_velocity import VelocityUpdateTimeout
from robot.errors import MapStreamUnavailable, RobotError, TransientReadError


MAX_RECOVERY_ATTEMPTS = len(RETRY_DELAYS)
WATCHDOG_RECOVERY_S = 10.
READ_RECOVERY_S = 6.
# 零速已应答后的只读复核。留出实际读取和连续停稳采样的时间。
READ_RETRY_DELAYS = (.1,) + (.2,) * 19
LEGACY_STAGE_TIMEOUT = "RobotError 阶段超时"
LEGACY_MAP_ERROR = "地图位姿跳变或断帧"
LEGACY_MAP_TRIAL_ERROR = "RobotError " + LEGACY_MAP_ERROR
LEGACY_RESUME_MOVING = "恢复前底盘未停稳"


class RouteRecovery:
    """同一次中断的续跑次数由重新接管和 SDK 原地恢复共享。"""

    def __init__(self, route_log):
        self.route_log = route_log
        self.last_progress = None
        self.attempts = 0

    def retry(self, error, *, limit=MAX_RECOVERY_ATTEMPTS):
        # 只认路线执行的已应答采样和已完成阶段。停稳、预检、重新接管都不算恢复成功。
        log = self.route_log
        progress = (len(log["samples"]), len(log["stages"]))
        if progress != self.last_progress:
            self.last_progress = progress
            self.attempts = 0
        if self.attempts >= limit:
            label = "定位" if isinstance(error, MapStreamUnavailable) else "控制台反馈"
            raise RobotError(f"{label}连续 {self.attempts} 次恢复失败，保持停车。{error}") from error
        self.attempts += 1
        return self.attempts


def remaining_motion(stage, pose, progress):
    if stage.kind == "ROTATE":
        return f"剩余转角 {degrees(angle(stage.goal.yaw_rad-pose.yaw_rad)):+.2f}°"
    return f"沿参考线剩余 {stage.length_m-progress:.3f} m"


def recover_feedback(console, log, base, guard, checkpoint, error, *, route, recovery, auto_localize=False):
    """普通读故障已有零速应答。看门狗超时须另验独立停车和 SDK 零速，始终使用原租约。"""
    if auto_localize and isinstance(error, MapStreamUnavailable):
        raise error  # 联测先退出速度模式并释放控制权，再从断点复核定位。
    events = log.setdefault("recoveries", [])
    watchdog = isinstance(error, (VelocityUpdateTimeout, ZeroAckLost))
    at_goal = checkpoint.settle_only or (isinstance(error, ZeroAckLost) and error.record["source"] == "stage_end")
    start = min(guard.deadline, monotonic()) if watchdog else monotonic()
    if isinstance(error, ZeroAckLost):
        start = min(start, error.started)
    deadline = start + (WATCHDOG_RECOVERY_S if watchdog else READ_RECOVERY_S)
    event = dict(stage=checkpoint.stage, progress_m=checkpoint.progress_m,
                 pose=point(checkpoint.pose), error=str(error), t=start-log["start"],
                 attempts=[], verified=False)
    events.append(event)
    if at_goal:
        event["settle_only"] = True
    if watchdog:
        event.update(watchdog=True, zero_ack=False)
        if isinstance(error, ZeroAckLost):
            event["zero_errors"] = [error.record]
        guard.begin_watchdog_recheck(base, event, deadline=deadline)
        cause = "零速应答丢失" if event.get("zero_errors") else "看门狗超时"
        console.report(f"阶段 {checkpoint.stage} {cause}，独立停车与新零速均已应答。保留控制权，复核通过后自动续跑。")
    elif at_goal:
        console.report(f"阶段 {checkpoint.stage} 到点后读取中断，保持零速并重新复核停稳。")
    else:
        console.report(f"阶段 {checkpoint.stage} 反馈中断，已发零速。复核通过后会自动续跑。")
    original_lease_only = watchdog
    delays = RETRY_DELAYS if watchdog else READ_RETRY_DELAYS
    for delay in delays:
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        sleep(min(delay, remaining))
        if monotonic() >= deadline:
            break
        number = recovery.retry(error, limit=len(delays))
        attempt = {"attempt": number, "elapsed_s": monotonic()-start}
        event["attempts"].append(attempt)
        try:
            # 直接 GET status，校验当前令牌的 mine、急停等，再只读核对 SDK 速度模式。
            # 不能用 console.status() 代替，它可能先发送心跳。
            base.verify_velocity_mode()
            if monotonic() >= deadline:
                break
            if console.heartbeat_pending:
                guard.heartbeat()
                attempt["heartbeat_ack"] = True
            stopped = stationary(base, guard, timeout=min(3., deadline-monotonic()), recovering=True)
            if monotonic() >= deadline:
                break
            if auto_localize:
                # 不嵌套 30 轮慢重试，避免长时间静止后突然启动。
                console.stationary(retry=False)
            else:
                console.stationary()
            if monotonic() >= deadline:
                break
            base.verify_velocity_mode()
        except RecoveryPoseGap as exc:
            # 仅在已发零速的复核循环内处理。下一轮 stationary 从新帧开始计时、计数。
            original_lease_only = True
            attempt.update(error=str(exc), map_gap_ms=exc.gap_ms)
            error = exc
            console.report(f"阶段 {checkpoint.stage} {exc}。保持停车，本轮采样作废。")
            continue
        except HeartbeatTimeout as exc:
            # 当前轮的地图和里程计样本全部作废。沿用剩余次数和截止时间。
            original_lease_only = True
            event["heartbeat_timeouts"] = event.get("heartbeat_timeouts", 0) + 1
            attempt["error"] = str(exc)
            error = exc
            console.report(f"阶段 {checkpoint.stage} 停车复核心跳超时，保持停车。"
                           "仅在确认原控制权和速度模式后重试心跳。")
            if event["heartbeat_timeouts"] >= MAX_RECOVERY_ATTEMPTS:
                break
            continue
        except (TransientReadError, MapStreamUnavailable) as exc:
            # 看门狗停车或心跳超时后只用原租约，不能通过重启定位重新接管。
            if not original_lease_only:
                if isinstance(exc, MapStreamUnavailable) and auto_localize:
                    raise
                if not isinstance(exc, TransientReadError):
                    raise
            error = exc
            attempt["error"] = str(exc)
            continue
        detail = "到点停车，验收本阶段"
        if not at_goal:
            stage = route.stages[checkpoint.stage-1]
            _, progress = stage_command(stage, stopped, None)
            event["projected_progress_m"] = progress
            detail = remaining_motion(stage, stopped, progress)
        if monotonic() >= deadline:
            break
        if watchdog:
            guard.finish_watchdog_recheck()
        event.update(verified=True, stopped_pose=point(stopped), pause_s=monotonic()-start)
        console.report(f"定位、停稳、控制权及模式复核通过，阶段 {checkpoint.stage} {detail}。")
        return stopped
    if console.heartbeat_pending:
        raise RobotError("停车复核未能确认原控制权和心跳，保持停车并退出") from error
    if watchdog:
        raise RobotError("看门狗停车复核超限，保持停车并退出") from error
    raise RobotError("只读重连超限，保持停车并退出") from error


def _pose(row):
    if (not isinstance(row, list) or len(row) != 3
            or not all(type(v) in (float, int) and isfinite(v) for v in row)):
        raise ValueError("无效的断点位姿")
    return BaseGoal(*row)


def read_checkpoint(path, server, trial):
    """只接受已停稳并释放的同机同向只读故障。目标和速度永远从当前路线重新计算。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["trial_error"] not in ("RobotError 控制台 rpc HTTP 502", "RobotError 只读重连超限，保持停车并退出"):
        raise ValueError("仅允许从已识别的只读通信故障续跑")
    return _route_checkpoint(data, server, trial)


def _slow_map_precheck(error, drive):
    """重新接管前的定位复核失败只写在外层日志，未进入 trial_control。"""
    if (error != "RobotError 行驶前定位检查失败。1/3 帧无效，首个错误发生在地图位姿校验，RobotError slow_map_feedback"
            or "trial_error" in drive or drive.get("stop_error")):
        return False
    frames = drive.get("precheck", {}).get("samples", [])
    bad = [row for row in frames if "error" in row]
    if len(frames) != 3 or len(bad) != 1 or sum("pose" in row for row in frames) != 2:
        return False
    slow = bad[0]
    if (slow.get("failed_at") != "地图位姿校验" or slow["error"] != "RobotError slow_map_feedback"
            or slow.get("timeout") is not False or slow.get("map_unavailable") is not False
            or not finite_number(slow.get("read_ms")) or slow["read_ms"] < 200):
        return False
    # 只允许行驶中断后的复核，且断点必须对应最后一条已应答的运动记录。
    if not drive.get("samples") or not drive.get("map_interruptions"):
        return False
    last = drive["samples"][-1]
    event = drive["map_interruptions"][-1]
    return (event.get("stage") == last["stage"] and event.get("reference") == last["pose"]
            and event.get("progress_m") == last["progress_m"])


def _legacy_watchdog_stop(error, drive):
    """旧版复核提前退出，须能对应到已确认停车和零速的最后一个断点。"""
    if (drive.get("trial_error") != error
            or drive.get("stop_error") or not drive.get("samples") or not drive.get("recoveries")):
        return False
    event, last = drive["recoveries"][-1], drive["samples"][-1]
    attempts = event.get("attempts", [])
    return (event.get("watchdog") is True and event.get("verified") is False
            and event.get("stop_ack") is True and event.get("zero_ack") is True
            and not event.get("stop_error") and not event.get("zero_failure")
            and finite_number(event.get("stop_ms")) and 0 <= event["stop_ms"] < 250
            and 0 < len(attempts) < MAX_RECOVERY_ATTEMPTS
            and attempts[-1].get("attempt") == len(attempts) and "error" not in attempts[-1]
            and event.get("stage") == last["stage"] and event.get("pose") == last["pose"]
            and event.get("progress_m") == last["progress_m"])


def read_drive_checkpoint(path, server, *, arm="left", returning=False):
    """从指定日志回溯原始任务，再按执行顺序核验每次人工续跑。"""
    path = path.resolve(strict=True)
    directory = path.parent
    seen = set()
    attempts = []
    while True:
        if path in seen or path.parent != directory or not path.is_file():
            raise ValueError("续跑日志引用循环或不在同一目录")
        seen.add(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if "resume_drive" not in data:
            break
        attempts.append(data)
        path = Path(data["resume_drive"]).resolve(strict=True)

    route = load_standard_route("return_home" if returning else "to_tray_2")
    checkpoint, opening, color = _original_checkpoint(data, route, server, arm, returning)
    for attempt in reversed(attempts):
        checkpoint = _continued_checkpoint(attempt, route, server, arm, returning, checkpoint, opening)
    return checkpoint, opening, color


def _original_checkpoint(data, route, server, arm, returning):
    steps = data["steps"]
    expected = ({"return": ["prepare", "return_home"]} if returning else
                {"outbound": ["pick", "prepare", "to_tray_2"], "carry": ["to_tray_2"]})
    if (data["server"] != server or data["backend"] != "sdk" or data["ok"] is not False
            or data["map_name"] != route.map_name or data.get("resume_drive")
            or [s["trial"] for s in steps] != expected.get(data["direction"])
            or not all(s["ok"] is True for s in steps[:-1])):
        raise ValueError("需要同机、同地图、同方向且在底盘移动中断的原始持瓶日志")
    drive = steps[-1]
    error = data.get("error")
    stop_failed = (error == "StopUnconfirmed 独立停车请求失败，立即现场急停"
                   and drive.get("trial_error") == error)
    if drive["map_name"] != route.map_name:
        raise ValueError("底盘日志的地图不匹配")
    if error == LEGACY_STAGE_TIMEOUT:
        _check_stage_timeout(drive)
    elif error == LEGACY_MAP_TRIAL_ERROR:
        drive = _legacy_gap_drive(drive)
    elif returning:
        if (not re.fullmatch(r"RobotError 起点不符，位置偏差 \d+\.\d+ cm，航向差 [+-]\d+\.\d+°", error or "")
                or not _legacy_watchdog_stop(error, drive)):
            raise ValueError("回程仅支持旧版阶段超时、纯地图断帧或看门狗已确认停车及零速、复核旧断点偏差中止的日志")
    elif not (stop_failed or _slow_map_precheck(error, drive)
              or (error == "RobotError 恢复检查期间地图位姿断帧" and _legacy_watchdog_stop(error, drive))):
        raise ValueError("仅支持独立停车请求失败、旧版阶段超时、纯地图断帧、定位复核慢帧或看门狗停车复核断帧的持瓶去程日志")
    if arm not in ("left", "right") or arm != data.get("arm", None if returning else "left"):
        raise ValueError("持瓶侧与断点记录不一致")
    opening = data[arm+"_opening_rad"]
    if not holding_opening(opening, arm):
        raise ValueError("缺少有效的原始持瓶开度")
    return _drive_checkpoint(drive, server, route.name), opening, data.get("color")


def _continued_checkpoint(data, route, server, arm, returning, previous, opening):
    """人工续跑时保留首次持瓶基准，并核对上一轮独立停车验证。"""
    error = data.get("error")
    current = data.get(arm+"_opening_rad")
    if (data["server"] != server or data["backend"] != "sdk" or data["map_name"] != route.map_name
            or data["direction"] != ("return" if returning else "carry") or data["ok"] is not False
            or data.get("operator_confirmed") is not True
            or error not in ("TransientReadError 控制台 RobotStatus/GetRobotStatus HTTP 502",
                             LEGACY_STAGE_TIMEOUT, LEGACY_MAP_TRIAL_ERROR)
            or data["arm"] != arm or data["original_opening_rad"] != opening
            or not holding_opening(current, arm) or abs(current-opening) > .04
            or len(data["steps"]) != 1):
        raise ValueError("续跑记录与原任务不符，或中断原因不属于状态读取 502、旧版阶段超时或地图断帧")
    drive = data["steps"][0]
    if (drive["trial_error"] != error or drive["map_name"] != route.map_name
            or drive.get("stop_error") or drive.get("stop_probe_ok") is not True
            or not finite_number(drive["stop_probe_ms"]) or not 0 <= drive["stop_probe_ms"] < 250
            or drive["resume_stage"] != previous.stage or drive["resume_progress_m"] != previous.progress_m
            or not drive["samples"] or drive["samples"][0]["stage"] != previous.stage):
        raise ValueError("续跑阶段、原断点或独立停车验证不符")
    if error == LEGACY_STAGE_TIMEOUT:
        _check_stage_timeout(drive)
        return _drive_checkpoint(drive, server, route.name, previous=previous)
    if error == LEGACY_MAP_TRIAL_ERROR:
        return _drive_checkpoint(_legacy_gap_drive(drive), server, route.name, previous=previous)
    last = drive["samples"][-1]
    failures = drive.get("feedback_errors", [])
    if last["v"] or last["w"]:
        if (len(failures) != 1 or failures[0]["source"] != "guard.health"
                or failures[0]["stage"] != last["stage"] or failures[0]["t"] < last["t"]
                or "TransientReadError " + failures[0]["error"] != error):
            raise ValueError("无法将读取故障对应到最后的运动指令")
    elif failures:
        raise ValueError("到点停车和读取故障记录不一致")
    return _drive_checkpoint(drive, server, route.name, previous=previous)


def _legacy_unsent_pair(drive, trial_error):
    """旧版在发车检查前记下末帧。只在确认该帧没有下发指令时回看前一帧。"""
    samples = drive.get("samples")
    if (drive.get("trial_error") != trial_error or drive.get("stop_error")
            or not isinstance(samples, list) or len(samples) < 2):
        raise ValueError("旧版中断缺少相邻采样或停车记录")
    sent, rejected = samples[-2:]
    if (not isinstance(sent, dict) or not isinstance(rejected, dict)
            or type(rejected.get("stage")) is not int or rejected["stage"] != sent.get("stage")
            or any(k in rejected for k in ("v", "w", "progress_m", "write_ms", "zero_recovered"))
            or any(row.get("error") or type(row.get("stamp_ns")) is not int or row["stamp_ns"] <= 0
                   or not finite_number(row.get("t")) for row in (sent, rejected))
            or not 0 <= sent["t"] < rejected["t"]
            or not (sent.get("v") or sent.get("w")) or not finite_number(sent.get("write_ms"))
            or not 0 <= sent["write_ms"] < MAX_GAP*1000
            or (drive.get("recoveries") and drive["recoveries"][-1].get("verified") is not True)):
        raise ValueError("中断前的运动应答或末帧记录不明确")
    return sent, rejected


def _legacy_gap_drive(drive):
    sent, rejected = _legacy_unsent_pair(drive, LEGACY_MAP_TRIAL_ERROR)
    if not map_frame_gap(_pose(sent["pose"]), _pose(rejected["pose"]), rejected["stamp_ns"] - sent["stamp_ns"]):
        raise ValueError("地图帧间隔未超限，无法确认旧版断帧")
    return dict(drive, samples=drive["samples"][:-1])


def _legacy_moving_checkpoint(drive, server, trial, previous):
    sent, rejected = _legacy_unsent_pair(drive, "RobotError " + LEGACY_RESUME_MOVING)
    event = (drive.get("recoveries") or [{}])[-1]
    if (rejected.get("moving") is not True or rejected["stamp_ns"] <= sent["stamp_ns"]
            or event.get("verified") is not True or event.get("watchdog") or event.get("settle_only")
            or event.get("stage") != sent["stage"] or event.get("pose") != sent["pose"]
            or event.get("progress_m") != sent["progress_m"]
            or not finite_number(event.get("t")) or not finite_number(event.get("pause_s"))
            or not sent["t"] < event["t"] < event["t"] + event["pause_s"] <= rejected["t"]):
        raise ValueError("无法确认中断发生在已停稳复核后的首次发车检查")
    prior = _drive_checkpoint(dict(drive, samples=drive["samples"][:-1]), server, trial, previous=previous)
    stopped = _pose(event["stopped_pose"])
    verify_still(_pose(rejected["pose"]), stopped)
    stage = load_standard_route(trial).stages[prior.stage-1]
    _, progress = stage_command(stage, stopped, None)
    if progress != event.get("projected_progress_m"):
        raise ValueError("停车复核进度与路线不符")
    return Checkpoint(prior.stage, stopped, progress, stop_anchor=stopped)


def _check_stage_timeout(drive):
    # The old timer fired at the top of the loop, after an acknowledged
    # motion command. A zero at the goal would already have exited the loop.
    if (drive.get("trial_error") != LEGACY_STAGE_TIMEOUT or drive.get("stop_error")
            or not drive.get("samples")):
        raise ValueError("旧版阶段超时缺少一致的行驶或停车记录")
    last = drive["samples"][-1]
    if (not (last.get("v") or last.get("w")) or not finite_number(last.get("write_ms"))
            or not 0 <= last["write_ms"] < MAX_GAP * 1000):
        raise ValueError("阶段超时前最后一条运动指令应答不明确")
    recoveries = drive.get("recoveries", [])
    if recoveries and recoveries[-1].get("verified") is not True:
        raise ValueError("阶段超时前的最后一次停车恢复未通过复核")


def _drive_checkpoint(drive, server, trial, *, previous=None, allow_settle=False, reacquire_event=None):
    checkpoint = _route_checkpoint(drive, server, trial, previous=previous, allow_settle=allow_settle,
                                   reacquire_event=reacquire_event)
    last = drive["samples"][-1]
    if (not all(finite_number(last[k]) for k in ("v", "w", "write_ms"))
            or not 0 <= last["v"] <= .05 or abs(last["w"]) > .12 + 1e-12 or last["write_ms"] < 0):
        raise ValueError("断点指令或应答无效")
    return checkpoint


def resume_position(route, checkpoint, samples, *, at_start=False):
    """接管前逐帧检查当前阶段能否继续，不使用旧位姿和旧进度限制停车位移。"""
    stage = route.stages[checkpoint.stage-1]
    if len(samples) != 3:
        raise RobotError("需要三帧有效的地图位姿")
    for row in samples:
        pose = _pose(row["pose"])
        if checkpoint.stop_anchor is not None:
            verify_still(pose, checkpoint.stop_anchor)
        if at_start:
            verify_start(pose, stage.start, stage_index=checkpoint.stage)
        if checkpoint.settle_only:
            verify_end(checkpoint.stage, stage, *pose_error(pose, stage.goal))
            progress = checkpoint.progress_m
        else:
            _, progress = stage_command(stage, pose, None)
    return Checkpoint(checkpoint.stage, pose, progress, settle_only=checkpoint.settle_only,
                      stop_anchor=checkpoint.stop_anchor)


def _verify_route_identity(data, server, trial, route, *, reacquire_event=None):
    if (data["server"] != server or data["backend"] != "sdk" or data["trial"] != trial
            or data["ok"] is not False
            or data.get("release_error") or data.get("recheck_error")
            or data.get("resume_from") or data.get("map_name", route.map_name) != route.map_name):
        raise ValueError("日志与本次路线、机器人或停稳释放条件不匹配")
    if reacquire_event is None:
        if data["stopped"] is not True or data["released"] is not True:
            raise ValueError("路线未确认停稳和释放")
    else:
        _check_failed_reacquire(data, reacquire_event)


def _check_failed_reacquire(drive, event):
    # live_compare.execute only appends an interruption after stationary() and
    # release. _drive_once clears both flags before the next control/acquire.
    last = drive["samples"][-1]
    probe = drive.get("precheck") or {}
    frames = probe.get("samples", [])
    if (drive.get("stopped") is not False or drive.get("released") is not False
            or drive.get("trial_error") or drive.get("arrival_recheck") or drive.get("stop_error")
            or not event.get("error") or type(event.get("attempt")) is not int
            or not 1 <= event["attempt"] <= MAX_RECOVERY_ATTEMPTS
            or not finite_number(last.get("write_ms")) or not 0 <= last["write_ms"] < MAX_GAP * 1000
            or last.get("error") or not (last["v"] or last["w"])
            or not finite_number(last.get("t")) or not finite_number(event.get("t"))
            or last["t"] >= event["t"] or len(frames) != 3
            or type(last.get("stamp_ns")) is not int or last["stamp_ns"] <= 0
            or probe.get("start") != drive["start"] or probe.get("localization_restart")):
        raise ValueError("缺少接管失败前的行驶应答、停车交接或断点复核记录")
    t, stamp = event["t"], last["stamp_ns"]
    anchor = _pose(last["pose"])
    for frame in frames:
        if (frame.get("error") or not finite_number(frame.get("t")) or frame["t"] <= t
                or type(frame.get("stamp_ns")) is not int or frame["stamp_ns"] <= stamp
                or not finite_number(frame.get("age_ms")) or not -50 <= frame["age_ms"] <= 200
                or not finite_number(frame.get("read_ms")) or not 0 <= frame["read_ms"] < 200):
            raise ValueError("重新接管前的三帧地图反馈无效")
        verify_still(_pose(frame["pose"]), anchor)
        t, stamp = frame["t"], frame["stamp_ns"]


def _verified_stages(data, server, trial, previous, *, reacquire_event=None):
    route = load_standard_route(trial)
    _verify_route_identity(data, server, trial, route, reacquire_event=reacquire_event)
    first = previous.stage if previous else 1
    if len(data["stages"]) > len(route.stages) - first + 1:
        raise ValueError("已完成阶段超出路线")
    origin = _pose(data["origin"])
    if previous:
        stage = route.stages[first-1]
        if previous.settle_only:
            verify_end(first, stage, *pose_error(origin, stage.goal))
        else:
            stage_command(stage, origin, None)
    else:
        verify_start(origin, route.start, stage_index=1)
    for i, completed in enumerate(data["stages"], first):
        stage = route.stages[i-1]
        if completed["stage"] != i or _pose(completed["goal"]) != stage.goal:
            raise ValueError("已完成阶段与标准路线不一致")
        verify_end(i, stage, *pose_error(_pose(completed["actual"]), stage.goal))
    return route, first + len(data["stages"])


def _route_checkpoint(data, server, trial, *, previous=None, allow_settle=False, reacquire_event=None):
    if not data["samples"]:
        raise ValueError("没有运动记录")
    route, expected = _verified_stages(data, server, trial, previous, reacquire_event=reacquire_event)
    last = data["samples"][-1]
    index = last["stage"]
    if (type(index) is not int or index != expected or index > len(route.stages) or "write_ms" not in last):
        raise ValueError("中断阶段或最后一条指令的应答不明确")
    p = _pose(last["pose"])
    stage = route.stages[index-1]
    if not (last["v"] or last["w"]):
        # 到点零速已应答，验收期间发生 502。仍从本阶段复核，不能直接跳到下一段。
        if (previous is None and not allow_settle) or not stage_command(stage, p, None)[0].reached:
            raise ValueError("未确认阶段到点停车")
    progress = last["progress_m"]
    if type(progress) not in (int, float) or not 0. <= progress <= stage.length_m:
        raise ValueError("断点进度超出行驶段")
    if stage.kind == "ROTATE":
        turned = angle(p.yaw_rad-stage.start.yaw_rad)
        low, high = sorted((0., stage.delta_yaw_rad))
        if not low-radians(3) <= turned <= high+radians(3):
            raise ValueError("断点不在计划转角内")
    else:
        track_drive(p, stage, progress)
    return Checkpoint(index, p, progress, settle_only=not (last["v"] or last["w"]))


def _arrival_checkpoint(drive, server, trial, previous):
    """A completed route can fail during the released console's post-drive checks."""
    route, expected = _verified_stages(drive, server, trial, previous)
    final = len(route.stages)
    if expected != final + 1:
        raise ValueError("缺少终点验收")
    if drive["samples"]:
        # Validate the command immediately preceding the recorded final acceptance.
        before = dict(drive, stages=drive["stages"][:-1])
        last = _drive_checkpoint(before, server, trial, previous=previous, allow_settle=True)
        if not last.settle_only:
            raise ValueError("终点缺少已应答的零速指令")
    else:
        # A settle-only restart deliberately issued no further velocity commands.
        if not previous or previous.stage != final or not previous.settle_only:
            raise ValueError("无行驶采样时必须能追溯到上次终点零速应答")
        last = resume_position(route, previous, drive["precheck"]["samples"])
        if _pose(drive["resume_pose"]) != last.pose or drive["projected_progress_m"] != last.progress_m:
            raise ValueError("到站复核与原断点不符")
    return Checkpoint(final, _pose(drive["stages"][-1]["actual"]), last.progress_m, settle_only=True)


REACQUIRE_FAILED = "console_control_acquire_failed"


def shared_drive_checkpoint(drive, server, trial, error, *, previous=None, feedback_failed=False,
                            already_arrived=False):
    """核验共享总控的运动应答、停车交接和恢复记录。"""
    route = load_standard_route(trial)
    if (drive.get("map_name") != route.map_name or drive.get("stop_error")
            or drive.get("trial_error") not in (None, "RobotError " + error)):
        raise ValueError("缺少可靠的行驶和停车记录")
    if previous is not None:
        ms = drive.get("stop_probe_ms")
        if (drive.get("resume_stage") != previous.stage or drive.get("resume_progress_m") != previous.progress_m
                or drive.get("stop_probe_ok") is not True or not finite_number(ms) or not 0 <= ms < 250):
            raise ValueError("续跑阶段或独立停车验证不符")
    elif "resume_stage" in drive:
        raise ValueError("缺少上一次续跑记录")
    if already_arrived:
        # The new session performed only the stop probe and read-only checks.
        # Never let a failed arrival recheck rewind a completed drive.
        _verify_route_identity(drive, server, trial, route)
        if (not feedback_failed or error != "action_interrupted" or drive.get("trial_error")
                or drive.get("arrival_recheck") is not True or "precheck" not in drive
                or drive["samples"] != [] or drive["stages"] != []
                or not previous or not previous.settle_only or previous.stage != len(route.stages)):
            raise ValueError("无法确认中断仅发生于终点复核期间")
        return previous, True
    if feedback_failed:
        if error != "action_interrupted" or drive.get("trial_error"):
            raise ValueError("反馈异常无法确认发生在控制权释放后")
        if drive["stages"] and drive["stages"][-1]["stage"] == len(route.stages):
            return _arrival_checkpoint(drive, server, trial, previous), True
    if not drive.get("samples"):
        raise ValueError("缺少可靠的行驶和停车记录")
    if error == LEGACY_MAP_ERROR:
        return _drive_checkpoint(_legacy_gap_drive(drive), server, trial, previous=previous), False
    if error == LEGACY_RESUME_MOVING:
        return _legacy_moving_checkpoint(drive, server, trial, previous), False
    if error == "阶段超时":
        # Earlier read failures may have recovered well before the timer expired.
        # Resume from the last accepted sample, not the last read failure.
        _check_stage_timeout(drive)
        return _drive_checkpoint(drive, server, trial, previous=previous), False
    # 只读复核转为断流时，超过 3 次的计数必须能追溯到同一断点的复核记录。
    counts = [MAX_RECOVERY_ATTEMPTS]
    recovery = (drive.get("recoveries") or [{}])[-1]
    if (not recovery.get("watchdog") and recovery.get("stage") == drive["samples"][-1]["stage"]
            and recovery.get("pose") == drive["samples"][-1]["pose"]):
        count = (recovery.get("attempts") or [{}])[-1].get("attempt")
        if type(count) is int and MAX_RECOVERY_ATTEMPTS < count <= len(READ_RETRY_DELAYS):
            counts.append(count)
    exhausted = tuple(f"{label}连续 {count} 次恢复失败，保持停车。"
                      for label in ("定位", "控制台反馈") for count in counts)
    precheck = tuple(f"行驶前定位检查失败。{label}连续 {MAX_RECOVERY_ATTEMPTS} 次复核失败，"
                     for label in ("定位", "控制台反馈"))
    reacquire = error == REACQUIRE_FAILED
    if not drive.get("trial_error") and (reacquire or feedback_failed or error.startswith(exhausted + precheck)):
        events = drive.get("map_interruptions", []) + drive.get("read_interruptions", [])
        event = max(events, key=lambda e: e["t"]) if events else {}
        pose = event.get("reference")
    elif drive.get("trial_error") and (error == "只读重连超限，保持停车并退出" or error.startswith(exhausted)):
        event = recovery
        if event.get("verified") is not False or event.get("watchdog"):
            raise ValueError("无法确认只读恢复故障")
        pose = event.get("pose")
    else:
        raise ValueError("仅允许已识别的地图或控制台读取中断、重新接管失败、旧版阶段超时或纯地图断帧续跑")
    last = drive["samples"][-1]
    if (event.get("stage") != last["stage"] or pose != last["pose"]
            or event.get("progress_m") != last["progress_m"]):
        raise ValueError("中断与最后的行驶记录不一致")
    if reacquire:
        checkpoint = _drive_checkpoint(drive, server, trial, previous=previous, reacquire_event=event)
        current = resume_position(route, checkpoint, drive["precheck"]["samples"])
        if (point(current.pose) != drive.get("resume_pose")
                or current.progress_m != drive.get("projected_progress_m")):
            raise ValueError("接管失败前的断点位置与进度不符")
        return current, False
    return _drive_checkpoint(drive, server, trial, previous=previous, allow_settle=True), False
