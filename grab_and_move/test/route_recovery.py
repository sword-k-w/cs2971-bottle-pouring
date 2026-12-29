"""标准路线的断流恢复和已退出试验的断点校验。"""

import json
from math import degrees, isfinite, radians
from time import monotonic, sleep

from grab_and_move.console_feedback import RETRY_DELAYS, finite_number, holding_opening
from grab_and_move.route_execution import (Checkpoint, RecoveryPoseGap, ZeroAckLost, point, stage_command,
                                            stationary, verify_end, verify_start)
from grab_and_move.routes import BaseGoal, angle, load_standard_route
from grab_and_move.test.chassis_console import HeartbeatTimeout
from grab_and_move.tracking import pose_error, track_drive
from robot.base_velocity import VelocityUpdateTimeout
from robot.errors import MapStreamUnavailable, RobotError, TransientReadError


MAX_RECOVERY_ATTEMPTS = len(RETRY_DELAYS)
WATCHDOG_RECOVERY_S = 10.
READ_RECOVERY_S = 6.


class RouteRecovery:
    """同一次中断的续跑次数由重新接管和 SDK 原地恢复共享。"""

    def __init__(self, route_log):
        self.route_log = route_log
        self.last_progress = None
        self.attempts = 0

    def retry(self, error):
        # 只认路线执行的已应答采样和已完成阶段。停稳、预检、重新接管都不算恢复成功。
        log = self.route_log
        progress = (len(log["samples"]), len(log["stages"]))
        if progress != self.last_progress:
            self.last_progress = progress
            self.attempts = 0
        if self.attempts >= MAX_RECOVERY_ATTEMPTS:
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
    at_goal = isinstance(error, ZeroAckLost) and error.record["source"] == "stage_end"
    start = min(guard.deadline, monotonic()) if watchdog else monotonic()
    if isinstance(error, ZeroAckLost):
        start = min(start, error.started)
    deadline = start + (WATCHDOG_RECOVERY_S if watchdog else READ_RECOVERY_S)
    event = dict(stage=checkpoint.stage, progress_m=checkpoint.progress_m,
                 pose=point(checkpoint.pose), error=str(error), t=start-log["start"],
                 attempts=[], verified=False)
    events.append(event)
    if watchdog:
        event.update(watchdog=True, zero_ack=False)
        if isinstance(error, ZeroAckLost):
            event["zero_errors"] = [error.record]
        guard.begin_watchdog_recheck(base, event, deadline=deadline)
        cause = "零速应答丢失" if event.get("zero_errors") else "看门狗超时"
        console.report(f"阶段 {checkpoint.stage} {cause}，独立停车与新零速均已应答。保留控制权，复核通过后自动续跑。")
    else:
        console.report(f"阶段 {checkpoint.stage} 反馈中断，已发零速。复核通过后会自动续跑。")
    original_lease_only = watchdog
    for delay in RETRY_DELAYS:
        number = recovery.retry(error)
        sleep(delay)
        if monotonic() >= deadline:
            break
        attempt = {"attempt": number, "elapsed_s": monotonic()-start}
        event["attempts"].append(attempt)
        try:
            # 直接 GET status，校验当前令牌的 mine、急停等，再只读核对 SDK 速度模式。
            # 不能用 console.status() 代替，它可能先发送心跳。
            base.verify_velocity_mode()
            if console.heartbeat_pending:
                if monotonic() >= deadline:
                    break
                guard.heartbeat()
                attempt["heartbeat_ack"] = True
            stopped = stationary(base, guard, timeout=min(3., deadline-monotonic()), recovering=True)
            if original_lease_only and auto_localize:
                # 不嵌套 30 轮慢重试，避免长时间静止后突然启动。
                console.stationary(retry=False)
            else:
                console.stationary()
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


def read_drive_checkpoint(path, server, *, arm="left"):
    """核对原始持瓶去程的停车故障或定位复核慢帧记录，不自动授权恢复。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    route = load_standard_route("to_tray_2")
    steps = data["steps"]
    expected = {"outbound": ["pick", "prepare", "to_tray_2"], "carry": ["to_tray_2"]}
    if (data["server"] != server or data["backend"] != "sdk" or data["ok"] is not False
            or data["map_name"] != route.map_name or data.get("resume_drive")
            or [s["trial"] for s in steps] != expected.get(data["direction"])
            or not all(s["ok"] is True for s in steps[:-1])):
        raise ValueError("需要同机、同地图、在底盘移动中断的原始持瓶去程日志")
    drive = steps[-1]
    error = data.get("error")
    stop_failed = (error == "StopUnconfirmed 独立停车请求失败，立即现场急停"
                   and drive.get("trial_error") == error)
    if drive["map_name"] != route.map_name or not (stop_failed or _slow_map_precheck(error, drive)):
        raise ValueError("仅支持独立停车请求失败或行驶中断后定位复核慢帧的持瓶去程日志")
    if arm != data.get("arm", "left"):
        raise ValueError("持瓶侧与断点记录不一致")
    opening = data[arm+"_opening_rad"]
    if not holding_opening(opening, arm):
        raise ValueError("缺少有效的原始持瓶开度")
    checkpoint = _route_checkpoint(drive, server, route.name)
    last = drive["samples"][-1]
    if (not all(finite_number(last[k]) for k in ("v", "w", "write_ms"))
            or not 0 <= last["v"] <= .05 or abs(last["w"]) > .12 + 1e-12 or last["write_ms"] < 0):
        raise ValueError("断点指令或应答无效")
    return checkpoint, opening, data.get("color")


def resume_position(route, checkpoint, samples, *, at_start=False):
    """接管前逐帧检查当前阶段能否继续，不使用旧位姿和旧进度限制停车位移。"""
    stage = route.stages[checkpoint.stage-1]
    if len(samples) != 3:
        raise RobotError("需要三帧有效的地图位姿")
    for row in samples:
        pose = _pose(row["pose"])
        if at_start:
            verify_start(pose, stage.start, stage_index=checkpoint.stage)
        _, progress = stage_command(stage, pose, None)
    return Checkpoint(checkpoint.stage, pose, progress)


def _route_checkpoint(data, server, trial):
    route = load_standard_route(trial)
    if (data["server"] != server or data["backend"] != "sdk" or data["trial"] != trial
            or data["ok"] is not False or data["stopped"] is not True or data["released"] is not True
            or data.get("release_error") or data.get("recheck_error")
            or data.get("resume_from") or data.get("map_name", route.map_name) != route.map_name):
        raise ValueError("日志与本次路线、机器人或停稳释放条件不匹配")
    if not data["samples"]:
        raise ValueError("没有运动记录")
    last = data["samples"][-1]
    index = last["stage"]
    if (type(index) is not int or not 1 <= index <= len(route.stages)
            or len(data["stages"]) != index-1 or "write_ms" not in last
            or not (last["v"] or last["w"])):
        raise ValueError("中断阶段或最后一条指令的应答不明确")
    verify_start(_pose(data["origin"]), route.start, stage_index=1)
    for i, completed in enumerate(data["stages"], 1):
        stage = route.stages[i-1]
        if completed["stage"] != i or _pose(completed["goal"]) != stage.goal:
            raise ValueError("已完成阶段与标准路线不一致")
        verify_end(i, stage, *pose_error(_pose(completed["actual"]), stage.goal))
    p = _pose(last["pose"])
    stage = route.stages[index-1]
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
    return Checkpoint(index, p, progress)
