"""空爪 SDK 标准路线的短暂断流恢复和已退出试验的断点校验。"""

import json
from math import isfinite, radians
from time import monotonic, sleep

from grab_and_move.route_execution import Checkpoint, point, stationary, verify_end, verify_start
from grab_and_move.routes import BaseGoal, angle, load_standard_route
from grab_and_move.tracking import pose_error, track_drive
from robot.errors import RobotError, TransientReadError


def recover_feedback(console, log, base, guard, checkpoint, error):
    """调用前已确认零速指令应答。只在原租约和原速度模式下重新读取反馈。"""
    events = log.setdefault("recoveries", [])
    if len(events) >= 2:
        raise RobotError("本次试验已恢复两次，终止执行") from error
    start = monotonic()
    event = dict(stage=checkpoint.stage, progress_m=checkpoint.progress_m,
                 pose=point(checkpoint.pose), error=str(error), t=start-log["start"],
                 attempts=[], verified=False)
    events.append(event)
    print(f"阶段 {checkpoint.stage} 反馈中断，已发零速。复核通过后会自动续跑。", flush=True)
    for delay in (.1, .2, .4, .6, .8):
        sleep(delay)
        if monotonic()-start >= 6.:
            break
        attempt = {"elapsed_s": monotonic()-start}
        event["attempts"].append(attempt)
        try:
            base.verify_velocity_mode()
            stopped = stationary(base, guard, timeout=min(3., 6.-(monotonic()-start)),
                                 reference=checkpoint.pose)
            console.stationary()  # Independent odometry and motion flags, not just zero ACK.
            base.verify_velocity_mode()
        except TransientReadError as exc:
            attempt["error"] = str(exc)
            continue
        if monotonic()-start >= 6.:
            break
        event.update(verified=True, stopped_pose=point(stopped), pause_s=monotonic()-start)
        print(f"定位、停稳、控制权及模式复核通过，继续阶段 {checkpoint.stage}。", flush=True)
        return stopped
    raise RobotError("只读重连超限，保持停车并退出") from error


def _pose(row):
    if (not isinstance(row, list) or len(row) != 3
            or not all(type(v) in (float, int) and isfinite(v) for v in row)):
        raise ValueError("无效的断点位姿")
    return BaseGoal(*row)


def read_checkpoint(path, server, trial):
    """只接受已停稳并释放的同机同向只读故障。目标和速度永远从当前路线重新计算。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    route = load_standard_route(trial)
    if (data["server"] != server or data["backend"] != "sdk" or data["trial"] != trial
            or data["ok"] is not False or data["stopped"] is not True or data["released"] is not True
            or data.get("release_error") or data.get("recheck_error")
            or data.get("resume_from") or data.get("map_name", route.map_name) != route.map_name):
        raise ValueError("日志与本次路线、机器人或停稳释放条件不匹配")
    if data["trial_error"] not in ("RobotError 控制台 rpc HTTP 502", "RobotError 只读重连超限，保持停车并退出"):
        raise ValueError("仅允许从已识别的只读通信故障续跑")
    if not data["samples"]:
        raise ValueError("没有运动记录")
    last = data["samples"][-1]
    index = last["stage"]
    if (type(index) is not int or not 1 <= index <= len(route.stages)
            or len(data["stages"]) != index-1 or "write_ms" not in last
            or not (last["v"] or last["w"])):
        raise ValueError("中断阶段或最后一条指令的应答不明确")
    verify_start(_pose(data["origin"]), route.start)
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
