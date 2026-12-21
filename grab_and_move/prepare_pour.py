"""直接使用控制台的关节任务，按左、右顺序调整到倒液姿态。"""

import logging
from math import degrees, isfinite, radians
from time import monotonic, sleep

from robot.errors import RobotError, RobotTimeout
from robot.types import Arm, JointPositions

from .pick import HeldBottle
from .pour_console import JointJobConflict, PourConsole


POUR_POSE_DEG: dict[Arm, JointPositions] = {
    "left": (-3.9, 125.7, -73.7, -58.8, 0.2, 22.9),
    "right": (27.7, 114.5, -107.5, 17.5, 0.6, 0.5),
}
JOINT_SPEED_DEG_S = 5.0
_JOB_MARGIN_S = 10.
_TRACE = logging.getLogger(__name__)


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _stamp(status, key):
    stamp = status["reading_times"].get(key)
    now = status["time"]
    if (not _number(stamp) or not _number(now) or not 0 <= now - stamp <= 2.
            or (status.get("errors") or {}).get(key)):
        raise RobotError(f"控制台 {key} 反馈缺失或过期")
    return stamp


def joint_degrees(status, side):
    key = side + "_joints"
    _stamp(status, key)
    data = status["readings"][key]
    values = data["position"]
    if len(values) != 6 or not all(map(_number, values)):
        raise RobotError(f"{side} 关节角无效")
    names = data.get("name")
    if names:
        by_name = dict(zip(names, values, strict=True))
        values = [by_name[f"{side}_arm_joint{i}"] for i in range(1, 7)]
    return tuple(map(degrees, values))


def _errors(status, side):
    return tuple(q - g for q, g in zip(joint_degrees(status, side), POUR_POSE_DEG[side], strict=True))


def prepare_pour_pose(console: PourConsole | str, held: HeldBottle | Arm | None = None, *,
                      empty_grippers_confirmed: bool = False) -> None:
    """独占一次 8088 控制台会话。按任务进度切换手臂，关节误差仅用于诊断。"""
    if isinstance(console, str):
        console = PourConsole(console)
    holding = held.arm if isinstance(held, HeldBottle) else held
    if holding not in (None, "left", "right") or (holding is None) != empty_grippers_confirmed:
        raise RobotError("请明确指定持瓶侧或确认双爪空载")
    opening = held.opening_rad if isinstance(held, HeldBottle) else None
    contact_seen = isinstance(held, HeldBottle)

    def observe(status):
        nonlocal opening, contact_seen
        if status.get("connected") is not True or status.get("telemetry_paused"):
            raise RobotError("控制台遥测不可用")
        _stamp(status, "health")
        readings = status["readings"]
        health = readings["health"]
        safety = health["safety"]
        if (safety.get("emergency_stop_active") is not False or safety.get("fault_alerts")
                or health["health"].get("active_error_count") != 0):
            raise RobotError("急停、故障告警或健康状态未确认")
        if health["motion"].get("is_navigating") is not False:
            raise RobotError("底盘正在导航或导航状态未知")
        contact = health["execution"].get("is_holding_object")
        if holding is None:
            if contact is True:
                raise RobotError("空爪模式检测到持物")
            return
        key = holding + "_grip"
        _stamp(status, key)
        grip = readings[key]["position"]
        if not _number(grip) or not .15 < grip < .72 or contact is False:
            raise RobotError(f"{holding} 夹持未确认，开度 {grip} rad")
        if contact_seen and contact is not True:
            raise RobotError("持物反馈丢失")
        contact_seen = contact_seen or contact is True
        if opening is None:
            opening = grip
            _TRACE.info("持瓶侧 %s，接管前开度 %.3f rad", holding, opening)
            if not contact_seen:
                _TRACE.info("持物标志未知，开度监测无法识别开度不变的滑落")
        if abs(grip - opening) > .04:
            raise RobotError(f"{holding} 夹爪开度变化超限 {opening:.3f} → {grip:.3f} rad")

    observe(console.ready())
    with console.control():
        status = console.status()
        observe(status)
        if (status.get("job") or {}).get("state") in ("pending", "running"):
            raise RobotError("控制台已有运行中的任务")
        # Estimate both timeouts before dispatch. A paused joint poll at handover
        # must not block the second arm or turn progress into an accuracy test.
        durations = {side: max(map(abs, _errors(status, side))) / JOINT_SPEED_DEG_S
                     for side in POUR_POSE_DEG}
        for side in ("left", "right"):
            previous = status.get("job") or {}
            target = tuple(map(radians, POUR_POSE_DEG[side]))
            speed = radians(JOINT_SPEED_DEG_S)
            deadline = monotonic() + durations[side] + _JOB_MARGIN_S
            _TRACE.info("[发送] %s /api/joints 目标°=%s 速度=%.1f°/s",
                        side, POUR_POSE_DEG[side], JOINT_SPEED_DEG_S)
            try:
                job_id = console.joints(side, target, speed)
            except JointJobConflict:
                # Only retry an explicitly rejected handover, never an ambiguous POST.
                if side != "right" or previous.get("state") != "running":
                    raise
                _TRACE.info("[控制台] 右臂请求被拒绝，等待左臂任务释放")
                while True:
                    sleep(.2)
                    if monotonic() >= deadline:
                        raise RobotTimeout("等待左臂任务释放超时")
                    status = console.status()
                    observe(status)
                    prior = status.get("job") or {}
                    if (prior.get("id") != previous["id"] or prior.get("kind") != "joints"
                            or prior.get("error") or prior.get("state") not in ("running", "succeeded")):
                        raise RobotError("左臂任务异常或被替换，取消右臂提交")
                    if prior["state"] == "succeeded":
                        break
                job_id = console.joints(side, target, speed)
            while True:
                sleep(.2)
                if monotonic() >= deadline:
                    raise RobotTimeout(f"{side} 控制台任务进度超时")
                status = console.status()
                observe(status)
                job = status.get("job") or {}
                if not job_id:
                    job_id = job.get("id")
                if (not job_id or job_id == previous.get("id") or job_id != job.get("id")
                        or job.get("kind") != "joints"):
                    raise RobotError(f"{side} 控制台任务无法确认或已被替换")
                phase, progress = job.get("state"), job.get("progress")
                _TRACE.info("[控制台] %s 任务=%s 状态=%s 进度=%s", side, job_id, phase, progress)
                if phase not in ("pending", "running", "succeeded") or job.get("error"):
                    raise RobotError(f"{side} 任务 {phase} {job.get('error') or ''}")
                if not status.get("arm_poll_paused"):
                    try:
                        errors = _errors(status, side)
                    except (RobotError, KeyError, TypeError, ValueError):
                        _TRACE.info("[反馈] %s 关节读数暂不可用", side)
                    else:
                        _TRACE.info("[反馈] %s 关节误差°=%s 最大=%.3f°", side,
                                    [round(e, 3) for e in errors], max(map(abs, errors)))
                if phase != "pending" and _number(progress) and progress == 1.0:
                    _TRACE.info("[进度完成] %s 100%%", side)
                    break
