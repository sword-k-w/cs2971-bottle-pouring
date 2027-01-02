"""直接使用控制台的关节任务，按持瓶臂、观察臂顺序调整到倒液姿态。"""

import logging
from math import degrees, radians
from time import monotonic, sleep

from robot.errors import RobotError, RobotTimeout
from robot.types import Arm, JointPositions

from .console_feedback import CarryMonitor, finite_number, fresh_stamp, pose_observer
from .pick import HeldBottle
from .pour_console import JointJobConflict, PourConsole


# Left holding-arm IK preserves the original gripper_base XYZ with RPY (50°, 0°, 0°).
# Insertion order matters: move the holding arm before the observing arm.
POUR_POSE_DEG: dict[Arm, JointPositions] = {
    "left": (-4.216626216542, 124.042388535853, -74.897339138349,
             -49.145049397504, 4.216626216542, 50.),
    # Measured with the right wrist observing the two rims (calibration/pour).
    "right": (25.323117593119033, 119.60644783932808, -116.68416506331647,
              21.649295442352575, 16.57850836102175, -6.436879556846737),
}


def mirror_joints(q: JointPositions) -> JointPositions:
    # X1 joint axes are Z, Y, Y, Y, Z, X. Reflect across the chassis XZ plane.
    j1, j2, j3, j4, j5, j6 = q
    return -j1, j2, j3, j4, -j5, -j6


RIGHT_POUR_POSE_DEG: dict[Arm, JointPositions] = {
    # IK at the right_zero XYZ recorded in calibration/pour_right, with RPY (-50°, 0°, 0°).
    "right": (2.865451829076361, 117.10749170815528, -69.90083456566508,
              -47.206657142490194, -2.865451829076361, -50.),
    # Measured observer joints from the same four-camera capture.
    "left": (-27.740075653576426, 114.53085230482158, -107.06026459822843,
             21.102880308751555, -0.12021132939222441, 4.07631153817697),
}


def pour_targets(held):
    arm = held.arm if isinstance(held, HeldBottle) else held
    return RIGHT_POUR_POSE_DEG if arm == "right" else POUR_POSE_DEG


JOINT_SPEED_DEG_S = 5.0
_JOB_MARGIN_S = 10.
_TRACE = logging.getLogger(__name__)


def joint_radians(status, side):
    key = side + "_joints"
    fresh_stamp(status, key)
    data = status["readings"][key]
    values = data["position"]
    if len(values) != 6 or not all(map(finite_number, values)):
        raise RobotError(f"{side} 关节角无效")
    names = data.get("name")
    if names:
        by_name = dict(zip(names, values, strict=True))
        values = [by_name[f"{side}_arm_joint{i}"] for i in range(1, 7)]
    return tuple(values)


def joint_degrees(status, side):
    return tuple(map(degrees, joint_radians(status, side)))


def _errors(status, side, targets):
    return tuple(q - g for q, g in zip(joint_degrees(status, side), targets[side], strict=True))


def prepare_pour_pose(console: PourConsole | str, held: HeldBottle | Arm | None = None, *,
                      empty_grippers_confirmed: bool = False, wait_for_success: bool = False,
                      carry: CarryMonitor | None = None) -> None:
    """默认按进度切换手臂。连续动作可要求每臂成功后才切换或释放控制权。"""
    if isinstance(console, str):
        console = PourConsole(console)
    if (held is None) != empty_grippers_confirmed:
        raise RobotError("请明确指定持瓶侧或确认双爪空载")
    targets = pour_targets(held)
    observe = pose_observer(held, _TRACE, carry=carry)
    observe(console.ready())
    with console.control():
        status = console.ready(required=("left_joints", "right_joints", "health"))
        observe(status)
        if (status.get("job") or {}).get("state") in ("pending", "running"):
            raise RobotError("控制台已有运行中的任务")
        # Estimate both timeouts before dispatch. A paused joint poll at handover
        # must not block the second arm or turn progress into an accuracy test.
        durations = {side: max(map(abs, _errors(status, side, targets))) / JOINT_SPEED_DEG_S
                     for side in targets}
        for side in targets:
            previous = status.get("job") or {}
            target = tuple(map(radians, targets[side]))
            speed = radians(JOINT_SPEED_DEG_S)
            deadline = monotonic() + durations[side] + _JOB_MARGIN_S
            _TRACE.info("[发送] %s /api/joints 目标°=%s 速度=%.1f°/s",
                        side, targets[side], JOINT_SPEED_DEG_S)
            try:
                job_id = console.joints(side, target, speed)
            except JointJobConflict:
                # Only retry an explicitly rejected handover, never an ambiguous POST.
                if side == next(iter(targets)) or previous.get("state") != "running":
                    raise
                _TRACE.info("[控制台] 第二臂请求被拒绝，等待首臂任务释放")
                while True:
                    sleep(.2)
                    if monotonic() >= deadline:
                        raise RobotTimeout("等待首臂任务释放超时")
                    status = console.status()
                    observe(status)
                    prior = status.get("job") or {}
                    if (prior.get("id") != previous["id"] or prior.get("kind") != "joints"
                            or prior.get("error") or prior.get("state") not in ("running", "succeeded")):
                        raise RobotError("首臂任务异常或被替换，取消后续提交")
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
                        errors = _errors(status, side, targets)
                    except (RobotError, KeyError, TypeError, ValueError):
                        _TRACE.info("[反馈] %s 关节读数暂不可用", side)
                    else:
                        _TRACE.info("[反馈] %s 关节误差°=%s 最大=%.3f°", side,
                                    [round(e, 3) for e in errors], max(map(abs, errors)))
                if (phase != "pending" and finite_number(progress) and progress == 1.0
                        and (not wait_for_success or phase == "succeeded")):
                    _TRACE.info("[进度完成] %s 100%%", side)
                    break
