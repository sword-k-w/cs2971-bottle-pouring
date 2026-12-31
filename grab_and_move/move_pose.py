"""通过 8088 控制台调整底盘移动前后的姿态，不驾驶底盘。"""

import logging
from time import monotonic, sleep

from robot.errors import RobotError, RobotTimeout
from robot.types import Arm

from .console_feedback import CarryMonitor, finite_number, fresh_stamp, pose_observer
from .pick import HeldBottle
from .pour_console import PourConsole


_TRACE = logging.getLogger(__name__)
_LIFT_TOLERANCE_M = .005


def _wait_job(console, observe, before, job_id, kind, timeout_s, *, height_m=None):
    previous_id = (before.get("job") or {}).get("id")
    deadline = monotonic() + timeout_s
    lift_page = height_m is not None
    while True:
        sleep(.2)
        status = console.status(lift=True) if lift_page else console.status()
        lift_page = height_m is not None and not lift_page
        observe(status)
        if monotonic() >= deadline:
            raise RobotTimeout(f"控制台 {kind} 任务或到位确认超时")
        job = status.get("job") or {}
        # 有些控制台只应答 ok，首次轮询时绑定新任务，之后不允许替换。
        job_id = job_id or job.get("id")
        if (not job_id or job_id == previous_id or job_id != job.get("id")
                or job.get("kind") != kind):
            raise RobotError(f"控制台 {kind} 任务无法确认或已被替换")
        state = job.get("state")
        if state not in ("pending", "running", "succeeded") or job.get("error"):
            raise RobotError(f"控制台 {kind} 任务 {state} {job.get('error') or ''}")
        if state != "succeeded":
            continue
        if height_m is not None:
            # 任务完成时遥测可能还停留在上一次采样。
            stamp = status["reading_times"].get("lift")
            finished = job.get("finished", before["time"])
            if not finite_number(finished):
                raise RobotError("控制台升降任务完成时间无效")
            if finite_number(stamp) and (stamp <= before["time"] or stamp < finished):
                continue
            fresh_stamp(status, "lift")
            actual = status["readings"]["lift"].get("position")
            if not finite_number(actual):
                raise RobotError("控制台升降读数无效")
            if abs(actual - height_m) > _LIFT_TOLERANCE_M:
                continue
        return status


def _move_pose(console, held, height_m, *, home_arms, carry):
    if isinstance(console, str):
        console = PourConsole(console)
    observe = pose_observer(held, _TRACE, carry=carry)

    def check_start(status):
        observe(status)
        previous = status.get("job") or {}
        if (previous.get("state") in ("pending", "running")
                or status["readings"]["health"]["motion"].get("is_moving") is not False):
            raise RobotError("已有控制台任务或底盘未确认停稳")

    required = ["health", "lift"]
    if home_arms:
        required.append("mode")
    if held is not None:
        side = held.arm if isinstance(held, HeldBottle) else held
        required.append(side + "_grip")
    check_start(console.ready(required=required))
    with console.control():
        status = console.ready(required=required)
        check_start(status)
        if home_arms:
            if status["readings"]["mode"].get("mode") != 1:
                raise RobotError("单臂回零需要关节位置模式")

        _TRACE.info("升降至 %.0f cm", height_m * 100)
        job_id = console.lift(height_m)
        status = _wait_job(console, observe, status, job_id, "lift", 20., height_m=height_m)
        if home_arms:
            for side in ("right", "left"):
                _TRACE.info("%s 臂关节回零", side)
                job_id = console.joint_home(side)
                status = _wait_job(console, observe, status, job_id, "joints", 50.)


def prepare_move(console: PourConsole | str, held: HeldBottle | Arm | None = None, *,
                 carry: CarryMonitor | None = None) -> None:
    """机身升至 50 cm，再依次将右臂、左臂的六个关节回零。空爪时省略 held。"""
    _move_pose(console, held, .50, home_arms=True, carry=carry)


def finish_move(console: PourConsole | str, held: HeldBottle | Arm | None = None, *,
                 carry: CarryMonitor | None = None) -> None:
    """底盘停稳后将机身降至 40 cm，保持双臂和夹爪指令不变。"""
    _move_pose(console, held, .40, home_arms=False, carry=carry)
