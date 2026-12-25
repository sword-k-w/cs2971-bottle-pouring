"""抓瓶移动子任务的完成判断。视觉判断器只接收观测，不接收运动接口。"""

from dataclasses import dataclass
from math import dist
from typing import Literal, Protocol

from robot.types import Arm

from .pick_gpt import BottleDetection, EndPose, Snapshot, Subtask
from .pick_motion import LIFT_M, pose_error
from .pick_plan import PlanError


@dataclass(frozen=True)
class CheckContext:
    detection: BottleDetection
    task: Subtask
    start: Snapshot
    current: Snapshot
    previous_target: EndPose
    is_final_step: bool


@dataclass(frozen=True)
class CheckResult:
    status: Literal["completed", "continue", "uncertain"]
    reason: str = ""


class CompletionChecker(Protocol):
    """对一次已执行的移动判断子任务完成情况。抬升和夹持另由本地检查。"""

    def __call__(self, context: CheckContext) -> CheckResult: ...


def planner_check(context: CheckContext) -> CheckResult:
    """仅在成功执行并取得新观测后使用同一次规划的预测。"""
    return CheckResult("completed" if context.is_final_step else "continue")


def human_check(context: CheckContext) -> CheckResult:
    task = context.task
    choice = input(f"[{task.arm}] {task.requirement}\n"
                   "完成输入 done，继续规划输入 next，其他输入中止 > ").strip()
    if choice == "done":
        return CheckResult("completed")
    if choice == "next":
        return CheckResult("continue")
    return CheckResult("uncertain", "现场中止")


def completed(result: CheckResult) -> bool:
    """仅明确的 continue 可以触发下一次规划，无法判定时交给外层停止。"""
    if not isinstance(result, CheckResult):
        raise PlanError("子任务判断器返回格式错误")
    if result.status == "uncertain":
        raise PlanError(result.reason or "无法确认子任务是否完成")
    if result.status not in ("completed", "continue"):
        raise PlanError("未知的子任务判断结果")
    return result.status == "completed"


def lift_complete(arm: Arm, start: Snapshot, current: Snapshot) -> bool:
    a, b = [s.pose(arm).pinch(s.offset(arm)) for s in (start, current)]
    dz = b.tcp_m[2]-a.tcp_m[2]
    goal = LIFT_M[arm]
    if not (-.005 <= dz <= goal+.005 and dist(a.tcp_m[:2], b.tcp_m[:2]) <= .01
            and pose_error(a, b)[1] <= 3.):
        raise PlanError("实际抬升偏离竖直路径或超高")
    return dz >= goal-.005


def check_lift_target(arm: Arm, start: Snapshot, current: Snapshot, target: EndPose) -> None:
    a = start.pose(arm).pinch(start.offset(arm))
    b = target.pinch(current.offset(arm))
    z = current.pose(arm).pinch(current.offset(arm)).tcp_m[2]
    goal = LIFT_M[arm]
    if not (z < b.tcp_m[2] <= a.tcp_m[2]+goal+.002 and dist(a.tcp_m[:2], b.tcp_m[:2]) <= .005
            and pose_error(a, b)[1] <= 1.):
        raise PlanError("规划偏离竖直抬升或超过累计目标")


def check_descent_target(arm: Arm, start: Snapshot, current: Snapshot, target: EndPose) -> None:
    """从上方停稳点累计，下降过程中不横移或转动，不能越过名义行程。"""
    a = start.pose(arm).pinch(start.offset(arm))
    b = target.pinch(current.offset(arm))
    z = current.pose(arm).pinch(current.offset(arm)).tcp_m[2]
    if not (a.tcp_m[2]-LIFT_M[arm]-1e-9 <= b.tcp_m[2] < z
            and dist(a.tcp_m[:2], b.tcp_m[:2]) <= .005 and pose_error(a, b)[1] <= 1.):
        raise PlanError("规划偏离竖直下降或超过累计目标")
