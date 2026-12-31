"""抓放瓶移动子任务的完成判断。视觉判断器只接收观测，不接收运动接口。"""

from dataclasses import dataclass
from math import dist
from typing import TYPE_CHECKING, Literal, Protocol

from robot.types import Arm

from .pick_gpt import BottleDetection, EndPose, PlannedMove, Snapshot, Subtask
from .pick_motion import pose_error
from .pick_plan import PlanError

if TYPE_CHECKING:
    from .place_gpt import PlaceTarget


REGRASP_LEVEL_TOL_DEG = 1.


def check_regrasp_level(pose: EndPose) -> None:
    """闭爪前按控制台末端实测角度逐轴复核，不限制偏航。"""
    roll, pitch, yaw = pose.rpy_deg
    if max(abs(roll), abs(pitch)) > REGRASP_LEVEL_TOL_DEG:
        raise PlanError(
            f"{pose.frame} 重抓闭爪前未调平，实测 Roll={roll:.3f}° Pitch={pitch:.3f}° Yaw={yaw:.3f}°，"
            f"Roll、Pitch 须各在 0° ±{REGRASP_LEVEL_TOL_DEG:g}° 内，未下发闭爪指令")


@dataclass(frozen=True)
class CheckContext:
    detection: "BottleDetection | PlaceTarget"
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


def lift_complete(arm: Arm, start: Snapshot, current: Snapshot, goal: float) -> bool:
    a, b = [s.pose(arm).pinch(s.offset(arm)) for s in (start, current)]
    dz = b.tcp_m[2]-a.tcp_m[2]
    if not (-.005 <= dz <= goal+.005 and dist(a.tcp_m[:2], b.tcp_m[:2]) <= .01
            and pose_error(a, b)[1] <= 3.):
        raise PlanError("实际抬升偏离竖直路径或超高")
    return dz >= goal-.005


def check_lift_target(arm: Arm, start: Snapshot, current: Snapshot, target: EndPose, goal: float) -> None:
    a = start.pose(arm).pinch(start.offset(arm))
    b = target.pinch(current.offset(arm))
    z = current.pose(arm).pinch(current.offset(arm)).tcp_m[2]
    if not (z < b.tcp_m[2] <= a.tcp_m[2]+goal+.002 and dist(a.tcp_m[:2], b.tcp_m[:2]) <= .005
            and pose_error(a, b)[1] <= 1.):
        raise PlanError("规划偏离竖直抬升或超过累计目标")


def check_descent_target(arm: Arm, start: Snapshot, current: Snapshot, target: EndPose, goal: float) -> None:
    """从上方停稳点累计，下降过程中不横移或转动，不能越过名义行程。"""
    a = start.pose(arm).pinch(start.offset(arm))
    b = target.pinch(current.offset(arm))
    z = current.pose(arm).pinch(current.offset(arm)).tcp_m[2]
    if not (a.tcp_m[2]-goal-1e-9 <= b.tcp_m[2] < z
            and dist(a.tcp_m[:2], b.tcp_m[:2]) <= .005 and pose_error(a, b)[1] <= 1.):
        raise PlanError("规划偏离竖直下降或超过累计目标")


def descent_complete(arm: Arm, start: Snapshot, current: Snapshot, previous: PlannedMove | None, *,
                     on_tray: bool, goal: float) -> bool:
    final = previous is not None and previous.is_final_step
    # 瓶底接触托盘可能改变实际位姿。末步停稳后直接核实支撑，不按位姿误差拒绝或补降。
    if on_tray and final:
        return True
    a, b = [s.pose(arm).pinch(s.offset(arm)) for s in (start, current)]
    dz = a.tcp_m[2]-b.tcp_m[2]
    if on_tray:
        # 中间步若已用完下降行程，也转入支撑确认，避免继续下压。
        return dz >= goal-.002
    drift = dist(a.tcp_m[:2], b.tcp_m[:2])
    angle = pose_error(a, b)[1]
    issues = []
    if not -.005 <= dz <= goal+.005:
        issues.append(f"下降量超出 -5 至 {(goal+.005)*1000:.0f} mm 范围")
    if drift > .01:
        issues.append("横移超过 10 mm")
    if angle > 3.:
        issues.append("转角超过 3°")
    if issues:
        raise PlanError(f"{arm} 指垫中心从本步起点累计下降 {dz*1000:.2f} mm，横移 {drift*1000:.2f} mm，"
                        f"转角 {angle:.3f}°。{'，'.join(issues)}，停止并核实支撑")
    # 瓶底可能提前接触桌面。末步结束即进入松爪检查，不设最小下降量或补降。
    return final or dz >= goal-.002
