"""在托盘 1 移动结束后，按抓瓶时保存的原瓶位放回并撤离。"""

from math import radians
from typing import Protocol

from robot.interfaces import RobotView
from robot.types import Arm

from .pick import HeldBottle, PickConsole, capture_snapshot, run_motion_step
from .pick_check import CompletionChecker, planner_check
from .pick_gpt import Snapshot
from .pick_plan import PlanError
from .place_gpt import PlaceTarget, place_tasks, reference_goal, references, vertical_distance_m


class PlaceConsole(PickConsole, Protocol):
    def joint_home_and_wait(self, arm: Arm, sample: Snapshot) -> None:
        """放瓶撤离并闭合空爪后，等待单臂关节回零成功。"""
        ...

    def confirm_scene(self, arm: Arm, checkpoint: str, requirement: str, sample: Snapshot) -> None:
        """使用当前观测独立核验，无法确认时抛出异常。"""
        ...

    def release_and_wait(self, arm: Arm, site: str, requirement: str, sample: Snapshot) -> None:
        """按当前支撑条件确认后才可松爪，等待张开到位。"""
        ...


def original_target(held: HeldBottle | PlaceTarget) -> PlaceTarget:
    if isinstance(held, PlaceTarget):
        return held
    detection = held.initial_detection
    if detection is None or held.arm != detection.side or not detection.position or detection.target_color != held.color:
        raise PlanError("抓取记录缺失或与原侧持瓶状态不符")
    target = PlaceTarget(held.color, detection.position)
    if detection.side != target.side:
        raise PlanError("原瓶位与首帧半区不符")
    return target


def place_bottle(devices: RobotView, held: HeldBottle | PlaceTarget, *, console: PlaceConsole,
                 planner, checker: CompletionChecker = planner_check, max_rounds: int = 12) -> None:
    """只继承抓取记录的目标信息。当前会话重新核验原侧持瓶、双臂回零和现场支撑。"""
    target = original_target(held)
    if type(max_rounds) is not int or max_rounds < 1 or not callable(checker) or not callable(planner):
        raise ValueError("无效的放瓶规划器、判断器或规划轮次")
    session = devices.session_id
    tasks = place_tasks(target)
    holding = {target.side}

    def verify(sample):
        state = sample.observation.state
        if (sample.calibration.get("position") != target.position
                or abs(state.lift.height_m-.400) > .005
                or abs(state.lift.height_m-sample.calibration["lift_m"]) > .005):
            raise PlanError("放瓶原瓶位或升降高度不符")
        if not devices.confirms_observation(sample.observation.observation_id):
            raise PlanError("放瓶观测已失效")
        for arm, grip in state.grippers.items():
            if arm in holding:
                if grip.contact != "CANDIDATE" or console.grip_verified(arm, sample) is not True:
                    raise PlanError(f"{arm} 爪未确认夹稳")
            elif grip.contact != "NONE":
                raise PlanError(f"{arm} 爪未确认空载")

    def capture(last=None):
        sample = capture_snapshot(devices, console, session, last)
        verify(sample)
        return sample

    def confirm(arm, checkpoint, requirement):
        console.confirm_scene(arm, checkpoint, requirement, current)
        verify(current)

    try:
        current = capture()
        refs = references(current.calibration, target)
        if any(abs(q) > radians(3) for a in current.observation.state.arms.values() for q in a.positions_rad):
            raise PlanError("放瓶前双臂须已回零")
        item = f"{target.target_color} 瓶"
        confirm(target.side, "place_start", f"确认位于托盘 1 前，{target.side} 爪夹稳直立的 {item}，另一爪空载，原位 {target.position} 空闲")
        for index, task in enumerate(tasks):
            arm, action = task.arm, task.action
            verify(current)
            if action in ("close_empty", "joint_home"):
                if arm != target.side or holding:
                    raise PlanError("持瓶状态不允许闭合空爪或回零")
                prior = tasks[index-1]
                if prior.arm != arm or prior.action != ("tray_retreat" if action == "close_empty" else "close_empty"):
                    raise PlanError("收臂前未确认同侧撤离和空爪闭合顺序")
                if action == "close_empty":
                    console.grip_and_wait(arm, action, current)
                else:
                    console.joint_home_and_wait(arm, current)
                current = capture(current)
                if action == "joint_home" and any(
                        abs(q) > radians(3) for q in current.observation.state.arms[arm].positions_rad):
                    raise PlanError(f"{arm} 臂关节回零偏差超过 3°")
                continue
            if action in ("open", "close"):
                if action == "open" and arm in holding:
                    prior = tasks[index-1].action
                    if prior == "table_down" and holding == {target.side}:
                        site = "table"
                        requirement = f"确认 {item} 直立且瓶底已由桌面支撑，瓶身距同侧盘沿至少 7 cm，允许松开 {arm} 爪"
                    elif prior == "tray_down" and holding == {target.side}:
                        site = "tray"
                        requirement = (f"确认 {item} 在托盘 1 的 {target.position} 原位直立，瓶底由盘底稳定支撑，"
                                       "未卡在盘沿或邻瓶上，允许松爪")
                    else:
                        raise PlanError("支撑步骤未完成，禁止松爪")
                    console.release_and_wait(arm, site, requirement, current)
                    holding.remove(arm)
                else:
                    console.grip_and_wait(arm, action, current)
                    if action == "close":
                        holding.add(arm)
                current = capture(current)
                continue

            if action == "above_tray":
                if holding != {target.side}:
                    raise PlanError("运瓶前未确认原侧单爪持瓶")
            if action == "lift":
                console.set_lift_arm(arm)
            try:
                current = run_motion_step(
                    devices, console, planner=planner, checker=checker, detection=target, task=task,
                    index=index, current=current, capture=capture, verify=verify, max_rounds=max_rounds,
                    vertical_m=vertical_distance_m(task, refs, current.pose(arm), current.offset(arm)),
                    reference_goal=reference_goal(target, task, refs))
            finally:
                if action == "lift":
                    console.set_lift_arm(None)
            if action == "tray_retreat":
                if holding or not current.observation.state.empty_grippers:
                    raise PlanError("撤离后双爪未确认空载")
                confirm(target.side, "placed", f"确认 {item} 稳定直立在托盘 1 的 {target.position} 原位，双爪空载且已撤离，无碰倒邻瓶")

        if holding or not current.observation.state.empty_grippers:
            raise PlanError("放瓶后双爪未确认空载")
    except BaseException:
        console.stop()
        raise
