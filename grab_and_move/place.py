"""在托盘 1 移动结束后，按抓瓶时保存的原瓶位放回并撤离。"""

from math import radians
from typing import Callable, Protocol

from robot.errors import RobotError
from robot.interfaces import RobotView
from robot.types import Arm

from .pick import HeldBottle, PickConsole, _check_target, capture_snapshot, run_motion_step
from .pick_check import CompletionChecker, check_descent_target, planner_check
from .pick_gpt import EndPose, Snapshot
from .pick_plan import PlanError
from .place_gpt import MAX_HANDOFF_REPLANS, TASKS, HandoffMiss, PlaceTarget, references


MAX_TRAY_LOWERINGS = 3
TRAY_LOWER_M = .010
TRAY_RELEASE_Z_ERROR_M = .010


class RightHandoffEmpty(RobotError):
    """放回交接时右爪已稳定空闭，左爪仍持瓶。超时或反馈不明不可使用此异常。"""


class PlaceConsole(PickConsole, Protocol):
    def joint_home_and_wait(self, arm: Arm, sample: Snapshot) -> None:
        """交接或放瓶撤离并闭合空爪后，等待单臂关节回零成功。"""
        ...

    def confirm_scene(self, arm: Arm, checkpoint: str, requirement: str, sample: Snapshot) -> None:
        """使用当前观测独立核验，无法确认时抛出异常。"""
        ...

    def release_and_wait(self, arm: Arm, site: str, requirement: str, sample: Snapshot) -> None:
        """按当前支撑或交接条件确认后才可松爪，等待张开到位。"""
        ...


def original_target(held: HeldBottle | PlaceTarget) -> PlaceTarget:
    if isinstance(held, PlaceTarget):
        return held
    detection = held.initial_detection
    if held.arm != "left" or detection is None or not detection.position or detection.target_color != held.color:
        raise PlanError("抓取记录缺失或与左爪持瓶状态不符")
    target = PlaceTarget(held.color, detection.position)
    if detection.side != target.side:
        raise PlanError("原瓶位与首帧半区不符")
    return target


def place_bottle(devices: RobotView, held: HeldBottle | PlaceTarget, *, console: PlaceConsole,
                 planner, checker: CompletionChecker = planner_check, max_rounds: int = 12,
                 right_tray_contact: Callable[[PlaceTarget, Snapshot], bool] | None = None) -> None:
    """只继承抓取记录的目标信息。当前会话重新核验左爪持瓶、双臂回零和现场支撑。"""
    target = original_target(held)
    if type(max_rounds) is not int or max_rounds < 1 or not callable(checker) or not callable(planner):
        raise ValueError("无效的放瓶规划器、判断器或规划轮次")
    session = devices.session_id
    tasks = TASKS[target.side]
    holding = {"left"}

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

    def finish_right_descent(sample: Snapshot, goal: EndPose) -> Snapshot:
        """仅在右臂 free 落盘时调用。每次比较刚执行的目标与停稳后的同帧实测末端。"""
        if right_tray_contact is None or holding != {"right"} or goal.frame != "right_zero":
            raise PlanError("右臂落盘前持瓶状态或目标坐标系不符")
        lowerings = 0
        while True:
            verify(sample)
            x, y, z = sample.right.position_m
            error = z - goal.position_m[2]
            print(f"请求 GPT 判断右臂瓶底接触  帧 {sample.observation.capture_seq}  "
                  f"末端实测 Z 减目标 Z 为 {error*1000:.3f} mm", flush=True)
            contact = right_tray_contact(target, sample)
            verify(sample)
            if type(contact) is not bool:
                raise PlanError("右臂落盘接触结果无效")
            if contact:
                print("GPT 确认瓶底接触盘底，进入松爪步骤", flush=True)
                return sample
            # 严格超过阈值才触发，避免浮点相减把恰好 10 mm 判为超限。
            if error > TRAY_RELEASE_Z_ERROR_M + 1e-12:
                print("GPT 判断瓶底未接触，但末端实测 Z 高于目标超过 10 mm，按高差条件松爪", flush=True)
                return sample
            if lowerings >= MAX_TRAY_LOWERINGS:
                raise PlanError(f"右臂已补降 {lowerings} 次，仍未满足落盘松爪条件，保持夹持")
            # 以本轮实测为起点，补降独立于原 15 cm 名义行程，不改变 XY 或姿态。
            goal = EndPose("right_zero", (x, y, z-TRAY_LOWER_M), sample.right.rpy_deg)
            _check_target(sample.right, goal, sample.offset("right"))
            check_descent_target("right", sample, sample, goal)
            lowerings += 1
            print(f"GPT 判断瓶底未接触，右臂竖直补降 1 cm（{lowerings}/{MAX_TRAY_LOWERINGS}）", flush=True)
            console.move_and_wait("right", goal, sample)
            sample = capture(sample)

    def close_receiver(receive_index):
        nonlocal current
        misses = []
        remaining = MAX_HANDOFF_REPLANS

        def replan(*args, **kwargs):
            nonlocal remaining
            remaining -= 1
            return planner(*args, **kwargs, handoff_misses=tuple(misses))

        while True:
            try:
                console.grip_and_wait("right", "close", current)
                return
            except RightHandoffEmpty as exc:
                if remaining == 0:
                    raise PlanError(f"右爪交接仍抓空，已用完 {MAX_HANDOFF_REPLANS} 次重新规划，左爪保持夹持") from exc
            before = current
            current = capture(before)
            misses.append(HandoffMiss(before.left, before.right,
                                      current.observation.state.grippers["right"].opening_rad))
            confirm("right", "handoff_retry",
                    f"右爪抓空，确认左爪独立夹稳直立的 {item}，右爪空载且张开路径有净空，剩余 {remaining} 次重新规划")
            console.grip_and_wait("right", "open", current)
            current = capture(current)
            # 每次调用规划器都计入预算，包括中间步和明确未下发后的改规划。
            current = run_motion_step(
                devices, console, planner=replan, checker=checker, detection=target, task=tasks[receive_index],
                index=receive_index, current=current, capture=capture, verify=verify,
                max_rounds=min(remaining, max_rounds))

    try:
        current = capture()
        references(current.calibration, target)
        if any(abs(q) > radians(3) for a in current.observation.state.arms.values() for q in a.positions_rad):
            raise PlanError("放瓶前双臂须已回零")
        item = f"{target.target_color} 瓶"
        confirm("left", "place_start", f"确认位于托盘 1 前，左爪夹稳直立的 {item}，右爪空载，原位 {target.position} 空闲")
        for index, task in enumerate(tasks):
            arm, action = task.arm, task.action
            verify(current)
            if action in ("close_empty", "joint_home"):
                if arm == "left" and holding == {"right"}:
                    retreat = "handoff_retreat"
                elif arm == target.side and not holding:
                    retreat = "tray_retreat"
                else:
                    raise PlanError("持瓶状态不允许闭合空爪或回零")
                prior = tasks[index-1]
                if prior.arm != arm or prior.action != (retreat if action == "close_empty" else "close_empty"):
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
                    if prior == "table_down" and holding == {"left"}:
                        site = "table"
                        requirement = f"确认 {item} 直立且瓶底已由桌面支撑，瓶身距盘左缘至少 7 cm，允许松开左爪"
                    elif prior == "close" and holding == {"left", "right"} and arm == "left":
                        site = "handoff"
                        requirement = f"确认右爪已接稳 {item}、瓶身直立且左爪可安全松开"
                    elif prior == "tray_down" and holding == {target.side}:
                        site = "tray"
                        requirement = (f"确认 {item} 在托盘 1 的 {target.position} 原位直立，瓶底由盘底稳定支撑，"
                                       "未卡在盘沿或邻瓶上，允许松爪")
                    else:
                        raise PlanError("支撑或交接步骤未完成，禁止松爪")
                    console.release_and_wait(arm, site, requirement, current)
                    holding.remove(arm)
                else:
                    if action == "close" and arm == "right" and tasks[index-1].action == "receive":
                        close_receiver(index-1)
                    else:
                        console.grip_and_wait(arm, action, current)
                    if action == "close":
                        holding.add(arm)
                current = capture(current)
                continue

            if action == "above_tray":
                if holding != {target.side}:
                    raise PlanError("运瓶前未确认原侧单爪持瓶")
                target = target.for_tray(current.calibration, current.observation.state.grippers[arm].opening_rad)
            if action == "lift":
                console.set_lift_arm(arm)
            check_contact = action == "tray_down" and arm == "right" and right_tray_contact is not None
            try:
                current = run_motion_step(
                    devices, console, planner=planner, checker=checker, detection=target, task=task,
                    index=index, current=current, capture=capture, verify=verify, max_rounds=max_rounds,
                    finish_descent=finish_right_descent if check_contact else None)
            finally:
                if action == "lift":
                    console.set_lift_arm(None)
            if action == "handoff_retreat":
                confirm("right", "handoff", f"确认左爪已撤离，右爪独立夹稳直立的 {item}，运瓶路径有净空")
            elif action == "tray_retreat":
                if holding or not current.observation.state.empty_grippers:
                    raise PlanError("撤离后双爪未确认空载")
                confirm(target.side, "placed", f"确认 {item} 稳定直立在托盘 1 的 {target.position} 原位，双爪空载且已撤离，无碰倒邻瓶")

        if holding or not current.observation.state.empty_grippers:
            raise PlanError("放瓶后双爪未确认空载")
    except BaseException:
        console.stop()
        raise
