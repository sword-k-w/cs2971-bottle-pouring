"""抓取指定颜色的瓶子。"""

from dataclasses import dataclass, replace
from math import dist
from typing import Protocol, get_args

from controller.types import Color
from robot.errors import RobotError
from robot.feedback import Observation
from robot.interfaces import RobotView
from robot.types import Arm, Vector3

from .pick_check import (CheckContext, CompletionChecker, check_descent_target, check_lift_target, check_regrasp_level,
                         completed, descent_complete, lift_complete, planner_check)
from .pick_gpt import VIEWS, BottleDetection, EndPose, GripFailure, PlannedMove, RejectedPlan, Snapshot, pick_tasks
from .pick_motion import LIFT_M, MAX_ROTATION_DEG, MAX_STEP_M, pose_error
from .pick_plan import PlanError


@dataclass(frozen=True)
class HeldBottle:
    """抓取时记录的信息。只有首帧像素时，原瓶底的里程计坐标未知。"""

    session_id: str
    color: Color
    arm: Arm
    original_bottom_odom_m: Vector3 | None
    opening_rad: float
    initial_detection: BottleDetection | None = None


class PosePlanRejected(RobotError):
    """本地目标检查或控制台规划拒绝，已明确未下发运动。"""

    def __init__(self, reason: str, *, start: EndPose | None = None):
        super().__init__(reason)
        self.start = start


class ModeReadConflict(RobotError):
    """控制台场景检查读模式冲突，已核实运动未开始、任务未替换且模式已刷新。"""


class ObservationChanged(RobotError):
    """下发前原观测已失效。本次动作确定未发送，必须先取得新观测。"""


MAX_OBSERVATION_RETRIES = 3


class LiftGripLost(RobotError):
    """抬升中开度过小。先停止并核实支撑，不能把这次运动当作未下发。"""

    def __init__(self, arm: Arm, opening_rad: float, job_id, opening_at_close_rad: float):
        super().__init__(f"{arm} 爪抬升时开度降至 {opening_rad:.4f} rad")
        self.arm, self.opening_rad, self.job_id = arm, opening_rad, job_id
        self.opening_at_close_rad = opening_at_close_rad


class PickConsole(Protocol):
    """控制台适配器持有独占控制权。所有检查必须来自本地测量，失败时中止。"""

    def snapshot(self, observation: Observation) -> Snapshot:
        """把同一观测的双臂控制台读数和标定与相机绑定。"""
        ...

    def move_and_wait(self, arm: Arm, target: EndPose, sample: Snapshot) -> None:
        """执行一次末端任务。仅在明确未下发且可重新规划时抛出 PosePlanRejected。"""
        ...

    def grip_and_wait(self, arm: Arm, action: str, sample: Snapshot) -> None:
        """执行开闭爪并核对反馈。close_empty 只确认空爪闭合，不建立持瓶记录。"""
        ...

    def grip_verified(self, arm: Arm, sample: Snapshot) -> bool:
        """独立验证指定爪已夹稳目标瓶且瓶身直立。"""
        ...

    def set_lift_arm(self, arm: Arm | None) -> None:
        """仅在已确认单爪夹稳至竖直抬升结束之间启用抬升监测。"""
        ...

    def prepare_grip_retry(self, loss: LiftGripLost, *, on_table: bool) -> None:
        """停止并核实空爪和瓶子支撑。此步骤不张爪。"""
        ...

    def stop(self) -> None:
        """停止运动并保持夹持。"""
        ...


def _check_target(current: EndPose, target: EndPose, offset: Vector3, *, rejections=()):
    if not isinstance(target, EndPose) or target.frame != current.frame:
        raise PlanError("末端目标用了错误的机械臂零位系")
    pinch = target.pinch(offset)
    for failure in rejections:
        d, angle = pose_error(pinch, failure.target.pinch(offset))
        if d < 1e-9 and angle < 1e-7:
            raise PlanError(f"GPT 重复了已拒绝的目标，未再次下发。{failure.error}")
    endpoint_m = dist(current.position_m, target.position_m)
    pinch_m, angle = pose_error(current.pinch(offset), pinch)
    if max(endpoint_m, pinch_m) > MAX_STEP_M+1e-12 or angle > MAX_ROTATION_DEG+1e-10:
        raise PosePlanRejected(
            f"本地拦截，单步超限。末端位移 {endpoint_m*100:.3f} cm，指垫中心位移 {pinch_m*100:.3f} cm"
            f"（各限 {MAX_STEP_M*100:g} cm），整体转角 {angle:.3f}°（限 {MAX_ROTATION_DEG:g}°），未下发运动",
            start=current)
    if pinch_m < 1e-9 and angle < 1e-7:
        raise PlanError("末端目标没有变化")


def _in_place_regrasp(arm: Arm, start: Snapshot, current: Snapshot, plan: PlannedMove) -> PlannedMove:
    """锁定松爪后的末端 XY，允许模型将米制坐标四舍五入到毫米。"""
    target = plan.target
    xy = start.pose(arm).position_m[:2]
    z = target.position_m[2]
    if any(abs(a-b) > .0005 for a, b in zip(target.position_m[:2], xy)):
        raise PosePlanRejected("远排原地重抓必须保持起点 XY，未下发运动")
    ref = start.calibration.get(arm+"_table_in_place_reference")
    if ref:
        goal_z = ref["position_m"][2]
        if plan.is_final_step:
            if abs(z-goal_z) > .0005:
                raise PosePlanRejected("远排重抓末步必须到达参考高度，未下发运动")
            z = goal_z
        elif z <= goal_z:
            raise PosePlanRejected("远排重抓中间点须在到达参考高度之前，未下发运动")
    if z > current.pose(arm).position_m[2]:
        raise PosePlanRejected("远排原地重抓只能下降，未下发运动")
    return PlannedMove(EndPose(target.frame, (*xy, z), target.rpy_deg), plan.is_final_step)


def _reference_move(arm: Arm, start: Snapshot, current: Snapshot, plan: PlannedMove,
                    goal: EndPose, *, upward: bool) -> PlannedMove:
    """允许模型按毫米、0.1° 取整，末步向控制台发送精确标定值。"""
    target = plan.target
    if target.frame != goal.frame:
        raise PlanError("参考目标坐标系错误")
    if plan.is_final_step:
        if (any(abs(a-b) > .0005 for a, b in zip(target.position_m, goal.position_m))
                or any(abs(a-b) > .05 for a, b in zip(target.rpy_deg, goal.rpy_deg))):
            raise PosePlanRejected("远排放瓶末步须到达 reference.goal 的完整位置和姿态，未下发运动")
        target = goal
    if upward:
        offset = current.offset(arm)
        a, b = start.pose(arm).pinch(offset), target.pinch(offset)
        now = current.pose(arm)
        goal_pinch = goal.pinch(offset)
        if not plan.is_final_step and (target.position_m[2] >= goal.position_m[2] or b.tcp_m[2] >= goal_pinch.tcp_m[2]):
            raise PosePlanRejected("上移中间点应低于终点，抵达完整参考位姿时才预测完成，未下发运动")
        if not (now.position_m[2] < target.position_m[2] <= goal.position_m[2]
                and now.pinch(offset).tcp_m[2] < b.tcp_m[2] <= goal_pinch.tcp_m[2]
                and dist(a.tcp_m[:2], b.tcp_m[:2]) <= .01 and pose_error(a, b)[1] <= 3.):
            raise PosePlanRejected("远排须沿瓶身上移，指垫横移限 1 cm，转角限 3°，不可下降或超高，未下发运动")
    return PlannedMove(target, plan.is_final_step)


class Planner(Protocol):
    def review_open(self, color: Color, sample: Snapshot, arm: Arm, requirement: str) -> bool: ...

    def identify(self, color: Color, sample: Snapshot, *, on_table: bool = False,
                 carrying: bool = False) -> BottleDetection: ...

    def __call__(self, detection: BottleDetection, index: int, sample: Snapshot,
                 start: EndPose, previous: EndPose | None, *,
                 rejections: tuple[RejectedPlan, ...] = ()) -> PlannedMove: ...


def capture_snapshot(devices: RobotView, console: PickConsole, session: str,
                     last: Snapshot | None = None) -> Snapshot:
    obs = devices.get_observation(required=tuple(VIEWS), timeout_s=6.)
    if (obs.session_id != session or not obs.state.stationary or obs.state.health != "OK"
            or not VIEWS.keys() <= obs.frames.keys()):
        raise PlanError("未获得同会话、停稳且健康的四路观测")
    if last is not None:
        before = last.observation
        if (obs.capture_seq <= before.capture_seq or obs.calibration_id != before.calibration_id
                or any(obs.frames[k].timestamp_s <= before.frames[k].timestamp_s for k in VIEWS)):
            raise PlanError("图像未更新或标定发生变化")
    sample = console.snapshot(obs)
    if sample.observation is not obs:
        raise PlanError("控制台读数未绑定当前观测")
    return sample


def run_motion_step(devices: RobotView, console: PickConsole, *, planner, checker, detection, task,
                    index: int, current: Snapshot, capture, verify, max_rounds: int,
                    failure=None, rejected=None, vertical_m: float | None = None,
                    reference_goal: EndPose | None = None) -> Snapshot:
    """抓放共用单个移动子任务。废弃失效观测上的计划，已执行动作不重发。"""
    arm = task.arm
    if vertical_m is None:
        vertical_m = LIFT_M[arm]
    descending = task.action in ("table_down", "tray_down")
    check_tray = task.action in ("grasp", "tray_down", "above_tray", "tray_retreat")
    start, previous = current, None
    rejections = [rejected] if rejected is not None else []
    mode_retries = observation_retries = 0
    for turn in range(max_rounds+1):
        verify(current)
        if task.action == "lift":
            if lift_complete(arm, start, current, vertical_m) and (
                    reference_goal is None or (previous is not None and previous.is_final_step)):
                break
        elif descending:
            if descent_complete(arm, start, current, previous, on_tray=task.action == "tray_down", goal=vertical_m):
                break
        # 接近后重采时，不能沿用旧图的末步预测。下降完成后只复核支撑，不能重复下压。
        elif (previous is not None and not rejections and not mode_retries and not observation_retries
              and (not current.observation_change or task.action == "lower")):
            result = checker(CheckContext(detection, task, start, current,
                                          previous.target, previous.is_final_step))
            if not devices.confirms_observation(current.observation.observation_id):
                raise PlanError("判断期间观测已过期或被替换")
            if completed(result) and (reference_goal is None or previous.is_final_step):
                break
        if turn == max_rounds:
            raise PlanError("子任务未在限定轮数内完成")
        sample = replace(current, grip_failure=failure) if failure else current
        args = detection, index, sample, start.pose(arm), previous.target if previous else None
        plan = planner(*args, rejections=tuple(rejections)) if rejections else planner(*args)
        if not isinstance(plan, PlannedMove):
            raise PlanError("规划结果须包含末端目标和 is_final_step")
        target = plan.target
        if not devices.confirms_observation(current.observation.observation_id):
            raise PlanError("规划期间观测已被替换")
        try:
            if reference_goal is not None:
                plan = _reference_move(arm, start, current, plan, reference_goal,
                                       upward=task.action in ("table_grasp", "lift"))
                target = plan.target
            elif task.action == "regrasp":
                if any(target.rpy_deg[:2]):
                    raise PosePlanRejected("重抓每一步的目标 Roll、Pitch 必须均为 0°，Yaw 可调整，未下发运动")
                if detection.position == arm+"_far":
                    plan = _in_place_regrasp(arm, start, current, plan)
                    target = plan.target
            _check_target(current.pose(arm), target, current.offset(arm), rejections=rejections)
            if task.action == "lift" and reference_goal is None:
                check_lift_target(arm, start, current, target, vertical_m)
            if descending:
                check_descent_target(arm, start, current, target, vertical_m)
            if check_tray:
                reason = current.tray_height_error(arm, target)
                if reason:
                    raise PosePlanRejected(f"本地拦截，{reason}，未下发运动")
            console.move_and_wait(arm, target, current)
        except ObservationChanged as exc:
            if observation_retries >= MAX_OBSERVATION_RETRIES or turn+1 >= max_rounds:
                raise PlanError(f"观测持续变化，已达重规划上限，未发送本次目标。{exc}") from exc
            observation_retries += 1
            print(f"{exc}。丢弃旧目标，重采四图并重新规划当前步骤 "
                  f"{observation_retries}/{MAX_OBSERVATION_RETRIES}。", flush=True)
            # 不把过期计划记为不可达，也不重置抬升起点或推进子任务。
            current = capture(current)
            continue
        except ModeReadConflict as exc:
            if mode_retries >= 3 or turn+1 >= max_rounds:
                raise PlanError(f"控制模式读取冲突，已重试 {mode_retries} 次，停止当前子任务") from exc
            mode_retries += 1
            print(f"控制模式读取冲突，复核通过。重采四图重新规划，恢复 {mode_retries}/3。", flush=True)
            # 此次目标没有执行，也不是不可达目标。保留此前成功的路点和几何拒绝记录。
            current = capture(current)
            continue
        except PosePlanRejected as exc:
            if turn+1 >= max_rounds:
                raise PlanError(f"子任务已达规划轮数上限，最后一次拒绝原因为 {exc}") from exc
            rejections.append(RejectedPlan(current.observation.capture_seq, exc.start or current.pose(arm),
                                           target, str(exc)))
            current = capture(current)
            continue
        mode_retries = observation_retries = 0
        rejections.clear()
        current = capture(current)
        if check_tray:
            reason = current.tray_height_error(arm, current.pose(arm))
            if reason:
                raise PlanError(f"实测{reason}，停止并禁止开闭爪")
        previous = plan
    return current


def pick_bottle(devices: RobotView, color: Color, *, console: PickConsole, planner: Planner,
                checker: CompletionChecker = planner_check, max_rounds: int = 12,
                resume_regrasp: RejectedPlan | None = None, resume_release: bool = False,
                resume_carry: bool = False) -> HeldBottle:
    """相机只读，运动统一走控制台。每次发出一个模型目标，停稳且取得新反馈后再规划。"""
    if color not in get_args(Color) or type(max_rounds) is not int or max_rounds < 1:
        raise ValueError("无效的目标颜色或规划轮次")
    if not callable(checker):
        raise ValueError("需要有效的子任务判断器")
    session = devices.session_id

    def capture(last=None):
        return capture_snapshot(devices, console, session, last)

    def verify(sample):
        for arm in holding:
            if console.grip_verified(arm, sample) is not True:
                raise PlanError(f"{arm} 爪未确认夹稳，停止抓取")

    holding = set()
    lower_finished = False
    try:
        current = capture()
        resume_arm = current.recovery_arm
        if resume_release or resume_carry:
            grips = current.observation.state.grippers
            if (resume_regrasp is not None or (resume_release and resume_carry)
                    or grips[resume_arm].contact != "CANDIDATE"
                    or any(g.contact != "NONE" for a, g in grips.items() if a != resume_arm)):
                raise PlanError("持瓶恢复要求唯一步骤、原侧持瓶且另一爪空载")
            holding.add(resume_arm)
            verify(current)
            lower_finished = resume_release  # 悬空持瓶时仍须完成平移、下降和支撑确认。
        elif not current.observation.state.empty_grippers:
            raise PlanError("抓瓶开始时双爪须空载")
        resuming = resume_regrasp is not None or resume_release or resume_carry
        if resume_carry:
            detection = planner.identify(color, current, carrying=True)
        elif resuming:
            detection = planner.identify(color, current, on_table=True)
        else:
            detection = planner.identify(color, current)
        if not isinstance(detection, BottleDetection):
            raise PlanError("未获得有效的目标瓶识别结果")
        detection.validate(color, current.observation, carrying=resume_carry, on_table=resuming and not resume_carry)
        if "position" in current.calibration and current.calibration["position"] != detection.position:
            raise PlanError("首帧瓶位与已选标定不符")
        if not devices.confirms_observation(current.observation.observation_id):
            raise PlanError("识别期间观测已被替换")
        tasks = pick_tasks(detection)
        first = 0
        if resuming:
            if detection.side != resume_arm or (resume_regrasp is not None and resume_regrasp.target.frame != resume_arm+"_zero"):
                raise PlanError("恢复记录与原侧不符")
            if resume_carry:
                first = next(i for i, step in enumerate(tasks) if step.action == "stage")
            elif resume_release:
                first = next(i for i, step in enumerate(tasks) if step.action == "lower") + 1
                if tasks[first].action != "open" or tasks[first].arm != resume_arm:
                    raise PlanError("未找到暂放后的夹爪松开步骤")
            else:
                first = next(i for i, step in enumerate(tasks) if step.action == "regrasp")
        initial_detection = detection
        failure = None
        retried = False
        grip_retries = 0

        def run_motion(index):
            nonlocal current
            current = run_motion_step(
                devices, console, planner=planner, checker=checker, detection=detection, task=tasks[index],
                index=index, current=current, capture=capture, verify=verify, max_rounds=max_rounds, failure=failure,
                rejected=resume_regrasp if index == first and not retried else None)

        def open_gripper(arm, requirement):
            nonlocal current
            for attempt in range(MAX_OBSERVATION_RETRIES+1):
                verify(current)
                if current.observation_change:
                    if (planner.review_open(color, current, arm, requirement) is not True
                            or not devices.confirms_observation(current.observation.observation_id)):
                        raise PlanError("重新观测后未能确认张爪条件，保持原夹持")
                try:
                    console.grip_and_wait(arm, "open", current)
                    return
                except ObservationChanged as exc:
                    if attempt == MAX_OBSERVATION_RETRIES:
                        raise PlanError(f"张爪前观测持续变化，已达恢复上限。{exc}") from exc
                    print(f"{exc}。未发送张爪指令，重采四图核对张爪条件 "
                          f"{attempt+1}/{MAX_OBSERVATION_RETRIES}。", flush=True)
                    current = capture(current)

        index = first
        while index < len(tasks):
            task = tasks[index]
            arm = task.arm
            if task.action == "open":
                if arm in holding and not lower_finished:
                    raise PlanError("暂放下降步骤未完成")
                open_gripper(arm, task.requirement)
                holding.discard(arm)
                current = capture(current)
                verify(current)
            elif task.action == "close":
                verify(current)
                if tasks[index-1].action == "regrasp":
                    check_regrasp_level(current.pose(arm))
                try:
                    console.grip_and_wait(arm, task.action, current)
                except ObservationChanged as exc:
                    if grip_retries >= MAX_OBSERVATION_RETRIES:
                        raise PlanError(f"闭爪前观测持续变化，已达恢复上限。{exc}") from exc
                    grip_retries += 1
                    print(f"{exc}。未发送夹爪指令，重采四图重新评估 "
                          f"{grip_retries}/{MAX_OBSERVATION_RETRIES}。", flush=True)
                    current = capture(current)
                    # 闭爪前重新规划接近或撤离，不重复上一次开爪。
                    index -= 1
                    continue
                grip_retries = 0
                holding.add(arm)
                # 下一步抬升从闭爪确认后的首组反馈开始监测。
            elif task.action == "lift":
                start = current
                console.set_lift_arm(arm)
                try:
                    current = capture(current)
                    start = current
                    run_motion(index)
                except LiftGripLost as loss:
                    if retried:
                        raise PlanError(f"{loss}，本次已重抓一次，停止") from loss
                    if loss.arm != arm or holding != {arm}:
                        raise
                    # 只退回本次抬升对应的抓取步骤，不重复暂放。
                    grasp_index = index - 2
                    grasp = tasks[grasp_index]
                    if grasp.action not in ("grasp", "regrasp") or grasp.arm != arm:
                        raise PlanError("无法定位上次抓取步骤") from loss
                    on_table = grasp.action == "regrasp"
                    console.prepare_grip_retry(loss, on_table=on_table)
                    holding.remove(arm)
                    current = capture(current)
                    failure = GripFailure(arm, grasp.action, start.pose(arm), loss.opening_at_close_rad,
                                          loss.opening_rad, current.pose(arm))
                    open_gripper(arm, "确认滑脱后的空爪能够安全张开，瓶底已得到支撑")
                    current = capture(current)
                    fresh = planner.identify(color, replace(current, grip_failure=failure), on_table=on_table)
                    if not isinstance(fresh, BottleDetection):
                        raise PlanError("滑脱后未获得有效识别结果")
                    fresh.validate(color, current.observation, on_table=on_table)
                    if on_table and fresh.position is None:
                        fresh = replace(fresh, position=initial_detection.position)
                    if (fresh.side != arm or fresh.position != initial_detection.position
                            or not devices.confirms_observation(current.observation.observation_id)):
                        raise PlanError("滑脱后目标瓶位变化或观测失效，停止重抓")
                    detection = fresh
                    retried = True
                    # 远排初抓滑脱后已经重新张爪，先回到瓶子上方再下降。
                    index = grasp_index - 1 if tasks[grasp_index-1].action == "above_bottle" else grasp_index
                    continue
                finally:
                    console.set_lift_arm(None)
                failure = None
            else:
                run_motion(index)
                lower_finished = task.action == "lower"
            index += 1

        arm = initial_detection.side
        if holding != {arm}:
            raise PlanError("最终持瓶臂未确认")
        opening = current.observation.state.grippers[arm].opening_rad
        return HeldBottle(session, color, arm, original_bottom_odom_m=None,
                          opening_rad=opening, initial_detection=initial_detection)
    except BaseException:
        console.stop()
        raise
