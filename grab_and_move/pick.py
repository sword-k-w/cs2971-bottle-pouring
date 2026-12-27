"""抓取指定颜色的瓶子。"""

from dataclasses import dataclass, replace
from functools import partial
from math import dist
from typing import Protocol, get_args

from controller.types import Color
from robot.errors import RobotError, RobotTimeout
from robot.feedback import Observation
from robot.interfaces import RobotView
from robot.types import Arm, Vector3

from .pick_check import (CheckContext, CompletionChecker, check_descent_target, check_lift_target,
                         completed, descent_complete, lift_complete, planner_check)
from .pick_gpt import (RECEIVE_MIN_GAP_M, TABLE_REGRASP_TASK, TASKS, VIEWS, BottleDetection, EndPose, GripFailure,
                       GripQuality, PlannedMove, RejectedPlan, Snapshot)
from .pick_motion import MAX_ROTATION_DEG, MAX_STEP_M, pose_error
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
    handoff_quality: GripQuality | None = None  # 右爪撤离后的首次结果，保留触发重抓的原因。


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
MAX_RIGHT_RELEASE_RETRIES = 4
HANDOFF_DROP_M = .010


class RightReleaseTimeout(RobotTimeout):
    """交接张爪任务已结束，右爪开度稳定但不足。此时只有左爪确认持瓶。"""


class ReceiveGapTooSmall(RobotError):
    """左臂已经接近，左爪尚未闭合。只允许回到接瓶规划。"""

    def __init__(self, gap_m: float):
        self.gap_m = gap_m
        super().__init__(f"接瓶实测指垫垂直间距 {gap_m*100:.3f} cm，低于 {RECEIVE_MIN_GAP_M*100:g} cm，未闭合左爪")


def check_receive_gap(sample: Snapshot, left: EndPose, right: EndPose) -> float:
    gap = sample.receive_gap_m(left, right)
    if gap + 1e-12 < RECEIVE_MIN_GAP_M:
        raise ReceiveGapTooSmall(gap)
    return gap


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


class Planner(Protocol):
    def review_open(self, color: Color, sample: Snapshot, arm: Arm, requirement: str) -> bool: ...

    def inspect_left_grip(self, detection: BottleDetection, sample: Snapshot, *,
                          after_regrasp: bool) -> GripQuality: ...

    def table_supported(self, color: Color, sample: Snapshot) -> bool: ...

    def identify(self, color: Color, sample: Snapshot, *, on_table: bool = False,
                 carrying: bool = False) -> BottleDetection: ...

    def __call__(self, detection: BottleDetection, index: int, sample: Snapshot,
                 start: EndPose, previous: EndPose | None, *,
                 rejections: tuple[RejectedPlan, ...] = (), handoff: GripQuality | None = None) -> PlannedMove: ...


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
                    failure=None, rejected=None, vertical_lower=False, receive_failed_gap_m=None) -> Snapshot:
    """抓放共用单个移动子任务。废弃失效观测上的计划，已执行动作不重发。"""
    arm = task.arm
    descending = task.action in ("table_down", "tray_down")
    check_tray = task.action in ("grasp", "tray_down", "above_tray", "tray_retreat")
    start, previous = current, None
    rejections = [rejected] if rejected is not None else []
    mode_retries = observation_retries = 0
    for turn in range(max_rounds+1):
        verify(current)
        if task.action == "lift":
            if lift_complete(arm, start, current):
                break
        elif descending:
            if descent_complete(arm, start, current, previous, on_tray=task.action == "tray_down"):
                break
        # 接近后重采时，不能沿用旧图的末步预测。下降完成后只复核支撑，不能重复下压。
        elif (previous is not None and not rejections and not mode_retries and not observation_retries
              and (not current.observation_change or task.action == "lower")):
            result = checker(CheckContext(detection, task, start, current,
                                          previous.target, previous.is_final_step))
            if not devices.confirms_observation(current.observation.observation_id):
                raise PlanError("判断期间观测已过期或被替换")
            if completed(result):
                break
        if turn == max_rounds:
            raise PlanError("子任务未在限定轮数内完成")
        sample = replace(current, grip_failure=failure) if failure else current
        if receive_failed_gap_m is not None:
            sample = replace(sample, receive_failed_gap_m=receive_failed_gap_m)
        args = detection, index, sample, start.pose(arm), previous.target if previous else None
        plan = planner(*args, rejections=tuple(rejections)) if rejections else planner(*args)
        if not isinstance(plan, PlannedMove):
            raise PlanError("规划结果须包含末端目标和 is_final_step")
        target = plan.target
        if not devices.confirms_observation(current.observation.observation_id):
            raise PlanError("规划期间观测已被替换")
        try:
            if task.action == "receive" and arm == "left" and plan.is_final_step:
                gap = current.receive_gap_m(target, current.right)
                if gap + 1e-12 < RECEIVE_MIN_GAP_M:
                    raise PosePlanRejected(f"接瓶目标指垫垂直间距 {gap*100:.3f} cm，"
                                           f"低于 {RECEIVE_MIN_GAP_M*100:g} cm，未下发运动")
            _check_target(current.pose(arm), target, current.offset(arm), rejections=rejections)
            if task.action == "lift":
                check_lift_target(arm, start, current, target)
            if descending or vertical_lower:
                check_descent_target(arm, start, current, target)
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
                raise PlanError(f"{arm} 爪未确认夹稳，停止交接")

    holding = set()
    lower_finished = False
    try:
        current = capture()
        if resume_release or resume_carry:
            grips = current.observation.state.grippers
            if (resume_regrasp is not None or (resume_release and resume_carry)
                    or grips["left"].contact != "CANDIDATE"
                    or grips["right"].contact != "NONE"):
                raise PlanError("持瓶恢复要求唯一步骤、左爪持瓶且右爪空载")
            holding.add("left")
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
        tasks = TASKS[detection.side]
        first = 0
        if resuming:
            if detection.side != "left" or (resume_regrasp is not None and resume_regrasp.target.frame != "left_zero"):
                raise PlanError("恢复仅支持左臂流程")
            if resume_carry:
                first = next(i for i, step in enumerate(tasks) if step.action == "stage")
            elif resume_release:
                first = next(i for i, step in enumerate(tasks) if step.action == "lower") + 1
                if tasks[first].action != "open" or tasks[first].arm != "left":
                    raise PlanError("未找到暂放后的左爪松开步骤")
            else:
                first = next(i for i, step in enumerate(tasks) if step.action == "regrasp")
        initial_detection = detection
        failure = None
        retried = False
        quality = None
        handoff = None
        receive_failed_gap_m = None
        receive_retries = 0
        grip_retries = 0
        release_retries = 0

        def inspect():
            if holding != {"left"}:
                raise PlanError("质量检查要求左爪独立持瓶")
            verify(current)
            result = planner.inspect_left_grip(initial_detection, current, after_regrasp=handoff is not None)
            if (not isinstance(result, GripQuality)
                    or not devices.confirms_observation(current.observation.observation_id)):
                raise PlanError("左爪质量检查无效或观测已过期")
            return result

        def run_motion(index):
            nonlocal current
            plan = planner if handoff is None else partial(planner, handoff=handoff)
            current = run_motion_step(
                devices, console, planner=plan, checker=checker, detection=detection, task=tasks[index],
                index=index, current=current, capture=capture, verify=verify, max_rounds=max_rounds, failure=failure,
                receive_failed_gap_m=receive_failed_gap_m if tasks[index].action == "receive" else None,
                vertical_lower=handoff is not None and tasks[index].action == "lower",
                rejected=resume_regrasp if index == first and not retried else None)

        def open_gripper(arm, requirement):
            nonlocal current
            for attempt in range(MAX_OBSERVATION_RETRIES+1):
                verify(current)
                if arm == "left" and arm in holding and handoff is not None:
                    if (planner.table_supported(color, current) is not True
                            or not devices.confirms_observation(current.observation.observation_id)):
                        raise PlanError("未确认交接后暂放的瓶底已受桌面支撑，禁止松爪")
                elif current.observation_change:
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

        def retry_right_release():
            """重新建立右爪持瓶，再调整左爪。每次修正只发一次下降指令。"""
            nonlocal current
            holding.remove("right")
            current = capture(current)

            def send(action):
                nonlocal current
                for attempt in range(MAX_OBSERVATION_RETRIES+1):
                    verify(current)
                    try:
                        return action(current)
                    except ObservationChanged as exc:
                        if attempt == MAX_OBSERVATION_RETRIES:
                            raise PlanError(f"交接修正前观测持续变化。{exc}") from exc
                        print(f"{exc}。交接修正尚未下发，重新观测。", flush=True)
                        current = capture(current)

            send(lambda sample: console.grip_and_wait("right", "close", sample))
            holding.add("right")
            current = capture(current)
            open_gripper("left", "确认右爪已重新夹稳直立瓶子，允许张开左爪")
            holding.remove("left")
            current = capture(current)

            def lower(sample):
                # 只在明确未下发时才允许依据新观测重新计算。
                x, y, z = sample.left.position_m
                target = replace(sample.left, position_m=(x, y, z-HANDOFF_DROP_M))
                _check_target(sample.left, target, sample.offset("left"))
                check_receive_gap(sample, target, sample.right)
                console.move_and_wait("left", target, sample)
                return z, target

            start_z, target = send(lower)
            current = capture(current)

            def close_left(sample):
                offset = sample.offset("left")
                error, angle = pose_error(sample.left.pinch(offset), target.pinch(offset))
                if error > .005 or angle > 1. or sample.left.position_m[2] >= start_z:
                    raise PlanError("交接修正未确认左爪下移到位，保持右爪夹持")
                check_receive_gap(sample, sample.left, sample.right)
                console.grip_and_wait("left", "close", sample)

            send(close_left)
            holding.add("left")
            current = capture(current)
            verify(current)

        index = first
        while index < len(tasks):
            task = tasks[index]
            arm = task.arm
            if task.action == "open":
                if arm in holding:
                    if arm == "right" and "left" not in holding:
                        raise PlanError("左爪尚未接稳")
                    if arm == "left" and not lower_finished:
                        raise PlanError("暂放下降步骤未完成")
                try:
                    open_gripper(arm, task.requirement)
                except RightReleaseTimeout as exc:
                    if (arm != "right" or holding != {"left", "right"} or detection.side != "right"
                            or handoff is not None or tasks[index-1].action != "close"):
                        raise
                    if release_retries >= MAX_RIGHT_RELEASE_RETRIES:
                        raise RobotTimeout(f"{exc}，已完成 {release_retries} 次下移重试，保持左爪夹持，禁止右臂撤离") from exc
                    release_retries += 1
                    print(f"{exc}。重新夹稳右爪，再张开左爪并下移 1 cm，"
                          f"交接重试 {release_retries}/{MAX_RIGHT_RELEASE_RETRIES}。", flush=True)
                    retry_right_release()
                    continue  # 仍在本次右爪松开步骤，不回到初次接瓶规划。
                holding.discard(arm)
                current = capture(current)
                verify(current)
            elif task.action in ("close", "close_empty"):
                verify(current)
                if task.action == "close_empty" and (
                        arm != "right" or holding != {"left"} or index == 0
                        or tasks[index-1].action != "retreat" or tasks[index-1].arm != "right"):
                    raise PlanError("只有右臂完成撤离且左爪独立持瓶时才能闭合空载右爪")
                receiving = (arm == "left" and task.action == "close" and index > 0
                             and tasks[index-1].action == "receive" and holding == {"right"})
                try:
                    if receiving:
                        check_receive_gap(current, current.left, current.right)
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
                except ReceiveGapTooSmall as exc:
                    if not receiving:
                        raise
                    if receive_retries >= 3:
                        raise PlanError(f"{exc}，已用完 3 次接瓶修正，保持右爪夹持") from exc
                    receive_retries += 1
                    receive_failed_gap_m = exc.gap_m
                    print(f"{exc}。重采四图，重新规划左爪接瓶 {receive_retries}/3。", flush=True)
                    current = capture(current)
                    index -= 1
                    continue
                grip_retries = 0
                if task.action == "close":
                    holding.add(arm)
                    if index+1 < len(tasks) and tasks[index+1].action == "lift":
                        # 从 held 确认后的第一组读数开始监测，交接闭爪仍走双爪核验。
                        index += 1
                        continue
                current = capture(current)
                verify(current)
                if task.action == "close_empty":
                    quality = inspect()
                    if quality.needs_regrasp:
                        # 保留首帧的右侧瓶位。只切换后续动作，不重选标定或重跑托盘抓取。
                        handoff = quality
                        tasks = TABLE_REGRASP_TASK
                        index = 0
                        current = capture(current)
                        continue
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
                    # 只退回本次抬升对应的抓取步骤，不重复暂放或跳到交接。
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
                    if on_table and fresh.position is None and handoff is None:
                        fresh = replace(fresh, position=initial_detection.position)
                    # 右侧交接后的桌面识别只描述当前左侧桌面，不改变回程的右侧原位。
                    if (fresh.side != arm or (handoff is None and fresh.position != initial_detection.position)
                            or not devices.confirms_observation(current.observation.observation_id)):
                        raise PlanError("滑脱后目标瓶位变化或观测失效，停止重抓")
                    detection = initial_detection if handoff is not None else fresh
                    retried = True
                    index = grasp_index
                    continue
                finally:
                    console.set_lift_arm(None)
                failure = None
            else:
                run_motion(index)
                lower_finished = task.action == "lower"
            index += 1

        if holding != {"left"}:
            raise PlanError("最终持瓶臂未确认")
        if handoff is not None and inspect().needs_regrasp:
            raise PlanError("桌面重抓后仍明确夹持不稳，保持夹持，不进入移动准备")
        opening = current.observation.state.grippers["left"].opening_rad
        return HeldBottle(session, color, "left", original_bottom_odom_m=None,
                          opening_rad=opening, initial_detection=initial_detection, handoff_quality=quality)
    except BaseException:
        console.stop()
        raise
