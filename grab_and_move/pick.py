"""抓取指定颜色的瓶子。"""

from dataclasses import dataclass
from math import dist
from typing import Protocol, get_args

from controller.types import Color
from robot.errors import RobotError
from robot.feedback import Observation
from robot.interfaces import RobotView
from robot.types import Arm, Vector3

from .pick_check import CheckContext, CompletionChecker, check_lift_target, completed, human_check, lift_complete
from .pick_gpt import BottleDetection, EndPose, RejectedPlan, Snapshot, TASKS, VIEWS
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


class PosePlanRejected(RobotError):
    """控制台确认路径不可达或触及关节限位，且未下发运动。"""


class PickConsole(Protocol):
    """控制台适配器持有独占控制权。所有检查必须来自本地测量，失败时中止。"""

    def snapshot(self, observation: Observation) -> Snapshot:
        """把同一观测的双臂控制台读数和标定与相机绑定。"""
        ...

    def move_and_wait(self, arm: Arm, target: EndPose, sample: Snapshot) -> None:
        """执行一次末端任务。仅明确未下发的路径或限位拒绝可抛出 PosePlanRejected。"""
        ...

    def grip_and_wait(self, arm: Arm, action: str, sample: Snapshot) -> None:
        """核对观测有效和开闭爪条件，执行并确认完成。"""
        ...

    def grip_verified(self, arm: Arm, sample: Snapshot) -> bool:
        """独立验证指定爪已夹稳目标瓶且瓶身直立。"""
        ...

    def stop(self) -> None:
        """停止运动并保持夹持。"""
        ...


def _check_target(current: EndPose, target: EndPose, offset: Vector3):
    if not isinstance(target, EndPose) or target.frame != current.frame:
        raise PlanError("末端目标用了错误的机械臂零位系")
    distance, angle = pose_error(current.pinch(offset), target.pinch(offset))
    if (max(distance, dist(current.position_m, target.position_m)) > MAX_STEP_M+1e-12
            or angle > MAX_ROTATION_DEG+1e-10):
        raise PlanError("末端目标超过单步位移或转角限制")
    if distance < 1e-9 and angle < 1e-7:
        raise PlanError("末端目标没有变化")


class Planner(Protocol):
    def identify(self, color: Color, sample: Snapshot, *, on_table: bool = False) -> BottleDetection: ...

    def __call__(self, detection: BottleDetection, index: int, sample: Snapshot,
                 start: EndPose, previous: EndPose | None, *,
                 rejections: tuple[RejectedPlan, ...] = ()) -> EndPose: ...


def pick_bottle(devices: RobotView, color: Color, *, console: PickConsole, planner: Planner,
                checker: CompletionChecker = human_check, max_rounds: int = 12,
                resume_regrasp: RejectedPlan | None = None, resume_release: bool = False) -> HeldBottle:
    """相机只读，运动统一走控制台。每次发出一个模型目标，停稳且取得新反馈后再规划。"""
    if color not in get_args(Color) or type(max_rounds) is not int or max_rounds < 1:
        raise ValueError("无效的目标颜色或规划轮次")
    if not callable(checker):
        raise ValueError("需要有效的子任务判断器")
    session = devices.session_id

    def capture(last: Snapshot | None = None) -> Snapshot:
        obs = devices.get_observation(required=tuple(VIEWS), timeout_s=3.)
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

    def verify(sample):
        for arm in holding:
            if console.grip_verified(arm, sample) is not True:
                raise PlanError(f"{arm} 爪未确认夹稳，停止交接")

        if right_hold is not None and "right" in holding:
            d, a = pose_error(right_hold.pinch(sample.offset("right")),
                              sample.right.pinch(sample.offset("right")))
            if d > .005 or a > 1.:
                raise PlanError("接瓶期间右臂发生移动")

    holding = set()
    right_hold = None
    supported = False
    try:
        current = capture()
        if resume_release:
            grips = current.observation.state.grippers
            if (resume_regrasp is not None or grips["left"].contact != "CANDIDATE"
                    or grips["right"].contact != "NONE"):
                raise PlanError("松爪恢复要求左爪持瓶、右爪空载")
            holding.add("left")
            verify(current)
            supported = True  # 现场已确认支撑，实际开爪前还须独立确认 release。
        elif not current.observation.state.empty_grippers:
            raise PlanError("抓瓶开始时双爪须空载")
        resuming = resume_regrasp is not None or resume_release
        detection = planner.identify(color, current, on_table=True) if resuming else planner.identify(color, current)
        if not isinstance(detection, BottleDetection):
            raise PlanError("未获得有效的目标瓶识别结果")
        detection.validate(color, current.observation)
        if not devices.confirms_observation(current.observation.observation_id):
            raise PlanError("识别期间观测已被替换")
        tasks = TASKS[detection.side]
        first = 0
        if resuming:
            if detection.side != "left" or (resume_regrasp is not None and resume_regrasp.target.frame != "left_zero"):
                raise PlanError("恢复仅支持左爪桌面重抓")
            if resume_release:
                first = next(i for i, step in enumerate(tasks) if step.action == "lower") + 1
                if tasks[first].action != "open" or tasks[first].arm != "left":
                    raise PlanError("未找到暂放后的左爪松开步骤")
            else:
                first = next(i for i, step in enumerate(tasks) if step.action == "regrasp")
        for index in range(first, len(tasks)):
            task = tasks[index]
            arm = task.arm
            if task.action in ("open", "close"):
                verify(current)
                if arm in holding and task.action == "open":
                    if arm == "right" and "left" not in holding:
                        raise PlanError("左爪尚未接稳")
                    if arm == "left" and not supported:
                        raise PlanError("桌面支撑未确认")
                console.grip_and_wait(arm, task.action, current)
                current = capture(current)
                if task.action == "close":
                    holding.add(arm)
                else:
                    holding.discard(arm)
                verify(current)
                continue

            start, previous = current, None
            rejections = [resume_regrasp] if resume_regrasp is not None and index == first else []
            for turn in range(max_rounds+1):
                verify(current)
                if task.action == "lift":
                    if lift_complete(arm, start, current):
                        break
                elif previous is not None and not rejections:
                    result = checker(CheckContext(detection, task, start, current, previous))
                    if not devices.confirms_observation(current.observation.observation_id):
                        raise PlanError("判断期间观测已过期或被替换")
                    if completed(result):
                        break
                if turn == max_rounds:
                    raise PlanError("子任务未在限定轮数内完成")
                args = detection, index, current, start.pose(arm), previous
                target = planner(*args, rejections=tuple(rejections)) if rejections else planner(*args)
                _check_target(current.pose(arm), target, current.offset(arm))
                for failure in rejections:
                    d, angle = pose_error(target.pinch(current.offset(arm)), failure.target.pinch(current.offset(arm)))
                    if d < 1e-9 and angle < 1e-7:
                        raise PlanError("GPT 重复了控制台已拒绝的目标，未再次下发")
                if task.action == "lift":
                    check_lift_target(arm, start, current, target)
                if not devices.confirms_observation(current.observation.observation_id):
                    raise PlanError("规划期间观测已被替换")
                try:
                    console.move_and_wait(arm, target, current)
                except PosePlanRejected as exc:
                    if turn+1 >= max_rounds:
                        raise PlanError(f"子任务已达规划轮数上限，最后一次拒绝原因为 {exc}") from exc
                    rejections.append(RejectedPlan(current.observation.capture_seq, current.pose(arm),
                                                   target, str(exc)))
                    current = capture(current)
                    continue
                rejections.clear()
                current = capture(current)
                previous = target
            if task.action == "transfer":
                right_hold = current.right
            supported = task.action == "lower"

        if holding != {"left"}:
            raise PlanError("最终持瓶臂未确认")
        opening = current.observation.state.grippers["left"].opening_rad
        return HeldBottle(session, color, "left", original_bottom_odom_m=None,
                          opening_rad=opening, initial_detection=detection)
    except BaseException:
        console.stop()
        raise
