"""抓取指定颜色的瓶子。"""

from dataclasses import dataclass
from math import dist
from typing import Protocol, get_args

from controller.types import Color
from robot.feedback import Observation
from robot.interfaces import RobotView
from robot.types import Arm, Vector3

from .pick_gpt import BottleDetection, EndPose, Snapshot, Subtask, TASKS, VIEWS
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


class PickConsole(Protocol):
    """控制台适配器持有独占控制权。所有检查必须来自本地测量，失败时中止。"""

    def snapshot(self, observation: Observation) -> Snapshot:
        """把同一观测的双臂控制台读数和标定与相机绑定。"""
        ...

    def reached(self, task: Subtask, start: Snapshot, current: Snapshot) -> bool:
        """按实测几何判断当前子任务完成，包括暂放支撑和接瓶对齐。"""
        ...

    def move_and_wait(self, arm: Arm, target: EndPose, sample: Snapshot) -> None:
        """复查观测时效、标定、夹爪位移与轨迹净空后，以默认速度执行一次并核实到位。"""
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
    def identify(self, color: Color, sample: Snapshot) -> BottleDetection: ...

    def __call__(self, detection: BottleDetection, index: int, sample: Snapshot,
                 start: EndPose, previous: EndPose | None) -> EndPose: ...


def pick_bottle(devices: RobotView, color: Color, *, console: PickConsole, planner: Planner,
                max_rounds: int = 12) -> HeldBottle:
    """相机只读，运动统一走控制台。每次发出一个模型目标，停稳且取得新反馈后再规划。"""
    if color not in get_args(Color) or type(max_rounds) is not int or max_rounds < 1:
        raise ValueError("无效的目标颜色或规划轮次")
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
        if not current.observation.state.empty_grippers:
            raise PlanError("抓瓶开始时双爪须空载")
        detection = planner.identify(color, current)
        if not isinstance(detection, BottleDetection):
            raise PlanError("未获得有效的目标瓶识别结果")
        detection.validate(color, current.observation)
        if not devices.confirms_observation(current.observation.observation_id):
            raise PlanError("识别期间观测已被替换")
        for index, task in enumerate(TASKS[detection.side]):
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
            for turn in range(max_rounds+1):
                verify(current)
                if console.reached(task, start, current) is True:
                    break
                if turn == max_rounds:
                    raise PlanError("子任务未在限定轮数内完成")
                target = planner(detection, index, current, start.pose(arm), previous)
                _check_target(current.pose(arm), target, current.offset(arm))
                if not devices.confirms_observation(current.observation.observation_id):
                    raise PlanError("规划期间观测已被替换")
                console.move_and_wait(arm, target, current)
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
