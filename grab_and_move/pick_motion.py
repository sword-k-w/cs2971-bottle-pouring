"""以指垫中心为参考点，每轮仅校验和执行规划器返回的一个绝对位姿。起点、反馈和目标必须在同一坐标系下。"""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import asin, cos, degrees, dist, isfinite, radians, sin

from robot.errors import RobotError
from robot.types import Arm, Vector3


MAX_STEP_M = .15
MAX_ROTATION_DEG = 20.


@dataclass(frozen=True)
class TcpPose:
    tcp_m: Vector3
    rpy_deg: Vector3  # Rz(yaw) Ry(pitch) Rx(roll)

    def __post_init__(self):
        for v in (self.tcp_m, self.rpy_deg):
            if (not isinstance(v, tuple) or len(v) != 3
                    or not all(type(x) in (int, float) and isfinite(x) for x in v)):
                raise ValueError("无效的指垫中心位姿")

    def quaternion(self):
        r, p, y = (radians(v) / 2 for v in self.rpy_deg)
        cr, cp, cy = cos(r), cos(p), cos(y)
        sr, sp, sy = sin(r), sin(p), sin(y)
        return (sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
                cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy)


def pose_error(start: TcpPose, goal: TcpPose) -> tuple[float, float]:
    """三维直线距离（米）与相对旋转角（度）。q 与 -q 表示同一姿态。"""
    a, b = start.quaternion(), goal.quaternion()
    chord = min(dist(a, b), dist(a, tuple(-v for v in b)))
    return dist(start.tcp_m, goal.tcp_m), degrees(4*asin(chord/2))


@dataclass(frozen=True)
class Measurement:
    capture_seq: int
    pose: TcpPose
    scene: dict
    arm: Arm = "left"
    other_pose: TcpPose | None = None
    right_grip_verified: bool | None = None

    def __post_init__(self):
        if (type(self.capture_seq) is not int or self.capture_seq < 0
                or not isinstance(self.pose, TcpPose) or not isinstance(self.scene, dict)
                or self.arm not in ("left", "right")):
            raise ValueError("无效的末端观测")


PosePlanner = Callable[[dict], dict]


def _parse_pose(reply: dict, seq: int) -> TcpPose:
    if (not isinstance(reply, dict) or set(reply) != {"capture_seq", "tcp_m", "rpy_deg"}
            or type(reply["capture_seq"]) is not int or reply["capture_seq"] != seq
            or not all(isinstance(reply[k], (tuple, list)) for k in ("tcp_m", "rpy_deg"))):
        raise RobotError("规划结果与当前观测不匹配")
    try:
        target = TcpPose(tuple(reply["tcp_m"]), tuple(reply["rpy_deg"]))
    except (TypeError, ValueError, OverflowError) as exc:
        raise RobotError("无效的规划位姿") from exc
    if any(abs(v) > 180 for v in target.rpy_deg):
        raise RobotError("规划角度超出表示范围")
    return target


def _check_path(action: str, start: TcpPose, goal: TcpPose, pose: TcpPose,
                tolerance_m: float, tolerance_deg: float):
    """预抓允许自由调整，其余步骤的中间目标须沿本动作的线段并保持姿态。"""
    if action == "pregrasp":
        return
    a, b = start.tcp_m, goal.tcp_m
    direction = [y-x for x, y in zip(a, b)]
    length_sq = sum(d*d for d in direction)
    along = sum((p-x)*d for p, x, d in zip(pose.tcp_m, a, direction))
    t = min(1., max(0., along/length_sq)) if length_sq else 0.
    nearest = tuple(x+t*d for x, d in zip(a, direction))
    if (dist(pose.tcp_m, nearest) > tolerance_m + 1e-10
            or pose_error(pose, goal)[1] > tolerance_deg + 1e-10):
        raise RobotError("末端偏离当前动作路径或姿态")


def move_to(current: Measurement, goal: TcpPose, send_and_measure: Callable[[TcpPose], Measurement],
            *, planner: PosePlanner, stage: str, action: str, tolerance_m: float,
            tolerance_deg: float, max_rounds: int = 12,
            right_hold_pose: TcpPose | None = None) -> Measurement:
    """每轮先规划、再检查、仅执行一次。回调等待默认速度的动作成功停稳，返回新观测。"""
    if not (0 <= tolerance_m < MAX_STEP_M and 0 <= tolerance_deg < MAX_ROTATION_DEG):
        raise ValueError("到位容差必须小于步长上限")
    if type(max_rounds) is not int or max_rounds < 1:
        raise ValueError("无效的规划轮次上限")
    arm = "right" if stage == "right_transfer" else "left"

    def check_arms(sample):
        if sample.arm != arm:
            raise RobotError("当前动作与反馈的机械臂不一致")
        if (stage == "right_transfer" and action in ("lift", "translate")
                and sample.right_grip_verified is not True):
            raise RobotError("右爪试提后的夹持未确认")
        if stage == "receive":
            if (sample.right_grip_verified is not True or sample.other_pose is None
                    or right_hold_pose is None):
                raise RobotError("左臂接瓶期间右爪持瓶未确认")
            shift, turn = pose_error(sample.other_pose, right_hold_pose)
            if shift > tolerance_m or turn > tolerance_deg:
                raise RobotError("接瓶期间右臂发生移动")

    check_arms(current)
    start = current.pose
    previous = None
    for _ in range(max_rounds):
        dp, dr = pose_error(current.pose, goal)
        if dp <= tolerance_m and dr <= tolerance_deg:
            return current
        request = dict(stage=stage, arm=arm, action=action, observation=asdict(current),
                       start=asdict(start), goal=asdict(goal), previous_target=previous,
                       max_step_m=MAX_STEP_M, max_rotation_deg=MAX_ROTATION_DEG,
                       tolerance_m=tolerance_m, tolerance_deg=tolerance_deg)
        target = _parse_pose(planner(request), current.capture_seq)
        distance, angle = pose_error(current.pose, target)
        if distance > MAX_STEP_M + 1e-12 or angle > MAX_ROTATION_DEG + 1e-10:
            raise RobotError("模型给出的单步位姿超限")
        if distance <= tolerance_m and angle <= tolerance_deg:
            raise RobotError("规划目标与当前位姿无有效差异")
        _check_path(action, start, goal, target, tolerance_m, tolerance_deg)
        remaining, rotation = pose_error(target, goal)
        if remaining/MAX_STEP_M + rotation/MAX_ROTATION_DEG >= dp/MAX_STEP_M + dr/MAX_ROTATION_DEG:
            raise RobotError("规划目标没有向当前动作终点靠近")
        measured = send_and_measure(target)
        if not isinstance(measured, Measurement) or measured.capture_seq <= current.capture_seq:
            raise RobotError("末端反馈缺失或未更新")
        check_arms(measured)
        error_m, error_deg = pose_error(measured.pose, target)
        if error_m > tolerance_m or error_deg > tolerance_deg:
            raise RobotError("末端未到达本轮目标")
        _check_path(action, start, goal, measured.pose, tolerance_m, tolerance_deg)
        remaining, rotation = pose_error(measured.pose, goal)
        if remaining <= tolerance_m and rotation <= tolerance_deg:
            return measured
        if remaining/MAX_STEP_M + rotation/MAX_ROTATION_DEG >= dp/MAX_STEP_M + dr/MAX_ROTATION_DEG:
            raise RobotError("末端未向目标靠近")
        previous = asdict(target)
        current = measured
    raise RobotError("当前动作规划轮次超限")
