"""左侧桌面重抓，右侧空中交接。托盘中心正下方的桌面为原点，x 向前、y 向左、z 向上。"""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import cos, dist, isfinite, radians, sin
from typing import get_args

from controller.types import Color
from robot.types import Arm, Vector3

from .pick_motion import LIFT_M, TcpPose, pose_error


class PlanError(ValueError):
    """缺少可用方案或观测，不能继续规划。"""


# 单位为米。接近距离、试提量和重定位容差为预览初值。
GAP = .07
REGRASP = .06
RISE = LIFT_M["left"]
HANDOFF_RISE = LIFT_M["right"]
TRIAL = .02
BACKOFF = .10
RELOCATE_TOL = .01


def _finite(*values):
    return all(type(v) in (float, int) and isfinite(v) for v in values)


@dataclass(frozen=True)
class Bottle:
    color: Color
    bottom_m: Vector3
    radius_m: float
    height_m: float

    def __post_init__(self):
        if (self.color not in get_args(Color) or len(self.bottom_m) != 3
                or not _finite(*self.bottom_m, self.radius_m, self.height_m)
                or self.radius_m <= 0 or self.height_m <= 0):
            raise PlanError("瓶子观测无效")


@dataclass(frozen=True)
class Scene:
    capture_seq: int
    target: Bottle
    others: tuple[Bottle, ...]
    tray_half_depth_m: float
    tray_half_width_m: float
    rim_z_m: float
    table_bounds_m: tuple[float, float, float, float]  # xmin, xmax, ymin, ymax
    front_xy_m: tuple[float, float] | None = None  # 机身正前方交接点，已转换到托盘坐标系

    def __post_init__(self):
        d, w = self.tray_half_depth_m, self.tray_half_width_m
        xmin, xmax, ymin, ymax = self.table_bounds_m
        if (type(self.capture_seq) is not int or self.capture_seq < 0
                or not _finite(d, w, self.rim_z_m, xmin, xmax, ymin, ymax)
                or min(d, w, self.rim_z_m) <= 0
                or not (xmin <= -d < d <= xmax and ymin <= -w < w <= ymax)):
            raise PlanError("托盘或桌面观测无效")
        if any(b.color == self.target.color for b in self.others):
            raise PlanError("目标颜色不唯一")
        front = self.front_xy_m
        if front is not None and (len(front) != 2 or not _finite(*front)):
            raise PlanError("交接点坐标无效")


@dataclass(frozen=True)
class Option:
    yaw_deg: float
    pitch_down_deg: float
    landing_m: Vector3 | None = None


@dataclass(frozen=True)
class Step:
    action: str
    tcp_m: Vector3 | None = None
    arm: Arm = "left"


@dataclass(frozen=True)
class Plan:
    scene: Scene
    option: Option
    steps: tuple[Step, ...]
    stage: str
    right_hold_pose: TcpPose | None = None

    def target(self, step: Step) -> TcpPose:
        """本阶段所有移动均沿用所选的夹爪姿态。"""
        if step.tcp_m is None:
            raise PlanError("该步骤没有末端目标")
        return TcpPose(step.tcp_m, (0., self.option.pitch_down_deg, self.option.yaw_deg))


# 只传递当前场景和候选项的副本。模型没有设备引用，也不能添加或跳过步骤。
Selector = Callable[[dict], dict]


def _select(scene: Scene, options: list[Option], select: Selector, stage: str,
            *, right_pose: TcpPose | None = None) -> Option:
    if not options:
        raise PlanError("无可用候选")
    choices = {f"{scene.capture_seq}-{i}": option for i, option in enumerate(options)}
    reply = select({"scene": asdict(scene), "stage": stage,
                    "arm": "right" if stage == "right_transfer" else "left",
                    "right_hold_pose": asdict(right_pose) if right_pose else None,
                    "choices": {k: asdict(v) for k, v in choices.items()}})
    if not isinstance(reply, dict) or set(reply) != {"choice"}:
        raise PlanError("规划回复只能包含 choice")
    key = reply["choice"]
    if not isinstance(key, str) or key not in choices:
        raise PlanError("未选择本帧有效候选")
    return choices[key]


def _clear(scene: Scene, start: Vector3, end: Vector3, radius=0., height=0.) -> bool:
    """按高度范围和水平线段检查邻瓶。默认只检查指垫中心，不包含夹爪实体。"""
    x, y, z = start
    dx, dy = end[0]-x, end[1]-y
    for other in scene.others:
        a, b, c = other.bottom_m
        if c + other.height_m < min(z, end[2]) or c > max(z, end[2]) + height:
            continue
        denom = dx*dx + dy*dy
        t = min(1., max(0., ((a-x)*dx + (b-y)*dy) / denom)) if denom else 0.
        if dist((a, b), (x+t*dx, y+t*dy)) <= other.radius_m + radius:
            return False
    return True


def _on_table(scene: Scene, point: Vector3) -> bool:
    x, y, z = point
    xmin, xmax, ymin, ymax = scene.table_bounds_m
    r = scene.target.radius_m
    return (abs(z) <= RELOCATE_TOL and xmin+r <= x <= xmax-r and ymin+r <= y <= ymax-r
            and y >= scene.tray_half_width_m + r + GAP - 1e-12
            and all(dist(point[:2], b.bottom_m[:2]) > r+b.radius_m for b in scene.others))


def _approach(point: Vector3, option: Option) -> Vector3:
    x, y, z = point
    yaw, pitch = radians(option.yaw_deg), radians(option.pitch_down_deg)
    return (x - BACKOFF*cos(pitch)*cos(yaw), y - BACKOFF*cos(pitch)*sin(yaw),
            z + BACKOFF*sin(pitch))


def _directions(scene: Scene, bottom: Vector3, landing: Vector3 | None = None) -> list[Option]:
    x, y, z = bottom
    offset = scene.target.height_m / 2 if landing else REGRASP
    point = (x, y, z+offset)
    choices = []
    for yaw in (0., -30., 30.):
        for pitch in ((35., 45.) if landing else (0.,)):
            option = Option(yaw, pitch, landing)
            if not _clear(scene, point, _approach(point, option)):
                continue
            if landing:
                release = (landing[0], landing[1], offset)
                if not _clear(scene, release, _approach(release, option)):
                    continue
            choices.append(option)
    return choices


def _steps(bottle: Bottle, option: Option) -> tuple[Step, ...]:
    x, y, z = bottle.bottom_m
    landing = option.landing_m
    offset = bottle.height_m / 2 if landing else REGRASP
    h = z + offset
    point = (x, y, h)
    steps = [
        Step("open"), Step("pregrasp", _approach(point, option)), Step("approach", point),
        Step("close"), Step("trial", (x, y, h+TRIAL)), Step("verify_grip"),
        Step("lift", (x, y, h+RISE)), Step("verify_grip"),
    ]
    if landing:
        a, b, c = landing
        steps.extend([
            Step("translate", (a, b, h+RISE)), Step("lower", (a, b, c+offset)),
            Step("verify_support"), Step("open"), Step("retreat", _approach((a, b, c+offset), option)),
            Step("reobserve"),
        ])
    return tuple(steps)


def _right_transfer(scene: Scene, select: Selector) -> Plan:
    b, front = scene.target, scene.front_xy_m
    if front is None:
        raise PlanError("缺少托盘坐标系下的机身正前方交接点")
    x, y, z = b.bottom_m
    # 15 cm 抬升后瓶底可能仍低于邻瓶瓶顶。直线受阻时先沿 Y 对齐交接点。
    start = (x, y, z + HANDOFF_RISE)
    end = (*front, start[2])
    route = (end,)
    if not _clear(scene, start, end, b.radius_m, b.height_m):
        via = (x, front[1], start[2])
        if not (_clear(scene, start, via, b.radius_m, b.height_m)
                and _clear(scene, via, end, b.radius_m, b.height_m)):
            raise PlanError("向机身正前方平移时瓶身会碰到邻瓶")
        route = (via, end)
    # 右爪先夹在瓶高 2/3，给左爪下方接瓶留出空间。该比例待实物标定。
    h = z + 2*b.height_m/3
    point = (x, y, h)
    options = [Option(yaw, pitch) for yaw in (30., 60.) for pitch in (35., 45.)]
    options = [o for o in options if _clear(scene, point, _approach(point, o))]
    option = _select(scene, options, select, "right_transfer")
    steps = (
        Step("open", arm="right"), Step("pregrasp", _approach(point, option), "right"),
        Step("approach", point, "right"), Step("close", arm="right"),
        Step("trial", (x, y, h+TRIAL), "right"), Step("verify_grip", arm="right"),
        Step("lift", (x, y, h+HANDOFF_RISE), "right"), Step("verify_grip", arm="right"),
        *(Step("translate", (px, py, h+HANDOFF_RISE), "right") for px, py, _ in route),
        Step("verify_grip", arm="right"), Step("reobserve", arm="right"),
    )
    return Plan(scene, option, steps, "right_transfer")


def plan_transfer(scene: Scene, select: Selector, *, side: Arm) -> Plan:
    """离线预览使用调用方指定的半区，几何坐标仅用于验证和生成路点。"""
    if side not in ("left", "right"):
        raise PlanError("必须指定初始半区")
    b = scene.target
    x, y, z = b.bottom_m
    r, w = b.radius_m, scene.tray_half_width_m
    if not (abs(y) <= w-r and abs(x)+r <= scene.tray_half_depth_m and 0 <= z <= scene.rim_z_m):
        raise PlanError("目标不在托盘内")
    if z + (HANDOFF_RISE if side == "right" else RISE) <= scene.rim_z_m or (side == "left" and b.height_m <= REGRASP):
        raise PlanError("无法越过盘沿或水平重抓")
    if any(dist(b.bottom_m[:2], other.bottom_m[:2]) <= r + other.radius_m for other in scene.others):
        raise PlanError("目标瓶与其他瓶接触或重叠")
    if side == "right":
        return _right_transfer(scene, select)
    options = []
    for gap in (.10, GAP):
        for shift in (0., -.05, .05):
            landing = (x+shift, w+r+gap, 0.)
            above = (landing[0], landing[1], z+RISE)
            if (_on_table(scene, landing) and _directions(scene, landing)
                    and _clear(scene, (x, y, z+RISE), above, r, b.height_m)):
                options.extend(_directions(scene, b.bottom_m, landing))
    option = _select(scene, options, select, "transfer")
    return Plan(scene, option, _steps(b, option), "transfer")


def plan_regrasp(previous: Plan, scene: Scene, select: Selector) -> Plan:
    """只接受撤离后同一固定坐标系的新观测，按实测瓶底重新计算抓点。"""
    old, b = previous.scene, scene.target
    landing = previous.option.landing_m
    if (landing is None or scene.capture_seq <= old.capture_seq
            or b.color != old.target.color or dist(b.bottom_m, landing) > RELOCATE_TOL
            or abs(old.target.radius_m-b.radius_m) > RELOCATE_TOL
            or abs(old.target.height_m-b.height_m) > RELOCATE_TOL
            or b.height_m <= REGRASP or not _on_table(scene, b.bottom_m)):
        raise PlanError("暂放后未重新确认目标瓶或净距不足")
    option = _select(scene, _directions(scene, b.bottom_m), select, "regrasp")
    return Plan(scene, option, _steps(b, option), "regrasp")


@dataclass(frozen=True)
class HandoffObservation:
    """同一帧内分臂确认，整机持物标志无法区分哪只手已抓稳。"""
    scene: Scene
    left_pose: TcpPose
    right_pose: TcpPose
    right_grip_verified: bool
    left_grip_verified: bool
    upright: bool
    stationary: bool


def _verify_handoff(obs: HandoffObservation, reference: Bottle, bottom: Vector3):
    b = obs.scene.target
    if (obs.right_grip_verified is not True or obs.stationary is not True or obs.upright is not True
            or b.color != reference.color or dist(b.bottom_m, bottom) > RELOCATE_TOL
            or abs(b.height_m-reference.height_m) > RELOCATE_TOL
            or abs(b.radius_m-reference.radius_m) > RELOCATE_TOL):
        raise PlanError("右爪持瓶状态或交接位置未确认")


def plan_receive(previous: Plan, obs: HandoffObservation, select: Selector) -> Plan:
    """右臂保持不动，左臂水平接瓶。此时尚不授权右爪松开。"""
    scene, old = obs.scene, previous.scene
    if (previous.stage != "right_transfer" or scene.capture_seq <= old.capture_seq
            or obs.left_grip_verified is not False or old.front_xy_m is None):
        raise PlanError("需要右臂到位后的新观测和空左爪")
    bottom = (*old.front_xy_m, old.target.bottom_m[2]+HANDOFF_RISE)
    hold = next(s for s in reversed(previous.steps) if s.action == "translate")
    delta, angle = pose_error(obs.right_pose, previous.target(hold))
    if delta > RELOCATE_TOL or angle > 1.:
        raise PlanError("右臂尚未到达交接点")
    _verify_handoff(obs, old.target, bottom)
    b = scene.target
    x, y, z = b.bottom_m
    point = (x, y, z+b.height_m/3)
    options = [Option(yaw, 0.) for yaw in (-30., -60., -90.)]
    options = [o for o in options if _clear(scene, point, _approach(point, o))]
    option = _select(scene, options, select, "receive", right_pose=obs.right_pose)
    steps = (Step("open"), Step("pregrasp", _approach(point, option)),
             Step("approach", point), Step("close"), Step("verify_grip"))
    return Plan(scene, option, steps, "receive", obs.right_pose)


def right_release(receive: Plan, closed_seq: int, obs: HandoffObservation) -> Step:
    """只有左爪闭合后的新反馈证实两爪都夹稳，才生成右爪开爪动作。"""
    if (receive.stage != "receive" or receive.right_hold_pose is None
            or type(closed_seq) is not int or not receive.scene.capture_seq < closed_seq < obs.scene.capture_seq
            or obs.left_grip_verified is not True):
        raise PlanError("未确认左爪接稳，保持右爪夹持")
    b = receive.scene.target
    _verify_handoff(obs, b, b.bottom_m)
    x, y, z = obs.scene.target.bottom_m
    expected = TcpPose((x, y, z+obs.scene.target.height_m/3), (0., 0., receive.option.yaw_deg))
    delta, angle = pose_error(obs.left_pose, expected)
    if delta > .005 or angle > 1.:
        raise PlanError("左爪接瓶高度或姿态未确认")
    return Step("open", arm="right")


def plan_right_retreat(transfer: Plan, scene: Scene, start: TcpPose) -> Plan:
    """仅供离线预览。模拟右爪张开后沿夹爪方向反向退出。"""
    if transfer.stage != "right_transfer" or scene.capture_seq <= transfer.scene.capture_seq:
        raise PlanError("缺少右爪松开后的新场景")
    goal = _approach(start.tcp_m, transfer.option)
    if not _clear(scene, start.tcp_m, goal):
        raise PlanError("右爪撤离路径有邻瓶")
    return Plan(scene, transfer.option, (Step("retreat", goal, "right"), Step("close_empty", arm="right")),
                "right_retreat")
