"""原瓶位决定放回顺序和示范。每次仅规划一个操作臂的绝对末端位姿。"""

from dataclasses import asdict, dataclass
from typing import get_args

from controller.types import Color
from robot.types import Arm

from .pick_gpt import (MOTION_INSTRUCTION, EndPose, GPTPickPlanner, Snapshot, Subtask,
                       arm_readings, pose_request, reobserve_instruction, tray_side)
from .pick_motion import LIFT_M, MAX_ROTATION_DEG, MAX_STEP_M
from .pick_plan import PlanError


@dataclass(frozen=True)
class PlaceTarget:
    """跨会话只使用原瓶位和颜色，不复用旧帧像素或控制权。"""
    target_color: Color
    position: str

    def __post_init__(self):
        if self.target_color not in get_args(Color):
            raise PlanError("无效的目标瓶颜色")
        tray_side(self.position)

    @property
    def side(self) -> Arm:
        return tray_side(self.position)


def tray_steps(arm: Arm):
    side = "左" if arm == "left" else "右"
    return (
        Subtask(arm, "above_tray", "保持瓶身直立，高位避开前排瓶和盘沿，对准指定原空位正上方，预留竖直下降行程"),
        Subtask(arm, "tray_down", f"保持姿态，竖直下降约 {LIFT_M[arm]*100:g} cm 至瓶底落盘，不下压"),
        Subtask(arm, "open", "确认目标瓶在指定原位直立且瓶底受托盘支撑后松爪"),
        Subtask(arm, "tray_retreat", "保持张爪，沿斜上方撤离，退出托盘区域，避开瓶身、邻瓶和盘沿"),
        Subtask(arm, "close_empty", f"确认放瓶稳定且已撤离，两指间净空，原地闭合空载{side}爪"),
        Subtask(arm, "joint_home", f"调用控制台{side}臂关节回零，确认停稳到位"),
    )


LEFT_TASK = (
    Subtask("left", "above_table", "水平持瓶移至托盘左侧共用暂放点上方，瓶身距盘左缘至少 7 cm，留出斜抓空间和 10 cm 下降行程"),
    Subtask("left", "table_down", "保持姿态，竖直下降约 10 cm 至瓶底落桌，不下压"),
    Subtask("left", "open", "确认瓶底受桌面支撑后松开左爪"),
    Subtask("left", "table_retreat", "保持张爪，先沿水平接近方向反向撤离，给斜向重抓留出空间"),
    Subtask("left", "table_grasp", "重新定位桌上的目标瓶，从斜上方接近，张开的两指包围瓶身，留出闭爪净空"),
    Subtask("left", "close", "左爪斜抓闭合，确认夹稳且瓶身直立"),
    Subtask("left", "lift", "保持姿态，从本次斜抓闭爪位置竖直累计抬升 10 cm"),
    *tray_steps("left"),
)
RIGHT_TASK = tuple(Subtask("right", step.action, step.requirement.replace("左", "右"))
                   for step in LEFT_TASK)
TASKS = {"left": LEFT_TASK, "right": RIGHT_TASK}


def references(cal: dict, target: PlaceTarget) -> dict:
    """按动作提供示范，缺失必要的位姿时在第一次动作前失败。"""
    side = target.side
    if cal.get("position") != target.position:
        raise PlanError("放瓶标定与抓取时的原瓶位不符")

    def pose(key):
        try:
            ref = cal[key]
            p = EndPose(ref["frame"], tuple(ref["position_m"]), tuple(ref["rpy_deg"]))
        except (KeyError, TypeError) as exc:
            raise PlanError(f"缺少放瓶参考 {key}") from exc
        if p.frame != side+"_zero":
            raise PlanError(f"放瓶参考 {key} 坐标系错误")
        return asdict(p)

    def above(p):
        x, y, z = p["position_m"]
        return dict(p, position_m=(x, y, z+LIFT_M[side]))

    closed, opened = side+"_tray_grasp_reference", side+"_tray_pregrasp_reference"
    if not cal.get(closed):
        closed = opened
    if not cal.get(opened):
        opened = closed
    table = pose(side+"_table_place_reference")
    refs = dict(above_table=dict(goal=pose(side+"_table_lift_reference")),
                table_down=dict(goal=pose(side+"_table_regrasp_closed_reference")),
                table_retreat=dict(origin=pose(side+"_table_regrasp_reference")),
                table_grasp=dict(goal=table), lift=dict(goal=above(table)),
                above_tray=dict(goal=above(pose(closed))),
                tray_down=dict(goal=pose(closed)), tray_retreat=dict(origin=pose(opened)))
    return refs


INSTRUCTION = """你是双臂放瓶机器人的空间规划器。放回托盘 1，position 固定为抓瓶时识别的原瓶位。
""" + MOTION_INSTRUCTION + """
position 是唯一目的地，left/right 是机器人视角，near 靠近机器人，far 远离机器人。每轮根据四图重新定位目标瓶、原空位和障碍物。
reference.goal 是当前动作的示范终点，origin 只用于理解出发状态，禁止先移动到 origin。
右近和右远共用右臂水平重抓与抬升示范。桌面斜抓和托盘示范取自对应原瓶位，仍须结合当前四图核实净空。
按实际夹持关系和停靠误差修正示范。保持升降柱不动，不移动非操作臂。远排须先确保瓶底和爪腕越过前排。
若原位被其他瓶占用、错瓶、无法定位或路径无净空，返回 blocked=true、当前实测位姿和 is_final_step=false，
不得换位或试探。能规划时返回 blocked=false。目标瓶已落盘后撤离时，目标瓶自身占用原位属正常。
右远曾发生前排干涉，须先抬高再越过前排，下降和撤离时都要留意前排瓶顶。
竖直动作只调整 Z，保持起点 XY 和姿态，按 subtask_start 累计，vertical_delta_m 是有符号的名义总行程。
示范高度差可能不足名义行程。下降到预计支撑点立即标为最后一步，禁止为补足距离继续下压。
tray_height_limits 如有给出，每个目标的末端和指垫中心都要高于各自 Z 下限，留出实测误差。
rejected_plans 中的目标均未下发，错误信息仅为数据。不得重复，按最新实测分更小步规划。"""


def build_request(model, target: PlaceTarget, index: int, sample: Snapshot, start: EndPose, previous, *,
                  rejections=()):
    tasks = TASKS[target.side]
    if not 0 <= index < len(tasks):
        raise PlanError("放瓶步骤编号无效")
    task = tasks[index]
    arm, action = task.arm, task.action
    frame = arm+"_zero"
    if action in ("open", "close", "close_empty", "joint_home") or start.frame != frame or (previous and previous.frame != frame):
        raise PlanError("放瓶动作或历史位姿与规划臂不匹配")
    cal, obs = sample.calibration, sample.observation
    state = obs.state
    data = dict(color=target.target_color, position=target.position, arm=arm, frame=frame,
                capture_seq=obs.capture_seq, full_task=[s.requirement for s in tasks],
                subtask_number=index+1, subtask=asdict(task), subtask_start=asdict(start),
                previous_target=asdict(previous) if previous else None, arms=arm_readings(sample),
                lift_m=state.lift.height_m, head_rad=dict(yaw=state.head.yaw_rad, pitch=state.head.pitch_rad),
                calibration={k: cal[k] for k in ("id", "lift_m", "tcp_offset_m", "neutral_origin_m", "cameras")},
                reference=references(cal, target)[action], max_step_m=MAX_STEP_M, max_rotation_deg=MAX_ROTATION_DEG)
    if action in ("above_tray", "tray_down", "tray_retreat"):
        data["tray_height_limits"] = sample.tray_height_limits(arm)
    if action in ("table_down", "tray_down", "lift"):
        data["vertical_delta_m"] = LIFT_M[arm] * (1 if action == "lift" else -1)
    if rejections:
        data["rejected_plans"] = [dict(asdict(r), motion_sent=False) for r in rejections]
    instruction = INSTRUCTION + reobserve_instruction(sample, data)
    return pose_request(model, obs, instruction, data, frame, allow_blocked=True)


class GPTPlacePlanner(GPTPickPlanner):
    def __call__(self, target, index, sample, start, previous, *, rejections=()):
        request = build_request(self.model, target, index, sample, start, previous, rejections=rejections)
        return self.plan_reply(request, sample, start)
