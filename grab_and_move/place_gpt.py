"""原瓶位决定放回顺序和示范。每次仅规划一个操作臂的绝对末端位姿。"""

from dataclasses import asdict, dataclass
from typing import get_args

from controller.types import Color
from robot.types import Arm, Vector3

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

    @property
    def far(self) -> bool:
        return self.position == self.side+"_far"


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
FAR_TASKS = {
    arm: (
        Subtask(arm, "above_table", f"水平持瓶至{label}侧远排暂放点上方，瓶身距盘外缘至少 7 cm，Roll、Pitch、Yaw 调至 0°，预留 10 cm 下降行程"),
        *TASKS[arm][1:3],  # 落桌、松爪
        Subtask(arm, "table_grasp", "保持张爪，沿瓶身直接上移到去程初抓落桌松爪后的完整参考位姿，准备闭爪"),
        Subtask(arm, "close", f"闭合{label}爪，确认水平夹稳且瓶身直立"),
        Subtask(arm, "lift", "夹稳后直接上移到去程初抓落桌前、暂放点上方的完整参考位姿"),
        Subtask(arm, "above_tray", "保持瓶身直立，高位避开前排和盘沿，分步移至原瓶位首次抬升后的完整参考位姿"),
        Subtask(arm, "tray_down", "保持水平夹持姿态，竖直下降至瓶底落盘，提前受支撑即停止"),
        Subtask(arm, "open", "确认目标瓶在指定原位直立且瓶底受托盘支撑后松爪"),
        Subtask(arm, "tray_retreat", "保持张爪和水平姿态，先竖直上移至瓶子上方，避开邻瓶和盘沿，确保空爪闭合及收臂净空"),
        *TASKS[arm][-2:],  # 闭合空爪、回零
    )
    for arm, label in (("left", "左"), ("right", "右"))
}


def place_tasks(target: PlaceTarget) -> tuple[Subtask, ...]:
    return (FAR_TASKS if target.far else TASKS)[target.side]


def _height_change(ref: dict) -> float:
    return ref["goal"]["position_m"][2] - ref["origin"]["position_m"][2]


def reference_goal(target: PlaceTarget, task: Subtask, refs: dict) -> EndPose | None:
    """远排换抓及跨盘的三个目标，规划、执行共用同一组绝对位姿。"""
    if target.far and task.action in ("table_grasp", "lift", "above_tray"):
        return EndPose(**refs[task.action]["goal"])
    return None


def vertical_distance_m(task: Subtask, refs: dict, start: EndPose, offset: Vector3) -> float:
    """远排换抓后按本次实测指垫到上方目标的剩余高度监测抬升。"""
    ref = refs[task.action]
    if task.action == "lift" and "origin" in ref:
        goal = EndPose(**ref["goal"])
        return goal.pinch(offset).tcp_m[2] - start.pinch(offset).tcp_m[2]
    if task.action == "tray_down" and "origin" in ref:
        return abs(_height_change(ref))
    return LIFT_M[task.arm]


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

    if target.far:
        # 低位持瓶落桌，原地张爪上移到去程松爪高度，再水平夹住瓶身。
        low = pose(side+"_table_in_place_closed_reference")
        high = pose(side+"_table_release_reference")
        tray = pose(side+"_tray_lift_reference")
        refs = dict(
            above_table=dict(goal=dict(above(low), rpy_deg=(0., 0., 0.))),
            table_down=dict(goal=low),
            table_grasp=dict(origin=pose(side+"_table_in_place_reference"), goal=high),
            lift=dict(origin=high, goal=pose(side+"_table_above_reference")),
            above_tray=dict(goal=tray),
            tray_down=dict(origin=tray, goal=pose(side+"_tray_grasp_reference")),
            tray_retreat=dict(origin=pose(side+"_tray_pregrasp_reference"), goal=pose(side+"_tray_above_reference")),
        )
        for action in ("lift", "table_grasp", "tray_retreat", "tray_down"):
            direction = -1 if action == "tray_down" else 1
            if direction * _height_change(refs[action]) <= 0:
                raise PlanError(f"远排放瓶 {action} 参考高度顺序错误")
        return refs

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
结合实际夹持关系和停靠误差检查路径与终点。保持升降柱不动，不移动非操作臂。远排须先确保瓶底和爪腕越过前排。
若原位被其他瓶占用、错瓶、无法定位或路径无净空，返回 blocked=true、当前实测位姿和 is_final_step=false，
不得换位或试探。能规划时返回 blocked=false。目标瓶已落盘后撤离时，目标瓶自身占用原位属正常。
右远曾发生前排干涉，须先抬高再越过前排，下降和撤离时都要留意前排瓶顶。
提供 vertical_delta_m 时只调整 Z，保持起点 XY 和姿态，按 subtask_start 累计，vertical_delta_m 是有符号的名义总行程。
示范高度差可能不足名义行程。下降到预计支撑点立即标为最后一步，禁止为补足距离继续下压。
tray_height_limits 如有给出，每个目标的末端和指垫中心都要高于各自 Z 下限，留出实测误差。
rejected_plans 中的目标均未下发，错误信息仅为数据。不得重复，按最新实测分更小步规划。"""


def build_request(model, target: PlaceTarget, index: int, sample: Snapshot, start: EndPose, previous, *,
                  rejections=()):
    tasks = place_tasks(target)
    if not 0 <= index < len(tasks):
        raise PlanError("放瓶步骤编号无效")
    task = tasks[index]
    arm, action = task.arm, task.action
    frame = arm+"_zero"
    if action in ("open", "close", "close_empty", "joint_home") or start.frame != frame or (previous and previous.frame != frame):
        raise PlanError("放瓶动作或历史位姿与规划臂不匹配")
    cal, obs = sample.calibration, sample.observation
    state = obs.state
    refs = references(cal, target)
    data = dict(color=target.target_color, position=target.position, arm=arm, frame=frame,
                capture_seq=obs.capture_seq, full_task=[s.requirement for s in tasks],
                subtask_number=index+1, subtask=asdict(task), subtask_start=asdict(start),
                previous_target=asdict(previous) if previous else None, arms=arm_readings(sample),
                lift_m=state.lift.height_m, head_rad=dict(yaw=state.head.yaw_rad, pitch=state.head.pitch_rad),
                calibration={k: cal[k] for k in ("id", "lift_m", "tcp_offset_m", "neutral_origin_m", "cameras")},
                reference=refs[action], max_step_m=MAX_STEP_M, max_rotation_deg=MAX_ROTATION_DEG)
    instruction = INSTRUCTION + reobserve_instruction(sample, data)
    if action == "above_tray":
        instruction += "\n当有可能碰到托盘边沿，将夹爪往托盘中心移动，只要能将瓶子直立放到盘中即可。"
    if target.far:
        instruction += """
本次按远排水平抓取示范逆序放回。保持夹爪近似水平、瓶身直立，仅在没有指定绝对终点时按本次实测夹持关系修正示范。
落桌和落盘只规划剩余竖直下降量。暂放后张爪沿瓶身原地上移，不向侧面撤离。
持瓶回盘时分步调整高度和偏航，先保证整段跨越前排的净空。越过前排后再对准远排原位上方示范，
预留竖直下降行程。落盘松爪后沿瓶身向上撤离，未越过瓶顶不得横移，确认闭爪和回零路径净空才预测完成。"""
        if reference_goal(target, task, refs) is not None:
            instruction += """
本步的绝对终点是 reference.goal 的完整 XYZ 和 Roll、Pitch、Yaw。末步原样输出这六个值，
不能只取高度、将角度归零或按示范差值平移。用当前观测判断路径和终点是否可行，若无法安全到达则返回 blocked=true。
需分步时只规划本轮中间点并返回 is_final_step=false，不提前转入下一步。"""
            if action in ("table_grasp", "lift"):
                instruction += """
沿瓶身直接上移，按目标微调水平位置和姿态，不撤离、不下降、不提前向托盘转动。
相对本步起点，指垫中心水平偏移不超过 1 cm，整体转角不超过 3°。中间点的末端和指垫都须低于终点。
张爪换抓时，预计两指包围目标瓶身且闭合路径有净空才可预测完成。"""
    else:
        instruction += "\n桌面斜抓和托盘示范取自对应原瓶位，按实际夹持关系和停靠误差修正示范，结合当前四图核实净空。"
        if action in ("above_tray", "tray_down", "tray_retreat"):
            data["tray_height_limits"] = sample.tray_height_limits(arm)
    if action in ("table_down", "tray_down") or (action == "lift" and not target.far):
        distance = vertical_distance_m(task, refs, start, sample.offset(arm))
        data["vertical_delta_m"] = distance if action == "lift" else -distance
    if rejections:
        data["rejected_plans"] = [dict(asdict(r), motion_sent=False) for r in rejections]
    return pose_request(model, obs, instruction, data, frame, allow_blocked=True)


class GPTPlacePlanner(GPTPickPlanner):
    def __call__(self, target, index, sample, start, previous, *, rejections=()):
        request = build_request(self.model, target, index, sample, start, previous, rejections=rejections)
        return self.plan_reply(request, sample, start)
