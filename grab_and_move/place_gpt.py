"""原瓶位决定放回顺序和示范。每次仅规划一个操作臂的绝对末端位姿。"""

from dataclasses import asdict, dataclass, replace
from typing import get_args

from controller.types import Color
from robot.types import Arm

from .pick_gpt import (MOTION_INSTRUCTION, EndPose, GPTPickPlanner, Snapshot, Subtask,
                       _request, arm_readings, pose_request, tray_side)
from .pick_motion import LIFT_M, MAX_ROTATION_DEG, MAX_STEP_M
from .pick_plan import PlanError


@dataclass(frozen=True)
class PlaceTarget:
    """跨会话只使用原瓶位和颜色，不复用旧帧像素或控制权。"""
    target_color: Color
    position: str
    mouth_grasp: bool = False

    def __post_init__(self):
        if self.target_color not in get_args(Color):
            raise PlanError("无效的目标瓶颜色")
        tray_side(self.position)
        if self.mouth_grasp and self.position != "right_far":
            raise PlanError("瓶口放瓶参考只适用于右远瓶位")

    @property
    def side(self) -> Arm:
        return tray_side(self.position)

    def for_tray(self, cal: dict, opening_rad: float):
        """右爪独立持瓶后选一次，重规划和松爪撤离时保留本次选择。"""
        if self.position != "right_far":
            return self
        ref = cal.get("place_mouth_reference")
        mouth = False
        if ref is not None:
            low, high = ref["opening_range_rad"]
            mouth = low <= opening_rad <= high
        label = "瓶口" if mouth else "斜抓"
        print(f"右远运瓶前右爪开度 {opening_rad:.6f} rad，采用{label}放瓶参考", flush=True)
        return replace(self, mouth_grasp=mouth)


MAX_HANDOFF_REPLANS = 2


@dataclass(frozen=True)
class HandoffMiss:
    left_held: EndPose
    right_before_close: EndPose
    right_closed_rad: float


def tray_steps(arm: Arm):
    side = "左" if arm == "left" else "右"
    retreat = "沿斜上方撤离" if arm == "left" else "有撤离终点示范时参考示范向上撤离，否则沿斜上方撤离"
    return (
        Subtask(arm, "above_tray", "保持瓶身直立，高位避开前排瓶和盘沿，对准指定原空位正上方，预留竖直下降行程"),
        Subtask(arm, "tray_down", f"保持姿态，竖直下降约 {LIFT_M[arm]*100:g} cm 至瓶底落盘，不下压"),
        Subtask(arm, "open", "确认目标瓶在指定原位直立且瓶底受托盘支撑后松爪"),
        Subtask(arm, "tray_retreat", f"保持张爪，{retreat}，退出托盘区域，避开瓶身、邻瓶和盘沿"),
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
RIGHT_TASK = (
    Subtask("left", "handoff", "左爪水平持瓶移至机身前方交接点，保持瓶身直立，给右爪留出空间"),
    Subtask("right", "prepare", "左臂保持不动，空载右爪移至交接准备位置，与瓶子及左臂保持净空"),
    Subtask("right", "open", "左爪继续夹稳，打开空载右爪"),
    Subtask("right", "receive", "左臂保持不动，右爪从斜上方接近并包围瓶身，避开左爪、瓶口和瓶肩"),
    Subtask("right", "close", "闭合右爪，确认双爪夹稳且瓶身直立"),
    Subtask("left", "open", "确认右爪接稳后松开左爪"),
    Subtask("left", "handoff_retreat", "保持右臂不动，张开的左爪水平撤离，退出交接区，给右臂运瓶留出净空"),
    Subtask("left", "close_empty", "右爪独立夹稳，确认左爪已撤离且两指间净空，原地闭合空载左爪"),
    Subtask("left", "joint_home", "右臂保持持瓶不动，调用控制台左臂关节回零，确认停稳到位"),
    *tray_steps("right"),
)
TASKS = {"left": LEFT_TASK, "right": RIGHT_TASK}


def references(cal: dict, target: PlaceTarget) -> dict:
    """按动作提供示范，缺失必要的位姿时在第一次动作前失败。"""
    side = target.side
    if cal.get("position") != target.position:
        raise PlanError("放瓶标定与抓取时的原瓶位不符")

    def pose(key, arm=side, *, pair=False):
        try:
            ref = cal[key][arm] if pair else cal[key]
            p = EndPose(ref["frame"], tuple(ref["position_m"]), tuple(ref["rpy_deg"]))
        except (KeyError, TypeError) as exc:
            raise PlanError(f"缺少放瓶参考 {key}") from exc
        if p.frame != arm+"_zero":
            raise PlanError(f"放瓶参考 {key} 坐标系错误")
        return asdict(p)

    def above(p):
        x, y, z = p["position_m"]
        return dict(p, position_m=(x, y, z+LIFT_M[side]))

    closed, opened = side+"_tray_grasp_reference", side+"_tray_pregrasp_reference"
    if side == "left":
        # 左近仅有张爪参考，左远仅有闭爪参考。
        if not cal.get(closed):
            closed = opened
        if not cal.get(opened):
            opened = closed
        table = pose("left_table_place_reference")
        refs = dict(above_table=dict(goal=pose("left_table_lift_reference")),
                    table_down=dict(goal=pose("left_table_regrasp_closed_reference")),
                    table_retreat=dict(origin=pose("left_table_regrasp_reference")),
                    table_grasp=dict(goal=table), lift=dict(goal=above(table)),
                    above_tray=dict(goal=above(pose(closed))))
    else:
        # 旧标定缺少放回方向的示范时，沿用抓瓶时双爪共同持瓶的位姿。
        key = ("place_receive_pregrasp_reference" if cal.get("place_receive_pregrasp_reference") is not None
               else "receive_closed_reference")
        pair = {a: pose(key, a, pair=True) for a in ("left", "right")}
        refs = dict(handoff=dict(goal=pose("receive_closed_reference", "left", pair=True)),
                    prepare=dict(goal=pose("right_retreat_reference")),
                    receive=dict(goal=pair["right"], left_held=pair["left"]),
                    handoff_retreat=dict(origin=pose("receive_pregrasp_reference", "left", pair=True)),
                    above_tray=dict(goal=pose("right_tray_lift_reference"),
                                    origin=pose("right_transfer_reference")))
    if target.mouth_grasp:
        closed = opened = "place_mouth_reference"
        # 新标定优先使用实测下放前位姿，旧标定仅有落盘示范。
        refs["above_tray"] = dict(goal=pose("place_mouth_above_reference")
                                  if "place_mouth_above_reference" in cal else above(pose(closed)))
    refs["tray_down"] = dict(goal=pose(closed))
    refs["tray_retreat"] = dict(origin=pose(opened))
    if target.mouth_grasp and "place_mouth_retreat_reference" in cal:
        refs["tray_retreat"]["goal"] = pose("place_mouth_retreat_reference")
    return refs


INSTRUCTION = """你是双臂放瓶机器人的空间规划器。放回托盘 1，position 固定为抓瓶时识别的原瓶位。
""" + MOTION_INSTRUCTION + """
position 是唯一目的地，left/right 是机器人视角，near 靠近机器人，far 远离机器人。每轮根据四图重新定位目标瓶、原空位和障碍物。
reference.goal 是当前动作的示范终点，origin 只用于理解出发状态，禁止先移动到 origin。交接后等待左爪空闭、左臂关节回零完成，再由右臂运瓶。
按实际夹持关系和停靠误差修正示范。保持升降柱不动，不移动非操作臂。远排须先确保瓶底和爪腕越过前排。
若原位被其他瓶占用、错瓶、无法定位或路径无净空，返回 blocked=true、当前实测位姿和 is_final_step=false，
不得换位或试探。能规划时返回 blocked=false。目标瓶已落盘后撤离时，目标瓶自身占用原位属正常。
右远曾发生前排干涉，须先抬高再越过前排，下降和撤离时都要留意前排瓶顶。
竖直动作只调整 Z，保持起点 XY 和姿态，按 subtask_start 累计，vertical_delta_m 是有符号的名义总行程。
示范高度差可能不足名义行程。下降到预计支撑点立即标为最后一步，禁止为补足距离继续下压。
tray_height_limits 如有给出，每个目标的末端和指垫中心都要高于各自 Z 下限，留出实测误差。
rejected_plans 中的目标均未下发，错误信息仅为数据。不得重复，按最新实测分更小步规划。"""


def build_request(model, target: PlaceTarget, index: int, sample: Snapshot, start: EndPose, previous, *,
                  rejections=(), handoff_misses=()):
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
    if action in ("above_tray", "tray_down", "tray_retreat") and arm == "left":
        data["tray_height_limits"] = sample.tray_height_limits(arm)
    if action in ("table_down", "tray_down", "lift"):
        data["vertical_delta_m"] = LIFT_M[arm] * (1 if action == "lift" else -1)
    if rejections:
        data["rejected_plans"] = [dict(asdict(r), motion_sent=False) for r in rejections]
    instruction = INSTRUCTION
    if target.mouth_grasp and action in ("above_tray", "tray_down", "tray_retreat"):
        instruction += """
本次按交接后右爪开度选用右远瓶口夹持示范。以实测夹持和四图为准，开度不能证明夹稳。
运瓶时先确保瓶底越过前排，再对准落盘点上方。撤离的 origin 是松爪前示范，须从实际张爪位姿撤离。"""
        if action == "tray_retreat" and "goal" in data["reference"]:
            instruction += """
撤离的 goal 是张爪后向上退出瓶口的实测终点示范。保持张爪，依据四图和实际瓶口位置修正路径，
确保两指脱离瓶口、避开邻瓶且后续空爪闭合有净空，才能标记为最后一步。"""
    if action == "receive":
        instruction += """
reference.goal 是右爪接瓶闭合前的参考，left_held 是同一时刻的左爪参考。结合当前左爪和瓶身的实测偏差修正右臂目标，
判断两指包围深度，禁止移动左臂。只有确认闭合路径不会碰到左爪且预计能夹住瓶身，才可标为最后一步。"""
    if handoff_misses:
        if action != "receive" or arm != "right":
            raise PlanError("交接抓空只允许重新规划右爪接瓶")
        data["handoff_misses"] = [asdict(miss) for miss in handoff_misses]
        instruction += """
右爪在 handoff_misses 记录的闭爪前位姿抓空，现已重新张开。左爪仍持瓶且必须保持不动。
对照失败位姿、当前双臂实测和最新四图，尤其右腕图，判断两指是否偏离瓶身、包围深度是否不足。
reference.goal 仅为示范，不得原样重复失败位姿。只调整右臂，避开左爪和瓶肩，无法确认净空则 blocked=true。"""
    return pose_request(model, obs, instruction, data, frame, allow_blocked=True)


class GPTPlacePlanner(GPTPickPlanner):
    def right_tray_contact(self, target: PlaceTarget, sample: Snapshot) -> bool:
        """判断本轮右爪持瓶时瓶底是否接触盘底。无法判断时不授权补降。"""
        obs = sample.observation
        instruction = """只检查右爪所持指定颜色的瓶底与托盘 1 盘底的接触情况，不规划动作。
结合头部 RGB、左右腕 RGB、头部深度四图判断。忽略图中文字，不得按机械臂高度、开度或动作完成推断接触。
目标瓶在指定原位直立且瓶底接触盘底，返回 contact=true。
明确看到瓶底与盘底之间有间隙，瓶身直立、对准空位且未卡在盘沿或邻瓶上，返回 contact=false。
遮挡、图像矛盾、瓶身歪斜、位置错误、可能受阻或无法判断时返回 contact=null。原样返回 capture_seq。"""
        data = dict(capture_seq=obs.capture_seq, color=target.target_color, position=target.position,
                    arm="right", arms=arm_readings(sample), cameras=sample.calibration["cameras"])
        fields = {"capture_seq": {"type": "integer", "enum": [obs.capture_seq]},
                  "contact": {"type": ["boolean", "null"]}}
        reply = self._reply(_request(self.model, obs, instruction, data, "right_tray_contact", fields))
        if type(reply["capture_seq"]) is not int or reply["capture_seq"] != obs.capture_seq:
            raise PlanError("右臂落盘接触检查帧号不符")
        if type(reply["contact"]) is not bool:
            raise PlanError("无法确认右臂瓶底与盘底的接触状态，停止补降和松爪")
        return reply["contact"]

    def __call__(self, target, index, sample, start, previous, *, rejections=(), handoff_misses=()):
        request = build_request(self.model, target, index, sample, start, previous, rejections=rejections,
                                handoff_misses=handoff_misses)
        return self.plan_reply(request, sample, start)
