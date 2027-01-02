"""四种颜色逐瓶真机测试。默认只读，只有 --execute 会申请控制权。"""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic, sleep
import sys
from typing import get_args

from controller.types import Color
from grab_and_move.console_feedback import finite_number, fresh_stamp
from grab_and_move.pick import pick_bottle
from grab_and_move.pick_check import CompletionChecker, human_check, planner_check
from grab_and_move.pick_motion import LIFT_M
from grab_and_move.pick_confirmation import (
    AutomaticConfirmation, ConfirmationFree, ConfirmationPolicy, HumanConfirmation, confirm,
)
from grab_and_move.pick_gpt import EndPose, gpt_pose_planner, pick_tasks, tray_side
from robot.errors import RobotError
from grab_and_move.test.pick_console import (
    LivePick, PickHTTP, SIDES, SITE_WARNINGS, check_calibration, check_resume, endpoint, grip_limits, healthy,
    opening, require, stationary,
)


DEFAULT_CALIBRATION_DIR = Path(__file__).resolve().parents[1] / "calibration"
TABLE_REFS = ("left_table_regrasp_reference", "left_table_regrasp_closed_reference", "left_table_lift_reference")
LEFT_FAR_REFS = ("left_table_above_reference", "left_table_release_reference", *TABLE_REFS)
RIGHT_TABLE_REFS = ("right_table_regrasp_reference", "right_table_regrasp_closed_reference", "right_table_lift_reference")
RIGHT_STAGING_REFS = ("right_table_above_reference", "right_table_place_reference",
                      "right_table_release_reference", "right_table_retreat_reference")
PLACE_RECEIVE_REFS = ("place_receive_pregrasp_reference", "place_receive_closed_reference")
FAR_PLACE_REFS = ("place_tray_down_reference", "place_tray_retreat_reference")
FAR_PICK_REFS = ("tray_above_reference", "tray_lift_reference", "table_lower_reference",
                 "table_in_place_reference", "table_in_place_closed_reference")
HANDOFF_REFS = ("transfer_reference", "receive_pregrasp_reference", "receive_closed_reference", "retreat_reference")


def show_status(status, images):
    r = status["readings"]
    mode = (r.get("mode") or {}).get("mode", "未设置")
    print(f"控制权已占用={status['owned']}  模式={mode}（末端逆解需要 1）"
          f"  升降={r['lift']['position']:.3f} m")
    health = r["health"]
    energy = health["energy"]
    print(f"电源故障={energy['has_power_fault']}  活动错误数={health['health']['active_error_count']}"
          f"  急停={health['safety']['emergency_stop_active']}")
    print("组件", health["safety"]["component_health"])
    for arm in SIDES:
        print(endpoint(status, arm), f"开度 {opening(status, arm):.3f} rad")
    stamps = []
    for source, image in images.frames.items():
        stamps.append(image.timestamp_s)
        print(f"{source}  {image.shape[1]}×{image.shape[0]}  {image.encoding}")
    print(f"四图时差 {(max(stamps)-min(stamps))*1000:.0f} ms")


def record_grip(http, path, color, arm):
    """只读多次采样已有的夹持，不能从空爪或夹爪运动中生成标定。"""
    original = path.read_bytes()
    raw = json.loads(original)
    position = raw.get("position")
    tray_side(position)
    require(path.stem == position and "color" not in raw, "请指定匹配瓶位的标定文件")
    key = arm+"_grip"
    # 仅采样。网页仍可持有控制权，运动会话的误报确认须另行进行。
    def check_sample(status):
        healthy(status, warnings=SITE_WARNINGS, before_control=True)
        require((status.get("job") or {}).get("state") not in ("pending", "running")
                and status["readings"]["health"]["execution"]["arm_state_"+arm] == "idle",
                "尚未停稳")

    check_sample(http.ready(required=(key, "health")))
    confirm(HumanConfirmation(), f"确认 {arm} 爪已静止夹稳 {color} 瓶身，瓶底有支撑，现场无干涉", "held")
    readings = []
    deadline = monotonic()+10.
    stamp = http.ready(required=(key,))["time"]
    while len(readings) < 5 and monotonic() < deadline:
        sleep(.2)
        status = http.status()
        check_sample(status)
        t = fresh_stamp(status, key)
        if t <= stamp:
            continue
        value = opening(status, arm)
        lo, hi = grip_limits(status, arm)
        require(lo+.10 < value < hi-.10, "读数接近空闭或全开，拒绝记录")
        readings.append(value)
        stamp = t
    require(len(readings) == 5 and max(readings)-min(readings) <= .02, "夹爪读数不足或未稳定")
    center = median(readings)
    bounds = [round(center-.04, 5), round(center+.04, 5)]
    print(f"{arm} 夹稳开度 {center:.4f} rad，拟用区间 {bounds} rad")
    confirm(HumanConfirmation(), f"确认把 {color} 瓶 {arm} 爪的实测结果写入 {path}", "save")
    require(path.read_bytes() == original, "文件已被更新，取消写入")
    raw.setdefault("grip_range_rad", {})[arm] = bounds
    raw.setdefault("samples_rad", {})[arm] = readings
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as dest:
        json.dump(raw, dest, ensure_ascii=False, indent=2, allow_nan=False)
        dest.write("\n")
    tmp.replace(path)
    print("开度已保存。本次没有接管机器人或发送运动。")


def load_calibration(path, color=None):
    # 不将本地配置、控制令牌或密钥整体交给模型。
    raw = json.loads(path.read_text(encoding="utf-8"))
    if color is not None:  # 兼容只有旧标定编号的恢复记录，不用于新任务。
        require(raw.get("color", color) == color, "恢复记录的目标瓶颜色不符")
    else:
        require("color" not in raw and "position" not in raw and not raw.get("left_tray_grasp_reference")
                and not raw.get("right_tray_grasp_reference"), "公共标定不能绑定颜色、瓶位或托盘斜抓参考")
    cal = {k: raw[k] for k in ("id", "lift_m", "tcp_offset_m", "neutral_origin_m", "cameras")}
    cal["grip_range_rad"] = raw.get("grip_range_rad", {})
    load_references(cal, raw, ("left_tray_grasp_reference", "left_table_above_reference",
                               "left_table_place_reference", *TABLE_REFS, *RIGHT_TABLE_REFS))
    return cal


def _reference_pose(ref, frame, lift_m, name):
    require(isinstance(ref, dict) and ref.get("frame") == frame, f"{name} 参考必须使用 {frame}")
    if "lift_m" in ref:
        require(finite_number(ref["lift_m"]) and abs(ref["lift_m"] - lift_m) <= .005,
                f"{name} 示范与公共标定的升降高度不符")
    return EndPose(frame, tuple(ref["position_m"]), tuple(ref["rpy_deg"]))


def load_references(cal, raw, keys):
    for key in keys:
        ref = raw.get(key)
        if ref is not None:
            if key.endswith("_table_retreat_reference") and isinstance(ref, dict) and ref.get("enabled") is False:
                continue
            frame = key.split("_", 1)[0] + "_zero"
            if frame == "left_zero" and isinstance(ref, dict) and "frame" not in ref:
                ref = dict(ref, frame=frame)  # 兼容旧版左臂标定。
            cal[key] = asdict(_reference_pose(ref, frame, cal["lift_m"], key))
            if key.endswith(("_table_regrasp_closed_reference", "_table_lift_reference")) and "opening_rad" in ref:
                value = ref["opening_rad"]
                require(finite_number(value) and 0 <= value <= 1.6, f"{key} 参考开度无效")
                cal[key]["opening_rad"] = value


def _position_data(directory, common, position):
    path = directory / f"{position}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    require(raw.get("position") == position and "color" not in raw, f"{path} 瓶位不符或仍绑定颜色")
    require(raw.get("calibration_id") == common["id"], f"{path} 尚未标定或公共标定编号不符")
    allowed = {"position", "calibration_id", "tray_grasp_reference", "tray_pregrasp_reference",
               "tray_pregrasp_alternatives", "grip_range_rad", "samples_rad", "notes"}
    if tray_side(position) == "left":
        allowed.update(LEFT_FAR_REFS if position == "left_far" else TABLE_REFS)
    else:
        allowed.update((*RIGHT_STAGING_REFS, *PLACE_RECEIVE_REFS, *HANDOFF_REFS))
    if position == "right_near":
        allowed.update(("handoff_from", "place_above_tray_reference", "place_tray_down_reference", "tray_lift_reference"))
    if position in ("left_far", "right_far"):
        allowed.update(FAR_PICK_REFS)
        allowed.update(FAR_PLACE_REFS)
    if position == "right_far":
        allowed.update(("pick_handoff_reference", "place_handoff_reference"))
        allowed.update(("place_mouth_reference", "place_mouth_above_reference", "place_mouth_retreat_reference"))
    require(not (raw.keys() - allowed), f"{path} 包含未支持的瓶位字段 {sorted(raw.keys() - allowed)}")
    return raw


def position_calibration(directory, common, position):
    """按原瓶位加载参考。远排可单独指定暂放区上方的完整位姿。"""
    arm = tray_side(position)
    refs = _position_data(directory, common, position)
    other_prefix = "right_" if arm == "left" else "left_"
    cal = {k: v for k, v in common.items() if not k.startswith(other_prefix)}
    cal["position"] = position
    if position == "left_far" and refs.get("table_in_place_closed_reference") is not None:
        # 新版放瓶要用远排同一抓取高度的示范算行程，不能混入左近暂放点。
        cal.pop("left_table_above_reference", None)
    left_refs = LEFT_FAR_REFS if position == "left_far" else TABLE_REFS
    load_references(cal, refs, left_refs if arm == "left" else RIGHT_STAGING_REFS)
    bounds = refs.get("grip_range_rad", {})
    require(isinstance(bounds, dict) and bounds.keys() <= set(SIDES), "瓶位开度区间格式错误")
    cal["grip_range_rad"] = {**common.get("grip_range_rad", {}),
                             **{key: value for key, value in bounds.items() if value is not None}}

    def tray_pose(ref):
        return asdict(_reference_pose(ref, arm+"_zero", common["lift_m"], position))

    pose_keys = ("tray_grasp_reference", "tray_pregrasp_reference")
    if position == arm+"_far":
        # 旧斜抓示范及左侧公共参考只描述暂放区域，不用它们调整持瓶姿态。
        above = refs.get(arm+"_table_above_reference") or {}
        if "use_full_pose" in above:
            require(type(above["use_full_pose"]) is bool, "暂放点上方 use_full_pose 必须为布尔值")
            cal["use_full_table_above_pose"] = above["use_full_pose"]
        pose_keys += (*FAR_PICK_REFS, *FAR_PLACE_REFS)
    elif position == "right_near":
        pose_keys += ("tray_lift_reference",)
    for key in pose_keys:
        if refs.get(key) is not None:
            cal[arm+"_"+key] = tray_pose(refs[key])
    alternatives = refs.get("tray_pregrasp_alternatives", [])
    require(isinstance(alternatives, list), "补充张爪示范须为列表")
    if alternatives:
        require(arm+"_tray_pregrasp_reference" in cal, "补充张爪示范需保留原始参考")
        cal[arm+"_tray_pregrasp_alternatives"] = [tray_pose(ref) for ref in alternatives]
    check_calibration(cal)
    print(f"已选择 {position}，首抓臂 {arm}，参考 {directory / (position+'.json')}", flush=True)
    return cal


def resume_calibration(args, resume):
    if "position" not in resume:
        require(args.calibration is not None, "旧恢复记录缺少原瓶位，请显式提供该记录原来的 --calibration")
        return load_calibration(args.calibration, args.color)
    require(args.calibration is None, "带原瓶位的恢复请使用瓶位目录")
    common = load_calibration(args.calibration_dir / "common.json")
    return position_calibration(args.calibration_dir, common, resume["position"])


class ReportPlanner:
    tasks = staticmethod(pick_tasks)

    @staticmethod
    def lift_distance(task, target, sample, start):
        return LIFT_M[task.arm]

    def __init__(self, planner, *, select_position=None, confirmation: ConfirmationPolicy = HumanConfirmation()):
        self.confirmation = confirmation
        self.planner = planner
        self.select_position = select_position

    def identify(self, color, sample, *, on_table=False, carrying=False):
        result = self.planner.identify(color, sample, on_table=on_table, carrying=carrying)
        if on_table or carrying:
            result = replace(result, position=sample.calibration.get("position"))
        print("GPT 滑脱后重新识别" if sample.grip_failure else "GPT 首帧识别", asdict(result), flush=True)
        if carrying:
            confirm(self.confirmation, f"现场核对 GPT 识别的是{result.side} 爪悬空夹持的 {color} 瓶，继续水平移瓶", "carry")
        elif on_table:
            confirm(self.confirmation, f"现场核对 GPT 识别的是托盘 {result.side} 侧桌面的 {color} 瓶", "table")
        else:
            if sample.grip_failure and result.position != sample.calibration.get("position", result.position):
                raise RobotError("滑脱后目标已离开原托盘瓶位，停止重抓")
            if self.select_position is not None and not sample.grip_failure:
                self.select_position(result.position)
            confirm(self.confirmation, f"现场核对目标 {color} 和托盘瓶位 {result.position} 正确", result.position)
        return result

    def review_open(self, color, sample, arm, requirement):
        print(f"重新观测后请求 GPT 核对 {arm} 张爪条件，帧 {sample.observation.capture_seq}", flush=True)
        return self.planner.review_open(color, sample, arm, requirement)

    def __call__(self, detection, index, sample, start, previous, *, rejections=(), **context):
        tasks = self.tasks(detection)
        task = tasks[index]
        if rejections:
            print(f"目标被拒绝，{rejections[-1].error}。已更新四图，重新规划当前步骤。", flush=True)
        print(f"[{task.arm}] {task.requirement}", flush=True)
        if task.action == "lift":
            arm = task.arm
            offset = sample.offset(arm)
            dz = sample.pose(arm).pinch(offset).tcp_m[2] - start.pinch(offset).tcp_m[2]
            goal = self.lift_distance(task, detection, sample, start)
            print(f"累计抬升 {dz*100:.1f} / {goal*100:.4g} cm")
        print(f"请求 GPT 规划  帧 {sample.observation.capture_seq}  子任务 {index+1}", flush=True)
        plan = self.planner(detection, index, sample, start, previous, rejections=rejections, **context)
        print(f"GPT 预测 is_final_step={json.dumps(plan.is_final_step)}"
              + ("，抬升以实测高度为准" if task.action == "lift" else ""), flush=True)
        return plan


def run_pick(http, color, cal, calibration_dir, planner, *, confirmation: ConfirmationPolicy | None,
             checker=planner_check, resume=None, expected_position=None, session=None):
    """执行单次抓瓶。宿主可传入 session(trial) 借用当前控制权和心跳。"""
    if confirmation is None:
        confirmation = AutomaticConfirmation(lambda point: trial.review(point, planner, color))
    trial = LivePick(http, cal, resume=resume, confirmation=confirmation)

    def select_position(position):
        require(expected_position is None or position == expected_position, "识别瓶位与指定原瓶位不一致")
        require(resume is None and "position" not in trial.cal, "不能在任务中重新选择瓶位")
        trial.cal = position_calibration(calibration_dir, cal, position)

    print("确认策略", type(confirmation).__name__, flush=True)
    if isinstance(confirmation, ConfirmationFree):
        print("警告：全部人工确认直接通过，包括常驻误报、移动、夹稳、松爪和重抓。", flush=True)
    elif isinstance(confirmation, AutomaticConfirmation):
        print("自动确认会额外调用同一 GPT 模型进行视觉判断，产生额外费用。", flush=True)
    with (trial.session() if session is None else session(trial)):
        return pick_bottle(trial, color, console=trial,
                           planner=ReportPlanner(planner, select_position=select_position,
                                                 confirmation=confirmation),
                           checker=checker, resume_regrasp=trial.resume_plan,
                           resume_release=trial.resume_release, resume_carry=trial.resume_carry)


def main(argv=None, *, checker: CompletionChecker | None = None, confirmation: ConfirmationPolicy | None = None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--server", required=True, help="控制台 HOST:8088")
    parser.add_argument("--color", choices=get_args(Color), help="每次指定一种颜色")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"), help="支持四图和结构化输出的 GPT 模型")
    parser.add_argument("--calibration-dir", type=Path, default=DEFAULT_CALIBRATION_DIR,
                        help="公共和四个瓶位的标定目录，默认 grab_and_move/calibration")
    parser.add_argument("--calibration", type=Path, help="仅用于旧记录恢复或指定开度采样文件")
    parser.add_argument("--completion-mode", choices=("planner", "human"),
                        help="普通移动完成判断，默认用规划预测，human 保留 done/next")
    parser.add_argument("--confirmation-mode", choices=("human", "automatic", "free"),
                        help="抓瓶确认策略，默认 human 逐项询问，automatic 额外调用 GPT，free 跳过全部人工确认")
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument("--resume-carry", type=Path, help="操作爪已抬升且上次平移未结束，继续水平移瓶")
    recovery.add_argument("--resume-regrasp", type=Path, help="使用指定失败记录恢复操作爪桌面水平重抓")
    recovery.add_argument("--resume-release", type=Path, help="从操作爪持瓶且瓶底已由桌面支撑的松爪确认恢复")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只读控制台状态和四图，不调用模型")
    mode.add_argument("--identify", action="store_true", help="仅上传四图识别，不申请控制权")
    mode.add_argument("--record-grip", choices=SIDES, help="可选，记录夹稳开度以额外限制验收范围")
    mode.add_argument("--execute", action="store_true", help="执行一次真实抓取，默认现场逐步确认")
    args = parser.parse_args(argv)
    if args.confirmation_mode and confirmation is not None:
        parser.error("--confirmation-mode 不能与自定义确认策略同时指定")
    if (args.confirmation_mode or confirmation is not None) and not args.execute:
        parser.error("抓瓶确认策略仅用于 --execute")
    if confirmation is not None and not callable(confirmation):
        parser.error("确认策略不可调用")
    if confirmation is None and args.confirmation_mode != "automatic":
        confirmation = ConfirmationFree() if args.confirmation_mode == "free" else HumanConfirmation()
    if args.completion_mode and (not args.execute or checker is not None):
        parser.error("--completion-mode 仅用于 --execute，不能与自定义判断器同时指定")
    if checker is None:
        checker = human_check if args.completion_mode == "human" else planner_check
        completion_label = "现场 done/next" if checker is human_check else "GPT 规划预测"
    else:
        completion_label = "自定义判断器"
    resume_path = args.resume_regrasp or args.resume_release or args.resume_carry
    if resume_path and not (args.color and (args.check or args.execute)):
        parser.error("恢复需要 --color 及 --check 或 --execute")
    use_gpt = args.execute or args.identify
    if use_gpt and not (args.color and args.model):
        parser.error("需要 --color 和 --model（或 OPENAI_MODEL）")
    if args.record_grip and not (args.color and args.calibration):
        parser.error("--record-grip 需要 --color 和 --calibration")
    if args.execute and not resume_path and args.calibration:
        parser.error("新任务由 GPT 识别瓶位，请移除 --calibration，或用 --calibration-dir 指定目录")
    if args.execute and not isinstance(confirmation, HumanConfirmation) and checker is human_check:
        parser.error("非人工确认模式不能同时指定人工 done/next")
    if args.execute and isinstance(confirmation, HumanConfirmation) and not sys.stdin.isatty():
        parser.error("人工确认需要交互终端和现场值守")
    if use_gpt and not os.getenv("OPENAI_API_KEY", "").strip():
        parser.error("请在本机环境设置 OPENAI_API_KEY")
    try:
        http = PickHTTP(args.server)
        print(f"控制台 {http.host}:{http.port}", flush=True)
        resume = None
        if resume_path:
            resume = json.loads(resume_path.read_text(encoding="utf-8"))
            require(isinstance(resume, dict) and resume["server"] == f"{http.host}:{http.port}"
                    and resume["color"] == args.color, "恢复记录的设备或目标瓶不符")
            action = "carry" if args.resume_carry else "release" if args.resume_release else "regrasp"
            require(resume["action"] == action, "恢复记录与指定步骤不符")
            if args.resume_carry:
                print("从操作爪持瓶平移恢复，重新观察后规划剩余位移，不重复抓取或抬升。")
            elif args.resume_release:
                print("从桌面支撑后的操作爪松开确认恢复，不重复下降。")
            else:
                print("从操作爪桌面水平重抓恢复，跳过托盘抓取、暂放、撤离和开爪。")
        if args.record_grip:
            record_grip(http, args.calibration, args.color, args.record_grip)
            return 0
        if not use_gpt:
            _, images, status = http.capture(1)
            show_status(status, images)
            if resume is not None:
                cal = resume_calibration(args, resume)
                require(status["owned"] is False, "控制台已被占用")
                stationary(status, cal, warnings=SITE_WARNINGS, before_control=True)
                check_resume(status, resume, cal)
                print("恢复记录与当前设备状态一致，瓶子位置及现场条件仍需确认。未申请控制权。")
                return 0
            print("只读采集通过。未检查运动条件，未申请控制权。")
            return 0

        from openai import OpenAI
        print(f"本次 {args.color}，将向 {args.model} 发送四路图像，模型请求会产生费用。", flush=True)
        with OpenAI(max_retries=0, timeout=35.) as client:
            planner = gpt_pose_planner(client, args.model)
            if args.identify:
                _, images, status = http.capture(1)
                show_status(status, images)
                print("GPT 识别", asdict(planner.identify_images(args.color, images)))
                return 0
            cal = (resume_calibration(args, resume) if resume is not None else
                   load_calibration(args.calibration_dir / "common.json"))
            print("普通移动完成判断", completion_label, flush=True)
            held = run_pick(http, args.color, cal, args.calibration_dir, planner,
                            confirmation=confirmation, checker=checker, resume=resume)
            print(f"完成  {held.color}  初始瓶位 {held.initial_detection.position or '旧记录未提供'}  {held.arm} 爪 {held.opening_rad:.3f} rad")
            print("仍在持瓶，未自动放瓶或回零。现场确认稳定并复位后再测试下一瓶。")
            return 0
    except (Exception, KeyboardInterrupt) as exc:
        # SDK 的异常可能包含原请求或凭据片段。
        if args.execute and isinstance(exc.__context__, RobotError) and exc.__cause__ is None:
            print(f"此前的控制台错误  {exc.__context__}", file=sys.stderr)
        detail = "" if type(exc).__module__.startswith("openai") else str(exc)
        print(f"中止  {type(exc).__name__} {detail}", file=sys.stderr)
        if args.execute:
            print("请现场核实停稳、夹持及控制权状态，程序不会自动松爪或重发动作。", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == "__main__":
    raise SystemExit(main())
