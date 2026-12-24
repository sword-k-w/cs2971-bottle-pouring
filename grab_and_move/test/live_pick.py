"""四种颜色逐瓶真机测试。默认只读，只有 --execute 会申请控制权。"""

import argparse
from dataclasses import asdict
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
from grab_and_move.pick_check import CompletionChecker, LIFT_M, human_check
from grab_and_move.pick_gpt import EndPose, TASKS, gpt_pose_planner
from robot.errors import RobotError
from grab_and_move.test.pick_console import (
    LivePick, PickHTTP, SIDES, SITE_WARNINGS, check_resume, confirm, endpoint, grip_limits, healthy,
    opening, require, stationary,
)


def show_status(status, images):
    r = status["readings"]
    mode = (r.get("mode") or {}).get("mode", "未设置")
    print(f"控制权已占用={status['owned']}  模式={mode}（末端逆解需要 1）"
          f"  升降={r['lift']['position']:.3f} m")
    health = r["health"]
    energy = health["energy"]
    print(f"充电={energy['is_charging']}  充电方式={energy.get('battery_charging_method', '未知')}"
          f"  电源故障={energy['has_power_fault']}  活动错误数={health['health']['active_error_count']}"
          f"  急停={health['safety']['emergency_stop_active']}")
    if energy["is_charging"] is not False:
        print("当前未确认停止充电，抓瓶程序会阻止运动。")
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
    require(raw.get("color", color) == color, "标定文件的目标瓶颜色不符")
    key = arm+"_grip"
    # 仅采样。网页仍可持有控制权，运动会话的误报确认须另行进行。
    def check_sample(status):
        healthy(status, warnings=SITE_WARNINGS, before_control=True)
        require((status.get("job") or {}).get("state") not in ("pending", "running")
                and status["readings"]["health"]["execution"]["arm_state_"+arm] == "idle",
                "尚未停稳")

    check_sample(http.ready(required=(key, "health")))
    confirm(f"确认 {arm} 爪已静止夹稳 {color} 瓶身，瓶底有支撑，现场无干涉", "held")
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
    confirm(f"确认把 {color} 瓶 {arm} 爪的实测结果写入 {path}", "save")
    require(path.read_bytes() == original, "文件已被更新，取消写入")
    raw["color"] = color
    raw.setdefault("grip_range_rad", {})[arm] = bounds
    raw.setdefault("samples_rad", {})[arm] = readings
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as dest:
        json.dump(raw, dest, ensure_ascii=False, indent=2, allow_nan=False)
        dest.write("\n")
    tmp.replace(path)
    print("开度已保存。本次没有接管机器人或发送运动。")


def load_calibration(path, color):
    # 不将本地配置、控制令牌或密钥整体交给模型。
    raw = json.loads(path.read_text(encoding="utf-8"))
    require(raw.get("color", color) == color, "标定文件的目标瓶颜色不符")
    cal = {k: raw[k] for k in ("id", "lift_m", "tcp_offset_m", "neutral_origin_m", "cameras")}
    cal["grip_range_rad"] = raw.get("grip_range_rad", {})
    for key in ("left_tray_grasp_reference", "left_table_regrasp_reference",
                "left_table_regrasp_closed_reference", "left_table_lift_reference"):
        ref = raw.get(key)
        if ref is not None:
            require(ref.get("frame", "left_zero") == "left_zero", f"{key} 必须使用左臂零位系")
            cal[key] = asdict(EndPose("left_zero", tuple(ref["position_m"]), tuple(ref["rpy_deg"])))
            if key in ("left_table_regrasp_closed_reference", "left_table_lift_reference") and "opening_rad" in ref:
                value = ref["opening_rad"]
                require(finite_number(value) and 0 <= value <= 1.6, f"{key} 参考开度无效")
                cal[key]["opening_rad"] = value
    return cal


class ReportPlanner:
    def __init__(self, planner):
        self.planner = planner

    def identify(self, color, sample, *, on_table=False):
        result = self.planner.identify(color, sample, on_table=on_table)
        print("GPT 首帧识别", asdict(result), flush=True)
        if on_table:
            confirm(f"现场核对 GPT 识别的是托盘左侧桌面的 {color} 瓶", "table")
        else:
            confirm(f"现场核对目标 {color} 和托盘半区 {result.side} 正确", result.side)
        return result

    def __call__(self, detection, index, sample, start, previous, *, rejections=()):
        task = TASKS[detection.side][index]
        if rejections:
            print(f"控制台拒绝目标，{rejections[-1].error}。已更新四图，重新规划当前步骤。", flush=True)
        print(f"[{task.arm}] {task.requirement}", flush=True)
        if task.action == "lift":
            arm = task.arm
            offset = sample.offset(arm)
            dz = sample.pose(arm).pinch(offset).tcp_m[2] - start.pinch(offset).tcp_m[2]
            print(f"累计抬升 {dz*100:.1f} / {LIFT_M[arm]*100:.0f} cm")
        print(f"请求 GPT 规划  帧 {sample.observation.capture_seq}  子任务 {index+1}", flush=True)
        return self.planner(detection, index, sample, start, previous, rejections=rejections)


def main(argv=None, *, checker: CompletionChecker = human_check):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--server", required=True, help="控制台 HOST:8088")
    parser.add_argument("--color", choices=get_args(Color), help="每次指定一种颜色")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"), help="支持四图和结构化输出的 GPT 模型")
    parser.add_argument("--calibration", type=Path, help="本机实测标定 JSON")
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument("--resume-regrasp", type=Path, help="使用指定失败记录恢复左爪桌面水平重抓")
    recovery.add_argument("--resume-release", type=Path, help="从左爪持瓶且瓶底已由桌面支撑的松爪确认恢复")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只读控制台状态和四图，不调用模型")
    mode.add_argument("--identify", action="store_true", help="仅上传四图识别，不申请控制权")
    mode.add_argument("--record-grip", choices=SIDES, help="可选，记录夹稳开度以额外限制验收范围")
    mode.add_argument("--execute", action="store_true", help="现场逐步确认并执行一次真实抓取")
    args = parser.parse_args(argv)
    resume_path = args.resume_regrasp or args.resume_release
    if resume_path and not (args.color and args.calibration and (args.check or args.execute)):
        parser.error("恢复需要 --color、--calibration 及 --check 或 --execute")
    use_gpt = args.execute or args.identify
    if use_gpt and not (args.color and args.model):
        parser.error("需要 --color 和 --model（或 OPENAI_MODEL）")
    if args.record_grip and not (args.color and args.calibration):
        parser.error("--record-grip 需要 --color 和 --calibration")
    if args.execute and not args.calibration:
        parser.error("--execute 需要 --calibration 指向实测标定")
    if args.execute and not sys.stdin.isatty():
        parser.error("真机执行需要交互终端和现场值守")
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
            require(resume["action"] == ("release" if args.resume_release else "regrasp"),
                    "恢复记录与指定步骤不符")
            if args.resume_release:
                print("从桌面支撑后的左爪松开确认恢复，不重复下降。")
            else:
                print("从左爪桌面水平重抓恢复，跳过托盘抓取、暂放、撤离和开爪。")
        if args.record_grip:
            record_grip(http, args.calibration, args.color, args.record_grip)
            return 0
        if not use_gpt:
            _, images, status = http.capture(1)
            show_status(status, images)
            if resume is not None:
                cal = load_calibration(args.calibration, args.color)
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
            trial = LivePick(http, load_calibration(args.calibration, args.color), resume=resume)
            with trial.session():
                held = pick_bottle(trial, args.color, console=trial, planner=ReportPlanner(planner),
                                   checker=checker, resume_regrasp=trial.resume_plan,
                                   resume_release=trial.resume_release)
            print(f"完成  {held.color}  初始半区 {held.initial_detection.side}  左爪 {held.opening_rad:.3f} rad")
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
