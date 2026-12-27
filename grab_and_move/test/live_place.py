"""在托盘 1 前将左爪持有的瓶子放回原位。默认仅预览，--check 只读，--execute 才接管。"""

import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep
from typing import get_args

from controller.types import Color
from grab_and_move import (AutomaticConfirmation, ConfirmationFree, GPTPlacePlanner,
                           HumanConfirmation, PlaceTarget, place_bottle)
from grab_and_move.console_feedback import CarryMonitor, finite_number, holding_opening
from grab_and_move.pick_check import human_check, planner_check
from grab_and_move.pick_confirmation import confirm
from grab_and_move.pick_gpt import POSITION_SIDES, tray_side
from grab_and_move.place import original_target
from grab_and_move.place_gpt import TASKS, references
from grab_and_move.prepare_pour import joint_degrees
from grab_and_move.test.live_pick import (DEFAULT_CALIBRATION_DIR, ReportPlanner, load_calibration,
                                          position_calibration, show_status)
from grab_and_move.test.pick_console import (LivePick, PickHTTP, SIDES, SITE_WARNINGS, grip_limits,
                                             opening, require, stationary)
from robot.errors import RobotTimeout


def check_start(status):
    r = status["readings"]
    require(abs(r["lift"]["position"]-.4) <= .005, "移动结束后升降高度应为 40 cm")
    for side in SIDES:
        require(max(map(abs, joint_degrees(status, side))) <= 3., f"{side} 臂未回零")
    require(holding_opening(opening(status, "left"), "left", status)
            and r["health"]["execution"].get("is_holding_object") is not False, "左爪未确认持瓶")
    require(any(abs(opening(status, "right")-limit) <= .04 for limit in grip_limits(status, "right")),
            "右爪应空载且处于全开或闭合位")


class LivePlace(LivePick):
    placing = True

    def __init__(self, http, cal, *, confirmation, carry: CarryMonitor | None = None):
        super().__init__(http, cal, confirmation=confirmation)
        self.carry = carry
        self.opened = set()
        self.closed_empty = set()
        self.placed = False

    def _check_initial(self, status):
        check_start(status)

    def _begin(self, status):
        check_start(status)
        confirm(self.confirmation, "确认已在托盘 1 前完成移动，左爪持瓶，右爪空载，现场有人值守急停", "start")
        self.held["left"] = opening(status, "left")
        if self.carry is not None:
            self.carry.hand_to_place(status)

    def _require_empty(self, status, arm):
        # 放瓶交接的整机持物信号来自左爪，不能套用抓瓶滑脱后的双爪空载检查。
        require(arm == "right" and set(self.held) == {"left"}
                and abs(opening(status, arm)-grip_limits(status, arm)[0]) <= .04,
                "右爪空闭状态已变化，禁止重新接瓶")

    def _check_held(self, status):
        super()._check_held(status)
        if self.carry is not None and "left" in self.held:
            self.carry.console(status)
        if self.placed:
            require(not self.held and status["readings"]["health"]["execution"].get("is_holding_object") is not True,
                    "撤离后仍有持物反馈")
        for arm in self.closed_empty:
            require(abs(opening(status, arm)-grip_limits(status, arm)[0]) <= .04,
                    f"{arm} 空爪未保持闭合")
        if self.retry_empty_arm:
            self._require_empty(status, self.retry_empty_arm)
        for arm in self.opened:
            require(abs(opening(status, arm)-grip_limits(status, arm)[1]) <= .04,
                    f"{arm} 爪未保持张开，禁止继续")

    def confirm_scene(self, arm, checkpoint, requirement, sample):
        if checkpoint == "handoff_retry":
            print(requirement, flush=True)
        confirm(self.confirmation, requirement, checkpoint, arm=arm)
        if checkpoint == "placed":
            require(arm == tray_side(self.cal["position"]) and arm in self.opened, "未确认放瓶爪张开")
            self.placed = True
        self._fresh(sample)

    def release_and_wait(self, arm, site, requirement, sample):
        expected = {"table": {"left"}, "handoff": {"left", "right"}, "tray": {arm}}
        release_arm = tray_side(self.cal["position"]) if site == "tray" else "left"
        require(arm == release_arm and arm in self.held and set(self.held) == expected[site],
                "持瓶状态不允许松爪")
        super().grip_and_wait(arm, "open", sample, release_requirement=requirement, release_site=site)
        if arm == "left":
            self.carry = None  # Deliberate release ends this continuous hold.
        self.opened.add(arm)

    def _retraction_context(self, arm):
        if self.placed:
            require(not self.held and arm == tray_side(self.cal["position"]), "放瓶后仅允许收回放瓶臂")
            return "瓶子已放稳，双爪空载"
        require(arm == "left" and set(self.held) == {"right"}, "交接后须确认右爪独立持瓶才能收回左臂")
        return "右爪独立夹稳直立瓶"

    def _confirm_empty_close(self, arm):
        side = "左" if arm == "left" else "右"
        confirm(self.confirmation, f"确认{self._retraction_context(arm)}，{side}臂已撤离，两指间及闭合路径净空，允许原地闭合空载{side}爪",
                "close_empty", arm=arm)

    def grip_and_wait(self, arm, action, sample):
        require(arm not in self.held and action in ("open", "close", "close_empty"), "禁止直接操作持瓶爪")
        if action in ("close", "close_empty"):
            require(arm in self.opened, "未张爪，不能闭合")
            self.opened.remove(arm)
        super().grip_and_wait(arm, action, sample)
        if action == "open":
            self.opened.add(arm)
        elif action == "close_empty":
            self.closed_empty.add(arm)

    def joint_home_and_wait(self, arm, sample):
        side = "左" if arm == "left" else "右"
        require(arm in self.closed_empty, f"回零前须确认空载{side}爪已闭合")
        confirm(self.confirmation, f"确认{self._retraction_context(arm)}，{side}爪已空闭，{side}臂六关节回零全程有净空",
                "joint_home", arm=arm)
        before = self._fresh(sample)
        previous = before.get("job") or {}
        require(previous.get("state") not in ("failed", "cancelled") and not previous.get("error"),
                f"空载{side}爪闭合后控制台任务异常，禁止回零")
        previous_id = previous.get("id")
        job_id = self.http.joint_home(arm)
        deadline = monotonic()+50.
        while monotonic() < deadline:
            sleep(.2)
            status = self._action_status(deadline, job_id=job_id)
            job = status.get("job") or {}
            job_id = job_id or job.get("id")
            require(job_id and job_id != previous_id and job.get("id") == job_id and job.get("kind") == "joints",
                    f"{side}臂回零任务未确认或被替换")
            require(job.get("state") in ("pending", "running", "succeeded") and not job.get("error"),
                    f"{side}臂回零失败 {job.get('error') or job.get('state')}")
            if job["state"] != "succeeded" or status.get("arm_poll_paused"):
                continue
            finished = job.get("finished", before["time"])
            stamp = status["reading_times"].get(arm+"_joints")
            require(finite_number(finished), f"{side}臂回零完成时间无效")
            if (not finite_number(stamp) or stamp <= before["time"] or stamp < finished
                    or status["readings"]["health"]["execution"]["arm_state_"+arm] != "idle"):
                continue
            error = max(map(abs, joint_degrees(status, arm)))
            require(error <= 3., f"{side}臂回零后最大关节偏差 {error:.2f}°，超过 3°")
            print(f"{side}臂关节回零完成，最大偏差 {error:.2f}°", flush=True)
            return
        raise RobotTimeout(f"{side}臂回零任务或关节反馈超时")


class ReportPlacePlanner(ReportPlanner):
    tasks = TASKS


def run_place(http, held, cal, planner, *, confirmation=HumanConfirmation(), checker=planner_check):
    target = original_target(held)
    references(cal, target)
    if confirmation is None:
        confirmation = AutomaticConfirmation(lambda point: trial.review(point, planner, target.target_color))
    elif isinstance(confirmation, ConfirmationFree):
        print("警告：free 跳过全部人工及 GPT 检查点确认，包括常驻误报、夹稳、交接、瓶底支撑和松爪。"
              "仍执行 GPT 运动规划和本地反馈检查，请现场值守急停。", flush=True)
    trial = LivePlace(http, cal, confirmation=confirmation)
    with trial.session():
        place_bottle(trial, target, console=trial, planner=ReportPlacePlanner(planner), checker=checker)


def read_target(path, server):
    log = json.loads(path.read_text(encoding="utf-8"))
    require(log.get("direction") == "outbound", "需要去程 outbound 日志")
    if server:
        require(PickHTTP(log["server"]).host == PickHTTP(server).host, "去程记录的机器人与当前设备不符")
    picks = [s for s in log["steps"] if s.get("trial") == "pick"]
    require(len(picks) == 1 and picks[0].get("ok") is True and picks[0]["color"] == log["color"],
            "去程日志缺少唯一成功且颜色一致的抓瓶记录")
    if log.get("ok") is not True:
        print("去程日志仅确认抓取成功，未记录全程成功。请核实当前瓶子与该记录一致且已完成持瓶回程。")
    return PlaceTarget(log["color"], picks[0]["position"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--outbound-log", type=Path, help="同一瓶的 live_trip outbound 日志")
    source.add_argument("--position", choices=POSITION_SIDES, help="抓取时记录的原瓶位")
    parser.add_argument("--color", choices=get_args(Color), help="与 --position 同时使用")
    parser.add_argument("--server", help="机器人 HOST 或 HOST:8088")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument("--calibration-dir", type=Path, default=DEFAULT_CALIBRATION_DIR)
    parser.add_argument("--completion-mode", choices=("planner", "human"), default="planner")
    parser.add_argument("--confirmation-mode", choices=("human", "automatic", "free"), default="human",
                        help="默认 human 逐项询问，automatic 由 GPT 确认，free 跳过所有确认（含支撑和松爪）")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只读检查四图、标定和起始状态")
    mode.add_argument("--execute", action="store_true", help="在有人值守急停时执行单次放瓶")
    args = parser.parse_args(argv)
    if bool(args.position) != bool(args.color):
        parser.error("--position 和 --color 须同时使用，或单独提供 --outbound-log")
    if (args.execute or args.check) and not args.server:
        parser.error("只读检查或执行需要 --server")
    if args.confirmation_mode == "free" and not args.execute:
        parser.error("--confirmation-mode free 仅用于 --execute")
    if args.execute:
        if not args.model or not os.getenv("OPENAI_API_KEY", "").strip():
            parser.error("需要 OPENAI_API_KEY 和 --model 或 OPENAI_MODEL")
        if args.confirmation_mode != "human" and args.completion_mode == "human":
            parser.error("非人工确认模式不能同时指定 --completion-mode human")
        if args.confirmation_mode == "human" and not sys.stdin.isatty():
            parser.error("人工确认需要交互终端和现场值守")
    try:
        target = (read_target(args.outbound_log, args.server) if args.outbound_log
                  else PlaceTarget(args.color, args.position))
        common = load_calibration(args.calibration_dir / "common.json")
        cal = position_calibration(args.calibration_dir, common, target.position)
        references(cal, target)
        print(f"放回 {target.target_color} → {target.position}")
        for i, task in enumerate(TASKS[target.side], 1):
            print(f"{i:2} [{task.arm}] {task.requirement}")
        if not (args.check or args.execute):
            print("仅预览，未连接设备。")
            return 0
        http = PickHTTP(args.server)
        if args.check:
            _, images, status = http.capture(1)
            show_status(status, images)
            require(status["owned"] is False, "控制台已被占用")
            stationary(status, cal, warnings=SITE_WARNINGS, before_control=True)
            check_start(status)
            print("只读检查通过，未申请控制权。瓶色、原位空闲和支撑情况须另行核实。")
            return 0
        from openai import OpenAI
        print(f"将向 {args.model} 发送四图，产生 API 费用。确认策略 {args.confirmation_mode}", flush=True)
        confirmation = {"human": HumanConfirmation(), "automatic": None,
                        "free": ConfirmationFree()}[args.confirmation_mode]
        with OpenAI(max_retries=0, timeout=35.) as client:
            run_place(http, target, cal, GPTPlacePlanner(client, args.model),
                      confirmation=confirmation,
                      checker=human_check if args.completion_mode == "human" else planner_check)
        print("已放回原瓶位并撤离，放瓶侧空爪已闭合，手臂已关节回零。")
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        detail = "" if type(exc).__module__.startswith("openai") else str(exc)
        print(f"放瓶中止  {type(exc).__name__} {detail}", file=sys.stderr)
        if args.execute:
            print("请现场核实停稳、夹持和控制权状态。不会补发动作或自动松爪。", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == "__main__":
    raise SystemExit(main())
