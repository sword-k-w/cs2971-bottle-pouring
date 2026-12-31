"""Verify a stopped shared-session drive before opening a new controller session."""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from grab_and_move import HeldBottle, load_standard_route
from grab_and_move.console_feedback import CarryMonitor, holding_opening
from grab_and_move.pick_gpt import BottleDetection
from grab_and_move.route_execution import Checkpoint
from grab_and_move.test import live_compare, live_trip
from grab_and_move.test.pick_console import opening
from grab_and_move.test.route_recovery import remaining_motion, resume_position, shared_drive_checkpoint
from robot.errors import RobotError

from .adapters.bottle_transfer import validate_pick
from .types import PourResult, Task

if TYPE_CHECKING:
    from .live_runner import LiveConfig


@dataclass(frozen=True)
class DriveResume:
    run_id: str
    route: str
    checkpoint: Checkpoint
    held: HeldBottle
    seen_contact: bool
    pour: PourResult | None

    def bind(self, session_id):
        return replace(self.held, session_id=session_id)

    def check_feedback(self, state):
        arm = self.held.arm
        other = "right" if arm == "left" else "left"
        grip = state.grippers[arm]
        # X1 copies a single robot-wide contact flag to both grippers. Only
        # the individual openings distinguish which arm holds the bottle.
        if (not holding_opening(grip.opening_rad, arm) or abs(grip.opening_rad-self.held.opening_rad) > .04
                or grip.contact == "NONE" or (self.seen_contact and grip.contact != "CANDIDATE")
                or holding_opening(state.grippers[other].opening_rad, other)):
            raise RobotError("续跑时 SDK 双爪反馈与原持瓶记录不符")

    def check_pose(self, console, carry: CarryMonitor):
        console.arm = self.held.arm
        console.resume_opening = self.held.opening_rad
        console.start_carry()
        live_trip.check_carry_pose(console, for_drive=True)
        status = console.ready(required=("health", "left_grip", "right_grip"))
        sides = [s for s in ("left", "right") if holding_opening(opening(status, s), s, status)]
        if (sides != [console.arm] or status.get("owned") is not False
                or (status.get("job") or {}).get("state") in ("running", "pending")
                or abs(opening(status, console.arm) - self.held.opening_rad) > .04):
            raise RobotError("续跑持瓶侧、开度或控制权与断点不符")
        carry.start(status)

    def preview(self, config: "LiveConfig"):
        console = live_trip.TripConsole(config.server)
        console.port = config.console_port
        console.contact_seen = self.seen_contact
        carry = CarryMonitor(self.held.arm)
        if self.seen_contact:
            carry.contact(True)
        self.check_pose(console, carry)
        log = dict(start=monotonic(), samples=[])
        with live_compare.sdk_transport(console, lambda: None, server=config.server) as base:
            live_compare.route_probe(console, base, log)
        route = load_standard_route(self.route)
        current = resume_position(route, self.checkpoint, log["samples"])
        detail = ("仅复核到点停稳" if current.settle_only else
                  remaining_motion(route.stages[current.stage-1], current.pose, current.progress_m))
        print(f"连续 3 帧符合阶段 {current.stage} 要求，{detail}。未申请控制权。")
        return replace(self, seen_contact=carry.seen_contact or console.contact_seen)


def _records(path):
    # Only consecutive attempts in the same append-only timeline can form a chain.
    runs = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "start":
                if not row.get("resume_run_id"):
                    runs.clear()
                runs.append([row])
            elif not runs or row["run_id"] != runs[-1][0]["run_id"] or runs[-1][-1]["kind"] == "result":
                raise ValueError("日志混入其他任务或缺少启动记录")
            elif row["kind"] in ("route_feedback", "result", "route_log_error"):
                runs[-1].append(row)
    if not runs:
        raise ValueError("没有总控任务记录")
    return runs


def read_resume(path: Path, config: "LiveConfig", task: Task, *, position, scenario, source) -> DriveResume:
    previous = None
    seen = set()
    for rows in _records(path):
        start, end = rows[0], rows[-1]
        if (not all(row["mode"] == "live" for row in rows) or not start["run_id"]
                or start["run_id"] in seen or end["kind"] != "result"
                or start.get("resume_run_id") != (previous.run_id if previous else None)
                or start.get("server") != config.server or start.get("console_port") != config.console_port
                or start["calibration_id"] != config.runtime.calibration_id or start["site_module"] != config.site_module
                or start["task"] != asdict(task) or end["task"] != asdict(task)
                or start["scenario"] != scenario or end["scenario"] != scenario
                or start["volume_source"] != source or end["volume_source"] != source
                or start["manual_pour"] is not (source == "manual") or end["manual_pour"] is not (source == "manual")
                or start["expected_position"] not in (None, position)):
            raise ValueError("需要新版同机、同任务、同模式且完整的总控日志")
        seen.add(start["run_id"])
        route = end.get("failed_step")
        if (route not in ("to_tray_2", "return_home") or end["completed"] is not False
                or end["failed_at"] != ("GRASPING" if route == "to_tray_2" else "RETURNING")
                or end.get("rejected_hold") or (end.get("stop") or {}).get("reason") != "route_failed"
                or end.get("route_stopped") is not True or end.get("route_released") is not True
                or not end.get("session_id")):
            raise ValueError("最后一次任务未在已停稳、已释放的持瓶行驶阶段中断")
        expected = [route]
        if route == "return_home" and (not previous or previous.route == "to_tray_2"):
            expected.insert(0, "to_tray_2")
        if ([r.get("route") for r in rows[1:-1]] != expected or
                any(r["ok"] is not True for r in rows[1:-2]) or
                (previous and previous.route == "return_home" and route != previous.route)):
            raise ValueError("路线顺序或续跑日志链不匹配")
        row = rows[-2]
        if ("drive" not in row or row["ok"] is not False or not isinstance(end.get("error"), str)
                or row.get("stopped") is not True or row.get("released") is not True):
            raise ValueError("缺少行驶断点，不能从旧摘要推断运动应答")
        data = dict(row["held"])
        detection = BottleDetection(**data.pop("initial_detection"))
        held = HeldBottle(**data, initial_detection=detection)
        if (validate_pick(held, end["session_id"], task.color) != position
                or not holding_opening(held.opening_rad, held.arm) or type(row["seen_contact"]) is not bool
                or (previous and (previous.bind(held.session_id) != held
                                  or previous.seen_contact and not row["seen_contact"]))):
            raise ValueError("原瓶位、持瓶臂或夹持记录不一致")
        prior = previous if previous and previous.route == route else None
        checkpoint = shared_drive_checkpoint(row["drive"], config.server, route, end["error"],
                                             previous=prior.checkpoint if prior else None)
        pour = PourResult(**end["pour"]) if end.get("pour") is not None else None
        if route == "return_home" and source != "manual":
            if (not pour or pour.target_ml != task.target_ml or not pour.attempts
                    or pour.success != (pour.measured_ml == task.target_ml)
                    or not (pour.success or pour.issue) or (prior and prior.pour != pour)):
                raise ValueError("缺少已完成倒液的原始结果")
        elif pour is not None:
            raise ValueError("断点的倒液结果与阶段不符")
        previous = DriveResume(start["run_id"], route, checkpoint, held, row["seen_contact"], pour)
    return previous
