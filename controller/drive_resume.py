"""Verify a shared-session drive or pre-pour alignment checkpoint."""

import json
from dataclasses import asdict, dataclass, replace
from math import radians
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Literal

from grab_and_move import BaseGoal, ConfirmationFree, HeldBottle, load_standard_route
from grab_and_move.console_feedback import CarryMonitor, finite_number, holding_opening
from grab_and_move.pick_gpt import BottleDetection
from grab_and_move.prepare_pour import pour_targets
from grab_and_move.route_execution import Checkpoint, verify_still
from grab_and_move.test import live_compare, live_pivot, live_trip
from grab_and_move.test.live_round_trip import JOINT_TOL_DEG
from grab_and_move.test.pick_console import PickHTTP, opening
from grab_and_move.test.route_recovery import (LEGACY_MAP_ERROR, LEGACY_RESUME_MOVING, REACQUIRE_FAILED,
                                               remaining_motion, resume_position, shared_drive_checkpoint)
from robot.errors import MapStreamUnavailable, RobotError

from .adapters.bottle_transfer import validate_pick
from .diagnostics import stop_request
from .types import PourResult, Task, volume_status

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
    arrived: bool = False
    approach: bool = False
    reacquire_failed: bool = False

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

    def check_pose(self, console, carry: CarryMonitor, server, *, verified_warnings=()):
        console.arm = self.held.arm
        console.resume_opening = self.held.opening_rad
        console.start_carry()
        if self.approach:
            console.stationary()
            warnings = live_pivot.precheck(
                PickHTTP(server, console_port=console.port), live_pivot.calibration(live_pivot.DEFAULT_CAL),
                prepared=True, side=console.arm, confirmation=ConfirmationFree(), carry=carry,
            )
            if not warnings <= set(verified_warnings):
                raise RobotError("未经核实的组件告警")
        else:
            live_trip.check_carry_pose(console, for_drive=True, mode_server=server)
        status = console.ready(required=("health", "left_grip", "right_grip"))
        if self.approach and (status.get("job") or {}).get("kind") != "joints":
            raise RobotError("无法确认仍处于倒液准备位，禁止重放粗调动作")
        sides = [s for s in ("left", "right") if holding_opening(opening(status, s), s, status)]
        if (sides != [console.arm] or status.get("owned") is not False
                or (status.get("job") or {}).get("state") in ("running", "pending")
                or abs(opening(status, console.arm) - self.held.opening_rad) > .04):
            raise RobotError("续跑持瓶侧、开度或控制权与断点不符")
        carry.start(status)

    def probe_position(self, console, server, log, *, auto_localize=False):
        with live_compare.sdk_transport(console, lambda: None, server=server) as base:
            live_compare.route_probe(console, base, log, auto_localize=auto_localize)
        current = resume_position(load_standard_route(self.route, arm=self.held.arm), self.checkpoint, log["samples"])
        if self.reacquire_failed:
            # This handoff has no final lease/stop acknowledgement. Do not
            # accept a different point on the same long stage as a restart.
            for frame in log["samples"]:
                verify_still(BaseGoal(*frame["pose"]), self.checkpoint.pose)
        return current

    def preview(self, config: "LiveConfig", *, phase: Literal["check", "before_confirm", "confirmed"] = "check"):
        console = live_trip.TripConsole(config.server)
        console.port = config.console_port
        console.contact_seen = self.seen_contact
        carry = CarryMonitor(self.held.arm)
        if self.seen_contact:
            carry.contact(True)
        self.check_pose(console, carry, config.server, verified_warnings=config.verified_warnings)
        log = dict(start=monotonic(), samples=[])
        try:
            auto_localize = phase == "confirmed" and not self.reacquire_failed
            current = self.probe_position(console, config.server, log, auto_localize=auto_localize)
        except MapStreamUnavailable:
            if self.reacquire_failed or phase != "before_confirm" or any("pose" in row for row in log["samples"]):
                raise
            print("暂未收到地图位姿，尚未核实断点位置，未申请控制权。")
            return replace(self, seen_contact=carry.seen_contact or console.contact_seen)
        if self.reacquire_failed or log.get("localization_restart"):
            self.check_pose(console, carry, config.server, verified_warnings=config.verified_warnings)
        if self.approach:
            detail = "倒液准备位复核通过，将重新采图进行视觉粗调"
        elif self.arrived:
            detail = "终点已验收，复核通过后直接执行移动结束摆姿"
        elif current.settle_only:
            detail = "仅复核到点停稳"
        else:
            stage = load_standard_route(self.route, arm=self.held.arm).stages[current.stage-1]
            detail = remaining_motion(stage, current.pose, current.progress_m)
        control = "已启动定位并释放控制权" if log.get("localization_restart") else "未申请控制权"
        print(f"连续 3 帧符合阶段 {current.stage} 要求，{detail}。{control}。")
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
                rows, samples = [row], []
                runs.append((rows, samples))
                aligning = False
            elif not runs or row["run_id"] != rows[0]["run_id"] or rows[-1]["kind"] == "result":
                raise ValueError("日志混入其他任务或缺少启动记录")
            elif row["kind"] in ("route_feedback", "result", "route_log_error"):
                rows.append(row)
            elif row["kind"] == "event" and row.get("progress") == "approach":
                aligning = True
            elif aligning and row["kind"] == "sample":
                samples.append(row)
    if not runs:
        raise ValueError("没有总控任务记录")
    return runs


def _read_held(row, end, task, position, previous):
    data = dict(row["held"])
    detection = BottleDetection(**data.pop("initial_detection"))
    held = HeldBottle(**data, initial_detection=detection)
    if (validate_pick(held, end["session_id"], task.color) != position
            or not holding_opening(held.opening_rad, held.arm) or type(row["seen_contact"]) is not bool
            or (previous and (previous.bind(held.session_id) != held
                              or previous.seen_contact and not row["seen_contact"]))):
        raise ValueError("原瓶位、持瓶臂或夹持记录不一致")
    return held, row["seen_contact"]


def _check_alignment_samples(samples, end, held, seen_contact):
    """Accept only a model wait at the prepared pose, never an interrupted arm command."""
    arm = held.arm
    other = "right" if arm == "left" else "left"
    targets = pour_targets(arm)
    if len(samples) < 2 or samples[-1].get("stop_reason") != "module_stop":
        raise ValueError("缺少视觉粗调等待期间的反馈或最终停止记录")
    for i, sample in enumerate(samples):
        status = sample["status"]
        feedback = sample["feedback"]
        final = i == len(samples) - 1
        if (sample["session_id"] != end["session_id"] or sample.get("rejections")
                or not feedback or feedback["health"] != "OK"
                or (final and status["motion"] != "FAULT")
                or (not final and (status["motion"] != "VALIDATING" or status["phase"] != "grasp"
                                   or status["device"] != arm + "_arm"
                                   or status["request_id"] != end["stop"]["request_id"]))):
            raise ValueError("无法确认粗调仅在等待模型，禁止重放动作")
        grip = feedback["grippers"][arm]
        if (not holding_opening(grip["opening_rad"], arm)
                or abs(grip["opening_rad"] - held.opening_rad) > .04
                or holding_opening(feedback["grippers"][other]["opening_rad"], other)
                or grip["contact"] not in ("UNKNOWN", "CANDIDATE")
                or (seen_contact and grip["contact"] != "CANDIDATE")):
            raise ValueError("粗调期间持瓶反馈异常")
        seen_contact |= grip["contact"] == "CANDIDATE"
        height = feedback["lift"]["height_m"]
        if not finite_number(height) or abs(height - .40) > .005:
            raise ValueError("粗调中断时升降高度不符")
        for side, target in targets.items():
            joints = feedback["arms"][side]["positions_rad"]
            first = samples[0]["feedback"]["arms"][side]["positions_rad"]
            if any(not finite_number(q) or abs(q - radians(t)) > radians(JOINT_TOL_DEG)
                   or abs(q - initial) > radians(.5)
                   for q, t, initial in zip(joints, target, first, strict=True)):
                raise ValueError("粗调期间双臂已偏离准备姿态")
    return seen_contact


def _alignment_resume(rows, samples, previous, task, position):
    start, end = rows[0], rows[-1]
    stop = end.get("stop") or {}
    events = end.get("events", [])
    progress = [event["progress"] for event in events if event.get("progress")]
    if (len(rows) != 3 or end["failed_at"] != "GRASPING" or end["completed"] is not False
            or end.get("error") not in ("Request timed out.", "Connection error.")
            or not end.get("session_id") or end.get("rejected_hold")
            or any(end.get(k) is not None for k in ("ready", "before_pour", "after_pour", "pour", "reset"))
            or any(e["state"] not in ("IDLE", "INITIALIZING", "GRASPING", "ERROR") for e in events)
            or progress[-2:] != ["observe_hold", "approach"] or progress.count("approach") != 1
            or f"picked position={position}" not in progress
            or stop.get("reason") != "module_stop" or stop.get("scope") != "robot"
            or stop.get("session_id") != end["session_id"] or not stop.get("request_id")
            or stop.get("request_status") != "sent"):
        raise ValueError("仅支持倒液前在准备位等待 GPT 超时或连接失败的视觉粗调断点")
    row = rows[1]
    if (row["kind"] != "route_feedback" or row.get("route") != "to_tray_2"
            or not all(row.get(key) is True for key in ("ok", "stopped", "released"))
            or (previous and previous.route != "to_tray_2")
            or (not (previous and previous.approach) and "prepare_pour_pose" not in progress)):
        raise ValueError("缺少已完成的去程或倒液准备记录")
    if "held" in row:
        held, seen_contact = _read_held(row, end, task, position, previous)
    elif previous and row.get("arrival_recheck") and "seen_contact" not in row:
        # Older successful arrival-only records omitted the bottle, but their
        # parent run already verified the exact slot, arm and grasp.
        held, seen_contact = previous.bind(end["session_id"]), previous.seen_contact
    else:
        raise ValueError("缺少可追溯的原始持瓶记录")
    route = load_standard_route("to_tray_2", arm=held.arm)
    # Only the goal is admissible. This checkpoint is never used to generate velocity.
    checkpoint = Checkpoint(len(route.stages), route.goal, 0., settle_only=True)
    if row.get("arrival_recheck"):
        if (not previous or not previous.arrived or row.get("stop_probe_ok") is not True
                or row.get("sample_count") != 0):
            raise ValueError("缺少去程终点复核记录")
        checkpoint = resume_position(route, previous.checkpoint, row["precheck"]["samples"])
    elif previous and previous.arrived:
        raise ValueError("已验收去程后不应再次行驶")
    seen_contact = _check_alignment_samples(samples, end, held, seen_contact)
    return DriveResume(start["run_id"], "to_tray_2", checkpoint, held, seen_contact, None,
                       arrived=True, approach=True)


def _check_reacquire_result(row, end):
    """Recognize only a failed POST between a verified retry probe and motion."""
    stop = end["stop"]
    drive = row["drive"]
    if (row.get("kind") != "route_feedback" or stop.get("reason") != "route_failed"
            or stop.get("scope") != "robot" or stop.get("session_id") != end["session_id"]
            or stop.get("request_status") != "no_lease" or stop_request(stop) != "no_lease"
            or not stop.get("request_id")
            or stop.get("confirmed") is not False
            or any(row.get(k) or drive.get(k) for k in
                   ("trial_error", "stop_error", "release_error", "recheck_error", "arrival_recheck"))
            or any(row.get(k) != drive.get(k) for k in
                   ("start", "map_interruptions", "read_interruptions", "precheck"))):
        raise ValueError("无法确认故障发生在停车释放后的重新接管阶段")


def read_resume(path: Path, config: "LiveConfig", task: Task, *, position, scenario, source) -> DriveResume:
    previous = None
    seen = set()
    for rows, samples in _records(path):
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
        if route == "approach":
            previous = _alignment_resume(rows, samples, previous, task, position)
            continue
        if previous and previous.approach and route == "to_tray_2":
            raise ValueError("视觉粗调断点不能回退到持瓶去程")
        stop = end.get("stop") or {}
        reacquire_failed = end.get("error") == REACQUIRE_FAILED
        expected_stop_flags = not reacquire_failed
        feedback_failed = stop.get("reason") == "feedback_failed"
        if feedback_failed and (stop.get("session_id") != end.get("session_id")
                                or stop.get("scope") != "robot" or stop.get("request_status") != "no_lease"):
            raise ValueError("反馈异常未能确认发生在已释放控制权的交接期间")
        if (route not in ("to_tray_2", "return_home") or end["completed"] is not False
                or end["failed_at"] != ("GRASPING" if route == "to_tray_2" else "RETURNING")
                or end.get("rejected_hold") or stop.get("reason") not in ("route_failed", "feedback_failed")
                or end.get("route_stopped") is not expected_stop_flags
                or end.get("route_released") is not expected_stop_flags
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
                or not isinstance(row["drive"].get("samples"), list)
                or row.get("sample_count") != len(row["drive"]["samples"])
                or row.get("stopped") is not expected_stop_flags or row.get("released") is not expected_stop_flags):
            raise ValueError("缺少行驶断点，不能从旧摘要推断运动应答")
        if reacquire_failed:
            _check_reacquire_result(row, end)
        if end["error"] in ("阶段超时", LEGACY_MAP_ERROR, LEGACY_RESUME_MOVING) and (
                row.get("trial_error") != row["drive"].get("trial_error")
                or row.get("stop_error") or row.get("release_error") or row.get("recheck_error")):
            raise ValueError(f"{end['error']}的路线摘要与行驶或停车记录不符")
        held, seen_contact = _read_held(row, end, task, position, previous)
        prior = previous if previous and previous.route == route else None
        checkpoint, arrived = shared_drive_checkpoint(
            row["drive"], config.server, route, end["error"], arm=held.arm,
            previous=prior.checkpoint if prior else None, feedback_failed=feedback_failed,
            already_arrived=bool(prior and prior.arrived),
        )
        pour = PourResult(**end["pour"]) if end.get("pour") is not None else None
        if route == "return_home" and source != "manual":
            if (not pour or pour.target_ml != task.target_ml or not pour.attempts
                    or pour.success != (volume_status(task.target_ml, pour.measured_ml) == "reached")
                    or not (pour.success or pour.issue) or (prior and prior.pour != pour)):
                raise ValueError("缺少已完成倒液的原始结果")
        elif pour is not None:
            raise ValueError("断点的倒液结果与阶段不符")
        previous = DriveResume(start["run_id"], route, checkpoint, held, seen_contact, pour, arrived,
                               reacquire_failed=reacquire_failed)
    return previous
