"""One operator-supervised X1 task with site-owned kinematics and transfer hooks."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import partial
from importlib import import_module
from math import isfinite
from pathlib import Path
from threading import TIMEOUT_MAX
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from urllib.parse import urlsplit

from robot.feedback import RobotFeedback, hold_feedback
from robot.interfaces import Robot
from robot.supervision import SupervisionLimits, SupervisionPolicy
from robot.x1_offline import AdapterLimits, PinchPose
from robot.x1_runtime import InverseKinematics, X1Runtime, X1RuntimeConfig
from robot.x1_sdk import X1SdkConnection

from .adapters.live import (
    GraspFactory,
    HoldFactory,
    PourFactory,
    ResetFactory,
    build_live_controller,
)
from .adapters.round_trip import RoundTrip
from .adapters.volume import ManualVolumeReader
from .diagnostics import failure_text
from .interfaces import VolumeReader
from .live_status import LiveOutput, ReportingReader
from .monitor import monitor_progress
from .records import result_record, stop_record
from .state_machine import Operator, TaskLog, TaskResult, TaskState, _error_message, _stop_failure
from .types import ResetResult, Scenario, Task

if TYPE_CHECKING:
    from .drive_resume import DriveResume


@dataclass(frozen=True)
class LiveBindings:
    """Return from the trusted local site's build_bindings(task, progress) function."""

    pinch_pose: PinchPose
    ik: InverseKinematics
    grasp_factory: GraspFactory
    hold_factory: HoldFactory
    reset_factory: ResetFactory
    pour_factory: PourFactory | None = None
    confirm_no_flow: Callable[[], bool] | None = None
    check_load: Callable[[RobotFeedback], None] | None = None
    resume_return: Callable[[Robot], None] | None = None

    @classmethod
    def round_trip(cls, *, pinch_pose: PinchPose, ik: InverseKinematics, trip: RoundTrip,
                   hold_factory: HoldFactory, pour_factory: PourFactory,
                   confirm_no_flow: Callable[[], bool] | None = None,
                   check_load: Callable[[RobotFeedback], None] | None = None) -> LiveBindings:
        """Require an explicit pour implementation for the two-tray assembly."""
        if not callable(pour_factory):
            raise TypeError("Missing round trip pour_factory")
        transfer = trip.transfer()
        return cls(pinch_pose, ik, transfer.grasp_factory, hold_factory,
                   transfer.reset_factory, pour_factory, confirm_no_flow, check_load)

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name in ("pour_factory", "confirm_no_flow", "check_load", "resume_return") and value is None:
                continue
            if not callable(value):
                raise TypeError(f"Missing callable {name}")


@dataclass(frozen=True)
class LiveConfig:
    server: str
    console_port: int
    site_module: str | None
    volume_url: str
    read_timeout_s: float
    settle_s: float
    max_attempts: int
    status_interval_s: float
    runtime: X1RuntimeConfig
    supervision: SupervisionLimits
    adapter: AdapterLimits
    flow_url: str | None = None
    verified_warnings: tuple[str, ...] = ()

    @classmethod
    def load(cls, path: Path) -> LiveConfig:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError("Expected a JSON object")
        for key in ("runtime", "supervision", "adapter"):
            if not isinstance(data.get(key), dict):
                raise TypeError(f"Missing JSON object {key}")
        if isinstance(data.get("verified_warnings"), list):
            data["verified_warnings"] = tuple(data["verified_warnings"])
        adapter = data.pop("adapter")
        for key in ("joint_lower", "joint_upper", "benign_component_faults", "accepted_missing_health"):
            if isinstance(adapter.get(key), list):
                adapter[key] = tuple(adapter[key])
        return cls(runtime=X1RuntimeConfig(**data.pop("runtime")),
                   supervision=SupervisionLimits(**data.pop("supervision")),
                   adapter=AdapterLimits(**adapter), **data)

    def __post_init__(self) -> None:
        if not isinstance(self.server, str) or not isinstance(self.volume_url, str):
            raise TypeError("Expected server and volume_url strings")
        server = urlsplit("x2://" + self.server.removeprefix("x2://"))
        if (not server.hostname or not server.port or server.username is not None
                or server.path or server.query or server.fragment or ":" in server.hostname
                or any(c.isspace() for c in self.server)):
            raise ValueError("Expected server host:port")
        if self.flow_url is not None:
            flow = urlsplit(self.flow_url) if isinstance(self.flow_url, str) else None
            if (flow is None or flow.scheme not in ("http", "https") or not flow.hostname
                    or flow.port == 0 or not flow.path.endswith("/read") or flow.query or flow.fragment):
                raise ValueError("Invalid flow_url")
        if type(self.console_port) is not int or not 1 <= self.console_port <= 65535:
            raise ValueError("Invalid console_port")
        if self.site_module is not None and (not isinstance(self.site_module, str)
                or not all(part.isidentifier() for part in self.site_module.split("."))):
            raise ValueError("Invalid site_module")
        if not isinstance(self.verified_warnings, tuple) or any(
            not isinstance(key, str) or key not in self.adapter.benign_component_faults
            for key in self.verified_warnings
        ):
            raise ValueError("Invalid verified_warnings")
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("Invalid max_attempts")
        for key in ("status_interval_s", "read_timeout_s", "settle_s"):
            value = getattr(self, key)
            if (type(value) not in (int, float) or not 0 <= value <= TIMEOUT_MAX
                    or (key != "settle_s" and value == 0)):
                raise ValueError(f"Invalid {key}")
        low, high = self.adapter.gripper_min_rad, self.adapter.gripper_max_rad
        if (any(lo >= hi for lo, hi in zip(self.adapter.joint_lower, self.adapter.joint_upper))
                or not all(type(x) in (int, float) and isfinite(x) for x in (low, high))
                or not low <= self.runtime.closed_opening_rad <= high):
            raise ValueError("Invalid joint or gripper limits")


def _bindings(config: LiveConfig, task: Task, progress: Callable[[str], None], *,
              capture: Callable[[], bytes] | None = None,
              scenario: Scenario, expected_position: str | None = None,
              manual_pour: bool = False,
              resume: DriveResume | None = None,
              route_log: Callable[[dict], None] | None = None) -> tuple[LiveBindings, AdapterLimits]:
    module = config.site_module
    if not module:
        raise ValueError("Missing site_module")
    site = import_module(module)
    if hasattr(site, "build_pulses"):
        if hasattr(site, "build_bindings"):
            raise ValueError("Choose either build_pulses or build_bindings")
        from grab_and_move.console_feedback import MAX_READING_AGE_S

        from .x1_site import build_visual_bindings
        hooks = build_visual_bindings(config, task, progress, site.build_pulses, scenario=scenario,
                                      expected_position=expected_position, manual_pour=manual_pour,
                                      route_log=route_log, resume=resume, capture=capture)
        # The SDK polls several services in sequence. Match the visual driver's
        # per-reading freshness policy instead of requiring simultaneous replies.
        age = config.adapter.max_age_s
        max_age = MAX_READING_AGE_S if age is None else min(age, MAX_READING_AGE_S)
        adapter = replace(config.adapter, sync_warning_only=True, max_age_s=max_age,
                          split_base_reads=True)
        progress(f"SDK 反馈逐项检查时效 ≤{max_age:g}s，采样跨度超限仅告警")
        progress("底盘行驶期间仅读状态与里程计，每 2 秒全量复核一次")
        return hooks, adapter
    if resume:
        raise ValueError("--resume-drive requires a visual site with build_pulses")
    if manual_pour:
        raise ValueError("--manual-pour requires a visual site with build_pulses")
    if capture is not None:
        raise ValueError("--detect-spill requires a visual site with build_pulses")
    if expected_position is not None:
        raise ValueError("--position requires a visual site with build_pulses")
    bindings = site.build_bindings(task, progress)
    if not isinstance(bindings, LiveBindings):
        raise TypeError("Expected build_bindings() to return LiveBindings")
    return bindings, config.adapter


def check_bindings(config: LiveConfig, task: Task, *, scenario: Scenario = "experiment",
                   capture: Callable[[], bytes] | None = None,
                   expected_position: str | None = None, manual_pour: bool = False) -> None:
    """Load trusted factories without constructing any devices or clients."""
    from pouring.integration import AdaptivePourConfig

    hooks, _ = _bindings(config, task, print, scenario=scenario, expected_position=expected_position,
                         manual_pour=manual_pour, capture=capture)
    if hooks.pour_factory:
        settings = AdaptivePourConfig(settle_s=config.settle_s, max_attempts=config.max_attempts,
                                      retry_read_errors=False)
        if not callable(getattr(hooks.pour_factory(settings, print), "run", None)):
            raise TypeError("Invalid pour controller")


def run_live(config: LiveConfig, task: Task, reader: VolumeReader | None, *, scenario: Scenario,
             capture: Callable[[], bytes] | None = None,
             operator: Operator | None, path: Path, warn_s: float, check_s: float,
             expected_position: str | None = None, manual_pour: bool = False,
             resume: DriveResume | None = None) -> int:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            source = "operator" if isinstance(reader, ManualVolumeReader) else "http"
            output = LiveOutput(stream, volume_source="manual" if manual_pour else source)
            if sys.platform != "win32":
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            elif resume:
                raise ValueError("续跑需要支持 flock 的日志文件系统")
            if resume:
                from .drive_resume import read_resume

                current = read_resume(path, config, task, position=expected_position,
                                      scenario=scenario, source=output.volume_source)
                if (current.seen_contact and not resume.seen_contact
                        or replace(current, seen_contact=resume.seen_contact) != resume):
                    raise ValueError("确认期间断点已变化，未接管")
                # Only recover localization under the log lock, before consuming the checkpoint.
                try:
                    resume = resume.preview(config, phase="confirmed")
                except OSError as exc:
                    # A device timeout is not a failure to write the log.
                    raise RuntimeError(f"续跑现场复核失败，{type(exc).__name__} {exc}") from exc
            output.emit("start", f"X1 真机任务 {task.color} {task.target_ml:g} mL  日志 {path}",
                        server=config.server, console_port=config.console_port,
                        resume_run_id=resume.run_id if resume else None,
                        volume_source=output.volume_source,
                        task=asdict(task), scenario=scenario, calibration_id=config.runtime.calibration_id,
                        site_module=config.site_module, verified_warnings=config.verified_warnings,
                        expected_position=expected_position, manual_pour=manual_pour, detect_spill=capture is not None,
                        measured_only=True, settle_s=config.settle_s,
                        max_attempts=config.max_attempts, status_interval_s=config.status_interval_s,
                        supervision=asdict(config.supervision),
                        runtime=asdict(config.runtime), adapter=asdict(config.adapter))
            if output.write_error:
                return 1
            return _execute(config, task, reader, output, scenario, operator, warn_s, check_s,
                            expected_position, manual_pour, resume, capture=capture)
    except OSError as exc:
        print(f"无法写入实验日志 {exc}", file=sys.stderr)
        return 1


def _resume_return(runtime, hooks, log, task, resume, scenario, manual_pour):
    """Create a fresh measured handoff. Never reuse a prior session's grants or run a pour."""
    if hooks.resume_return is None:
        raise ValueError("缺少回程续跑及放瓶入口")
    log.transition(TaskState.INITIALIZING)
    reset = failed = error = stop_error = None
    try:
        obs = runtime.grasp().get_observation(required=(), timeout_s=1.)
        resume.check_feedback(obs.state)
        runtime.handoff(arm=resume.held.arm, handoff_id=uuid4().hex, observation_id=obs.observation_id)
        devices = runtime.reset()
        log.transition(TaskState.RETURNING)
        hooks.resume_return(devices)
        runtime.finish()
        reset = ResetResult(True)
        log.transition(TaskState.COMPLETED)
    except (Exception, KeyboardInterrupt) as exc:
        failed = log.state
        error = _error_message(exc)
        log.transition(TaskState.ERROR)
        try:
            runtime.stop(reason=error)
        except Exception as stop_exc:
            stop_error = _stop_failure(stop_exc)
    return TaskResult(task, runtime.session_id, log.events, None, None, None, resume.pour, reset,
                      scenario=scenario, manual_pour=manual_pour, failed_at=failed, error=error,
                      stop_error=stop_error)


def _execute(config: LiveConfig, task: Task, reader: VolumeReader | None, output: LiveOutput,
             scenario: Scenario, operator: Operator | None, warn_s: float, check_s: float,
             expected_position: str | None, manual_pour: bool, resume: DriveResume | None = None, *,
             capture: Callable[[], bytes] | None = None) -> int:
    log = TaskLog(on_event=output.event)
    runtime: X1Runtime | None = None
    result: TaskResult | None = None
    error = None

    def site_progress(message: str) -> None:
        # The site checks the prepared pose before a task or SDK session exists.
        if log.state == TaskState.IDLE:
            output.emit("event", f"[IDLE] {message}", state=TaskState.IDLE.value, progress=message)
        else:
            log.progress(message)

    try:
        hooks, adapter = _bindings(config, task, site_progress, scenario=scenario,
                                   capture=capture,
                                   expected_position=expected_position, manual_pour=manual_pour,
                                   route_log=output.route_feedback, resume=resume)
        runtime, controller = build_live_controller(
            X1SdkConnection(config.server, console_port=config.console_port),
            pinch_pose=hooks.pinch_pose, ik=hooks.ik, adapter_limits=adapter,
            supervision_limits=config.supervision,
            policy=SupervisionPolicy(measured_only=True, check_load=hooks.check_load,
                                     check_initial_load=resume.check_feedback if resume else None),
            config=config.runtime, manual_pour=manual_pour,
            reader=ReportingReader(reader, output, task.target_ml) if reader is not None else None,
            settle_s=config.settle_s, max_attempts=config.max_attempts,
            grasp_factory=hooks.grasp_factory, hold_factory=hooks.hold_factory,
            reset_factory=hooks.reset_factory, pour_factory=hooks.pour_factory,
            confirm_no_flow=hooks.confirm_no_flow,
            log=log, scenario=scenario, operator=operator,
        )
        with runtime, output.monitor(runtime, log, config.status_interval_s), monitor_progress(
            log, partial(output.idle, runtime), warn_s=warn_s, check_s=check_s,
        ):
            if resume and resume.route == "return_home":
                result = _resume_return(runtime, hooks, log, task, resume, scenario, manual_pour)
            else:
                result = controller.run(task, initial_volume_ml=0.0)
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - record third-party driver failures
        # Keep the task result when cleanup separately raises StopUnconfirmed.
        error = f"{type(exc).__name__}: {exc}"
    if runtime is not None:
        output.sample(runtime, log)
    stop = runtime.stop_result if runtime else None
    record: dict[str, Any]
    if result is None:
        record = {
            "task": asdict(task), "scenario": scenario, "session_id": runtime.session_id if runtime else None,
            "manual_pour": manual_pour, "volume_source": output.volume_source,
            "success": False, "completed": False, "goal_reached": False, "stop": stop_record(stop),
            "failed_step": None,
        }
    else:
        record = result_record(result, output.volume_source, stop, mode="live")
        record.pop("mode")
        record.update(output.routes.get(record["failed_step"], {}))
    if error:
        record["success"] = False
    message = f"completed={record['completed']} goal_reached={record['goal_reached']}"
    if manual_pour:
        message = f"手动试倒 completed={record['completed']}  未测量液量"
    if result and result.pour:
        previous = "上次" if resume and resume.route == "return_home" else ""
        message += f"  {previous}倾倒 {result.pour.attempts} 次"
        if result.pour.measured_ml is not None:
            message += f"  读数 {result.pour.measured_ml} mL"
        elif result.pour.last_known_ml is not None:
            message += f"  最后有效读数 {result.pour.last_known_ml:g} mL，最终液量未知"
        else:
            message += "  最终液量未知"
    if result and result.error:
        message += f"  {result.error}"
    if stop:
        message += f"  停止原因 {stop.reason}"
    if runtime is not None and runtime.rejected_hold is not None:
        rejected, arm = runtime.rejected_hold
        detail = f"stage=supervision sample={rejected.sample_seq} {hold_feedback(rejected, arm)}"
        record["rejected_hold"] = detail
        message += f"  {detail}"
    evidence = record.get("stop") or {}
    details = failure_text(record.get("failed_step"), record.get("route_stopped"), record.get("route_released"),
                           evidence.get("request_status"), evidence.get("confirmed"))
    if details:
        message += f"  {details}"
    if error:
        message += f"  {error}"
    output.emit("result", message, runtime_error=error, **record)
    return 0 if record["success"] and not output.write_error else 1
