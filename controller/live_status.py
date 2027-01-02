"""Live experiment output. All status reads use the runtime's existing samples."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from threading import Event, Lock, Thread
from typing import TextIO
from uuid import uuid4

from robot.supervision import SessionStatus
from robot.x1_offline import OfflineFeedback
from robot.x1_runtime import X1Runtime

from .diagnostics import ROUTES, route_evidence
from .interfaces import VolumeReader
from .state_machine import TaskEvent, TaskLog, TaskState
from .types import Mode, VolumeReading


def _show(value: object) -> str:
    if value is None:
        return "?"
    if isinstance(value, tuple):
        return "(" + ",".join(f"{v:.3f}" for v in value) + ")"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


class LiveOutput:
    """Append one timeline per run, even if startup or session cleanup fails."""

    def __init__(self, stream: TextIO, *, mode: Mode = "live", volume_source: str = "http") -> None:
        self.mode = mode
        self.volume_source = volume_source
        self.waiting_for_volume = Event()
        self.stream = stream
        self.run_id = uuid4().hex
        self.lock = Lock()
        self.write_error: OSError | None = None
        self._last_warnings: tuple[str, ...] = ()
        self.routes: dict[str, dict[str, bool | None]] = {}

    def emit(self, kind: str, message: str, **fields: object) -> None:
        with self.lock:
            row = dict(mode=self.mode, run_id=self.run_id, timestamp=datetime.now(timezone.utc).isoformat(),  # noqa: UP017 - Python 3.10
                       kind=kind, **fields)
            if self.write_error is None:
                try:
                    self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    self.stream.flush()
                except OSError as exc:
                    self.write_error = exc
                    message += f"  日志写入失败 {exc}"
            if not message or (kind == "idle" and self.waiting_for_volume.is_set()):
                return
            try:
                print(message, flush=True)
            except OSError:
                pass  # A closed terminal must not interrupt a motion or cleanup.

    def event(self, event: TaskEvent) -> None:
        message = f"[{event.state.value}] {event.progress or ''}".rstrip()
        if event.progress and event.progress.startswith("reading status="):
            message = ""  # ReportingReader already printed the sample.
        self.emit("event", message, state=event.state, progress=event.progress)

    def idle(self, runtime: X1Runtime, message: str) -> None:
        status = runtime.status
        report = runtime.latest_sample
        feedback = "暂无可用反馈"
        if report and report.feedback:
            feedback = f"#{report.feedback.sample_seq} {report.feedback.health}"
        elif report and report.rejections:
            feedback = "已拒绝 " + " | ".join(report.rejections)
        message += f"  设备={status.device or '-'} 执行状态={status.motion} 最近反馈={feedback}"
        self.emit("idle", message, message_text=message)

    def route_feedback(self, record: dict) -> None:
        try:
            if record.get("route") in ROUTES:
                self.routes[record["route"]] = route_evidence(record)
            self.emit("route_feedback", "", **record)
        except (TypeError, ValueError) as exc:
            # A malformed diagnostic must not hide the original route failure.
            self.emit("route_log_error", "底盘日志格式异常", error=str(exc))

    def sample(self, runtime: X1Runtime, log: TaskLog | str) -> None:
        for check in runtime.drain_lift_checks():
            self.emit("lift_check", "", session_id=runtime.session_id, **check)
        stop = runtime.stop_result
        self.snapshot(runtime.session_id, log if isinstance(log, str) else log.state.value,
                      runtime.latest_sample, runtime.status, stop.reason if stop else None)

    def snapshot(self, session_id: str, phase: str, report: OfflineFeedback | None,
                 status: SessionStatus | None = None, stop_reason: str | None = None) -> None:
        state = report.feedback if report else None
        warnings = report.warnings if report else ()
        rejected = report.rejections if report else ()
        message = f"[{phase}] 只读"
        if status:
            message = (f"[{phase}] 连接={status.connected} 控制权={status.lease_active}"
                       f" 心跳距今={_show(status.heartbeat_age_s)}s {status.motion} {status.device or '-'}")
        feedback = None
        if state:
            feedback = {
                "seq": state.sample_seq, "sampled_at_s": state.sampled_at_s, "health": state.health,
                "base": asdict(state.base), "head": asdict(state.head), "lift": asdict(state.lift),
                "arms": {side: asdict(arm) for side, arm in state.arms.items()},
                "grippers": {side: asdict(grip) for side, grip in state.grippers.items()},
            }
            message += (f" #{state.sample_seq} {state.health} 底盘={_show(state.base.odometry)}"
                        f" 移动={_show(state.base.is_moving)} 导航={_show(state.base.is_navigating)}")
            if not status:
                message += (f" 升降={state.lift.height_m:.3f}m"
                            f" 头部={_show((state.head.yaw_rad, state.head.pitch_rad))}")
            for side, arm in state.arms.items():
                grip = state.grippers[side]
                message += (f" {side}={_show(arm.tcp_pose.position_m)}"
                            f" 爪={grip.opening_rad:.3f}/{grip.contact}")
        else:
            message += " 暂无可用反馈"
        changed = warnings != self._last_warnings
        self._last_warnings = warnings
        if (changed and warnings) or rejected:
            message += "  " + " | ".join((*warnings, *rejected))
        elif (phase == TaskState.PAUSED or self.waiting_for_volume.is_set()) and status and not stop_reason:
            message = ""  # Keep logging without overwriting the operator prompt.
        if stop_reason:
            message += f"  停止原因 {stop_reason}"
        self.emit("sample", message, session_id=session_id, state=phase,
                  status=asdict(status) if status else None, feedback=feedback,
                  warnings=warnings, rejections=rejected, stop_reason=stop_reason)

    @contextmanager
    def monitor(self, runtime: X1Runtime, log: TaskLog | str, interval_s: float) -> Iterator[None]:
        done = Event()

        def watch() -> None:
            while not done.wait(interval_s):
                self.sample(runtime, log)

        self.sample(runtime, log)
        thread = Thread(target=watch, daemon=True, name="live-status")
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()


class ReportingReader:
    """Record actual read attempts separately from tilt attempts."""

    def __init__(self, reader: VolumeReader, output: LiveOutput, target_ml: float) -> None:
        self.reader = reader
        self.output = output
        self.target_ml = target_ml

    def read(self) -> VolumeReading:
        if self.output.volume_source == "operator":
            self.output.waiting_for_volume.set()
        try:
            reading = self.reader.read()
        finally:
            self.output.waiting_for_volume.clear()
        volume = "?" if reading.volume_ml is None else f"{reading.volume_ml:g}"
        self.output.emit("reading", f"液量 {volume} / {self.target_ml:g} mL"
                         f"  {reading.status} {reading.reason or ''}".rstrip(),
                         target_ml=self.target_ml, volume_source=self.output.volume_source, **asdict(reading))
        return reading
