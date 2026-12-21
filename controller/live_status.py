"""Live experiment output. All status reads use the runtime's existing samples."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from threading import Event, Lock, Thread
from typing import TextIO
from uuid import uuid4

from robot.x1_runtime import X1Runtime

from .interfaces import VolumeReader
from .state_machine import TaskEvent, TaskLog, TaskState
from .types import VolumeReading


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

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.run_id = uuid4().hex
        self.lock = Lock()
        self.write_error: OSError | None = None
        self._last_warnings: tuple[str, ...] = ()

    def emit(self, kind: str, message: str, **fields: object) -> None:
        with self.lock:
            row = dict(mode="live", run_id=self.run_id, timestamp=datetime.now(timezone.utc).isoformat(),  # noqa: UP017 - Python 3.10
                       kind=kind, **fields)
            if self.write_error is None:
                try:
                    self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    self.stream.flush()
                except OSError as exc:
                    self.write_error = exc
                    message += f"  日志写入失败 {exc}"
            if not message:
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

    def sample(self, runtime: X1Runtime, log: TaskLog) -> None:
        status = runtime.status
        stop = runtime.stop_result
        phase = log.state
        report = runtime.latest_sample
        state = report.feedback if report else None
        warnings = report.warnings if report else ()
        rejected = report.rejections if report else ()
        message = (f"[{phase.value}] 连接={status.connected} 控制权={status.lease_active}"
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
        elif phase == TaskState.PAUSED and status.lease_active:
            message = ""  # Keep logging without overwriting the operator prompt.
        if stop:
            message += f"  停止原因 {stop.reason}"
        self.emit("sample", message, session_id=runtime.session_id, state=phase,
                  status=asdict(status), feedback=feedback, warnings=warnings, rejections=rejected,
                  stop_reason=stop.reason if stop else None)

    @contextmanager
    def monitor(self, runtime: X1Runtime, log: TaskLog, interval_s: float) -> Iterator[None]:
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
        reading = self.reader.read()
        volume = "?" if reading.volume_ml is None else f"{reading.volume_ml:g}"
        self.output.emit("reading", f"液量 {volume} / {self.target_ml:g} mL"
                         f"  {reading.status} {reading.reason or ''}".rstrip(),
                         target_ml=self.target_ml, **asdict(reading))
        return reading
