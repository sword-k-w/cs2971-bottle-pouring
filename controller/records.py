"""JSON records shared by the simulated and live command lines."""

from dataclasses import asdict
from typing import Any

from robot.results import StopResult

from .diagnostics import failed_step, stop_request
from .state_machine import TaskResult
from .types import Mode


def stop_record(stop: StopResult | None) -> dict[str, Any] | None:
    if stop is None:
        return None
    record = {
        "session_id": stop.session_id, "reason": stop.reason, "scope": stop.scope,
        "request_id": stop.request_id, "confirmed": stop.confirmed,
        "devices": {name: asdict(device) for name, device in stop.devices.items()},
    }
    return dict(record, request_status=stop_request(record))


def result_record(result: TaskResult, volume_source: str, stop: StopResult | None,
                  *, mode: Mode) -> dict[str, Any]:
    data = asdict(result)
    return dict(data, failed_step=failed_step(result.failed_at, data["events"]),
                success=result.success, completed=result.completed,
                goal_reached=result.goal_reached, mode=mode, initial_volume_ml=0.0,
                volume_source=volume_source, stop=stop_record(stop))
