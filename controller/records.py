"""JSON records shared by the simulated and live command lines."""

from dataclasses import asdict

from robot.results import StopResult

from .state_machine import TaskResult
from .types import Mode


def stop_record(stop: StopResult | None) -> dict[str, object] | None:
    if stop is None:
        return None
    return {
        "session_id": stop.session_id, "reason": stop.reason, "scope": stop.scope,
        "request_id": stop.request_id, "confirmed": stop.confirmed,
        "devices": {name: asdict(device) for name, device in stop.devices.items()},
    }


def result_record(result: TaskResult, volume_source: str, stop: StopResult | None,
                  *, mode: Mode) -> dict[str, object]:
    return dict(asdict(result), success=result.success, completed=result.completed,
                goal_reached=result.goal_reached, mode=mode, initial_volume_ml=0.0,
                volume_source=volume_source, stop=stop_record(stop))
