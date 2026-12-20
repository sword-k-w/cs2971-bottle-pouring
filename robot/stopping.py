"""Bounded, independent stop requests for a single session."""

from collections.abc import Callable
from queue import Empty, Queue
from threading import TIMEOUT_MAX, Thread
from time import monotonic
from typing import Literal, get_args

from ._checks import text
from .control import budget
from .results import Device, DeviceStop, Failure, StopResult


def collect_stop(
    request: Callable[[Device, float], DeviceStop], *, session_id: str, reason: str,
    request_id: str | None, timeout_s: float, scope: Literal["robot", "base"] = "robot",
) -> StopResult:
    """Pass each driver the remaining wall-clock budget. Never join blocked SDK calls."""
    text(session_id, "session_id")
    text(reason, "reason")
    if request_id is not None:
        text(request_id, "request_id")
    budget(timeout_s)
    if timeout_s > TIMEOUT_MAX:
        raise ValueError("stop_timeout_too_large")
    if scope not in ("robot", "base"):
        raise ValueError("invalid_stop_scope")
    devices: tuple[Device, ...] = ("base",) if scope == "base" else get_args(Device)
    deadline = monotonic() + timeout_s
    replies: Queue[tuple[Device, DeviceStop]] = Queue()
    # A timeout alone cannot prove the driver sent a stop request.
    missing = DeviceStop(False, None, Failure("stop_timeout", "No timely stop evidence"))
    evidence = dict.fromkeys(devices, missing)

    def stop_one(device: Device) -> None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            return
        try:
            reply = request(device, remaining)
            if not isinstance(reply, DeviceStop):
                raise TypeError("invalid_stop_evidence")
        except Exception as exc:  # noqa: BLE001 - one driver cannot suppress other evidence
            reply = DeviceStop(False, None, Failure("stop_failed", type(exc).__name__))
        if monotonic() <= deadline:
            replies.put((device, reply))

    pending = 0
    for device in devices:
        try:
            Thread(target=stop_one, args=(device,), daemon=True, name=f"stop-{device}").start()
            pending += 1
        except RuntimeError as exc:
            evidence[device] = DeviceStop(False, None, Failure("stop_worker_failed", type(exc).__name__))
    for _ in range(pending):
        try:
            device, reply = replies.get(timeout=max(0.0, deadline - monotonic()))
        except Empty:
            break
        evidence[device] = reply
    return StopResult(session_id, reason, evidence, request_id, scope)
