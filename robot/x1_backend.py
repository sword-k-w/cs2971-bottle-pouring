"""Session-scoped execution backend over a vendor X1 connection.

This module provides the live half of the public execution layer: a thin
``X1Connection`` protocol over the vendor SDK, a ``SessionBackend``
implementation for [SupervisedSession](supervision.py), and a site preflight
checklist. Everything here is offline-verified against an injected fake
connection; the real ``x2robot`` wrapper is written from SDK knowledge and
teammate experiment code but **never executed without real-machine
authorization**.

- ``X1Connection.read_state`` returns one polling round in the same entry
  format the [offline adapter](x1_offline.py) parses (``start``, ``joints``,
  ``head``, ``lift``, ``odom`` and optional diagnostics), with host receive
  times on the connection clock. The backend translates rounds with
  ``X1OfflineAdapter``; a rejected round raises instead of fabricating state.
- Health follows the same rules as the offline adapter. Component keys listed
  in ``AdapterLimits.benign_component_faults`` (body and both grippers on
  EX001, per the team decision) keep their raw report as a warning and do not
  block. Devices without any component report stay ``UNKNOWN``; accepting
  ``UNKNOWN`` feedback is controlled by SupervisionPolicy.
- ``stop_device`` issues the raw stop and returns honest evidence: a stop
  request that was not sent is ``requested=False``, and confirmation stays
  ``None`` until a measured standstill criterion is established on site.
  Velocity noise observed at rest rules out a naive zero-velocity check.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Literal, Protocol, runtime_checkable

from ._checks import text
from .errors import RobotError
from .feedback import RobotFeedback, SensorFrame
from .results import Device, DeviceStop, Failure
from .types import Vector3
from .x1_offline import AdapterLimits, OfflineFeedback, PinchPose, X1OfflineAdapter

# SDK calls each live wrapper must map, for the real-machine verification pass:
# connect      -> channel setup and read-only handshake
# read_state   -> sequential getters for status, joints, head, lift, odometry
#                 (host receive times; whether any call is atomic is unverified)
# read_frame   -> one camera frame per source; device timestamp if the SDK
#                 reports one, host receive time otherwise
# acquire      -> set_work_mode(SDK) plus the console lease, exclusive
# heartbeat    -> ownership verification, never a take-over
# stop         -> per-device stop request, independent of the command path
# move_joint   -> set_joint_positions for one arm, single segment
# set_gripper  -> gripper position command, blocking until completion
# set_lift     -> lift position command, blocking until completion
# set_head     -> head pose command, blocking until completion
# move_base    -> relative chassis command, blocking until completion
# release      -> lease and work-mode hand-back
# close        -> channel teardown, safe after partial setup


@runtime_checkable
class ArmConsoleConnection(Protocol):
    """Optional asynchronous console jobs under the existing X1 lease."""

    def arm_status(self, timeout_s: float) -> dict[str, Any]: ...
    def submit_joints(self, side: str, positions: tuple[float, ...], speed: float,
                      timeout_s: float) -> dict[str, Any]: ...


@runtime_checkable
class MovePoseConnection(ArmConsoleConnection, Protocol):
    """Additional console operations for the poses before and after travel."""

    def lift_status(self, timeout_s: float) -> dict[str, Any]: ...
    def submit_lift(self, height_m: float, timeout_s: float) -> dict[str, Any]: ...
    def submit_joint_home(self, side: str, timeout_s: float) -> dict[str, Any]: ...


@runtime_checkable
class VisionConnection(MovePoseConnection, Protocol):
    """Console operations for supervised visual grasp, placement and approach."""

    def chassis_status(self, timeout_s: float) -> dict[str, Any]: ...
    def arm_joint_states(self, side: str, timeout_s: float) -> Any: ...
    def camera_reply(self, method: str, timeout_s: float) -> dict[str, Any]: ...
    def submit_pose(self, side: str, xyz: tuple[float, ...], rpy: tuple[float, ...],
                    timeout_s: float) -> dict[str, Any]: ...
    def submit_gripper(self, side: str, target: float, speed: float,
                       timeout_s: float) -> dict[str, Any]: ...


class X1Connection(Protocol):
    """Thin, session-scoped surface over the vendor SDK. Honors every timeout.

    Device commands block until the SDK reports completion or the timeout
    expires, then raise on any failure. The runtime never queues segments.
    """

    def connect(self, timeout_s: float) -> None: ...
    def read_state(self, timeout_s: float) -> Mapping[str, Mapping]: ...
    def read_frame(self, source: str, timeout_s: float) -> SensorFrame: ...
    def acquire(self, timeout_s: float) -> None:
        """Return only on exclusive acquisition. Roll back partial work on failure."""
        ...
    def heartbeat(self, timeout_s: float) -> None:
        """Raise on any failure to verify current ownership. Never take over."""
        ...
    def stop(self, device: Device, timeout_s: float) -> bool:
        """Send one stop request. Return whether the request was actually sent."""
        ...
    def move_joint(self, side: str, positions: tuple[float, ...], timeout_s: float) -> None:
        """One single-arm joint segment. The device layer verifies arrival."""
        ...
    def set_gripper(self, side: str, opening_rad: float, timeout_s: float) -> None: ...
    def set_lift(self, height_m: float, timeout_s: float) -> None: ...
    def set_head(self, yaw_rad: float, pitch_rad: float, timeout_s: float) -> None: ...
    def move_base(self, distance_m: float, angle_rad: float, timeout_s: float) -> None: ...
    def start_route(self, points: tuple[Vector3, ...], timeout_s: float) -> None:
        """Submit one robot-relative navigation path. The runtime monitors completion."""
        ...
    def release(self, timeout_s: float) -> None: ...
    def close(self, timeout_s: float) -> None:
        """Also safe after partial connection. Report incomplete cleanup."""
        ...


class X1Backend:
    """``SessionBackend`` over one injected ``X1Connection``.

    Feedback translation reuses the offline adapter; site policy lives in the
    injected ``AdapterLimits`` (sync tolerance, joint ranges, benign faults).
    """

    def __init__(self, connection: X1Connection, pinch_pose: PinchPose,
                 limits: AdapterLimits, *, clock=monotonic) -> None:
        self._connection = connection
        self._adapter = X1OfflineAdapter(pinch_pose, limits)
        self._clock = clock
        self._session_id: str | None = None
        self._sample_seq = 0
        self.latest_sample: OfflineFeedback | None = None
        self._opened = False
        self._acquired = False
        self.rollback_errors: list[Exception] = []

    def connect(self, session_id: str, timeout_s: float) -> None:
        text(session_id, "session_id")
        self._connection.connect(timeout_s)
        self._session_id = session_id
        self._opened = True

    def feedback(self, timeout_s: float) -> RobotFeedback:
        if not self._opened:
            raise RobotError("not_connected")
        assert self._session_id is not None
        round_data = self._connection.read_state(timeout_s)
        result = self._adapter.adapt(round_data, self._session_id, self._sample_seq + 1,
                                     now_s=self._clock())
        self.latest_sample = result
        if not result.usable:
            raise RobotError("unverified_feedback: " + "; ".join(result.rejections))
        self._sample_seq += 1
        assert result.feedback is not None
        return result.feedback

    def acquire(self, timeout_s: float) -> None:
        if not self._opened or self._acquired:
            raise RobotError("invalid_acquisition")
        try:
            self._connection.acquire(timeout_s)
        except BaseException:
            self._rollback_release(timeout_s)
            raise
        self._acquired = True

    def heartbeat(self, timeout_s: float) -> None:
        self._connection.heartbeat(timeout_s)

    def stop_device(self, device: Device, timeout_s: float) -> DeviceStop:
        try:
            sent = self._connection.stop(device, timeout_s)
        except Exception as exc:  # noqa: BLE001 - any driver failure is evidence the request failed
            return DeviceStop(False, None, Failure("stop_failed", type(exc).__name__))
        if not sent:
            return DeviceStop(False, None, Failure("stop_rejected", "SDK did not accept the stop"))
        # The request went out. Measured confirmation needs a standstill
        # criterion established on the real machine; see the module docstring.
        return DeviceStop(True, None, Failure("unverified_stop", "No measured stop evidence"))

    def release(self, timeout_s: float) -> None:
        if self._acquired:
            self._connection.release(timeout_s)
            self._acquired = False

    def close(self, timeout_s: float) -> None:
        self._connection.close(timeout_s)
        self._opened = False
        self._acquired = False

    def _rollback_release(self, timeout_s: float) -> None:
        try:
            self._connection.release(timeout_s)
        except Exception as exc:  # noqa: BLE001 - never mask the acquisition failure
            self.rollback_errors.append(exc)


@dataclass(frozen=True)
class PreflightCheck:
    name: str
    status: Literal["ok", "warn", "fail"]
    detail: str

    def __post_init__(self) -> None:
        text(self.name, "name")
        text(self.detail, "detail")
        if self.status not in ("ok", "warn", "fail"):
            raise ValueError("Invalid preflight status")


@dataclass(frozen=True)
class PreflightConfig:
    """Site thresholds and files. Fill in real values on site."""

    min_battery_percent: float
    required_files: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.min_battery_percent) not in (float, int) \
                or not 0 <= self.min_battery_percent <= 100:
            raise ValueError("Expected battery percentage threshold")
        if not isinstance(self.required_files, tuple) or \
                any(not isinstance(path, str) or not path.strip()
                    for path in self.required_files):
            raise ValueError("Expected required file paths")


def _nested(msg: Mapping | None, key: str) -> Mapping:
    if msg is None:
        return {}
    value = msg.get(key)
    return value if isinstance(value, Mapping) else {}


def preflight(round_data: Mapping[str, Mapping], config: PreflightConfig,
              benign: tuple[str, ...] = ()) -> tuple[PreflightCheck, ...]:
    """Site checks over one raw round. Never touches the network or the SDK."""
    start = round_data.get("start")
    status = _nested(start, "msg") if isinstance(start, Mapping) else {}
    safety = _nested(status, "safety")
    health = _nested(status, "health")
    energy = _nested(status, "energy")
    component = _nested(safety, "component_health")
    checks: list[PreflightCheck] = []

    estop = safety.get("emergency_stop_active")
    checks.append(PreflightCheck(
        "emergency_stop",
        "ok" if estop is False else "fail" if estop is True else "warn",
        "inactive" if estop is False else "active" if estop is True else "unreported",
    ))
    active_errors = health.get("active_error_count")
    checks.append(PreflightCheck(
        "active_errors",
        "ok" if active_errors == 0 else "fail" if active_errors else "warn",
        f"{active_errors} active" if active_errors else "none reported",
    ))
    faults = {key: value for key, value in component.items() if value == "error"}
    blocking = sorted(set(faults) - set(benign))
    checks.append(PreflightCheck(
        "component_health",
        "fail" if blocking else "warn" if faults else "ok",
        "blocking faults: " + ", ".join(blocking) if blocking else
        "known benign only: " + ", ".join(sorted(faults)) if faults else "all healthy",
    ))
    battery = energy.get("battery_level")
    checks.append(PreflightCheck(
        "battery",
        "ok" if isinstance(battery, (int, float)) and battery >= config.min_battery_percent
        else "warn",
        f"{battery}%" if isinstance(battery, (int, float)) else "unreported",
    ))
    missing = [path for path in config.required_files if not Path(path).is_file()]
    checks.append(PreflightCheck(
        "site_files",
        "fail" if missing else "ok",
        "missing: " + ", ".join(missing) if missing else "all present",
    ))
    return tuple(checks)
