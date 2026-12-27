"""Preflight, execution and stop evidence for device adapters."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Generic, Literal, TypeVar, get_args

from ._checks import finite, flag, index, text
from .feedback import ArmState, BaseState, DeviceState

ExecutionStatus = Literal["SUCCEEDED", "REJECTED", "INTERRUPTED", "UNKNOWN"]
Device = Literal["left_arm", "right_arm", "left_gripper", "right_gripper", "lift", "base", "head"]
_State = TypeVar("_State", bound=DeviceState)


@dataclass(frozen=True)
class Failure:
    code: str
    reason: str

    def __post_init__(self) -> None:
        text(self.code, "code")
        text(self.reason, "reason")


def _check_error(success: bool, error: Failure | None) -> None:
    if type(success) is not bool:
        raise ValueError("Expected a boolean result")
    if success and error is not None:
        raise ValueError("Success cannot carry an error")
    if not success and not isinstance(error, Failure):
        raise ValueError("Failure requires an error code and reason")


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    error: Failure | None = None
    point_index: int | None = None

    def __post_init__(self) -> None:
        _check_error(self.valid, self.error)
        if self.point_index is not None:
            index(self.point_index, "point_index")
            if self.valid:
                raise ValueError("Valid paths have no failing point")


@dataclass(frozen=True)
class ExecutionResult(Generic[_State]):
    request_id: str
    status: ExecutionStatus
    state: _State | None
    elapsed_s: float
    error: Failure | None = None
    stop_confirmed: bool | None = None

    def __post_init__(self) -> None:
        text(self.request_id, "request_id")
        finite(self.elapsed_s, "elapsed_s")
        if self.elapsed_s < 0 or self.status not in get_args(ExecutionStatus):
            raise ValueError("Invalid execution duration or status")
        flag(self.stop_confirmed, "stop_confirmed")
        _check_error(self.status == "SUCCEEDED", self.error)
        if self.state is not None and not isinstance(self.state, DeviceState):
            raise ValueError("Expected measured device state")
        if self.status == "SUCCEEDED":
            if self.state is None or self.state.health == "FAULT" or self.state.is_moving is True:
                raise ValueError("Successful motion requires device feedback without a fault or active motion")
            if isinstance(self.state, BaseState) and self.state.is_navigating is True:
                raise ValueError("Base navigation is active")
        if self.status == "INTERRUPTED" and self.stop_confirmed is not True:
            raise ValueError("Interrupted motion needs a confirmed stop")
        if self.status in ("SUCCEEDED", "REJECTED") and self.stop_confirmed is not None:
            raise ValueError("No stop expected for completed or rejected actions")


@dataclass(frozen=True)
class TrajectoryResult(ExecutionResult[ArmState]):
    last_confirmed_index: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.state is not None and not isinstance(self.state, ArmState):
            raise ValueError("Expected arm feedback")
        if self.last_confirmed_index is not None:
            index(self.last_confirmed_index, "last_confirmed_index")
            if self.status == "REJECTED":
                raise ValueError("Rejected trajectories have no reached points")
        if self.status == "SUCCEEDED" and self.last_confirmed_index is None:
            raise ValueError("Missing final trajectory point")


@dataclass(frozen=True)
class DeviceStop:
    requested: bool
    confirmed: bool | None
    error: Failure | None = None

    def __post_init__(self) -> None:
        flag(self.confirmed, "confirmed")
        if type(self.requested) is not bool:
            raise ValueError("Missing stop request status")
        _check_error(self.confirmed is True, self.error)


@dataclass(frozen=True)
class StopResult:
    session_id: str
    reason: str
    devices: Mapping[Device, DeviceStop]
    request_id: str | None = None  # In-flight motion, if any.
    scope: Literal["robot", "base"] = "robot"

    def __post_init__(self) -> None:
        text(self.session_id, "session_id")
        text(self.reason, "reason")
        if self.request_id is not None:
            text(self.request_id, "request_id")
        if self.scope not in ("robot", "base"):
            raise ValueError("Invalid stop scope")
        expected = {"base"} if self.scope == "base" else set(get_args(Device))
        devices = dict(self.devices)
        if set(devices) != expected or not all(isinstance(d, DeviceStop) for d in devices.values()):
            raise ValueError("Each device in scope needs explicit stop evidence")
        object.__setattr__(self, "devices", MappingProxyType(devices))

    @property
    def confirmed(self) -> bool:
        return all(d.confirmed is True for d in self.devices.values())
