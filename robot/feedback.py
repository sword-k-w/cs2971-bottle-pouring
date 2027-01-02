"""Measured device samples and explicitly captured planning observations."""

from dataclasses import dataclass
from math import degrees
from types import MappingProxyType
from typing import Literal, Mapping, TypeVar

from ._checks import finite, flag, index, text, vector
from .types import Arm, JointPositions, Pose

Contact = Literal["NONE", "CANDIDATE", "UNKNOWN"]
Health = Literal["OK", "FAULT", "UNKNOWN"]


@dataclass(frozen=True, kw_only=True)
class DeviceState:
    """Host sample time in seconds. None indicates missing telemetry."""

    sampled_at_s: float
    is_moving: bool | None
    health: Health

    def __post_init__(self) -> None:
        finite(self.sampled_at_s, "sampled_at_s")
        flag(self.is_moving, "is_moving")
        if self.health not in ("OK", "FAULT", "UNKNOWN"):
            raise ValueError("Invalid device health")


@dataclass(frozen=True)
class ArmState(DeviceState):
    positions_rad: JointPositions
    tcp_pose: Pose
    velocities_rad_s: JointPositions | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        vector(self.positions_rad, 6, "positions_rad")
        if not isinstance(self.tcp_pose, Pose):
            raise ValueError("Missing tool pose")
        if self.velocities_rad_s is not None:
            vector(self.velocities_rad_s, 6, "velocities_rad_s")


@dataclass(frozen=True)
class GripperState(DeviceState):
    opening_rad: float
    contact: Contact
    stop_reason: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        finite(self.opening_rad, "opening_rad")
        if self.contact not in ("NONE", "CANDIDATE", "UNKNOWN"):
            raise ValueError("Invalid contact estimate")


@dataclass(frozen=True)
class LiftState(DeviceState):
    height_m: float

    def __post_init__(self) -> None:
        super().__post_init__()
        finite(self.height_m, "height_m")


@dataclass(frozen=True)
class BaseState(DeviceState):
    is_navigating: bool | None
    odometry: tuple[float, float, float] | None = None  # x_m, y_m, yaw_rad in odom
    velocity_ready: bool = False  # SDK safety and execution flags checked for velocity control
    # Vendor flags have ambiguous scope. Only route execution uses them as extra
    # vetoes alongside measured map pose or odometry, never for general supervision.
    route_flags: tuple[bool, bool] | None = None
    # RobotStatus arrives separately from odometry. A later odometry sample
    # must never refresh the safety or motion flags.
    route_status_at_s: float | None = None
    route_safe: bool = False  # also required at rest, before checking charging for driving

    @property
    def route_motion(self) -> tuple[bool | None, bool | None]:
        if self.route_flags is not None:
            return self.route_flags
        return self.is_moving, self.is_navigating

    def __post_init__(self) -> None:
        super().__post_init__()
        flag(self.is_navigating, "is_navigating")
        if self.route_status_at_s is not None:
            finite(self.route_status_at_s, "route_status_at_s")
        if type(self.velocity_ready) is not bool or type(self.route_safe) is not bool:
            raise ValueError("Invalid velocity readiness")
        if self.route_flags is not None and (
            not isinstance(self.route_flags, tuple) or len(self.route_flags) != 2
            or any(type(v) is not bool for v in self.route_flags)
        ):
            raise ValueError("Invalid route motion flags")
        if self.odometry is not None:
            vector(self.odometry, 3, "odometry")


@dataclass(frozen=True)
class HeadState(DeviceState):
    yaw_rad: float
    pitch_rad: float

    def __post_init__(self) -> None:
        super().__post_init__()
        finite(self.yaw_rad, "yaw_rad")
        finite(self.pitch_rad, "pitch_rad")


_Side = TypeVar("_Side", ArmState, GripperState)


def _sides(states: Mapping[Arm, _Side], kind: type[_Side]) -> Mapping[Arm, _Side]:
    snapshot = dict(states)
    if set(snapshot) != {"left", "right"} or not all(isinstance(s, kind) for s in snapshot.values()):
        raise ValueError(f"Expected both left and right {kind.__name__}")
    return MappingProxyType(snapshot)


@dataclass(frozen=True)
class RobotFeedback:
    session_id: str
    sample_seq: int
    sampled_at_s: float
    arms: Mapping[Arm, ArmState]
    grippers: Mapping[Arm, GripperState]
    lift: LiftState
    base: BaseState
    head: HeadState
    health: Health

    def __post_init__(self) -> None:
        text(self.session_id, "session_id")
        index(self.sample_seq, "sample_seq")
        finite(self.sampled_at_s, "sampled_at_s")
        object.__setattr__(self, "arms", _sides(self.arms, ArmState))
        object.__setattr__(self, "grippers", _sides(self.grippers, GripperState))
        if not (isinstance(self.lift, LiftState) and isinstance(self.base, BaseState)
                and isinstance(self.head, HeadState)):
            raise ValueError("Missing device feedback")
        devices = (*self.arms.values(), *self.grippers.values(), self.lift, self.base, self.head)
        if self.health not in ("OK", "FAULT", "UNKNOWN"):
            raise ValueError("Invalid robot health")
        if self.health == "OK" and any(d.health != "OK" for d in devices):
            raise ValueError("Cannot report healthy with faulty or unknown devices")

    @property
    def stationary(self) -> bool:
        """Only measured motion or navigation counts; unknown flags pass."""
        devices = (*self.arms.values(), *self.grippers.values(), self.base, self.lift, self.head)
        return self.base.is_navigating is not True and not any(d.is_moving is True for d in devices)

    @property
    def strictly_stationary(self) -> bool:
        """Every device must report False; unknown motion or navigation blocks."""
        devices = (*self.arms.values(), *self.grippers.values(), self.base, self.lift, self.head)
        return self.base.is_navigating is False and all(d.is_moving is False for d in devices)

    @property
    def empty_grippers(self) -> bool:
        """Only explicit absence of contact qualifies in the mock task."""
        return all(g.contact == "NONE" for g in self.grippers.values())


def hold_feedback(state: RobotFeedback, arm: Arm) -> str:
    """Describe the failing SDK sample without requesting another observation."""
    grip = state.grippers[arm]
    base = state.base
    devices = {**{f"{side}_arm": item for side, item in state.arms.items()},
               **{f"{side}_gripper": item for side, item in state.grippers.items()},
               "base": base, "head": state.head, "lift": state.lift}
    moving = [name for name, device in devices.items() if device.is_moving is True]
    faults = [name for name, device in devices.items() if device.health == "FAULT"]
    return (f"arm={arm} J6={degrees(state.arms[arm].positions_rad[5]):.4f}° "
            f"opening_rad={grip.opening_rad:.8g} contact={grip.contact} "
            f"base_moving={base.is_moving} navigating={base.is_navigating} "
            f"moving={moving} health={state.health} faults={faults}")


@dataclass(frozen=True)
class SensorFrame:
    """Packed immutable data with explicit shape, timestamp origin and clock."""

    source: str
    frame_id: str
    timestamp_s: float
    time_source: Literal["device", "host_receive"]
    clock_id: str
    encoding: str
    shape: tuple[int, ...]
    data: bytes

    def __post_init__(self) -> None:
        text(self.source, "source")
        text(self.frame_id, "frame_id")
        text(self.clock_id, "clock_id")
        text(self.encoding, "encoding")
        finite(self.timestamp_s, "timestamp_s")
        if self.time_source not in ("device", "host_receive"):
            raise ValueError("Invalid timestamp origin")
        if not isinstance(self.data, bytes) or not self.data:
            raise ValueError("Expected immutable frame bytes")
        if (not isinstance(self.shape, tuple) or not self.shape
                or any(type(d) is not int or d <= 0 for d in self.shape)):
            raise ValueError("Invalid frame shape")
        if self.encoding == "rgb8":
            if len(self.shape) != 3 or self.shape[2] != 3 or len(self.data) != 3 * self.shape[0] * self.shape[1]:
                raise ValueError("Invalid packed RGB image")
        elif self.encoding == "depth_f32le_m":
            if len(self.shape) != 2 or len(self.data) != 4 * self.shape[0] * self.shape[1]:
                raise ValueError("Invalid packed depth image")


@dataclass(frozen=True)
class Observation:
    session_id: str
    observation_id: str
    capture_seq: int
    captured_at_s: float
    state: RobotFeedback
    frames: Mapping[str, SensorFrame]
    calibration_id: str
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        text(self.session_id, "session_id")
        text(self.observation_id, "observation_id")
        text(self.calibration_id, "calibration_id")
        index(self.capture_seq, "capture_seq")
        finite(self.captured_at_s, "captured_at_s")
        if not isinstance(self.state, RobotFeedback) or self.session_id != self.state.session_id:
            raise ValueError("Observation and feedback must share a session")
        frames = dict(self.frames)
        if any(not isinstance(f, SensorFrame) or key != f.source for key, f in frames.items()):
            raise ValueError("Frame source mismatch")
        object.__setattr__(self, "frames", MappingProxyType(frames))
        if not isinstance(self.warnings, tuple):
            raise ValueError("Expected an immutable warning sequence")
        for warning in self.warnings:
            text(warning, "warning")
