"""Shared types for grasping, pouring and volume readings.

Geometry uses chassis_base_link unless explicitly local.
"""

from dataclasses import dataclass
from decimal import Decimal
from math import hypot, isclose, isfinite
from typing import Literal, get_args

# Preserve the public controller.types imports used by task adapters.
from robot.types import (
    Arm as Arm, Mode as Mode, SessionPhase as SessionPhase, Vector3 as Vector3,
)

Color = Literal["red", "green", "blue", "yellow"]
Scenario = Literal["experiment", "test"]
PourIssue = Literal["reading_unavailable", "goal_unreached"]
ReadingStatus = Literal["ok", "below_range", "above_range", "unreadable", "error"]


def volume_status(target_ml: float, measured_ml: float | None) -> Literal["under", "reached", "over"] | None:
    """Stop at 95% and count both endpoints of the full-score band as reached."""
    if measured_ml is None:
        return None
    # Preserve decimal mL boundaries for fractional targets and manual readings.
    target = Decimal(str(target_ml))
    measured = Decimal(str(measured_ml)) * 100
    if measured < target * 95:
        return "under"
    if measured > target * 105:
        return "over"
    return "reached"


def _number(value: float) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _positive(value: float) -> bool:
    return _number(value) and value > 0


def _vector(value: Vector3) -> bool:
    return isinstance(value, tuple) and len(value) == 3 and all(map(_number, value))


def _check_result(success: bool, error: str | None) -> None:
    if type(success) is not bool:
        raise ValueError("Expected a boolean result")
    if success and error is not None:
        raise ValueError("Success cannot carry an error")
    if not success and (not isinstance(error, str) or not error.strip()):
        raise ValueError("Failure requires an error description")


@dataclass(frozen=True)
class Task:
    color: Color
    target_ml: float

    def __post_init__(self) -> None:
        if self.color not in get_args(Color) or not _positive(self.target_ml):
            raise ValueError("Expected a valid bottle color and a positive target_ml")


@dataclass(frozen=True)
class BottleState:
    color: Color
    height_m: float
    radius_m: float
    grasp_offset_m: float
    mouth_xyz_m: Vector3
    axis_local: Vector3  # Unit vector from bottom to mouth in the gripper frame.

    def __post_init__(self) -> None:
        if self.color not in get_args(Color):
            raise ValueError("Unknown bottle color")
        if not (_positive(self.height_m) and _positive(self.radius_m)
                and _positive(self.grasp_offset_m) and self.grasp_offset_m < self.height_m):
            raise ValueError("Invalid bottle dimensions or grasp offset")
        if not _vector(self.mouth_xyz_m) or not _vector(self.axis_local):
            raise ValueError("Expected finite 3D mouth position and bottle axis")
        if not isclose(hypot(*self.axis_local), 1.0, abs_tol=1e-6):
            raise ValueError("Expected a unit bottle axis")


@dataclass(frozen=True)
class CylinderState:
    rim_xyz_m: Vector3
    outer_radius_m: float

    def __post_init__(self) -> None:
        if not _vector(self.rim_xyz_m) or not _positive(self.outer_radius_m):
            raise ValueError("Invalid cylinder geometry")


@dataclass(frozen=True)
class RobotState:
    mode: Mode
    session_id: str
    handoff_id: str
    observation_id: str
    holding: bool
    base_stopped: bool | None  # Unknown motion flags in a measured-only live handoff.
    grip_verified: bool
    upright: bool


@dataclass(frozen=True)
class J6Preparation:
    """Feedback at handoff. The visual route captures it after J6 alignment."""

    observation_id: str
    tilt_deg: float
    opening_rad: float
    joints_rad: tuple[float, ...]

    def __post_init__(self) -> None:
        if (not isinstance(self.observation_id, str) or not self.observation_id.strip()
                or not _number(self.tilt_deg) or not 0 <= self.tilt_deg <= 180
                or not _positive(self.opening_rad) or not isinstance(self.joints_rad, tuple)
                or len(self.joints_rad) != 6 or not all(map(_number, self.joints_rad))):
            raise ValueError("invalid_j6_preparation")


@dataclass(frozen=True)
class PourReady:
    """One verified handoff snapshot. A snapshot cannot authorize live motion."""

    arm: Arm
    bottle: BottleState
    cylinder: CylinderState
    robot: RobotState
    preparation: J6Preparation | None = None

    def __post_init__(self) -> None:
        r = self.robot
        if self.arm not in get_args(Arm) or r.mode not in get_args(Mode):
            raise ValueError("Expected a concrete arm and session mode")
        if not all(isinstance(key, str) and key.strip()
                   for key in (r.session_id, r.handoff_id, r.observation_id)):
            raise ValueError("Missing handoff source")
        if r.base_stopped is not True and not (r.mode == "live" and r.base_stopped is None):
            raise ValueError("base_not_stopped")
        if r.holding is not True or r.grip_verified is not True:
            raise ValueError("Handoff requires a verified hold")
        if self.preparation is None:
            if r.upright is not True:
                raise ValueError("Handoff requires a verified upright hold")
        else:
            # The physical monitor normalizes a verified upright reading to zero.
            if (r.mode != "live" or not isinstance(self.preparation, J6Preparation)
                    or self.preparation.observation_id != r.observation_id
                    or r.upright is not (self.preparation.tilt_deg == 0.)):
                raise ValueError("invalid_j6_handoff")


@dataclass(frozen=True)
class GraspResult:
    success: bool
    ready: PourReady | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        _check_result(self.success, self.error)
        if self.success != (self.ready is not None):
            raise ValueError("Only a successful grasp provides PourReady")


@dataclass(frozen=True)
class ResetResult:
    success: bool
    error: str | None = None

    def __post_init__(self) -> None:
        _check_result(self.success, self.error)


@dataclass(frozen=True)
class PourState:
    angle_deg: float
    upright: bool
    grip_verified: bool
    base_stopped: bool

    def __post_init__(self) -> None:
        if not _number(self.angle_deg):
            raise ValueError("Expected a finite measured angle")


@dataclass(frozen=True)
class MotionResult:
    success: bool
    state: PourState | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        _check_result(self.success, self.error)
        if self.success and (self.state is None or self.state.grip_verified is not True
                             or self.state.base_stopped is not True):
            raise ValueError("Successful motion requires verified grip and stationary base")


@dataclass(frozen=True)
class VolumeReading:
    status: ReadingStatus
    volume_ml: float | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.status == "ok":
            if self.volume_ml is None or not _number(self.volume_ml) or self.volume_ml < 0:
                raise ValueError("Expected a finite, nonnegative volume")
        elif self.status not in get_args(ReadingStatus):
            raise ValueError("Unknown volume status")
        elif self.volume_ml is not None:
            raise ValueError("Only ok may carry volume_ml")


@dataclass(frozen=True)
class PourResult:
    success: bool
    target_ml: float
    measured_ml: float | None
    attempts: int
    error: str | None = None
    # Only explicit, verified end-of-cycle outcomes permit further handling.
    issue: PourIssue | None = None
    last_known_ml: float | None = None

    def __post_init__(self) -> None:
        _check_result(self.success, self.error)
        if not _positive(self.target_ml) or type(self.attempts) is not int or self.attempts < 0:
            raise ValueError("Invalid target or attempt count")
        if self.measured_ml is None:
            if self.success:
                raise ValueError("Successful pour requires a final reading")
        elif not _number(self.measured_ml) or self.measured_ml < 0:
            raise ValueError("Invalid measured volume")
        if self.issue is not None:
            if self.success or self.attempts == 0 or self.issue not in get_args(PourIssue):
                raise ValueError("Expected an unsuccessful pour with at least one attempt")
            if self.issue == "reading_unavailable" and self.measured_ml is not None:
                raise ValueError("An unavailable reading cannot provide a final volume")
        if self.last_known_ml is not None and (
            not _number(self.last_known_ml) or self.last_known_ml < 0
        ):
            raise ValueError("Invalid previous volume")
