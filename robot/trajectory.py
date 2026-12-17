"""Timed single-arm paths. Device limits and measured starts require a backend."""

from dataclasses import dataclass

from ._checks import finite, vector
from .types import Arm, JointPositions, Pose


def _time(time_s: float) -> None:
    finite(time_s, "time_s")
    if time_s < 0:
        raise ValueError("Negative trajectory time")


@dataclass(frozen=True)
class JointPoint:
    time_s: float
    positions_rad: JointPositions

    def __post_init__(self) -> None:
        _time(self.time_s)
        vector(self.positions_rad, 6, "positions_rad")


@dataclass(frozen=True)
class CartesianPoint:
    time_s: float
    pose: Pose

    def __post_init__(self) -> None:
        _time(self.time_s)
        if not isinstance(self.pose, Pose):
            raise ValueError("Expected a tool pose")


def _check_path(
    arm: Arm, points: tuple[JointPoint | CartesianPoint, ...],
    kind: type[JointPoint] | type[CartesianPoint],
) -> None:
    if arm not in ("left", "right"):
        raise ValueError("Expected a concrete arm")
    if not isinstance(points, tuple) or len(points) < 2:
        raise ValueError("Expected an immutable path with at least two points")
    if any(not isinstance(point, kind) for point in points):
        raise ValueError(f"Expected only {kind.__name__} points")
    if points[0].time_s != 0 or any(a.time_s >= b.time_s for a, b in zip(points, points[1:])):
        raise ValueError("Times must start at zero and increase strictly")


@dataclass(frozen=True)
class JointTrajectory:
    arm: Arm
    points: tuple[JointPoint, ...]

    def __post_init__(self) -> None:
        _check_path(self.arm, self.points, JointPoint)


@dataclass(frozen=True)
class CartesianTrajectory:
    arm: Arm
    points: tuple[CartesianPoint, ...]

    def __post_init__(self) -> None:
        _check_path(self.arm, self.points, CartesianPoint)


Trajectory = JointTrajectory | CartesianTrajectory
