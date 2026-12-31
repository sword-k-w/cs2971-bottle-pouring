"""Failures raised outside the normal motion result path."""


class RobotError(Exception):
    """Base for device and runtime errors."""


class StateReadError(RobotError):
    """Required state could not be verified."""


class TransientReadError(StateReadError):
    """Transport failure of a read-only operation, never a rejected command."""


class ConsoleReadError(TransientReadError):
    """A retryable console response with a bounded, non-sensitive diagnosis."""

    def __init__(self, path: str, status: int, category: str) -> None:
        self.status = status
        self.category = category
        super().__init__(f"控制台 {path} HTTP {status} ({category})")


class MapStreamUnavailable(StateReadError):
    """No fresh map samples. Does not include status, command or frame errors."""


class MapStreamTimeout(MapStreamUnavailable, TransientReadError):
    """A timed-out pose read also supports existing read-only transport retries."""


class ObservationError(RobotError):
    """The capture could not be published."""


class RobotTimeout(RobotError):
    """The operation exceeded its time budget."""


class ConsoleJointConflict(RobotError):
    """The console explicitly rejected a joint task with HTTP 409."""


class ConsolePose502(RobotError):
    """The pose POST returned 502. Its execution status is unknown."""

    def __init__(self) -> None:
        super().__init__("控制台 pose HTTP 502")


class ConnectionLost(RobotError):
    """The robot connection was lost."""


class StopUnconfirmed(RobotError):
    """The session adapter cannot confirm a requested stop."""
