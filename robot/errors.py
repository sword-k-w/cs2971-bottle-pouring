"""Failures raised outside the normal motion result path."""


class RobotError(Exception):
    """Base for device and runtime errors."""


class StateReadError(RobotError):
    """Required state could not be verified."""


class TransientReadError(StateReadError):
    """Transport failure of a read-only operation, never a rejected command."""


class ObservationError(RobotError):
    """The capture could not be published."""


class RobotTimeout(RobotError):
    """The operation exceeded its time budget."""


class ConsoleJointConflict(RobotError):
    """The console explicitly rejected a joint task with HTTP 409."""


class ConnectionLost(RobotError):
    """The robot connection was lost."""


class StopUnconfirmed(RobotError):
    """The session adapter cannot confirm a requested stop."""
