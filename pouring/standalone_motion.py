"""Stop handling for standalone commands without a task-level robot owner."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Protocol


class HoldingRobot(Protocol):
    def hold(self) -> None: ...


def describe_failure(exc: BaseException) -> str:
    """Even an SDK exception with an empty or broken formatter must allow a stop."""
    try:
        detail = str(exc).strip()
    except Exception:  # noqa: BLE001 - third-party exception formatter
        detail = ""
    name = type(exc).__name__
    return f"{name}: {detail}" if detail else name


def request_hold(
    robot: HoldingRobot, *, return_upright: Callable[[], object] | None = None,
) -> list[str]:
    """Attempt hold even when a preceding stop step fails. Never retry a motion."""
    errors = []

    def attempt(name: str, action: Callable[[], object]) -> None:
        try:
            action()
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - continue remaining stop steps
            errors.append(f"{name}: {describe_failure(exc)}")

    clear = getattr(robot, "clear_action_queue", None)
    if clear is not None:
        attempt("clear_action_queue", clear)
    # Only known, completed motions may use the normal upright recovery path.
    if return_upright is not None and not errors:
        attempt("return_upright", return_upright)
    attempt("hold", robot.hold)
    return errors


def failure_message(message: str, stop_errors: list[str]) -> str:
    if stop_errors:
        return f"{message} (stop unconfirmed: {', '.join(stop_errors)})"
    return message


@contextmanager
def guard_motion(
    robot: HoldingRobot, error_type: type[RuntimeError] = RuntimeError,
) -> Iterator[None]:
    """On an unknown motion outcome, request a hold without another trajectory."""
    try:
        yield
    except (Exception, KeyboardInterrupt) as failure:
        errors = request_hold(robot)
        message = failure_message(f"motion failed: {describe_failure(failure)}", errors)
        raise error_type(message) from failure
