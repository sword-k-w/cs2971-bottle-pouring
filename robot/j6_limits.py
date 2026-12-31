"""Joint checks for automatic J6 volume pulses, in degrees."""

import logging
from math import isfinite

from .errors import RobotError

J6_RETURN_TOL_DEG = 2.0
DRIFT_WARNING_DEG = 0.5


def warn_pulse_drift(actual_deg, expected_deg, *, stage: str) -> None:
    """Report J1–J5 deviations without changing the original pulse reference."""
    if len(actual_deg) != 6 or len(expected_deg) != 6:
        raise RobotError("关节角数量无效")
    drift = []
    for i, (actual, target) in enumerate(zip(actual_deg[:5], expected_deg[:5]), 1):
        if not isfinite(actual) or not isfinite(target):
            raise RobotError(f"J{i} 关节角无效")
        error = actual - target
        if abs(error) > DRIFT_WARNING_DEG + 1e-9:
            drift.append(f"J{i} target={target:.4f}° actual={actual:.4f}° error={error:+.4f}°")
    if drift:
        logging.getLogger(__name__).warning(
            "[WARNING] joint_drift stage=%s %s threshold=%g°", stage, ", ".join(drift), DRIFT_WARNING_DEG,
        )


def within_j6_return(error_deg: float) -> bool:
    # Preserve the inclusive boundary across SDK radian conversions.
    return abs(error_deg) <= J6_RETURN_TOL_DEG + 1e-9
