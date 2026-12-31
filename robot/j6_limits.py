"""Return tolerance for automatic J6 volume pulses, in degrees."""

J6_RETURN_TOL_DEG = 2.0


def within_j6_return(error_deg: float) -> bool:
    # Preserve the inclusive boundary across SDK radian conversions.
    return abs(error_deg) <= J6_RETURN_TOL_DEG + 1e-9
