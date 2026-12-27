"""Provider-neutral single-stage targets. Never issue commands from a planner."""
import math


def vector(value, length):
    if not isinstance(value, (list, tuple)) or len(value) != length or not all(
            type(x) in (int, float) and math.isfinite(x) for x in value):
        raise ValueError(f"Expected {length} finite numbers, got {value!r}")
    return list(value)


def validate(plan, context):
    if not isinstance(plan, dict):
        raise ValueError("Expected a JSON object")
    if context["stage"] == "dock":
        if set(plan) != {"base_xy_yaw_deg"}:
            raise ValueError("Expected base_xy_yaw_deg")
        return {"base_xy_yaw_deg": vector(plan["base_xy_yaw_deg"], 3)}
    if set(plan) != {"arm", "xyz_m", "zyx_deg"}:
        raise ValueError("Expected only arm, xyz_m, zyx_deg")
    side = plan["arm"]
    if side not in ("left", "right", "auto") or context["arm"] not in ("auto", side):
        raise ValueError("Invalid arm or conflict with requested arm")
    angles = vector(plan["zyx_deg"], 3)
    if max(map(abs, angles)) > 180:
        raise ValueError("Angles must be in [-180, 180] degrees")
    return dict(arm=side, xyz_m=vector(plan["xyz_m"], 3), zyx_deg=angles)
