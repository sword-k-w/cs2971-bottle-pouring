"""Structural session checks shared by the mock and live assemblies.

Motion authorization stays with the runtime backend and its supervision
policy; these checks only verify session identity, phase and handoff binding.
"""

from math import hypot

from .interfaces import RobotSession
from .types import PourReady, PourState, SessionPhase, Task


def validate_initial_conditions(task: Task, initial_volume_ml: float | None) -> None:
    if not 5.0 <= task.target_ml <= 50.0:
        raise ValueError("target_out_of_range")
    if type(initial_volume_ml) not in (int, float) or initial_volume_ml != 0:
        raise ValueError("empty_cylinder_required")


def validate_session(robot: RobotSession, session_id: str) -> None:
    if robot.mode not in ("mock", "live"):
        raise ValueError("unknown_session_mode")
    if not isinstance(session_id, str) or not session_id.strip() or robot.session_id != session_id:
        raise ValueError("session_mismatch")


def validate_grasp_session(robot: RobotSession, session_id: str) -> None:
    validate_session(robot, session_id)
    if robot.phase != "grasp" or robot.handoff_id is not None:
        raise ValueError("grasp_control_required")


def validate_binding(robot: RobotSession, ready: PourReady, *phases: SessionPhase) -> None:
    """After acceptance, frames may advance within the same verified hold."""
    validate_session(robot, ready.robot.session_id)
    if robot.mode != ready.robot.mode or robot.handoff_id != ready.robot.handoff_id:
        raise ValueError("handoff_mismatch")
    if robot.phase not in phases:
        raise ValueError("control_phase_mismatch")
    if not isinstance(robot.observation_id, str) or not robot.observation_id.strip():
        raise ValueError("missing_observation")


def validate_handoff(
    task: Task, ready: PourReady, robot: RobotSession, previous_observation: str | None,
) -> None:
    # PourReady already checks holding, grip, base, upright and individual dimensions.
    if ready.robot.mode != robot.mode or ready.robot.session_id != robot.session_id:
        raise ValueError("handoff_session_mismatch")
    if ready.bottle.color != task.color:
        raise ValueError("bottle_color_mismatch")
    observation = ready.robot.observation_id
    if not observation.strip() or observation == previous_observation or observation != robot.observation_id:
        raise ValueError("stale_observation")

    # In the mock upright hold the mouth and rim lie on their vertical axes.
    x, y, z = ready.bottle.mouth_xyz_m
    cx, cy, cz = ready.cylinder.rim_xyz_m
    if z <= cz or hypot(x - cx, y - cy) <= ready.bottle.radius_m + ready.cylinder.outer_radius_m:
        raise ValueError("invalid_hold_geometry")


def validate_hold(state: PourState) -> None:
    if (state.upright is not True or state.angle_deg != 0.0
            or state.grip_verified is not True or state.base_stopped is not True):
        raise ValueError("unverified_upright_hold")
