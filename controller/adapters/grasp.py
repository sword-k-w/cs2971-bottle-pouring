"""Translate a verified post-hold observation into the controller's immutable snapshot."""

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from ..interfaces import GraspBackend, HoldReport, RobotSession
from ..types import (
    BottleState,
    CylinderState,
    GraspResult,
    PourReady,
    RobotState,
    Task,
    Vector3,
)
from ..validation import validate_grasp_session, validate_handoff
from .stage import StageSession


def _identifier(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("invalid_handoff_id")
    return value


def _xyz(value: object) -> Vector3:
    # Freeze JSON arrays. BottleState and CylinderState check the individual numbers.
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("invalid_handoff_vector")
    return value[0], value[1], value[2]


def _post_hold_context(report: HoldReport, robot: RobotSession) -> dict[str, Any]:
    request = report["request"]
    if report["session_id"] != robot.session_id or request["environment"] != robot.mode:
        raise ValueError("handoff_session_mismatch")

    previous = request["previous"]
    command = previous["command"]
    result = previous["result"]
    hold_id = _identifier(report["hold_request_id"])
    if (command["cmd"] != "hold" or command["request_id"] != hold_id
            or _identifier(request["request_id"]) == hold_id):
        raise ValueError("hold_request_mismatch")
    if (previous["executed"] is not True or result["status"] != "feedback_verified"
            or result["feedback"]["holding"] is not True):
        raise ValueError("hold_not_verified")

    context: dict[str, Any] = request["context"]
    observation = _identifier(context["observation_id"])
    if observation == _identifier(report["hold_observation_id"]):
        raise ValueError("stale_observation")
    if report["measurements"]["observation_id"] != observation:
        raise ValueError("measurement_observation_mismatch")
    if context["frame"] != "chassis_base_link":
        raise ValueError("unexpected_handoff_frame")
    return context


def _to_ready(task: Task, report: HoldReport, robot: RobotSession) -> PourReady:
    context = _post_hold_context(report, robot)
    scene = context["scene"]
    payload = scene["payload"]
    status = context.get("robot_status", {})
    motion = status.get("motion", {}) if isinstance(status, dict) else None
    if not isinstance(motion, dict):
        raise TypeError("invalid_handoff_data")
    measured = report["measurements"]
    if context["target"] != task.color:
        raise ValueError("grasp_target_mismatch")
    if scene["holding"] is not True or not payload:
        raise ValueError("missing_held_bottle")
    if context.get("arm", "auto") not in ("auto", payload["arm"]):
        raise ValueError("grasp_arm_mismatch")
    measured_only = robot.mode == "live" and isinstance(robot, StageSession) and robot.policy.measured_only
    flags = (motion.get("is_moving"), motion.get("is_navigating"))
    if any(flag is not False and not (measured_only and flag is None) for flag in flags):
        raise ValueError("base_not_stopped")
    if payload["trial_verified"] is not True or measured["grip_verified"] is not True:
        raise ValueError("grip_not_verified")
    preparation = measured.get("preparation")
    if preparation is not None and not measured_only:
        raise ValueError("invalid_j6_handoff")
    if measured["upright"] is not True and preparation is None:
        raise ValueError("bottle_not_upright")

    return PourReady(
        arm=payload["arm"], preparation=preparation,
        bottle=BottleState(
            color=measured["bottle_color"], height_m=payload["height"], radius_m=payload["radius"],
            grasp_offset_m=payload["offset"], mouth_xyz_m=_xyz(measured["mouth_xyz_m"]),
            axis_local=_xyz(payload["axis_local"]),
        ),
        cylinder=CylinderState(
            rim_xyz_m=_xyz(measured["rim_xyz_m"]), outer_radius_m=measured["outer_radius_m"],
        ),
        robot=RobotState(
            mode=robot.mode, session_id=robot.session_id, handoff_id=uuid4().hex,
            observation_id=context["observation_id"],
            holding=scene["holding"], base_stopped=None if None in flags else True,
            grip_verified=measured["grip_verified"], upright=measured["upright"],
        ),
    )


@dataclass
class GraspAdapter:
    backend: GraspBackend

    def run(self, task: Task, robot: RobotSession) -> GraspResult:
        if not isinstance(robot, RobotSession):
            return GraspResult(False, error="missing_observation_source")
        session_id = robot.session_id
        try:
            validate_grasp_session(robot, session_id)
        except ValueError as exc:
            return GraspResult(False, error=str(exc))
        before = robot.observation_id

        # Backend exceptions (including motion timeouts) go directly to TaskController.
        report = self.backend.grasp_and_transfer(color=task.color, robot=robot)
        try:
            validate_grasp_session(robot, session_id)
            if not isinstance(report, dict):
                return GraspResult(False, error="invalid_handoff_data")
            if "error" in report:
                reason = report.get("error")
                if not isinstance(reason, str) or not reason.strip():
                    return GraspResult(False, error="invalid_grasp_failure")
                return GraspResult(False, error=reason)
            ready = _to_ready(task, report, robot)
            validate_handoff(task, ready, robot, before)
        except KeyError as exc:
            return GraspResult(False, error=f"missing_handoff_field:{exc.args[0]}")
        except ValueError as exc:
            return GraspResult(False, error=str(exc))
        except (TypeError, OverflowError):
            return GraspResult(False, error="invalid_handoff_data")
        return GraspResult(True, ready)
