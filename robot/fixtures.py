"""Small synthetic samples for independent module tests. No hardware calibration."""

from struct import pack

from .feedback import (
    ArmState, BaseState, GripperState, HeadState, LiftState, RobotFeedback, SensorFrame,
)
from .types import Arm, Pose


def sample_feedback(session_id: str, *, holding: Arm | None = None) -> RobotFeedback:
    """Start at rest near the example cylinder. Contact alone does not verify a grasp."""
    if holding not in (None, "left", "right"):
        raise ValueError("Invalid holding side")

    def arm(y: float) -> ArmState:
        pose = Pose((0.5, y, 0.92), (0, 0, 0, 1))
        return ArmState((0, 0, 0, 0, 0, 0), pose, sampled_at_s=0, is_moving=False, health="OK")

    def gripper(side: Arm) -> GripperState:
        return GripperState(0.2 if side == holding else 0.8, "CANDIDATE" if side == holding else "NONE",
                            sampled_at_s=0, is_moving=False, health="OK")

    return RobotFeedback(
        session_id, 0, 0, {"left": arm(0.1), "right": arm(-0.1)},
        {"left": gripper("left"), "right": gripper("right")},
        LiftState(0.3, sampled_at_s=0, is_moving=False, health="OK"),
        BaseState(False, (0, 0, 0), sampled_at_s=0, is_moving=False, health="OK"),
        HeadState(0, 0, sampled_at_s=0, is_moving=False, health="OK"), "OK",
    )


def sample_frames(timestamp_s: float = 0) -> dict[str, SensorFrame]:
    """2x2 RGB and depth frames for checking source, shape and encoding."""
    frames = {
        source: SensorFrame(source, source + "_optical", timestamp_s, "host_receive", "mock",
                            "rgb8", (2, 2, 3), bytes([16, 64, 192]) * 4)
        for source in ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")
    }
    frames["head_depth"] = SensorFrame(
        "head_depth", "head_depth_optical", timestamp_s, "host_receive", "mock",
        "depth_f32le_m", (2, 2), pack("<4f", 0.5, 0.6, 0.7, float("nan")),
    )
    return frames
