"""Value invariants shared by all backends."""

import unittest
from dataclasses import replace
from math import inf, nan
from typing import get_args

from robot.feedback import (
    ArmState,
    BaseState,
    GripperState,
    HeadState,
    LiftState,
    Observation,
    RobotFeedback,
    SensorFrame,
)
from robot.results import (
    Device,
    DeviceStop,
    ExecutionResult,
    Failure,
    StopResult,
    TrajectoryResult,
    ValidationResult,
)
from robot.trajectory import (
    CartesianPoint,
    CartesianTrajectory,
    JointPoint,
    JointTrajectory,
)
from robot.types import ActionContext, Arm, JointPositions, Pose, SessionPhase

JOINTS: JointPositions = (0, 0, 0, 0, 0, 0)
POSE = Pose((0.3, 0.2, 0.1), (0, 0, 0, 1))
ARM = ArmState(JOINTS, POSE, sampled_at_s=1, is_moving=False, health="OK")
ERROR = Failure("timeout", "Device did not respond")


class TrajectoryTests(unittest.TestCase):
    def test_dwell_and_strict_time_order(self) -> None:
        start = JointPoint(0, JOINTS)
        end = replace(start, time_s=1)
        path = JointTrajectory("left", (start, end))
        for points in ((start,), (end, end), (start, start), (start, end, start)):
            with self.subTest(points=points), self.assertRaises(ValueError):
                replace(path, points=points)
        with self.assertRaises(ValueError):
            replace(path, points=[start, end])  # type: ignore[arg-type]

    def test_pose_and_joint_units(self) -> None:
        for angles in (JOINTS[:-1], (*JOINTS[:-1], nan), (*JOINTS[:-1], False)):
            with self.subTest(angles=angles), self.assertRaises(ValueError):
                replace(JointPoint(0, JOINTS), positions_rad=angles)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            replace(POSE, quaternion_xyzw=(0, 0, 0, 2))
        with self.assertRaises(ValueError):
            replace(POSE, position_m=(0, inf, 0))

    def test_cartesian_path_rejects_mixed_points_or_sides(self) -> None:
        start = CartesianPoint(0, POSE)
        path = CartesianTrajectory("right", (start, CartesianPoint(1, POSE)))
        with self.assertRaises(ValueError):
            replace(path, arm="both")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            replace(path, points=(start, JointPoint(1, JOINTS)))  # type: ignore[arg-type]
        for time_s in (-1, inf, nan, True):
            with self.subTest(time_s=time_s), self.assertRaises(ValueError):
                CartesianPoint(time_s, POSE)

    def test_action_context_requires_motion_phase_and_correct_handoff(self) -> None:
        context = ActionContext("s", "grasp", None, 1, "frame", 0, "req", 4.5)
        for phase in get_args(SessionPhase):
            if phase in ("pour", "reset"):
                replace(context, phase=phase, handoff_id="hold")
            else:
                with self.assertRaises(ValueError):
                    replace(context, phase=phase, handoff_id="hold")
            if phase != "grasp":
                with self.assertRaises(ValueError):
                    replace(context, phase=phase)
        for changes in (dict(epoch=-1), dict(capture_seq=True), dict(request_id=" "), dict(deadline=inf)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(context, **changes)


class FeedbackTests(unittest.TestCase):
    def setUp(self) -> None:
        grip = GripperState(0.2, "CANDIDATE", sampled_at_s=1, is_moving=False, health="OK")
        self.arms: dict[Arm, ArmState] = {"left": ARM, "right": ARM}
        self.state = RobotFeedback(
            "s", 7, 1, self.arms, {"left": grip, "right": grip},
            LiftState(0.3, sampled_at_s=1, is_moving=False, health="OK"),
            BaseState(False, sampled_at_s=1, is_moving=False, health="OK"),
            HeadState(0, 0, sampled_at_s=1, is_moving=False, health="OK"), "OK",
        )
        self.frame = SensorFrame("head_rgb", "optical", 1, "device", "camera",
                                 "rgb8", (1, 1, 3), bytes(3))

    def test_independent_capture_and_sample_identity(self) -> None:
        obs = Observation("s", "hash", 2, 1, self.state, {}, "calibration")
        later = replace(obs, capture_seq=3, state=replace(self.state, sample_seq=10))
        self.assertEqual(obs.observation_id, later.observation_id)
        self.assertEqual((obs.capture_seq, obs.state.sample_seq), (2, 7))
        with self.assertRaises(ValueError):
            replace(obs, session_id="other")

    def test_input_mutation_does_not_change_snapshot(self) -> None:
        frames = {"head_rgb": self.frame}
        obs = Observation("s", "hash", 2, 1, self.state, frames, "calibration")
        frames.clear()
        self.arms.clear()
        self.assertEqual(obs.frames["head_rgb"], self.frame)
        self.assertEqual(obs.state.arms["left"], ARM)
        with self.assertRaises(TypeError):
            obs.frames["head_rgb"] = self.frame  # type: ignore[index]
        with self.assertRaises(ValueError):
            replace(obs, frames={"wrist": self.frame})

    def test_device_coverage_and_health(self) -> None:
        with self.assertRaises(ValueError):
            replace(self.state, arms={"left": ARM})
        unknown = replace(self.state.base, health="UNKNOWN", is_moving=None)
        with self.assertRaises(ValueError):
            replace(self.state, base=unknown)
        self.assertIsNone(replace(self.state, base=unknown, health="UNKNOWN").base.is_moving)
        with self.assertRaises(ValueError):
            replace(self.state.head, pitch_rad=nan)

    def test_packed_images(self) -> None:
        depth = replace(self.frame, source="head_depth", shape=(1, 1),
                        encoding="depth_f32le_m", data=bytes(4))
        for frame in (self.frame, depth):
            with self.assertRaises(ValueError):
                replace(frame, data=bytes(2))
            with self.assertRaises(ValueError):
                replace(frame, data=bytearray(frame.data))  # type: ignore[arg-type]


class ResultTests(unittest.TestCase):
    def test_success_requires_feedback_and_trajectory_endpoint(self) -> None:
        result = TrajectoryResult("r", "SUCCEEDED", ARM, 1, last_confirmed_index=1)
        for changes in (dict(state=None), dict(state=replace(ARM, health="FAULT")),
                        dict(last_confirmed_index=None), dict(error=ERROR), dict(elapsed_s=nan)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(result, **changes)

    def test_success_rejects_measured_active_motion(self) -> None:
        # Unknown standstill passes under the measured-only site policy.
        ExecutionResult("r", "SUCCEEDED", replace(ARM, is_moving=None), 1)
        with self.assertRaises(ValueError):
            ExecutionResult("r", "SUCCEEDED", replace(ARM, is_moving=True), 1)
        with self.assertRaises(ValueError):
            base = BaseState(True, sampled_at_s=1, is_moving=False, health="OK")
            ExecutionResult("r", "SUCCEEDED", base, 1)

    def test_rejection_and_preflight_have_distinct_evidence(self) -> None:
        failure = Failure("limit", "Point exceeds joint limit")
        ValidationResult(False, failure, point_index=1)
        with self.assertRaises(ValueError):
            ValidationResult(True, point_index=1)
        rejected = TrajectoryResult("r", "REJECTED", None, 0, failure)
        with self.assertRaises(ValueError):
            replace(rejected, last_confirmed_index=0)
        with self.assertRaises(ValueError):
            replace(rejected, error=None)

    def test_unknown_outcome_and_interruption(self) -> None:
        unknown = ExecutionResult[ArmState]("r", "UNKNOWN", None, 2, ERROR)
        self.assertEqual(replace(unknown, stop_confirmed=True).status, "UNKNOWN")
        with self.assertRaises(ValueError):
            replace(unknown, status="INTERRUPTED")
        replace(unknown, status="INTERRUPTED", stop_confirmed=True)

    def test_stop_scope_and_missing_confirmation(self) -> None:
        done = DeviceStop(True, True)
        base = StopResult("s", "cancel", {"base": done}, scope="base")
        self.assertTrue(base.confirmed)
        with self.assertRaises(ValueError):
            replace(base, scope="robot")
        devices = {key: done for key in get_args(Device)}
        stopped = StopResult("s", "cancel", devices)
        devices["right_arm"] = DeviceStop(True, None, ERROR)
        self.assertTrue(stopped.confirmed)
        self.assertFalse(replace(stopped, devices=devices).confirmed)
        devices["right_arm"] = DeviceStop(True, False, ERROR)
        self.assertFalse(replace(stopped, devices=devices).confirmed)
