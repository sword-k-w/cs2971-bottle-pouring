"""Planning observations, feedback and revocation in the default task session."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from controller.adapters.grasp import GraspAdapter
from controller.adapters.mock import build_mock_controller
from controller.adapters.runtime_session import RuntimeSession
from controller.examples.module_fixtures import TASK, HeldBottle, action
from controller.examples.robot_reset import ExampleReset
from controller.examples.trajectory_executor import TrajectoryExecutor
from controller.state_machine import OperatorAction
from controller.types import PourResult, PourState
from robot.errors import RobotError
from robot.fixtures import sample_feedback
from robot.mock import MockRobot


class SessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.robot = RuntimeSession(MockRobot(sample_feedback("session")))
        self.grasp = self.robot.start_grasp(TASK, initial_volume_ml=0)
        self.assertEqual(self.grasp.gripper.close("left", context=action(self.grasp)).status, "SUCCEEDED")
        result = GraspAdapter(HeldBottle(self.grasp)).run(TASK, self.robot.stage)
        assert result.ready is not None
        self.ready = result.ready

    def test_only_capture_changes_observation_and_preserves_handoff(self) -> None:
        robot = self.robot
        devices = robot.start_pour(self.ready)
        executor = TrajectoryExecutor(devices, self.ready)
        original = self.ready.robot.observation_id
        before = devices.get_state(timeout_s=1)
        executor.get_state()
        self.assertGreater(devices.get_state(timeout_s=1).sample_seq, before.sample_seq)
        self.assertEqual(robot.observation_id, original)
        self.assertTrue(executor.tilt_to(15, 1).success)
        tilt_frame = robot.observation_id
        self.assertTrue(executor.return_upright().success)
        self.assertEqual(len({original, tilt_frame, robot.observation_id}), 3)
        self.assertEqual(executor.ready.robot.observation_id, original)
        self.assertEqual(robot.handoff_id, self.ready.robot.handoff_id)
        reset = robot.start_reset()
        with self.assertRaises(RobotError):
            executor.stop()
        self.assertTrue(ExampleReset(reset, self.ready).run(robot.stage).success)
        robot.finish()
        self.assertIsNone(robot.handoff_id)
        with self.assertRaises(RobotError):
            executor.return_upright()

    def test_stale_snapshot_rejected_before_acceptance(self) -> None:
        self.grasp.get_observation(required=(), timeout_s=1)
        with self.assertRaisesRegex(ValueError, "stale_observation"):
            self.robot.start_pour(self.ready)
        self.assertIsNone(self.robot.handoff_id)
        self.assertEqual(self.robot.phase, "grasp")

    def test_only_current_pause_view_can_stop(self) -> None:
        executor = TrajectoryExecutor(self.robot.start_pour(self.ready), self.ready)
        paused = self.robot.pause()
        with self.assertRaises(RobotError):
            executor.stop()
        self.assertEqual(paused.gripper.get_state("left").contact, "CANDIDATE")
        paused.stop()
        self.assertEqual(self.robot.phase, "stopped")
        self.assertIsNone(self.robot.handoff_id)
        with self.assertRaises(RobotError):
            paused.get_observation(required=(), timeout_s=1)

    def test_wrong_handoff_cannot_publish_bind_or_reset(self) -> None:
        robot = self.robot
        devices = robot.start_pour(self.ready)
        other = replace(self.ready, robot=replace(self.ready.robot, handoff_id="old"))
        with self.assertRaisesRegex(ValueError, "handoff_mismatch"):
            TrajectoryExecutor(devices, other)
        with self.assertRaisesRegex(ValueError, "handoff_mismatch"):
            robot.transfer(other, "reset")
        with self.assertRaises(ValueError):
            robot.publish_observation("late", phase="grasp", handoff_id=None)
        with self.assertRaises(ValueError):
            robot.publish_observation("late", phase="pour", handoff_id="old")
        self.assertEqual(robot.observation_id, self.ready.robot.observation_id)
        self.assertEqual(robot.phase, "pour")

    def test_phase_and_feedback_gate_transfer(self) -> None:
        with self.assertRaises(ValueError):
            self.robot.start_reset()
        executor = TrajectoryExecutor(self.robot.start_pour(self.ready), self.ready)
        self.assertTrue(executor.tilt_to(15, 1).success)
        with self.assertRaisesRegex(RobotError, "unverified_mock_hold"):
            self.robot.pause()
        self.assertTrue(executor.return_upright().success)
        self.robot.pause()
        resumed = TrajectoryExecutor(self.robot.resume(), self.ready)
        with self.assertRaises(RobotError):
            executor.tilt_to(10, 1)
        self.assertTrue(resumed.tilt_to(10, 1).success)
        self.robot.stop()
        with self.assertRaises(RobotError):
            resumed.return_upright()
        with self.assertRaises(ValueError):
            self.robot.start_reset()

    def test_pause_accepts_next_frame_from_same_hold(self) -> None:
        actions: tuple[OperatorAction, ...] = ("resume", "finish")
        for choice in actions:
            with self.subTest(action=choice):
                self._check_pause_frame(choice)

    def _check_pause_frame(self, action: OperatorAction) -> None:
        def operator(_: PourResult) -> OperatorAction:
            robot = controller.robot
            self.assertEqual(robot.phase, "paused")
            frame = robot.stage.view.get_observation(required=(), timeout_s=1)
            self.assertEqual(robot.observation_id, frame.observation_id)
            return action

        controller = build_mock_controller(
            [{"status": "error", "reason": "lost"}, {"status": "ok", "volume_ml": 40}],
            operator=operator,
        )
        result = controller.run(TASK, initial_volume_ml=0)
        self.assertTrue(result.completed, result.error)
        self.assertEqual(result.success, action == "resume")
        self.assertEqual(controller.robot.phase, "finished")
        self.assertIsNone(controller.robot.handoff_id)

    def test_revocation_during_state_check_prevents_pour(self) -> None:
        controller = build_mock_controller([])
        get_state = TrajectoryExecutor.get_state

        def revoke(executor: TrajectoryExecutor) -> PourState:
            feedback = get_state(executor)
            controller.robot.stop()
            return feedback

        with patch.object(TrajectoryExecutor, "get_state", autospec=True, side_effect=revoke), \
                patch.object(controller.pour, "run") as pour, \
                patch.object(controller, "reset_factory") as reset:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "handoff_mismatch")
        pour.assert_not_called()
        reset.assert_not_called()
