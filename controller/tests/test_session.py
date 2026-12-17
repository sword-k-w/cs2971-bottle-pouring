"""Integration checks for one shared session with changing observations."""

from dataclasses import replace
import unittest
from unittest.mock import patch

from controller.adapters.mock import MockReset, bind_executor, build_mock_controller
from controller.adapters.session import MockSession
from controller.examples.grasp_example import DemoGrasp
from controller.interfaces import TaskSession
from controller.state_machine import OperatorAction
from controller.types import PourResult, Task


class SessionTests(unittest.TestCase):
    task = Task("blue", 40)

    def setUp(self) -> None:
        self.robot = MockSession()
        result = DemoGrasp().run(self.task, self.robot)
        assert result.ready is not None
        self.ready = result.ready

    def test_refresh_during_motion_keeps_the_original_handoff(self) -> None:
        robot = self.robot
        self.assertIsInstance(robot, TaskSession)
        self.assertIsNone(robot.handoff_id)
        robot.transfer(self.ready, "pour")
        executor = bind_executor(robot, self.ready)
        observations = [robot.observation_id]
        executor.get_state()
        observations.append(robot.observation_id)
        self.assertTrue(executor.tilt_to(15, 1).success)
        observations.append(robot.observation_id)
        self.assertTrue(executor.return_upright().success)
        observations.append(robot.observation_id)
        self.assertEqual(len(set(observations)), 4)
        self.assertEqual(self.ready.robot.observation_id, observations[0])
        self.assertEqual(robot.handoff_id, self.ready.robot.handoff_id)
        robot.transfer(self.ready, "reset")
        self.assertFalse(executor.tilt_to(10, 1).success)
        executor.stop()
        self.assertEqual(robot.phase, "reset")
        self.assertTrue(MockReset().run(robot).success)
        robot.transfer(self.ready, "finished")
        self.assertIsNone(robot.handoff_id)
        self.assertFalse(executor.return_upright().success)
        self.assertFalse(MockReset().run(robot).success)

    def test_stale_snapshot_rejected_before_acceptance(self) -> None:
        self.robot.publish_observation("new", phase="grasp", handoff_id=None)
        with self.assertRaisesRegex(ValueError, "stale_observation"):
            self.robot.transfer(self.ready, "pour")
        self.assertIsNone(self.robot.handoff_id)
        self.assertEqual(self.robot.phase, "grasp")

    def test_executor_stop_during_pause_revokes_the_hold_without_release(self) -> None:
        robot = self.robot
        robot.transfer(self.ready, "pour")
        executor = bind_executor(robot, self.ready)
        robot.transfer(self.ready, "paused")
        executor.stop()
        self.assertEqual(robot.phase, "stopped")
        self.assertIsNone(robot.handoff_id)
        self.assertTrue(robot.state.grip_verified)
        with self.assertRaises(ValueError):
            robot.publish_observation("late", phase="paused", handoff_id=self.ready.robot.handoff_id)

    def test_wrong_handoff_cannot_publish_bind_or_reset(self) -> None:
        robot = self.robot
        robot.transfer(self.ready, "pour")
        other = replace(self.ready, robot=replace(self.ready.robot, handoff_id="old"))
        with self.assertRaisesRegex(ValueError, "handoff_mismatch"):
            bind_executor(robot, other)
        with self.assertRaisesRegex(ValueError, "handoff_mismatch"):
            robot.transfer(other, "reset")
        with self.assertRaises(ValueError):
            robot.publish_observation("late", phase="grasp", handoff_id=None)
        with self.assertRaises(ValueError):
            robot.publish_observation("late", phase="pour", handoff_id="old")
        self.assertEqual(robot.observation_id, self.ready.robot.observation_id)
        self.assertEqual(robot.phase, "pour")
        self.assertFalse(DemoGrasp().run(self.task, robot).success)
        self.assertFalse(MockReset().run(robot).success)

    def test_phase_and_feedback_gate_transfer(self) -> None:
        robot = self.robot
        with self.assertRaisesRegex(ValueError, "invalid_control_transfer"):
            robot.transfer(self.ready, "reset")
        robot.transfer(self.ready, "pour")
        executor = bind_executor(robot, self.ready)
        self.assertTrue(executor.tilt_to(15, 1).success)
        with self.assertRaisesRegex(ValueError, "unverified_upright_hold"):
            robot.transfer(self.ready, "reset")
        self.assertTrue(executor.return_upright().success)
        robot.transfer(self.ready, "paused")
        self.assertTrue(executor.get_state().upright)
        self.assertFalse(executor.tilt_to(10, 1).success)
        self.assertFalse(executor.return_upright().success)
        self.assertTrue(robot.state.upright)
        robot.transfer(self.ready, "pour")
        self.assertTrue(executor.tilt_to(10, 1).success)
        robot.stop()
        self.assertIsNone(robot.handoff_id)
        self.assertFalse(executor.return_upright().success)
        self.assertEqual(robot.state.angle_deg, 10)
        with self.assertRaises(ValueError):
            robot.transfer(self.ready, "pour")

    def test_pause_accepts_next_frame_from_same_hold(self) -> None:
        actions: tuple[OperatorAction, ...] = ("resume", "finish")
        for action in actions:
            def operator(_: PourResult) -> OperatorAction:
                robot = controller.robot
                self.assertEqual(robot.phase, "paused")
                robot.publish_observation("next", phase="paused", handoff_id=robot.handoff_id)
                return action

            controller = build_mock_controller(
                [{"status": "error", "reason": "lost"}, {"status": "ok", "volume_ml": 40}],
                operator=operator,
            )
            with self.subTest(action=action):
                result = controller.run(self.task, initial_volume_ml=0)
                self.assertTrue(result.completed, result.error)
                self.assertEqual(result.success, action == "resume")
                self.assertEqual(controller.robot.phase, "finished")
                self.assertIsNone(controller.robot.handoff_id)

    def test_revocation_during_state_check_prevents_pour(self) -> None:
        controller = build_mock_controller([])
        robot = controller.robot
        assert isinstance(robot, MockSession)
        publish = robot.publish_observation

        def revoke(observation_id: str, **source: object) -> None:
            publish(observation_id, phase=robot.phase, handoff_id=robot.handoff_id)
            if source["phase"] == "pour":
                robot.stop()

        with patch.object(robot, "publish_observation", side_effect=revoke), \
                patch.object(controller.pour, "run") as pour, \
                patch.object(controller.reset, "run") as reset:
            result = controller.run(self.task, initial_volume_ml=0)
        self.assertEqual(result.error, "handoff_mismatch")
        pour.assert_not_called()
        reset.assert_not_called()
