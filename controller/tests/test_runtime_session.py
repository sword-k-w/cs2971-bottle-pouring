"""Task ownership and revocation across the public mock device interfaces."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from controller.adapters.grasp import GraspAdapter
from controller.adapters.runtime_session import RuntimeSession
from controller.examples.module_fixtures import TASK, HeldBottle, action
from controller.examples.robot_reset import ExampleReset
from controller.examples.trajectory_executor import TrajectoryExecutor
from controller.interfaces import RobotSession, TaskSession
from controller.types import Task
from robot.errors import RobotError, StopUnconfirmed
from robot.fixtures import sample_feedback
from robot.mock import MockRobot
from robot.results import Device
from robot.trajectory import JointPoint, JointTrajectory


class RuntimeSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runtime = MockRobot()
        self.session = RuntimeSession(self.runtime)

    def test_preflight_rejects_before_issuing_devices(self) -> None:
        session = self.session
        with patch.object(self.runtime, "grasp") as grasp, patch.object(self.runtime, "stop") as stop:
            for task, initial in ((TASK, None), (TASK, 1), (Task("blue", 51), 0)):
                with self.subTest(task=task, initial=initial), self.assertRaises(ValueError):
                    session.start_grasp(task, initial_volume_ml=initial)
            with patch.object(self.runtime, "mode", "live"), self.assertRaisesRegex(
                ValueError, "mock_session_required"
            ):
                session.start_grasp(TASK, initial_volume_ml=0)
            grasp.assert_not_called()
            stop.assert_not_called()
        with self.assertRaisesRegex(ValueError, "no_active_stage"):
            _ = session.stage

    def test_module_stop_is_visible_and_preserves_original_evidence(self) -> None:
        session = self.session
        session.start_grasp(TASK, initial_volume_ml=0)
        session.stage.stop()
        self.assertEqual(session.phase, "stopped")
        session.stop()
        result = session.stop_result
        assert result is not None
        self.assertTrue(result.confirmed)
        self.assertEqual(result.reason, "module_stop")
        session.stop(reason="another_request")
        self.assertIs(session.stop_result, result)

    def test_unconfirmed_stop_remains_terminal_on_repeated_request(self) -> None:
        unconfirmed: tuple[Device, ...] = ("right_arm",)
        session = RuntimeSession(MockRobot(unconfirmed=unconfirmed))
        session.start_grasp(TASK, initial_volume_ml=0)
        with self.assertRaises(StopUnconfirmed):
            session.stage.stop()
        for _ in range(2):
            with self.assertRaises(StopUnconfirmed):
                session.stop()
        self.assertEqual(session.phase, "stopped")
        result = session.stop_result
        assert result is not None
        self.assertFalse(result.confirmed)
        self.assertIsNot(result.devices["right_arm"].confirmed, True)

    def test_stop_requires_whole_robot_evidence_from_this_session(self) -> None:
        session = self.session
        session.start_grasp(TASK, initial_volume_ml=0)
        result = self.runtime.stop(reason="fault")
        for invalid in (
            replace(result, session_id="other"),
            replace(result, scope="base", devices={"base": result.devices["base"]}),
        ):
            with self.subTest(scope=invalid.scope), patch.object(
                self.runtime, "stop", return_value=invalid
            ), self.assertRaises(StopUnconfirmed):
                session.stop()


class HandoffTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runtime = MockRobot(sample_feedback("task-1"))
        self.session = RuntimeSession(self.runtime)
        self.grasp = self.session.start_grasp(TASK, initial_volume_ml=0)
        self.assertEqual(self.grasp.gripper.close("left", context=action(self.grasp)).status, "SUCCEEDED")
        report = GraspAdapter(HeldBottle(self.grasp)).run(TASK, self.session.stage)
        assert report.ready is not None
        self.ready = report.ready

    def test_one_session_with_scoped_views_and_verified_finish(self) -> None:
        session = self.session
        self.assertIsInstance(session, TaskSession)
        self.assertIsInstance(session.stage, RobotSession)
        self.assertNotIsInstance(session.stage, TaskSession)
        self.assertIs(session.stage.view, self.grasp)
        with self.assertRaisesRegex(ValueError, "grasp_already_started"):
            session.start_grasp(TASK, initial_volume_ml=0)
        pour = session.start_pour(self.ready)
        self.assertIs(session.stage.view, pour)
        self.assertFalse(hasattr(pour.gripper, "open"))
        with self.assertRaises(RobotError):
            self.grasp.get_state(timeout_s=1)
        reset = session.start_reset()
        self.assertEqual(reset.session_id, self.grasp.session_id)
        self.assertEqual(session.handoff_id, self.ready.robot.handoff_id)
        with self.assertRaises(RobotError):
            pour.stop()
        with self.assertRaisesRegex(RobotError, "mock_release_unconfirmed"):
            session.finish()
        self.assertIs(session.stage.view, reset)
        self.assertTrue(ExampleReset(reset, self.ready).run(session.stage).success)
        session.finish()
        self.assertEqual(session.phase, "finished")
        self.assertIsNone(session.handoff_id)
        self.assertIsNone(session.observation_id)
        with self.assertRaises(ValueError):
            _ = session.stage
        with self.assertRaises(RobotError):
            reset.get_state(timeout_s=1)

    def test_bad_handoff_never_grants_pour(self) -> None:
        ready = self.ready
        for invalid in (
            replace(ready, robot=replace(ready.robot, session_id="other")),
            replace(ready, robot=replace(ready.robot, mode="live")),
            replace(ready, bottle=replace(ready.bottle, color="red")),
            replace(ready, bottle=replace(ready.bottle, mouth_xyz_m=ready.cylinder.rim_xyz_m)),
        ):
            with self.subTest(ready=invalid), self.assertRaises(ValueError):
                self.session.start_pour(invalid)
        with self.assertRaisesRegex(RobotError, "unverified_mock_hold"):
            self.session.start_pour(replace(ready, arm="right"))
        self.grasp.get_observation(required=(), timeout_s=1)
        with self.assertRaisesRegex(ValueError, "stale_observation"):
            self.session.start_pour(ready)
        self.assertIsNone(self.session.handoff_id)
        self.assertIs(self.session.stage.view, self.grasp)

    def test_confirmation_requires_a_capture_under_the_current_grant(self) -> None:
        session = self.session
        original = self.ready.robot.observation_id
        pour = session.start_pour(self.ready)
        with self.assertRaisesRegex(ValueError, "observation_source_mismatch"):
            session.publish_observation(original, phase="pour", handoff_id=session.handoff_id)
        obs = pour.get_observation(required=(), timeout_s=1)
        session.publish_observation(obs.observation_id, phase="pour", handoff_id=session.handoff_id)
        # No intervening capture. Even the next pour grant has a different epoch.
        for transition in (session.pause, session.resume, session.start_reset):
            view = transition()
            self.assertEqual(session.observation_id, obs.observation_id)
            with self.subTest(phase=view.phase), self.assertRaisesRegex(ValueError, "observation_source_mismatch"):
                session.publish_observation(obs.observation_id, phase=view.phase, handoff_id=view.handoff_id)
        current = session.stage.view.get_observation(required=(), timeout_s=1)
        session.publish_observation(current.observation_id, phase="reset", handoff_id=session.handoff_id)

    def test_pause_and_resume_revoke_old_objects_and_requests(self) -> None:
        session = self.session
        pour = session.start_pour(self.ready)
        previous = session.stage
        context = action(pour)
        joints = pour.arm.get_state("left").positions_rad
        path = JointTrajectory("left", (JointPoint(0, joints), JointPoint(1, joints)))
        paused = session.pause()
        self.assertFalse(hasattr(paused, "create_action_context"))
        self.assertFalse(hasattr(paused.arm, "execute_trajectory"))
        paused.get_state(timeout_s=1)
        self.assertEqual(session.observation_id, context.observation_id)
        obs = paused.get_observation(required=(), timeout_s=1)
        session.publish_observation(obs.observation_id, phase="paused", handoff_id=paused.handoff_id)
        with self.assertRaises(ValueError):
            session.publish_observation("invented", phase="paused", handoff_id=paused.handoff_id)
        resumed = session.resume()
        self.assertIsNot(resumed, pour)
        self.assertEqual(resumed.handoff_id, self.ready.robot.handoff_id)
        with self.assertRaises(RobotError):
            paused.get_state(timeout_s=1)
        with self.assertRaises(RobotError):
            previous.publish_observation(context.observation_id, phase="pour",
                                         handoff_id=pour.handoff_id)
        for devices in (pour, resumed):
            self.assertEqual(devices.arm.execute_trajectory(path, context=context).status, "REJECTED")
        self.assertEqual(resumed.arm.execute_trajectory(path, context=action(resumed)).status,
                         "SUCCEEDED")

    def test_transfer_preserves_snapshot_and_allows_early_reset(self) -> None:
        session = self.session
        session.transfer(self.ready, "pour")
        altered = replace(self.ready, robot=replace(self.ready.robot, observation_id="other"))
        with self.assertRaisesRegex(ValueError, "handoff_mismatch"):
            session.transfer(altered, "paused")
        session.transfer(self.ready, "paused")
        session.transfer(self.ready, "pour")
        session.transfer(self.ready, "paused")
        session.transfer(self.ready, "reset")
        self.assertEqual(session.phase, "reset")
        self.assertEqual(session.handoff_id, self.ready.robot.handoff_id)

    def test_tilted_hold_blocks_pause_and_reset_but_allows_stop(self) -> None:
        session = self.session
        executor = TrajectoryExecutor(session.start_pour(self.ready), self.ready)
        self.assertTrue(executor.tilt_to(10, 10).success)
        for transfer in (session.pause, session.start_reset):
            with self.assertRaisesRegex(RobotError, "unverified_mock_hold"):
                transfer()
        self.assertEqual(session.phase, "pour")
        session.stop(reason="hold_fault")
        self.assertEqual(session.phase, "stopped")
        self.assertIsNone(session.handoff_id)
        with self.assertRaises(RobotError):
            executor.get_state()
        with self.assertRaises(ValueError):
            session.resume()
