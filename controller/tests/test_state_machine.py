"""Offline sequencing, handoff isolation and stop behavior."""

from dataclasses import replace
import unittest
from unittest.mock import patch

from controller.adapters.mock import build_mock_controller
from controller.examples.grasp_example import DemoGrasp, DemoSession
from controller.examples.pour_example import DemoExecutor
from controller.state_machine import TaskLog, TaskState
from controller.types import GraspResult, PourReady, PourResult, PourState, ResetResult, Task


class TaskControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = Task("blue", 40)
        self.controller = build_mock_controller([
            {"status": "ok", "volume_ml": 28.5},
            {"status": "unreadable"},
            {"status": "ok", "volume_ml": 40},
        ])
        robot = self.controller.robot
        assert isinstance(robot, DemoSession)
        self.robot = robot

    def test_complete_task_uses_one_session_and_reports_progress(self) -> None:
        with patch.object(self.controller.reset, "run", wraps=self.controller.reset.run) as reset:
            result = self.controller.run(self.task, initial_volume_ml=0)
        reset.assert_called_once_with(self.robot)
        self.assertTrue(result.success)
        self.assertEqual(result.pour, PourResult(True, 40, 40, 2))
        self.assertEqual(result.reset, ResetResult(True))
        self.assertEqual(
            [e.state.value for e in result.events if e.progress is None],
            ["IDLE", "INITIALIZING", "GRASPING", "VALIDATING", "POURING", "RETURNING", "COMPLETED"],
        )
        self.assertIn("grip_verified", [e.progress for e in result.events])
        self.assertEqual(sum((e.progress or "").startswith("reading ") for e in result.events), 3)
        self.assertFalse(self.robot.stopped)
        with self.assertRaises(RuntimeError):
            self.controller.run(self.task, initial_volume_ml=0)

    def test_overshoot_keeps_handoff_and_completes_return(self) -> None:
        controller = build_mock_controller([])
        miss = PourResult(False, 40, 43, 1, "overshoot", "goal_unreached")
        with patch.object(controller.pour, "run", return_value=miss), \
                patch.object(controller.reset, "run", wraps=controller.reset.run) as reset:
            result = controller.run(self.task, initial_volume_ml=0)
        self.assertTrue(result.completed)
        self.assertFalse(result.goal_reached)
        self.assertEqual(result.pour, miss)
        reset.assert_called_once()

    def test_no_skipping_or_leaving_terminal_state(self) -> None:
        log = TaskLog()
        with self.assertRaises(RuntimeError):
            log.transition(TaskState.POURING)
        log.transition(TaskState.INITIALIZING)
        log.transition(TaskState.ERROR)
        with self.assertRaises(RuntimeError):
            log.transition(TaskState.RETURNING)

    def test_initialization_rejects_live_unknown_or_nonempty_cylinder_and_invalid_range(self) -> None:
        for target, initial, live in (
            (40, 0, True), (40, None, False), (40, 5, False), (4, 0, False), (51, 0, False),
        ):
            controller = build_mock_controller([])
            robot = controller.robot
            assert isinstance(robot, DemoSession)
            if live:
                robot.mode = "live"
            with self.subTest(target=target, initial=initial, live=live), \
                    patch.object(controller.grasp, "run") as grasp:
                result = controller.run(Task("blue", target), initial_volume_ml=initial)
                self.assertEqual(result.failed_at, TaskState.INITIALIZING)
                grasp.assert_not_called()
                self.assertFalse(robot.stopped)

    def test_failed_grasp_stops_before_binding(self) -> None:
        with patch.object(self.controller.grasp, "run", return_value=GraspResult(False, error="lost")), \
                patch.object(self.controller, "executor_factory") as bind:
            result = self.controller.run(self.task, initial_volume_ml=0)
        bind.assert_not_called()
        self.assertEqual(result.failed_at, TaskState.GRASPING)
        self.assertEqual(result.error, "lost")
        self.assertTrue(self.robot.stopped)

    def test_other_session_cannot_supply_both_snapshot_and_executor(self) -> None:
        other = DemoSession(session_id="previous-session")

        def wrong_session(*args: object) -> GraspResult:
            grasp = DemoGrasp().run(self.task, other)
            assert other.observation_id is not None
            self.robot.publish_observation(other.observation_id, phase="grasp", handoff_id=None)
            return grasp

        with patch.object(self.controller.grasp, "run", side_effect=wrong_session), \
                patch.object(self.controller, "executor_factory") as bind:
            result = self.controller.run(self.task, initial_volume_ml=0)
        self.assertEqual(result.failed_at, TaskState.VALIDATING)
        self.assertEqual(result.error, "handoff_session_mismatch")
        bind.assert_not_called()
        self.assertTrue(self.robot.stopped)

    def test_executor_bound_to_another_observation_is_rejected(self) -> None:
        def bind_other(robot: object, ready: PourReady) -> DemoExecutor:
            executor = DemoExecutor(ready, self.robot)
            executor.ready = replace(ready, robot=replace(ready.robot, observation_id="other"))
            return executor

        self.controller.executor_factory = bind_other
        with patch.object(self.controller.pour, "run") as pour:
            result = self.controller.run(self.task, initial_volume_ml=0)
        self.assertEqual(result.error, "executor_handoff_mismatch")
        pour.assert_not_called()

    def test_changed_session_after_pouring_blocks_reset(self) -> None:
        def switch_session(*args: object) -> PourResult:
            self.robot.session_id = "another-session"
            return PourResult(True, 40, 40, 1)

        with patch.object(self.controller.pour, "run", side_effect=switch_session), \
                patch.object(self.controller.reset, "run") as reset:
            result = self.controller.run(self.task, initial_volume_ml=0)
        self.assertEqual(result.error, "session_mismatch")
        self.assertTrue(self.robot.stopped)
        reset.assert_not_called()

    def test_stale_observation_wrong_color_mode_or_geometry_prevents_pouring(self) -> None:
        for fault in ("replayed", "superseded", "color", "mode", "height", "clearance"):
            controller = build_mock_controller([])
            robot = controller.robot
            assert isinstance(robot, DemoSession)
            robot.publish_observation("previous", phase="grasp", handoff_id=None)
            original = controller.grasp.run

            def bad_grasp(*args: object) -> GraspResult:
                ready = original(self.task, robot).ready
                assert ready is not None
                if fault == "replayed":
                    robot.publish_observation("previous", phase="grasp", handoff_id=None)
                    ready = replace(ready, robot=replace(ready.robot, observation_id="previous"))
                elif fault == "superseded":
                    robot.publish_observation("newer", phase="grasp", handoff_id=None)
                elif fault == "color":
                    ready = replace(ready, bottle=replace(ready.bottle, color="red"))
                elif fault == "mode":
                    ready = replace(ready, robot=replace(ready.robot, mode="live"))
                else:
                    rim = (0.5, 0.0, 1.1) if fault == "height" else (0.5, 0.1, 0.97)
                    ready = replace(ready, cylinder=replace(ready.cylinder, rim_xyz_m=rim))
                return GraspResult(True, ready)

            with self.subTest(fault=fault), patch.object(controller.grasp, "run", side_effect=bad_grasp), \
                    patch.object(controller.pour, "run") as pour:
                result = controller.run(self.task, initial_volume_ml=0)
                self.assertEqual(result.failed_at, TaskState.VALIDATING)
                self.assertTrue(robot.stopped)
                pour.assert_not_called()

    def test_unverified_hold_before_pour(self) -> None:
        with patch.object(DemoExecutor, "get_state", return_value=PourState(0, True, False, True)), \
                patch.object(self.controller.pour, "run") as pour:
            result = self.controller.run(self.task, initial_volume_ml=0)
        self.assertEqual(result.failed_at, TaskState.VALIDATING)
        self.assertEqual(result.error, "unverified_upright_hold")
        pour.assert_not_called()

    def test_pour_success_alone_does_not_authorize_reset(self) -> None:
        upright = PourState(0, True, True, True)
        for feedback in (replace(upright, upright=False), replace(upright, angle_deg=20),
                         replace(upright, grip_verified=False), replace(upright, base_stopped=False)):
            controller = build_mock_controller([])
            with self.subTest(feedback=feedback), \
                    patch.object(controller.pour, "run", return_value=PourResult(True, 40, 40, 1)), \
                    patch.object(DemoExecutor, "get_state", side_effect=[upright, feedback]), \
                    patch.object(controller.reset, "run") as reset:
                result = controller.run(self.task, initial_volume_ml=0)
                self.assertEqual(result.failed_at, TaskState.POURING)
                self.assertEqual(result.after_pour, feedback)
                reset.assert_not_called()

    def test_failed_or_inconsistent_pour_never_resets(self) -> None:
        for outcome in (PourResult(False, 40, None, 1, "tracking_lost"),
                        PourResult(True, 30, 30, 1), PourResult(True, 40, 44, 1),
                        PourResult(True, 40, 40, 0)):
            controller = build_mock_controller([])
            with self.subTest(outcome=outcome), \
                    patch.object(controller.pour, "run", return_value=outcome) as pour, \
                    patch.object(controller.reset, "run") as reset:
                result = controller.run(self.task, initial_volume_ml=0)
                self.assertEqual(result.failed_at, TaskState.POURING)
                self.assertEqual(result.pour, outcome)
                pour.assert_called_once()
                reset.assert_not_called()

    def test_timeout_and_stop_failure_are_both_preserved(self) -> None:
        with patch.object(self.controller.pour, "run", side_effect=TimeoutError("no feedback")) as pour, \
                patch.object(self.robot, "stop", side_effect=OSError("offline")) as stop, \
                patch.object(self.controller.reset, "run") as reset:
            result = self.controller.run(self.task, initial_volume_ml=0)
        self.assertEqual(result.error, "no feedback")
        self.assertEqual(result.stop_error, "OSError: offline")
        self.assertIsNotNone(result.ready)
        self.assertIsNone(result.after_pour)
        self.assertEqual(self.controller.state, TaskState.ERROR)
        pour.assert_called_once()
        stop.assert_called_once()
        reset.assert_not_called()

    def test_reset_failure_preserves_pour_and_stops(self) -> None:
        failed = ResetResult(False, "reset_blocked")
        with patch.object(self.controller.reset, "run", return_value=failed) as reset:
            result = self.controller.run(self.task, initial_volume_ml=0)
        reset.assert_called_once_with(self.robot)
        self.assertEqual(result.failed_at, TaskState.RETURNING)
        self.assertEqual(result.pour, PourResult(True, 40, 40, 2))
        self.assertEqual(result.reset, failed)
        self.assertTrue(self.robot.stopped)
        self.assertFalse(result.success)
        with self.assertRaises(RuntimeError):
            self.controller.run(self.task, initial_volume_ml=0)
