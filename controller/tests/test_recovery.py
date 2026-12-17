"""Offline recovery, verified early return, and advisory progress monitoring."""

from dataclasses import replace
from threading import Event
import unittest
from unittest.mock import Mock, patch

from controller.adapters.mock import build_mock_controller
from controller.examples.grasp_example import DemoSession
from controller.examples.pour_example import DemoExecutor
from controller.monitor import monitor_progress
from controller.state_machine import TaskLog, TaskState
from controller.types import PourResult, PourState, ResetResult, Scenario, Task, VolumeReading


class RecoveryTests(unittest.TestCase):
    task = Task("blue", 40)
    lost = {"status": "error", "reason": "camera_disconnected"}

    def test_formal_test_stops_without_intervention_or_reset(self) -> None:
        operator = Mock(return_value="resume")
        c = build_mock_controller([self.lost, {"status": "ok", "volume_ml": 40}],
                                  scenario="test", operator=operator)
        with patch.object(c.robot, "stop") as stop, patch.object(c.reset, "run") as reset:
            result = c.run(self.task, initial_volume_ml=0)
        self.assertEqual(c.state, TaskState.ABORTED)
        self.assertEqual(result.error, "camera_disconnected")
        operator.assert_not_called()
        stop.assert_called_once()
        reset.assert_not_called()

    def test_camera_disconnect_does_not_mask_session_change(self) -> None:
        scenarios: tuple[Scenario, ...] = ("test", "experiment")
        for scenario in scenarios:
            for operator in (None, Mock(return_value="resume")):
                c = build_mock_controller([], scenario=scenario, operator=operator)
                robot = c.robot
                assert isinstance(robot, DemoSession)

                def disconnect() -> VolumeReading:
                    robot.session_id = "changed"
                    return VolumeReading("error", reason="camera_disconnected")

                with self.subTest(scenario=scenario, interactive=operator is not None), \
                        patch.object(c.reader, "read", side_effect=disconnect), \
                        patch.object(c.reset, "run") as reset:
                    result = c.run(self.task, initial_volume_ml=0)
                    self.assertEqual(c.state, TaskState.ERROR)
                    self.assertEqual(result.error, "session_mismatch")
                    self.assertEqual(result.failed_at, TaskState.POURING)
                    assert result.pour is not None
                    self.assertEqual(result.pour.error, "camera_disconnected")
                    self.assertTrue(robot.stopped)
                    reset.assert_not_called()
                    if operator is not None:
                        operator.assert_not_called()

    def test_resume_remeasures_before_any_motion_and_does_not_repeat_grasp(self) -> None:
        c = build_mock_controller([self.lost, {"status": "ok", "volume_ml": 40}],
                                  operator=lambda _: "resume")
        with patch.object(c.grasp, "run", wraps=c.grasp.run) as grasp, \
                patch.object(DemoExecutor, "tilt_to", autospec=True,
                             side_effect=DemoExecutor.tilt_to) as tilt:
            result = c.run(self.task, initial_volume_ml=0)
        self.assertTrue(result.success)
        self.assertEqual(result.pour, PourResult(True, 40, 40, 1))
        grasp.assert_called_once()
        tilt.assert_called_once()
        states = [e.state for e in result.events if e.progress is None]
        pause = states.index(TaskState.PAUSED)
        self.assertEqual(states[pause + 1:pause + 3], [TaskState.VALIDATING, TaskState.POURING])

    def test_resume_keeps_attempt_limit_and_previous_reading(self) -> None:
        operator = Mock(return_value="resume")
        c = build_mock_controller([{"status": "ok", "volume_ml": 25}, self.lost,
                                   {"status": "ok", "volume_ml": 35}], operator=operator)
        result = c.run(self.task, initial_volume_ml=0)
        self.assertEqual(operator.call_args.args[0].last_known_ml, 25)
        self.assertTrue(result.completed)
        self.assertFalse(result.goal_reached)
        self.assertEqual(result.pour, PourResult(False, 40, 35, 2, "demo_limit", "goal_unreached"))

    def test_read_timeout_can_pause_but_motion_timeout_cannot(self) -> None:
        for is_read in (False, True):
            operator = Mock(return_value="abort")
            c = build_mock_controller([], operator=operator)
            with self.subTest(is_read=is_read), \
                    patch.object(c.reader if is_read else DemoExecutor,
                                 "read" if is_read else "tilt_to", side_effect=TimeoutError), \
                    patch.object(c.reset, "run") as reset:
                c.run(self.task, initial_volume_ml=0)
                self.assertEqual(c.state, TaskState.ABORTED if is_read else TaskState.ERROR)
                self.assertEqual(operator.call_count, int(is_read))
                reset.assert_not_called()

    def test_wrong_handoff_while_paused_prevents_resume_or_return(self) -> None:
        for action in ("resume", "finish"):
            operator = Mock()
            c = build_mock_controller([self.lost], operator=operator)
            robot = c.robot
            assert isinstance(robot, DemoSession)

            def invalidate(_: PourResult) -> str:
                robot.publish_observation("changed", phase="paused", handoff_id="another-hold")
                return action

            operator.side_effect = invalidate
            with self.subTest(action=action), patch.object(c.reset, "run") as reset:
                result = c.run(self.task, initial_volume_ml=0)
                self.assertEqual(result.error, "observation_source_mismatch")
                self.assertTrue(robot.stopped)
                reset.assert_not_called()

    def test_manual_finish_keeps_unknown_volume(self) -> None:
        c = build_mock_controller([self.lost], operator=lambda _: "finish")
        result = c.run(self.task, initial_volume_ml=0)
        self.assertTrue(result.completed)
        self.assertFalse(result.goal_reached)
        assert result.pour is not None
        self.assertIsNone(result.pour.measured_ml)
        self.assertEqual(result.reset, ResetResult(True))

    def test_stop_during_pause_invalidates_hold(self) -> None:
        operator = Mock()
        c = build_mock_controller([self.lost, {"status": "ok", "volume_ml": 40}], operator=operator)

        def stop_session(_: PourResult) -> str:
            c.robot.stop()
            return "resume"

        operator.side_effect = stop_session
        with patch.object(c.reader, "read", wraps=c.reader.read) as read, \
                patch.object(c.reset, "run") as reset:
            result = c.run(self.task, initial_volume_ml=0)
        self.assertEqual(result.failed_at, TaskState.VALIDATING)
        self.assertEqual(result.error, "handoff_mismatch")
        self.assertEqual(c.state, TaskState.ERROR)
        read.assert_called_once()
        reset.assert_not_called()

    def test_early_return_requires_verified_feedback(self) -> None:
        upright = PourState(0, True, True, True)
        miss = PourResult(False, 40, 43, 1, "overshoot", "goal_unreached")
        c = build_mock_controller([])
        with patch.object(c.pour, "run", return_value=miss), \
                patch.object(DemoExecutor, "get_state",
                             side_effect=[upright, replace(upright, grip_verified=False)]), \
                patch.object(c.reset, "run") as reset:
            result = c.run(self.task, initial_volume_ml=0)
        self.assertEqual(result.error, "unverified_upright_hold")
        self.assertFalse(result.completed)
        reset.assert_not_called()

    def test_untyped_motion_failure_cannot_enable_early_return(self) -> None:
        c = build_mock_controller([])
        with patch.object(c.pour, "run", return_value=PourResult(False, 40, 43, 1, "overshoot")), \
                patch.object(c.reset, "run") as reset:
            result = c.run(self.task, initial_volume_ml=0)
        self.assertFalse(result.completed)
        reset.assert_not_called()

    def test_goal_reached_despite_reset_failure(self) -> None:
        c = build_mock_controller([{"status": "ok", "volume_ml": 40}])
        with patch.object(c.reset, "run", return_value=ResetResult(False, "blocked")):
            result = c.run(self.task, initial_volume_ml=0)
        self.assertFalse(result.completed)
        self.assertTrue(result.goal_reached)
        self.assertFalse(result.success)


class MonitorTests(unittest.TestCase):
    def test_duplicate_progress_does_not_postpone_alert(self) -> None:
        log = TaskLog()
        log.transition(TaskState.INITIALIZING)
        with patch("controller.state_machine.monotonic", side_effect=[10, 20]):
            log.progress("checking")
            log.progress("checking")
            self.assertEqual(log.last_progress_at, 10)
            log.progress("checked")
            self.assertEqual(log.last_progress_at, 20)

    def test_alerts_while_module_is_blocked_do_not_stop_the_task(self) -> None:
        warned = Event()
        checked = Event()
        log = TaskLog()
        controller = build_mock_controller([{"status": "ok", "volume_ml": 40}], log=log)
        grasp = controller.grasp.run

        def notify(message: str) -> None:
            (checked if "人工检查" in message else warned).set()

        def wait_for_check(*args: object) -> object:
            if not checked.wait(2):
                raise TimeoutError("no alert")
            return grasp(RecoveryTests.task, controller.robot)

        with patch.object(controller.grasp, "run", side_effect=wait_for_check), \
                patch("controller.monitor.monotonic", side_effect=lambda: log.last_progress_at +
                      (61 if warned.is_set() else 31)), monitor_progress(log, notify):
            result = controller.run(RecoveryTests.task, initial_volume_ml=0)
        self.assertTrue(warned.is_set())
        self.assertTrue(checked.is_set())
        self.assertTrue(result.success)
