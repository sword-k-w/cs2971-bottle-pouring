"""Offline recovery, verified early return, and advisory progress monitoring."""

import unittest
from dataclasses import replace
from threading import Event
from typing import ClassVar
from unittest.mock import Mock, PropertyMock, patch

from controller.adapters.mock import build_mock_controller
from controller.examples.robot_reset import ExampleReset
from controller.examples.trajectory_executor import TrajectoryExecutor
from controller.monitor import monitor_progress
from controller.state_machine import TaskLog, TaskState
from controller.types import (
    PourResult,
    PourState,
    ResetResult,
    Scenario,
    Task,
    VolumeReading,
)
from robot.interfaces import Robot
from robot.mock import MockRobot
from robot.types import ActionContext


class RecoveryTests(unittest.TestCase):
    task = Task("blue", 40)
    lost: ClassVar[dict[str, str]] = {"status": "error", "reason": "camera_disconnected"}

    def test_formal_test_stops_without_intervention_or_reset(self) -> None:
        operator = Mock(return_value="resume")
        c = build_mock_controller([self.lost, {"status": "ok", "volume_ml": 40}],
                                  scenario="test", operator=operator)
        with patch.object(c.robot, "stop") as stop, patch.object(c, "reset_factory") as reset:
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

                def disconnect() -> VolumeReading:
                    identity.return_value = "changed"
                    return VolumeReading("error", reason="camera_disconnected")

                with self.subTest(scenario=scenario, interactive=operator is not None), \
                        patch.object(MockRobot, "session_id", new_callable=PropertyMock,
                                     return_value=robot.session_id) as identity, \
                        patch.object(c.reader, "read", side_effect=disconnect), \
                        patch.object(c, "reset_factory") as reset:
                    result = c.run(self.task, initial_volume_ml=0)
                    self.assertEqual(c.state, TaskState.ERROR)
                    self.assertEqual(result.error, "session_mismatch")
                    self.assertEqual(result.failed_at, TaskState.POURING)
                    assert result.pour is not None
                    self.assertEqual(result.pour.error, "camera_disconnected")
                    self.assertEqual(robot.phase, "stopped")
                    reset.assert_not_called()
                    if operator is not None:
                        operator.assert_not_called()

    def test_resume_remeasures_before_any_motion_and_does_not_repeat_grasp(self) -> None:
        actions: list[ActionContext] = []
        c = build_mock_controller([self.lost, {"status": "ok", "volume_ml": 40}],
                                  operator=lambda _: "resume", runtime=MockRobot(on_dispatch=actions.append))
        result = c.run(self.task, initial_volume_ml=0)
        self.assertTrue(result.success)
        self.assertEqual(result.pour, PourResult(True, 40, 40, 1))
        self.assertEqual([action.phase for action in actions], ["grasp", "pour", "pour", "reset"])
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
                    patch.object(c.reader if is_read else TrajectoryExecutor,
                                 "read" if is_read else "tilt_to", side_effect=TimeoutError), \
                    patch.object(c, "reset_factory") as reset:
                c.run(self.task, initial_volume_ml=0)
                self.assertEqual(c.state, TaskState.ABORTED if is_read else TaskState.ERROR)
                self.assertEqual(operator.call_count, int(is_read))
                reset.assert_not_called()

    def test_wrong_handoff_while_paused_prevents_resume_or_return(self) -> None:
        for action in ("resume", "finish"):
            with self.subTest(action=action):
                self._check_wrong_handoff(action)

    def _check_wrong_handoff(self, action: str) -> None:
        operator = Mock()
        c = build_mock_controller([self.lost], operator=operator)
        robot = c.robot

        def invalidate(_: PourResult) -> str:
            robot.publish_observation("changed", phase="paused", handoff_id="another-hold")
            return action

        operator.side_effect = invalidate
        with patch.object(c, "reset_factory") as reset:
            result = c.run(self.task, initial_volume_ml=0)
            self.assertEqual(result.error, "observation_source_mismatch")
            self.assertEqual(robot.phase, "stopped")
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
                patch.object(c, "reset_factory") as reset:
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
                patch.object(TrajectoryExecutor, "get_state",
                             side_effect=[upright, replace(upright, grip_verified=False)]), \
                patch.object(c, "reset_factory") as reset:
            result = c.run(self.task, initial_volume_ml=0)
        self.assertEqual(result.error, "unverified_upright_hold")
        self.assertFalse(result.completed)
        reset.assert_not_called()

    def test_untyped_motion_failure_cannot_enable_early_return(self) -> None:
        c = build_mock_controller([])
        with patch.object(c.pour, "run", return_value=PourResult(False, 40, 43, 1, "overshoot")), \
                patch.object(c, "reset_factory") as reset:
            result = c.run(self.task, initial_volume_ml=0)
        self.assertFalse(result.completed)
        reset.assert_not_called()

    def test_goal_reached_despite_reset_failure(self) -> None:
        c = build_mock_controller([{"status": "ok", "volume_ml": 40}])
        with patch.object(ExampleReset, "run", return_value=ResetResult(False, "blocked")):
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
        messages = []
        log = TaskLog()
        controller = build_mock_controller([{"status": "ok", "volume_ml": 40}], log=log)
        grasp = controller.grasp_factory

        def notify(message: str) -> None:
            messages.append(message)
            (checked if "人工检查" in message else warned).set()

        def wait_for_check(devices: Robot) -> object:
            log.progress("pick color=red")
            log.progress("prepare_move")
            if not checked.wait(2):
                raise TimeoutError("no alert")
            return grasp(devices)

        with patch.object(controller, "grasp_factory", side_effect=wait_for_check), \
                patch("controller.monitor.monotonic", side_effect=lambda: log.last_progress_at +
                      (61 if warned.is_set() else 31)), monitor_progress(log, notify):
            result = controller.run(RecoveryTests.task, initial_volume_ml=0)
        self.assertTrue(warned.is_set())
        self.assertTrue(checked.is_set())
        self.assertIn("GRASPING 已有 31.0 秒未收到新的步骤报告，请留意", messages[0])
        self.assertIn("GRASPING 已有 61.0 秒未收到新的步骤报告，请人工检查", messages[1])
        for message in messages[:2]:
            self.assertIn("最近步骤为 prepare_move", message)
            self.assertNotIn("pick color=red", message)
        self.assertTrue(result.success)

    def test_alert_does_not_reuse_previous_stage_step(self) -> None:
        log = TaskLog()
        log.transition(TaskState.INITIALIZING)
        log.progress("check cameras")
        log.transition(TaskState.GRASPING)
        notified = Event()
        messages = []

        def notify(message: str) -> None:
            messages.append(message)
            notified.set()

        with patch("controller.monitor.monotonic", return_value=log.last_progress_at + 31), \
                monitor_progress(log, notify):
            self.assertTrue(notified.wait(2))
        self.assertIn("本阶段尚未上报步骤", messages[0])
        self.assertNotIn("check cameras", messages[0])
