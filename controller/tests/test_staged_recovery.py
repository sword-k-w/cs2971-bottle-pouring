"""Recovery must use current grants while preserving the same verified hold."""

import unittest
from unittest.mock import Mock, patch

from controller.adapters.mock import build_mock_controller
from controller.examples.module_fixtures import TASK
from controller.examples.trajectory_executor import TrajectoryExecutor
from controller.interfaces import PourController
from controller.state_machine import TaskState
from controller.types import (
    PourReady,
    PourResult,
    PourState,
    ResetResult,
    VolumeReading,
)
from robot.errors import RobotError
from robot.interfaces import ArmRobot, RobotView
from robot.mock import MockRobot
from robot.results import Device
from robot.types import ActionContext


class StagedRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.lost = {"status": "error", "reason": "camera_disconnected"}
        self.target = {"status": "ok", "volume_ml": 40}

    def test_check_and_resume_bind_new_executor_and_reread_before_any_motion(self) -> None:
        events: list[str] = []
        runtime = MockRobot(on_dispatch=lambda context: events.append(context.phase))
        readings = iter([VolumeReading("error"), VolumeReading("ok", 25), VolumeReading("ok", 40)])

        def read() -> VolumeReading:
            events.append("read")
            return next(readings)

        operator = Mock(side_effect=["check", "check", "resume"])
        controller = build_mock_controller(
            reader=Mock(read=read), operator=operator, runtime=runtime,
        )
        with patch.object(controller, "executor_factory", wraps=controller.executor_factory) as bind, \
                patch.object(controller, "hold_factory", wraps=controller.hold_factory) as monitor:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        self.assertEqual(events, ["grasp", "pour", "pour", "read", "read", "pour", "pour",
                                  "read", "reset"])
        self.assertEqual(result.pour, PourResult(True, 40, 40, 2))
        self.assertEqual(sum(e.progress == "hold_verified" for e in result.events), 2)
        self.assertEqual(bind.call_count, 2)
        first, resumed = (call.args[0] for call in bind.call_args_list)
        self.assertIsNot(first, resumed)
        monitor.assert_called_once()
        paused = monitor.call_args.args[0]
        self.assertFalse(hasattr(paused, "create_action_context"))
        self.assertFalse(hasattr(paused.arm, "execute_trajectory"))
        for call in [*bind.call_args_list, monitor.call_args]:
            self.assertIs(call.args[1], result.ready)
            self.assertEqual(call.args[0].session_id, result.session_id)

    def test_repeated_disconnect_after_second_attempt_never_adds_a_third(self) -> None:
        actions: list[ActionContext] = []
        operator = Mock(return_value="resume")
        controller = build_mock_controller(
            [{"status": "ok", "volume_ml": 25}, self.lost, self.lost, self.target],
            operator=operator, runtime=MockRobot(on_dispatch=actions.append),
        )
        with patch.object(controller, "executor_factory", wraps=controller.executor_factory) as bind:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        self.assertEqual(bind.call_count, 3)
        self.assertEqual(operator.call_count, 2)
        for call in operator.call_args_list:
            self.assertEqual(call.args[0].attempts, 2)
            self.assertEqual(call.args[0].last_known_ml, 25)
        self.assertEqual(result.pour, PourResult(True, 40, 40, 2))
        self.assertEqual([a.phase for a in actions], ["grasp", "pour", "pour", "pour", "pour", "reset"])

    def test_finish_uses_paused_feedback_and_never_reactivates_pour(self) -> None:
        runtime = MockRobot()
        controller = build_mock_controller([self.lost], runtime=runtime, operator=lambda _: "finish")
        with patch.object(runtime, "resume") as resume, \
                patch.object(controller, "executor_factory", wraps=controller.executor_factory) as bind:
            result = controller.run(TASK, initial_volume_ml=0)
        resume.assert_not_called()
        bind.assert_called_once()
        self.assertTrue(result.completed, result.error)
        self.assertFalse(result.goal_reached)
        self.assertEqual(result.after_pour, PourState(0, True, True, True))
        self.assertEqual(result.reset, ResetResult(True))
        assert result.pour is not None
        self.assertIsNone(result.pour.measured_ml)
        self.assertEqual(result.pour.issue, "reading_unavailable")
        states = [e.state for e in result.events if e.progress is None]
        self.assertEqual(states[-3:], [TaskState.PAUSED, TaskState.RETURNING, TaskState.COMPLETED])

    def test_paused_feedback_loss_blocks_check_resume_and_finish(self) -> None:
        def bind(view: RobotView, ready: PourReady) -> Mock:
            monitor = Mock(ready=ready)
            monitor.get_state.side_effect = [
                PourState(0, True, True, True), PourState(0, True, False, True),
            ]
            return monitor

        for choice in ("check", "resume", "finish"):
            runtime = MockRobot()
            controller = build_mock_controller(
                [self.lost], runtime=runtime, operator=Mock(return_value=choice),
            )
            with self.subTest(choice=choice), patch.object(controller, "hold_factory", side_effect=bind), \
                    patch.object(runtime, "resume") as resume, patch.object(runtime, "reset") as reset:
                result = controller.run(TASK, initial_volume_ml=0)
                self.assertEqual(controller.state, TaskState.ERROR)
                self.assertEqual(result.error, "unverified_upright_hold")
                self.assertEqual(runtime.phase, "stopped")
                resume.assert_not_called()
                reset.assert_not_called()

    def test_reusing_revoked_executor_fails_before_reread(self) -> None:
        controller = build_mock_controller([self.lost, self.target], operator=lambda _: "resume")
        previous: TrajectoryExecutor | None = None

        def bind(devices: ArmRobot, ready: PourReady) -> TrajectoryExecutor:
            nonlocal previous
            if previous is None:
                previous = TrajectoryExecutor(devices, ready)
            return previous

        with patch.object(controller, "executor_factory", side_effect=bind), \
                patch.object(controller.reader, "read", wraps=controller.reader.read) as read:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.failed_at, TaskState.VALIDATING)
        self.assertEqual(result.error, "inactive_grant")
        read.assert_called_once()
        self.assertIsNone(result.reset)

    def test_unsupported_resume_never_reissues_motion_authority(self) -> None:
        runtime = MockRobot()
        controller = build_mock_controller([self.lost], runtime=runtime, operator=lambda _: "resume")
        policy = Mock(spec=PourController, wraps=controller.pour)
        controller.pour = policy
        with patch.object(runtime, "resume") as resume:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "resume_not_supported")
        self.assertEqual(result.failed_at, TaskState.VALIDATING)
        policy.run.assert_called_once()
        resume.assert_not_called()
        self.assertEqual(runtime.phase, "stopped")

    def test_attempt_regression_keeps_last_trusted_count_and_rejects_reset(self) -> None:
        controller = build_mock_controller(
            [{"status": "ok", "volume_ml": 25}, self.lost], operator=lambda _: "resume",
        )
        with patch.object(controller.pour, "resume_from_hold", return_value=PourResult(True, 40, 40, 1)):
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "attempt_count_regressed")
        self.assertIsNone(result.reset)
        self.assertFalse(result.goal_reached)
        assert result.pour is not None
        self.assertEqual(result.pour.attempts, 2)
        self.assertEqual(result.pour.last_known_ml, 25)

    def test_pause_revokes_old_executor_and_external_stop_blocks_resume(self) -> None:
        runtime = MockRobot()
        operator = Mock()
        controller = build_mock_controller([self.lost], runtime=runtime, operator=operator)
        with patch.object(controller, "executor_factory", wraps=controller.executor_factory) as bind:
            def stop_while_paused(_: PourResult) -> str:
                with self.assertRaises(RobotError):
                    bind.call_args.args[0].get_state(timeout_s=1)
                controller.robot.stage.stop()
                return "resume"

            operator.side_effect = stop_while_paused
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.failed_at, TaskState.VALIDATING)
        self.assertEqual(controller.state, TaskState.ERROR)
        self.assertIsNone(result.reset)
        self.assertIsNone(result.stop_error)
        bind.assert_called_once()
        evidence = controller.robot.stop_result
        assert evidence is not None
        self.assertEqual(evidence.reason, "module_stop")

    def test_noninteractive_or_formal_test_aborts_without_pause(self) -> None:
        operator = Mock(return_value="resume")
        for interactive in (False, True):
            controller = build_mock_controller(
                [self.lost], operator=operator if interactive else None,
                scenario="test" if interactive else "experiment",
            )
            with self.subTest(interactive=interactive), patch.object(controller, "hold_factory") as hold:
                result = controller.run(TASK, initial_volume_ml=0)
                self.assertEqual(controller.state, TaskState.ABORTED)
                self.assertEqual(result.failed_at, TaskState.POURING)
                self.assertEqual(result.error, "camera_disconnected")
                self.assertIsNone(result.reset)
                self.assertIsNone(result.stop_error)
                hold.assert_not_called()
                operator.assert_not_called()

    def test_manual_abort_and_keyboard_interrupt_do_not_release_the_bottle(self) -> None:
        for operator in (Mock(return_value="abort"), Mock(side_effect=KeyboardInterrupt)):
            actions: list[ActionContext] = []
            controller = build_mock_controller(
                [self.lost], operator=operator, runtime=MockRobot(on_dispatch=actions.append),
            )
            result = controller.run(TASK, initial_volume_ml=0)
            self.assertEqual(controller.state, TaskState.ABORTED)
            self.assertEqual(result.failed_at, TaskState.PAUSED)
            self.assertEqual([a.phase for a in actions], ["grasp", "pour", "pour"])
            self.assertEqual(controller.robot.phase, "stopped")

    def test_unconfirmed_stop_preserves_disconnect_reason(self) -> None:
        unconfirmed: tuple[Device, ...] = ("right_arm",)
        controller = build_mock_controller(
            [self.lost], scenario="test", runtime=MockRobot(unconfirmed=unconfirmed),
        )
        result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(controller.state, TaskState.ABORTED)
        self.assertEqual(result.error, "camera_disconnected")
        self.assertEqual(result.stop_error, "StopUnconfirmed: stop_unconfirmed")
        self.assertIsNone(result.reset)
        self.assertEqual(controller.robot.phase, "stopped")
