"""End-to-end task supervision with a single staged mock robot."""

import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from controller.adapters.mock import build_mock_controller
from controller.adapters.stage import StageSession
from controller.examples.module_fixtures import TASK, sample_reader
from controller.examples.robot_grasp import ExampleGrasp
from controller.examples.robot_reset import ExampleReset
from controller.examples.trajectory_executor import TrajectoryExecutor
from controller.models import MockProvider
from controller.state_machine import TaskState
from controller.types import MotionResult, PourResult, ResetResult, Task
from robot.errors import RobotError
from robot.fixtures import sample_feedback
from robot.mock import MockRobot
from robot.types import ActionContext


class StagedControllerTests(unittest.TestCase):
    def test_complete_task_dispatches_only_in_the_authorized_stages(self) -> None:
        actions: list[ActionContext] = []
        runtime = MockRobot(on_dispatch=actions.append)
        controller = build_mock_controller(reader=sample_reader(), runtime=runtime)
        self.assertEqual(actions, [])
        result = controller.run(TASK, initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.pour, PourResult(True, 40, 40, 2))
        self.assertEqual(result.reset, ResetResult(True))
        self.assertEqual(
            [e.state.value for e in result.events if e.progress is None],
            ["IDLE", "INITIALIZING", "GRASPING", "VALIDATING", "POURING", "RETURNING", "COMPLETED"],
        )
        # Close, tilt/return twice (no extra tilt for the reread), release.
        self.assertEqual([a.phase for a in actions], ["grasp", "pour", "pour", "pour", "pour", "reset"])
        self.assertEqual({a.session_id for a in actions}, {result.session_id})
        self.assertIsNone(actions[0].handoff_id)
        assert result.ready is not None
        self.assertEqual({a.handoff_id for a in actions[1:]}, {result.ready.robot.handoff_id})
        self.assertEqual(runtime.phase, "finished")
        self.assertIsNone(runtime.handoff_id)
        with self.assertRaises(RuntimeError):
            controller.run(TASK, initial_volume_ml=0)

    def test_modules_receive_current_stage_and_original_snapshot(self) -> None:
        controller = build_mock_controller([{"status": "ok", "volume_ml": 15}])
        with patch.object(ExampleGrasp, "grasp_and_transfer", autospec=True,
                          side_effect=ExampleGrasp.grasp_and_transfer) as grasp, \
                patch.object(ExampleReset, "run", autospec=True, side_effect=ExampleReset.run) as reset, \
                patch.object(controller, "executor_factory", wraps=controller.executor_factory) as bind:
            result = controller.run(Task("yellow", 15), initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        grasp_module = grasp.call_args.args[0]
        grasp_stage = grasp.call_args.kwargs["robot"]
        pour_devices, pour_ready = bind.call_args.args
        reset_module, reset_stage = reset.call_args.args
        for module, stage in ((grasp_module, grasp_stage), (reset_module, reset_stage)):
            self.assertIsInstance(stage, StageSession)
            self.assertIs(stage.view, module.devices)
            self.assertFalse(hasattr(stage, "transfer"))
        self.assertEqual((grasp_stage.phase, pour_devices.phase, reset_stage.phase),
                         ("grasp", "pour", "reset"))
        self.assertFalse(hasattr(pour_devices.gripper, "open"))
        self.assertIs(pour_ready, result.ready)
        self.assertIs(reset_module.ready, result.ready)
        for devices in (grasp_stage.view, pour_devices, reset_stage.view):
            with self.assertRaises(RobotError):
                devices.get_state(timeout_s=1)

    def test_unreached_goal_still_returns_bottle(self) -> None:
        for records in (
            [{"status": "ok", "volume_ml": 43}],
            [{"status": "below_range"}],
            [{"status": "above_range"}],
            [{"status": "ok", "volume_ml": 20}, {"status": "ok", "volume_ml": 35}],
        ):
            with self.subTest(records=records):
                controller = build_mock_controller(records, scenario="test")
                result = controller.run(TASK, initial_volume_ml=0)
                self.assertTrue(result.completed, result.error)
                self.assertFalse(result.goal_reached)
                self.assertFalse(result.success)
                self.assertEqual(result.reset, ResetResult(True))
                self.assertEqual(controller.robot.phase, "finished")

    def test_preflight_failure_creates_no_skill_and_does_not_stop(self) -> None:
        runtime = MockRobot()
        controller = build_mock_controller([], runtime=runtime)
        with patch.object(runtime, "grasp") as grant, patch.object(runtime, "stop") as stop, \
                patch.object(controller, "grasp_factory") as factory:
            result = controller.run(TASK, initial_volume_ml=None)
        self.assertEqual(result.failed_at, TaskState.INITIALIZING)
        grant.assert_not_called()
        factory.assert_not_called()
        stop.assert_not_called()

    def test_preflight_requires_healthy_stationary_robot_and_empty_grippers(self) -> None:
        state = sample_feedback("preflight")
        for feedback in (
            replace(state, health="UNKNOWN"),
            replace(state, health="FAULT"),
            replace(state, base=replace(state.base, is_moving=True)),
            replace(state, base=replace(state.base, is_navigating=None)),
            replace(state, lift=replace(state.lift, is_moving=True)),
            replace(state, head=replace(state.head, is_moving=None)),
            replace(state, arms={**state.arms, "right": replace(state.arms["right"], is_moving=True)}),
            replace(state, grippers={**state.grippers, "left": replace(state.grippers["left"], contact="UNKNOWN")}),
            sample_feedback("preflight", holding="left"),
            sample_feedback("preflight", holding="right"),
        ):
            dispatch = Mock()
            runtime = MockRobot(feedback, on_dispatch=dispatch)
            controller = build_mock_controller(reader=sample_reader(), runtime=runtime)
            with self.subTest(feedback=feedback), patch.object(controller, "grasp_factory") as factory, \
                    patch.object(runtime, "stop") as stop:
                result = controller.run(TASK, initial_volume_ml=0)
                self.assertEqual(result.failed_at, TaskState.INITIALIZING)
                self.assertEqual(controller.state, TaskState.ERROR)
                factory.assert_not_called()
                dispatch.assert_not_called()
                stop.assert_not_called()

    def test_unprintable_failure_still_revokes_and_returns_a_result(self) -> None:
        class BrokenMessage(Exception):
            def __str__(self) -> str:
                raise RuntimeError("format failed")

        reader = Mock()
        reader.read.side_effect = BrokenMessage()
        controller = build_mock_controller(reader=reader)
        result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "BrokenMessage")
        self.assertIsNone(result.stop_error)
        self.assertEqual(controller.robot.phase, "stopped")
        stop = controller.robot.stop_result
        assert stop is not None
        self.assertEqual(stop.reason, "BrokenMessage")
        self.assertTrue(stop.confirmed)

    def test_pour_and_stop_failures_are_both_retained(self) -> None:
        for method in ("tilt_to", "return_upright"):
            controller = build_mock_controller(reader=sample_reader(), runtime=MockRobot(unconfirmed=["base"]))
            with self.subTest(method=method), patch.object(
                TrajectoryExecutor, method, return_value=MotionResult(False, error="invalid_path"),
            ):
                result = controller.run(TASK, initial_volume_ml=0)
                self.assertEqual(result.error, "invalid_path")
                self.assertEqual(result.pour, PourResult(False, 40, None, 1, "invalid_path"))
                self.assertEqual(result.stop_error, "StopUnconfirmed: stop_unconfirmed")
                self.assertIsNone(result.reset)
                stop = controller.robot.stop_result
                assert stop is not None
                self.assertIsNone(stop.devices["base"].confirmed)

    def test_owner_stops_after_executor_stop_raises(self) -> None:
        controller = build_mock_controller(reader=sample_reader())
        with patch.object(TrajectoryExecutor, "tilt_to", return_value=MotionResult(False, error="blocked")), \
                patch.object(TrajectoryExecutor, "stop", side_effect=OSError("offline")):
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.error, "blocked")
        self.assertEqual(result.stop_error, "OSError: offline")
        self.assertEqual(controller.robot.phase, "stopped")
        stop = controller.robot.stop_result
        assert stop is not None
        self.assertTrue(stop.confirmed)
        self.assertEqual(stop.reason, "blocked")

    def test_default_selection_tracks_the_actual_capture_sequence(self) -> None:
        runtime = MockRobot()
        for _ in range(2):
            runtime.grasp().get_observation(required=(), timeout_s=1)
        controller = build_mock_controller(reader=sample_reader(), runtime=runtime)
        result = controller.run(TASK, initial_volume_ml=0)
        self.assertTrue(result.success, result.error)

    def test_stale_model_reply_blocks_all_actions_and_later_factories(self) -> None:
        dispatch = Mock()
        controller = build_mock_controller(
            [], runtime=MockRobot(on_dispatch=dispatch),
            model=MockProvider([{"request_id": "old", "arm": "left"}]),
        )
        with patch.object(controller, "executor_factory") as bind, \
                patch.object(controller, "reset_factory") as reset:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.failed_at, TaskState.GRASPING)
        self.assertEqual(result.error, "invalid_mock_selection")
        self.assertEqual(controller.robot.phase, "stopped")
        dispatch.assert_not_called()
        bind.assert_not_called()
        reset.assert_not_called()

    def test_unknown_pour_motion_never_reads_or_resets(self) -> None:
        actions = []

        def interrupt(context: ActionContext) -> None:
            actions.append(context.phase)
            if context.phase == "pour":
                raise ConnectionError("no feedback")

        reader = Mock()
        controller = build_mock_controller(reader=reader, runtime=MockRobot(on_dispatch=interrupt))
        with patch.object(controller, "reset_factory") as reset:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(actions, ["grasp", "pour"])
        self.assertEqual(result.failed_at, TaskState.POURING)
        self.assertEqual(controller.state, TaskState.ERROR)
        self.assertEqual(controller.robot.phase, "stopped")
        reader.read.assert_not_called()
        reset.assert_not_called()

    def test_reset_factory_failure_is_attributed_to_returning(self) -> None:
        controller = build_mock_controller([{"status": "ok", "volume_ml": 40}])
        with patch.object(controller, "reset_factory", side_effect=ValueError("reset_setup_failed")):
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.failed_at, TaskState.RETURNING)
        self.assertEqual(result.error, "reset_setup_failed")
        self.assertIsNone(result.reset)
        self.assertTrue(result.goal_reached)
        self.assertEqual(controller.robot.phase, "stopped")

    def test_reset_success_without_release_cannot_finish(self) -> None:
        controller = build_mock_controller([{"status": "ok", "volume_ml": 40}])
        with patch.object(ExampleReset, "run", return_value=ResetResult(True)):
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertEqual(result.failed_at, TaskState.RETURNING)
        self.assertEqual(result.error, "mock_release_unconfirmed")
        self.assertTrue(result.goal_reached)
        self.assertFalse(result.completed)
        self.assertEqual(controller.robot.phase, "stopped")
