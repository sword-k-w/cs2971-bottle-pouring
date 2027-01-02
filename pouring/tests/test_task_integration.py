"""Offline checks against the staged controller and real pouring policy."""

import unittest
from unittest.mock import Mock, patch

from controller.adapters.mock import build_adaptive_controller
from controller.examples.module_fixtures import TASK
from controller.types import MotionResult, Task, VolumeReading
from pouring.arm_executor import ArmRobotPourExecutor
from pouring.controller import PourProfile
from pouring.flow_alignment import FlowAlignmentConfig, FlowReading
from pouring.integration import ExecutorFlowAligner
from pouring.source_level import FixedStartAnglePlanner
from robot.mock import MockRobot


class TaskIntegrationTests(unittest.TestCase):
    def test_35ml_stops_on_first_reading_at_or_above_95_percent(self):
        for final in (33.25, 34, 35, 36.75, 36.76):
            with self.subTest(final=final):
                reader = Mock()
                reader.read.side_effect = [
                    VolumeReading("ok", v) for v in (31, 33.24, final, 40)
                ]
                controller = build_adaptive_controller(reader=reader, sleep_fn=lambda _: None)
                result = controller.run(Task("yellow", 35), initial_volume_ml=0)
                self.assertTrue(result.completed, result.error)
                self.assertEqual(result.success, final <= 36.75)
                self.assertEqual(result.pour.error, None if final <= 36.75 else "overshoot")
                self.assertEqual(result.pour.measured_ml, final)
                self.assertEqual(result.pour.attempts, 3)
                self.assertEqual(reader.read.call_count, 3)

    def run_task(self, readings, *, limit=20, unconfirmed=(), operator=None, aligner=None):
        self.actions = []
        self.reader = Mock()
        self.reader.read.side_effect = [
            VolumeReading("ok", value) if isinstance(value, int) else VolumeReading(value)
            for value in readings
        ]
        runtime = MockRobot(on_dispatch=self.actions.append, unconfirmed=unconfirmed)
        controller = build_adaptive_controller(
            reader=self.reader, runtime=runtime, operator=operator,
            max_attempts=limit, aligner=aligner, sleep_fn=lambda _: None,
        )
        return controller.run(TASK, initial_volume_ml=0)

    def test_corrected_target_never_dispatches_an_extra_tilt(self):
        for limit in (2, 20):
            with self.subTest(limit=limit):
                result = self.run_task([25, 20, 40, 43], limit=limit)
                self.assertTrue(result.success, result.error)
                self.assertEqual(result.pour.attempts, 2)
                self.assertEqual(self.reader.read.call_count, 3)
                self.assertEqual([c.phase for c in self.actions], ["grasp"] + ["pour"] * 4 + ["reset"])

    def test_corrected_overshoot_and_range_end_with_reset(self):
        for reading, error in ((43, "overshoot"), ("above_range", "above_range"), ("below_range", "below_range")):
            with self.subTest(reading=reading):
                result = self.run_task([25, 20, reading])
                self.assertTrue(result.completed, result.error)
                self.assertFalse(result.goal_reached)
                self.assertEqual(result.pour.error, error)
                self.assertEqual(result.pour.attempts, 2)

    def test_retries_share_a_budget_and_resume_rereads_first(self):
        operator = Mock(return_value="resume")
        result = self.run_task([25, "unreadable", 20, 40], operator=operator)
        self.assertTrue(result.success, result.error)
        operator.assert_called_once()
        self.assertEqual(result.pour.attempts, 2)
        self.assertEqual(self.reader.read.call_count, 4)

    def test_resume_rebinds_and_reads_before_any_new_tilt(self):
        events = []
        runtime = MockRobot(on_dispatch=lambda action: events.append(action.phase))
        samples = iter([VolumeReading("error"), VolumeReading("ok", 25), VolumeReading("ok", 40)])

        def read():
            events.append("read")
            return next(samples)

        controller = build_adaptive_controller(
            reader=Mock(read=read), runtime=runtime, operator=lambda _: "resume", sleep_fn=lambda _: None,
        )
        with patch.object(controller, "executor_factory", wraps=controller.executor_factory) as bind:
            result = controller.run(TASK, initial_volume_ml=0)
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.pour.attempts, 2)
        first, resumed = bind.call_args_list
        self.assertIsNot(first.args[0], resumed.args[0])
        self.assertIs(first.args[1], resumed.args[1])
        self.assertEqual(events, ["grasp", "pour", "pour", "read", "read", "pour", "pour",
                                  "read", "reset"])

    def test_finish_from_pause_resets_without_another_read_or_tilt(self):
        result = self.run_task(["error", 40], operator=lambda _: "finish")
        self.assertTrue(result.completed, result.error)
        self.assertFalse(result.goal_reached)
        self.assertEqual(result.pour.attempts, 1)
        self.reader.read.assert_called_once()
        self.assertEqual([c.phase for c in self.actions], ["grasp", "pour", "pour", "reset"])

    def test_motion_and_stop_failures_are_preserved(self):
        for method in ("tilt_to", "return_upright"):
            with self.subTest(method=method), patch.object(
                ArmRobotPourExecutor, method, return_value=MotionResult(False, error="invalid_path"),
            ):
                result = self.run_task([], unconfirmed=("base",))
                self.assertEqual(result.error, "invalid_path")
                self.assertEqual(result.pour.error, "invalid_path")
                self.assertEqual(result.pour.attempts, 1)
                self.assertIn("StopUnconfirmed", result.stop_error)
                self.assertIsNone(result.reset)
                self.reader.read.assert_not_called()

    def test_unreliable_probe_never_dispenses_again_and_preserves_stop_failure(self):
        source = Mock()
        source.read.return_value = FlowReading("unreadable", reason="rim_not_visible")
        planner = FixedStartAnglePlanner()
        aligner = ExecutorFlowAligner(
            source, PourProfile(20, 0), lambda *_: None, angle_planner=planner,
            config=FlowAlignmentConfig(settle_s=0), sleep_fn=lambda _: None,
        )
        result = self.run_task([], aligner=aligner, unconfirmed=("base",))
        self.assertIn("rim_not_visible", result.error)
        self.assertEqual(result.pour.attempts, 1)
        self.assertIn("StopUnconfirmed", result.stop_error)
        self.assertEqual([c.phase for c in self.actions], ["grasp", "pour", "pour"])
        self.assertEqual(planner.search_base_deg, 20)
        source.reset.assert_called_once()
        self.assertEqual(source.read.call_count, 3)
        self.reader.read.assert_not_called()

    def test_low_confidence_retries_only_the_read_before_measuring_volume(self):
        source = Mock()
        source.read.side_effect = [
            FlowReading("ok", False, confidence=0.3),
            FlowReading("ok", True, True, 0.0, 0.0, 0.9),
        ]
        aligner = ExecutorFlowAligner(
            source, PourProfile(20, 0), lambda *_: None,
            config=FlowAlignmentConfig(settle_s=0), sleep_fn=lambda _: None,
        )
        result = self.run_task([40], aligner=aligner)
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.pour.attempts, 1)
        self.assertEqual([c.phase for c in self.actions], ["grasp", "pour", "pour", "reset"])
        source.reset.assert_called_once()
        self.assertEqual(source.read.call_count, 2)
        self.reader.read.assert_called_once()
