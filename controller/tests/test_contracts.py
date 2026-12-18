"""Run from the repository root with python -m unittest discover -s controller/tests."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from controller.examples.grasp_example import DemoGrasp, DemoSession
from controller.examples.pour_example import DemoExecutor, DemoPour
from controller.examples.volume_example import DemoReader, decode_read
from controller.types import (
    GraspResult, MotionResult, PourResult, PourState, Task, VolumeReading,
)
from perception.volume.result import Reading


class ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = Task("blue", 40)
        self.robot = DemoSession()
        ready = DemoGrasp().run(self.task, self.robot).ready
        assert ready is not None
        self.ready = ready
        self.robot.transfer(ready, "pour")
        self.executor = DemoExecutor(ready, self.robot)
        self.controller = DemoPour()

    def test_handoff_requires_confirmed_hold(self) -> None:
        robot = self.ready.robot
        for state in (
            replace(robot, holding=False), replace(robot, base_stopped=False),
            replace(robot, grip_verified=False), replace(robot, upright=False),
        ):
            with self.subTest(state=state), self.assertRaises(ValueError):
                replace(self.ready, robot=state)

    def test_geometry_and_target(self) -> None:
        with self.assertRaises(ValueError):
            Task("blue", float("nan"))
        with self.assertRaises(ValueError):
            replace(self.ready.bottle, grasp_offset_m=self.ready.bottle.height_m)
        with self.assertRaises(ValueError):
            replace(self.ready.bottle, axis_local=(0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            replace(self.ready.cylinder, rim_xyz_m=(0.0, float("inf"), 1.0))

    def test_reject_inconsistent_results(self) -> None:
        with self.assertRaises(ValueError):
            GraspResult(True)
        with self.assertRaises(ValueError):
            GraspResult(False, ready=self.ready, error="bad_grip")
        with self.assertRaises(ValueError):
            PourResult(True, 40, None, 1)
        with self.assertRaises(ValueError):
            MotionResult(False)
        with self.assertRaises(ValueError):
            MotionResult(True, PourState(0.0, True, False, True))

    def test_no_live_demo(self) -> None:
        self.assertFalse(DemoGrasp().run(self.task, DemoSession(mode="live")).success)
        live = replace(self.ready, robot=replace(self.ready.robot, mode="live"))
        with self.assertRaises(ValueError):
            DemoExecutor(live, self.robot)

    def test_wrong_observation_or_color_never_moves(self) -> None:
        stale = replace(self.ready, robot=replace(self.ready.robot, observation_id="old"))
        with patch.object(self.executor, "tilt_to") as tilt:
            for task, ready in [(self.task, stale), (Task("red", 40), self.ready)]:
                result = self.controller.run(task, ready, self.executor, DemoReader([]))
                self.assertFalse(result.success)
                self.assertEqual(result.attempts, 0)
            tilt.assert_not_called()

    def test_phone_record_compatibility(self) -> None:
        record = Reading("cv", "ok", 18.31).as_record()
        record.update(capture_ms=520.4, cv_ms=680.2, used_focus_stack=False)
        self.assertEqual(decode_read(record), VolumeReading("ok", 18.3))
        for status in ("unreadable", "below_range", "above_range"):
            reading = decode_read(Reading("cv", status).as_record())
            self.assertEqual(reading.status, status)
            self.assertIsNone(reading.volume_ml)

    def test_grip_lost_after_handoff(self) -> None:
        self.robot.state = replace(self.robot.state, grip_verified=False)
        result = self.controller.run(self.task, self.ready, self.executor, DemoReader([]))
        self.assertEqual(result, PourResult(False, 40, None, 0, "hold_changed"))
        self.assertTrue(self.executor.stopped)

    def test_bad_data_never_becomes_zero(self) -> None:
        for record in (
            {}, {"status": "unknown"}, {"status": "ok"}, {"status": "ok", "volume_ml": True},
            {"status": "ok", "volume_ml": float("nan")}, {"status": "ok", "volume_ml": 99},
            {"status": "unreadable", "volume_ml": 0},
        ):
            with self.subTest(record=record):
                self.assertEqual(decode_read(record).status, "error")
                self.assertIsNone(decode_read(record).volume_ml)

    def test_repeat_read_without_another_tilt(self) -> None:
        reader = DemoReader([
            {"status": "ok", "volume_ml": 28.5},
            {"status": "unreadable"},
            {"status": "ok", "volume_ml": 40},
        ])
        with patch.object(reader, "read", wraps=reader.read) as read:
            result = self.controller.run(self.task, self.ready, self.executor, reader)
            self.assertEqual(read.call_count, 3)
        self.assertEqual(result, PourResult(True, 40, 40, 2))
        self.assertTrue(self.executor.get_state().upright)

    def test_failed_return_stops_without_reading(self) -> None:
        reader = DemoReader([])
        failure = MotionResult(False, error="tracking_lost")
        with patch.object(self.executor, "return_upright", return_value=failure), \
                patch.object(reader, "read") as read:
            result = self.controller.run(self.task, self.ready, self.executor, reader)
            self.assertEqual(result.error, "tracking_lost")
            self.assertTrue(self.executor.stopped)
            read.assert_not_called()

    def test_unusable_reading_or_overshoot_ends_demo(self) -> None:
        for sample in (
            {"status": "above_range"}, {"status": "unreadable"},
            {"status": "error"}, {"status": "ok", "volume_ml": 42},
        ):
            with self.subTest(sample=sample):
                reader = DemoReader([sample, sample])
                result = self.controller.run(self.task, self.ready, self.executor, reader)
                self.assertFalse(result.success)
                self.assertEqual(result.attempts, 1)
