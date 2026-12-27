"""Offline service-to-controller checks for a delayed probe result."""

import unittest
from unittest.mock import Mock, patch

from controller.examples.module_fixtures import prepare_pour
from perception.flow.detector import FlowDetection
from perception.flow.server import DetectionBuffer
from pouring.arm_executor import ArmRobotPourExecutor
from pouring.controller import PourProfile
from pouring.flow_alignment import FlowAlignmentError, FlowReading
from pouring.integration import ExecutorFlowAligner
from pouring.source_level import FixedStartAnglePlanner


class ProbeResultTests(unittest.TestCase):
    def test_delayed_read_never_increases_angle_after_observed_flow(self):
        self.check_probe(camera_live=True)
        self.check_probe(camera_live=False)

    def check_probe(self, *, camera_live):
        with patch("perception.flow.server.time.monotonic", return_value=1.0) as clock:
            buffer = DetectionBuffer(3.0)
            idle = FlowDetection("ok", False, False, None, None, 0.99)
            buffer.update(idle)

            def reset():
                self.assertTrue(buffer.begin_probe())
                buffer.update(FlowDetection("ok", True, True, 0.0, 0.0, 0.99))

            def read():
                for timestamp in (2.0, 3.0, 4.1):
                    clock.return_value = timestamp
                    if camera_live:
                        buffer.update(idle)
                return FlowReading.from_payload(buffer.payload())

            source = Mock()
            source.reset.side_effect = reset
            source.read.side_effect = read
            planner = FixedStartAnglePlanner()
            aligner = ExecutorFlowAligner(
                source, PourProfile(20, 0.2), lambda *_: None,
                angle_planner=planner, sleep_fn=lambda _: None,
            )
            _, devices, ready = prepare_pour()
            executor = ArmRobotPourExecutor(devices, ready)
            if camera_live:
                result = aligner.run(executor)
                self.assertEqual(result.attempts, 1)
                self.assertTrue(result.last_reading.inside_cylinder)
            else:
                with self.assertRaisesRegex(FlowAlignmentError, "no_recent_observation"):
                    aligner.run(executor)
            source.reset.assert_called_once()
            self.assertEqual(planner.search_base_deg, 20)

    def test_gap_before_read_invalidates_probe_even_after_idle_frames_resume(self):
        with patch("perception.flow.server.time.monotonic", return_value=1.0) as clock:
            buffer = DetectionBuffer(3.0)
            idle = FlowDetection("ok", False, False, None, None, 0.99)
            buffer.update(idle)

            def reset():
                self.assertTrue(buffer.begin_probe())
                buffer.update(idle)
                clock.return_value += 3.2
                buffer.update(idle)

            source = Mock()
            source.reset.side_effect = reset
            source.read.side_effect = lambda: FlowReading.from_payload(buffer.payload())
            planner = FixedStartAnglePlanner()
            aligner = ExecutorFlowAligner(
                source, PourProfile(20, 0.2), lambda *_: None,
                angle_planner=planner, sleep_fn=lambda _: None,
            )
            _, devices, ready = prepare_pour()
            executor = ArmRobotPourExecutor(devices, ready)
            with self.assertRaisesRegex(FlowAlignmentError, "observation_gap"):
                aligner.run(executor)
            source.reset.assert_called_once()
            self.assertEqual(planner.search_base_deg, 20)
            self.assertTrue(buffer.begin_probe())
            buffer.update(idle)
            self.assertEqual(buffer.payload()["status"], "ok")
