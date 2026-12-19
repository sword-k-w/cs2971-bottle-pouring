"""Failure paths of standalone controllers, using only simulated commands."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from pouring.__main__ import main
from pouring.controller import PouringController, PouringError, PourLevel, PourProfile
from pouring.flow_alignment import (
    FlowAlignmentController,
    FlowAlignmentError,
    FlowReading,
)
from pouring.hardware_test import _run_empty, _run_joint, _run_one_water_pulse
from pouring.volume_client import VolumeReading


class StandaloneMotionTests(unittest.TestCase):
    def setUp(self):
        self.robot = Mock()
        self.reader = Mock()
        self.reader.read.return_value = VolumeReading("ok", 10)
        self.controller = PouringController(self.robot, self.reader, log=lambda _: None)

    def test_cli_reports_incomplete_tilt_without_commanding_upright(self):
        self.robot.pour_pulse.side_effect = RuntimeError("joint_target_unverified")
        errors = io.StringIO()
        with patch("pouring.__main__.SimulatedRobotPourer", return_value=self.robot), \
                patch("pouring.__main__.VolumeHttpClient", return_value=self.reader), \
                redirect_stderr(errors), redirect_stdout(io.StringIO()):
            status = main(["--target", "40"])
        self.assertEqual(status, 1)
        self.assertIn("joint_target_unverified", errors.getvalue())
        self.robot.return_upright.assert_called_once()
        self.assertEqual(self.robot.method_calls[-2:], [call.clear_action_queue(), call.hold()])
        self.reader.read.assert_called_once()

    def test_failed_return_is_not_repeated_even_if_stop_fails(self):
        failure = RuntimeError("return_failed")
        self.robot.return_upright.side_effect = [None, failure]
        self.robot.clear_action_queue.side_effect = OSError("queue_failure")
        self.robot.hold.side_effect = RuntimeError("hold_failure")
        with self.assertRaises(PouringError) as caught:
            self.controller.run(40)
        self.assertIs(caught.exception.__cause__, failure)
        for reason in ("return_failed", "queue_failure", "hold_failure"):
            self.assertIn(reason, str(caught.exception))
        self.assertEqual(self.robot.return_upright.call_count, 2)
        self.robot.hold.assert_called_once()
        self.reader.read.assert_called_once()

    def test_probe_and_correction_failure_stop_without_another_probe(self):
        for action in ("pour_pulse", "apply_alignment_correction"):
            with self.subTest(action=action):
                robot = Mock()
                getattr(robot, action).side_effect = RuntimeError("unverified")
                source = Mock()
                source.read.return_value = FlowReading("ok", True, False, 1, 1, 0.9)
                controller = FlowAlignmentController(
                    robot, source, PourProfile(20, 0.2), sleep=lambda _: None, log=lambda _: None,
                )
                with self.assertRaisesRegex(FlowAlignmentError, "unverified"):
                    controller.run()
                source.reset.assert_called_once()
                self.assertEqual(robot.return_upright.call_count, 1 if action == "pour_pulse" else 2)
                self.assertEqual(robot.method_calls[-2:], [call.clear_action_queue(), call.hold()])

    def test_diagnostic_pulses_never_blindly_return_after_failure(self):
        args = SimpleNamespace(level="fine", delta_deg=2, direction=1, hold=0.2, motion=1)
        for action in (_run_joint, _run_empty, _run_one_water_pulse):
            robot = Mock()
            robot.pour_pulse.side_effect = RuntimeError("invalid_feedback")
            with self.subTest(action=action), \
                    patch("pouring.hardware_test._require_motion_confirmation"), \
                    patch("pouring.hardware_test._connect_pourer", return_value=(None, robot)), \
                    redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "invalid_feedback"):
                if action is _run_one_water_pulse:
                    action(pourer=robot, volume=self.reader, level=PourLevel.FINE,
                           settle_s=0, log_path=None, metadata={})
                else:
                    action(args)
            robot.return_upright.assert_not_called()
            robot.hold.assert_called_once()

    def test_volume_error_survives_failed_hold(self):
        self.reader.read.return_value = VolumeReading("above_range")
        self.robot.hold.side_effect = RuntimeError("joint_command_rejected")
        with self.assertRaisesRegex(PouringError, "above.*range.*joint_command_rejected"):
            self.controller.run(40)
        self.robot.hold.assert_called_once()
        self.robot.pour_pulse.assert_not_called()

    def test_flow_reader_error_survives_return_and_hold_failures(self):
        self.reader.read.side_effect = OSError("camera disconnected")
        self.robot.return_upright.side_effect = [None, None, RuntimeError("return failed")]
        self.robot.hold.side_effect = OSError("hold failed")
        controller = FlowAlignmentController(
            self.robot, self.reader, PourProfile(20, 0.2), sleep=lambda _: None, log=lambda _: None,
        )
        with self.assertRaises(FlowAlignmentError) as caught:
            controller.run()
        self.assertIn("camera disconnected", str(caught.exception))
        self.assertIn("return failed", str(caught.exception))
        self.assertIn("hold failed", str(caught.exception))
        self.robot.hold.assert_called_once()
        self.robot.pour_pulse.assert_called_once()
