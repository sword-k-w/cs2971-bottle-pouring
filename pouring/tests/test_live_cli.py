import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from math import radians
from pathlib import Path
from unittest.mock import Mock, patch
from controller.types import PourResult, PourState

from pouring.controller import DEFAULT_PROFILES, PourLevel, PourProfile
from pouring.live_cli import build_parser, main
from pouring.source_level import FixedStartAnglePlanner


class LiveCliTests(unittest.TestCase):
    def test_observe_requires_no_motion_flag(self):
        args = build_parser().parse_args(["--arm", "right", "observe"])
        self.assertEqual(args.command, "observe")
        self.assertFalse(hasattr(args, "execute_steps"))

    def test_pour_defaults_are_conservative(self):
        args = build_parser().parse_args([
            "--arm", "right", "pour", "--target-ml", "20", "--color", "blue",
            "--flow-url", "http://flow/read", "--volume-url", "http://volume/read",
        ])
        self.assertEqual(args.start_angle, 20.0)
        self.assertEqual(args.angle_step, 1.0)
        self.assertEqual(args.execute_steps, 1)
        self.assertEqual(args.action_hz, 5.0)
        self.assertEqual(args.motion_time, 3.0)
        self.assertEqual(args.trajectory_hz, 20.0)
        self.assertEqual(args.onset_mode, "flow")

    def test_volume_onset_mode_does_not_require_flow_endpoint(self):
        args = build_parser().parse_args([
            "--arm", "left", "pour", "--target-ml", "20", "--color", "blue",
            "--onset-mode", "volume", "--volume-url", "http://phone/read",
            "--empty-baseline-zero",
        ])
        self.assertEqual(args.onset_mode, "volume")
        self.assertIsNone(args.flow_url)
        self.assertEqual(args.volume_delta_ml, 0.5)
        self.assertEqual(args.probe_settle, 2.0)
        self.assertEqual(args.no_change_angle_step, 0.1)
        self.assertEqual(args.no_change_delta_ml, 0.0)
        self.assertEqual(args.max_attempts, 100)
        self.assertEqual(args.max_pour_attempts, 100)
        self.assertTrue(args.empty_baseline_zero)

    def test_fixed_planner_advances_and_builds_formal_profiles(self):
        planner = FixedStartAnglePlanner(20, 2, 30)
        template = PourProfile(1, 0.2, 1.0)
        self.assertEqual(planner.probe_profile(template).angle_deg, 20)
        planner.observe_flow(False)
        self.assertEqual(planner.probe_profile(template).angle_deg, 22)
        profiles = planner.formal_profiles(DEFAULT_PROFILES)
        self.assertEqual(profiles[PourLevel.FINE].angle_deg, 22)
        self.assertEqual(profiles[PourLevel.COARSE].angle_deg, 24)
        planner.observe_flow(False)
        planner.observe_flow(True)
        self.assertEqual(profiles[PourLevel.FINE].angle_deg, 24)
        self.assertEqual(profiles[PourLevel.COARSE].angle_deg, 26)

    def fake_hardware(self, arm):
        robot = Mock()
        getattr(robot, arm + "_gripper").get_position.return_value.position = 0.2
        twist = robot.chassis.get_odometry.return_value.twist.twist
        twist.linear.x = twist.linear.y = twist.angular.z = 0.0
        pourer = Mock()
        pourer.config.arm = arm
        pourer.config.joint_index = 5
        pourer.config.direction = 1 if arm == "left" else -1
        pourer.upright = (0.0,) * 6
        pourer.arm.get_joint_states.return_value.position = pourer.upright
        return robot, pourer

    def test_manual_volume_runs_probe_and_reread_after_move_confirmation(self):
        robot, pourer = self.fake_hardware("left")
        pourer.pour_pulse.side_effect = lambda profile, *, pulse: (0.,) * 5 + (radians(profile.angle_deg),)
        pourer.return_upright.return_value = pourer.upright
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
                patch("pouring.live_cli.connect_x2robot", return_value=robot), \
                patch("pouring.live_cli.X2JointPourer", return_value=pourer), \
                patch("pouring.live_cli.VolumeHttpClient", side_effect=AssertionError("phone client")), \
                patch("builtins.input", side_effect=["MOVE", "0", "5.5", "5.5"]) as prompt:
            output = Path(folder) / "result.json"
            code = main(["--arm", "left", "--output", str(output), "pour", "--target-ml", "5.5",
                         "--color", "blue", "--onset-mode", "volume", "--manual-volume",
                         "--probe-hold", "0", "--probe-settle", "0"])
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(code, 0, report)
        self.assertTrue(report["success"])
        self.assertEqual(report["measured_ml"], 5.5)
        self.assertEqual(report["volume_source"], "operator")
        self.assertEqual(prompt.call_count, 4)
        pourer.pour_pulse.assert_called_once()
        pourer.return_upright.assert_called_once()

    def test_hold_failure_keeps_last_volume_and_failing_sample(self):
        robot, pourer = self.fake_hardware("right")
        twist = robot.chassis.get_odometry.return_value.twist.twist
        twist.linear.x = .001  # Inclusive boundary remains accepted.

        def tilt(profile, *, pulse):
            if pourer.pour_pulse.call_count == 2:
                twist.linear.y = -.0014
            return (0.,) * 5 + (radians(-profile.angle_deg),)

        pourer.pour_pulse.side_effect = tilt
        pourer.return_upright.return_value = pourer.upright
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as stdout, \
                patch("pouring.live_cli.connect_x2robot", return_value=robot), \
                patch("pouring.live_cli.X2JointPourer", return_value=pourer), \
                patch("builtins.input", side_effect=["MOVE", "0", "24", "24"]):
            output = Path(folder) / "result.json"
            code = main(["--arm", "right", "--output", str(output), "pour", "--target-ml", "30",
                         "--color", "red", "--onset-mode", "volume", "--manual-volume",
                         "--probe-hold", "0", "--probe-settle", "0"])
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(code, 1)
        self.assertEqual(report["stop_status"], "hold_requested")
        self.assertEqual(report["last_known_ml"], 24.)
        self.assertIsNone(report["measured_ml"])
        for detail in ("hold_changed stage=after_tilt", "arm=right J6=-21.0000°", "gripper=OK",
                       "chassis=FAILED", "vx=0.001 vy=-0.0014", "wz=0 rad/s limit=0.001"):
            self.assertIn(detail, report["error"])
            self.assertIn(detail, stdout.getvalue())
        self.assertIn("last_known_ml=24", stdout.getvalue())
        pourer.return_upright.assert_called_once()
        pourer.hold.assert_called_once()

    def run_result(self, result, *, feedback=PourState(0., True, True, True), stopped=False):
        robot = Mock()
        robot.left_gripper.get_position.return_value.position = .2
        with tempfile.TemporaryDirectory() as folder, patch("pouring.live_cli._confirm"), \
                patch("pouring.live_cli.connect_x2robot", return_value=robot), \
                patch("pouring.live_cli.X2JointPourer"), \
                patch("pouring.live_cli.X2PourExecutor") as factory, \
                patch("pouring.live_cli.AdaptivePourController.run", return_value=result), \
                redirect_stdout(io.StringIO()):
            executor = factory.return_value
            executor.stopped = stopped
            executor.get_state.side_effect = [feedback]
            output = Path(folder) / "result.json"
            status = main([
                "--arm", "left", "--output", str(output), "pour", "--target-ml", "40",
                "--color", "blue", "--onset-mode", "volume", "--volume-url", "http://phone/read",
            ])
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["exit_code"], status)
            executor.return_upright.assert_not_called()
            return status, report, executor

    def test_serial_exit_preserves_volume_outcome(self):
        for result, expected in [
            (PourResult(True, 40., 40., 2), 0),
            (PourResult(False, 40., 41., 2, "overshoot", "goal_unreached"), 3),
            (PourResult(False, 40., 36., 20, "attempt_limit", "goal_unreached"), 3),
            (PourResult(False, 40., None, 2, "above_range", "goal_unreached"), 3),
            (PourResult(False, 40., None, 2, "occluded", "reading_unavailable"), 1),
            (PourResult(False, 40., None, 2, "motion_failed"), 1),
        ]:
            with self.subTest(result=result):
                status, report, executor = self.run_result(result)
                self.assertEqual(status, expected)
                self.assertEqual(report, {**vars(result), "exit_code": expected})
                executor.stop.assert_not_called()
                if expected in (0, 3):
                    executor.get_state.assert_called_once_with()

    def test_serial_handoff_requires_fresh_verified_hold(self):
        for feedback in (PourState(5., False, True, True), PourState(0., True, False, True),
                         PourState(0., True, True, False), OSError("feedback lost")):
            for result in (PourResult(True, 40., 40., 2),
                           PourResult(False, 40., 41., 2, "overshoot", "goal_unreached")):
                with self.subTest(feedback=feedback, result=result):
                    status, report, executor = self.run_result(result, feedback=feedback)
                    self.assertEqual(status, 1)
                    self.assertFalse(report["success"])
                    self.assertEqual(report["measured_ml"], result.measured_ml)
                    self.assertTrue(report["handoff_error"])
                    executor.stop.assert_called_once_with()

    def test_stop_overrides_recoverable_result(self):
        result = PourResult(False, 40., 41., 2, "overshoot", "goal_unreached")
        status, report, executor = self.run_result(result, stopped=True)
        self.assertEqual(status, 1)
        self.assertEqual(report["stop_status"], "hold_requested")
        executor.stop.assert_not_called()

    def run_interrupted_pour(self, *, stop_fails, arm="left", manual_input=None):
        robot, pourer = self.fake_hardware(arm)
        if stop_fails:
            pourer.hold.side_effect = OSError("hold disconnected")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "result.json"
            with patch("pouring.live_cli._confirm") as confirm, \
                    patch("pouring.live_cli.connect_x2robot", return_value=robot), \
                    patch("pouring.live_cli._api"), \
                    patch("pouring.live_cli.X2JointPourer", return_value=pourer) as factory, \
                    patch("pouring.live_cli.VolumeHttpClient") as phone, \
                    patch("builtins.input", side_effect=[manual_input]) as prompt, \
                    patch("pouring.live_cli.FlowHttpClient") as flow, redirect_stdout(io.StringIO()):
                flow.return_value.reset.side_effect = KeyboardInterrupt()
                source = (["--onset-mode", "volume", "--manual-volume"] if manual_input is not None
                          else ["--flow-url", "http://flow/read", "--volume-url", "http://volume/read"])
                status = main([
                    "--arm", arm, "--output", str(output), "pour", "--target-ml", "40",
                    "--color", "blue", *source,
                ])
                confirm.assert_called_once_with("MOVE")
                if manual_input is not None:
                    phone.assert_not_called()
                    prompt.assert_called_once()
            self.assertEqual(status, 1)
            config = factory.call_args.args[1]
            self.assertEqual((config.arm, config.direction), (arm, pourer.config.direction))
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(report["success"])
            if manual_input is None:
                self.assertIn("KeyboardInterrupt", report["error"])
            else:
                self.assertEqual(report["volume_source"], "operator")
                self.assertIn("人工读数", report["error"])
            pourer.hold.assert_called_once()
            pourer.pour_pulse.assert_not_called()
            return report

    def test_manual_volume_abort_during_baseline_never_sends_a_pulse(self):
        for answer in ("ABORT", EOFError(), KeyboardInterrupt()):
            with self.subTest(answer=answer):
                self.run_interrupted_pour(stop_fails=False, manual_input=answer)

    def test_right_pour_defaults_to_negative_j6(self):
        self.run_interrupted_pour(stop_fails=False, arm="right")

    def test_live_report_separates_interruption_and_failed_stop(self):
        report = self.run_interrupted_pour(stop_fails=True)
        self.assertEqual(report["stop_status"], "unconfirmed")
        self.assertIn("hold disconnected", report["stop_error"])

    def test_live_report_only_claims_a_hold_request(self):
        report = self.run_interrupted_pour(stop_fails=False)
        self.assertEqual(report["stop_status"], "hold_requested")
        self.assertIsNone(report["stop_error"])


if __name__ == "__main__":
    unittest.main()
