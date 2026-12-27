import unittest

from pouring.live_cli import build_parser
from pouring.source_level import FixedStartAnglePlanner
from pouring.controller import DEFAULT_PROFILES, PourLevel, PourProfile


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
        self.assertEqual(args.max_pour_attempts, 40)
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


if __name__ == "__main__":
    unittest.main()
