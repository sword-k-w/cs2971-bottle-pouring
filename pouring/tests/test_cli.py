import unittest

from pouring.__main__ import build_parser, profiles_from_args
from pouring.controller import PourLevel
from pouring.robot import DEFAULT_X2ROBOT_SERVER


class PouringCliTests(unittest.TestCase):
    def test_remote_and_motion_defaults(self):
        args = build_parser().parse_args(["--target", "40"])
        self.assertFalse(args.execute)
        self.assertEqual(args.server, DEFAULT_X2ROBOT_SERVER)

    def test_profiles_can_be_fine_tuned_from_cli(self):
        args = build_parser().parse_args(
            [
                "--target", "40",
                "--fine-angle", "2.5",
                "--fine-hold", "0.1",
                "--motion-time", "1.5",
            ]
        )
        profile = profiles_from_args(args)[PourLevel.FINE]
        self.assertEqual(profile.angle_deg, 2.5)
        self.assertEqual(profile.hold_s, 0.1)
        self.assertEqual(profile.motion_s, 1.5)

    def test_flow_alignment_is_disabled_by_default(self):
        args = build_parser().parse_args(["--target", "40"])
        self.assertIsNone(args.flow_url)
        self.assertIsNone(args.flow_probe_angle)


if __name__ == "__main__":
    unittest.main()
