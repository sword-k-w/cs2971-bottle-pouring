import json
import tempfile
import unittest
from pathlib import Path

from pouring.controller import PourLevel
from pouring.hardware_test import _append_jsonl, _parse_levels, build_parser
from pouring.robot import DEFAULT_X2ROBOT_SERVER, normalize_server


class HardwareTestHelpersTests(unittest.TestCase):
    def test_parse_levels(self):
        self.assertEqual(
            _parse_levels("fine,medium,coarse"),
            [PourLevel.FINE, PourLevel.MEDIUM, PourLevel.COARSE],
        )
        with self.assertRaises(ValueError):
            _parse_levels("fine,fine")

    def test_jsonl_append(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "results.jsonl"
            _append_jsonl(path, {"delta_ml": 1.5})
            _append_jsonl(path, {"delta_ml": 0.5})
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows, [{"delta_ml": 1.5}, {"delta_ml": 0.5}])

    def test_motion_subcommand_defaults_to_disabled(self):
        args = build_parser().parse_args(["joint"])
        self.assertFalse(args.execute)
        self.assertEqual(args.delta_deg, 2.0)
        self.assertEqual(args.server, DEFAULT_X2ROBOT_SERVER)

    def test_status_can_show_both_arms(self):
        args = build_parser().parse_args(["status", "--arm", "both"])
        self.assertEqual(args.arm, "both")

    def test_remote_server_validation(self):
        self.assertEqual(
            normalize_server("x2://192.168.31.124:50051"),
            "192.168.31.124:50051",
        )
        with self.assertRaises(ValueError):
            normalize_server("192.168.31.124")
        with self.assertRaises(ValueError):
            normalize_server("192.168.31.124:70000")


if __name__ == "__main__":
    unittest.main()
