import json
import tempfile
import unittest
from pathlib import Path

from pouring.controller import PourLevel
from pouring.hardware_test import _append_jsonl, _parse_levels, build_parser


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


if __name__ == "__main__":
    unittest.main()
