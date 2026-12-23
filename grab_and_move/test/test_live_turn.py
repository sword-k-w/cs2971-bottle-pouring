"""Offline checks for manual multi-turn calibration."""

import json
from math import radians, remainder, tau
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from grab_and_move.tools import live_turn


def rotation(deg):
    return [[i*.1, 2., 3., remainder(radians(179 + deg*i/600), tau)] for i in range(601)]


class TurnTests(TestCase):
    def test_multiple_wraps_and_reference_sign(self):
        for direction, sign in (("left", 1), ("right", -1)):
            with self.subTest(direction=direction):
                r = live_turn.analyze(rotation(sign*1062), direction, 3, -3)
                self.assertAlmostEqual(r["odom_deg"], 1062)
                self.assertAlmostEqual(r["reference_deg"], 1077)
                self.assertAlmostEqual(r["error_per_turn_deg"], -5)
                self.assertAlmostEqual(r["scale"], 1077/1062)
                r = live_turn.analyze(rotation(sign*1090), direction, 3, 2)
                self.assertAlmostEqual(r["error_deg"], 8)
                self.assertLess(r["scale"], 1)

    def test_bad_recordings(self):
        reverse = rotation(1080)
        reverse.extend([[60+i*.1, *reverse[600-i][1:]] for i in range(1, 11)])
        jump = rotation(1080)
        jump[300][3] += 1
        gap = rotation(1080)
        del gap[100:120]
        for samples in (rotation(0), rotation(-1080), rotation(720), reverse, jump, gap):
            with self.assertRaises(ValueError):
                live_turn.analyze(samples, "left", 3, 0)

    def test_both_save_independently_and_skip_unconfirmed_reference(self):
        with TemporaryDirectory() as directory, patch("builtins.print"), \
                patch("builtins.input", side_effect=["nan", "0", ""]), \
                patch.object(live_turn, "capture_from_server",
                             side_effect=[rotation(1080), rotation(-1062)]) as capture:
            live_turn.main(["--server", "offline", "--log-dir", directory])
            self.assertEqual(capture.call_count, 2)
            logs = [json.loads(p.read_text()) for p in Path(directory).glob("*.json")]
            self.assertEqual(len(logs), 2)
            results = {log["direction"]: log["result"] for log in logs}
            self.assertAlmostEqual(results["left"]["scale"], 1)
            self.assertAlmostEqual(results["right"]["odom_deg"], 1062)
            self.assertNotIn("scale", results["right"])

    def test_invalid_run_keeps_raw_samples(self):
        with TemporaryDirectory() as directory, patch("builtins.print"), \
                patch("builtins.input", return_value="0"), \
                patch.object(live_turn, "capture_from_server", return_value=rotation(360)):
            live_turn.main(["right", "--server", "offline", "--turns", "1", "--log-dir", directory])
            record, = Path(directory).glob("*.json")
            data = json.loads(record.read_text())
            self.assertTrue(data["error"])
            self.assertEqual(data["samples"], rotation(360))
            self.assertIsNone(data["result"])
