"""Regression checks for the two archived starts. No hardware calls."""
from pathlib import Path
import json
import unittest

from diagnostics.compare_start import compare

DATA = Path(__file__).resolve().parents[1]/"data"
OLD = DATA/"green-real-20261208/00_enabled/body_state.json"
NEW = DATA/"experiments/20261214-142535-green"


class StartComparison(unittest.TestCase):
    @unittest.skipUnless(OLD.exists(), "Dec 8 recording absent")
    def test_old_start(self):
        rows = compare(json.loads(OLD.read_text()), {}, .006)["at_rest"]
        self.assertAlmostEqual(rows["left"]["legacy_mm"], 31.271, places=3)
        self.assertAlmostEqual(rows["right"]["legacy_mm"], 23.522, places=3)
        for row in rows.values():
            self.assertEqual(row["current_pair"][1], "lift_link_beam")
            self.assertGreaterEqual(row["lower_mm"], 20)

    @unittest.skipUnless((NEW/"refinement.json").exists(), "Dec 14 recording absent")
    def test_new_first_steps(self):
        body = json.loads((NEW/"preflight/body_state.json").read_text())
        plans = json.loads((NEW/"refinement.json").read_text())["approaches"]
        report = compare(body, plans, .006)
        self.assertEqual(report["summary"], dict(paths=12, legacy_below_20mm=12, current_unresolved=0))
        with self.assertRaises(ValueError):
            compare(body, plans, .03)
