"""Optional local regression fixtures. Never open a camera, socket or SDK session."""
import importlib.util
import json
from pathlib import Path
from planners.rule import candidates
from tasks.checks import evaluate
from tasks.observations import load_real, load_sim
import unittest

from tasks.run import settings

ROOT = Path(__file__).resolve().parents[1] / "data/green-real-20261208"
FRAME = ROOT / "00_enabled"
GEOMETRY = ROOT / "official-geometry.json"
COLORS = ("red", "yellow", "green", "blue")


class ReplayTests(unittest.TestCase):
    @unittest.skipUnless((FRAME/"head_rgb.jpg").exists() and
                         (ROOT/"01_above_green/body_state.json").exists() and
                         (ROOT.parent/"head-registration-Ym7VUSCe/rgb-info.json").exists(),
                         "local calibrated RGB-D replay not present")
    def test_four_color_replay(self):
        reference = json.loads((ROOT/"perception.json").read_text())
        for color in COLORS:
            with self.subTest(color=color):
                c, _ = settings(target=color)
                c.update(stage="grasp", scene={"support_z_m": .764, "table_z_m": .753})
                load_real(FRAME, c, None, None)
                result = evaluate(c, candidates(c), None)
                self.assertEqual(result["status"], "preview_passed")
                self.assertGreater(result["attempts"][-1]["check"]["samples"], 0)
                # Counterfactual: same targets, arm joints from a later open pose.
                opened = json.loads((ROOT/"01_above_green/body_state.json").read_text())
                for key in ("q_left", "q_right"):
                    c["body"][key] = opened[key]
                result = evaluate(c, candidates(c), None)
                self.assertEqual(result["status"], "preview_passed")
                # Regression against historical annotations, not ground-truth positioning accuracy.
                x, y, r, b = reference[color]["bbox_xyxy"]
                a, t, u, v = c["bottle"]["bbox_xyxy"]
                self.assertTrue(x < (a+u)/2 < r and y < (t+v)/2 < b)

    @unittest.skipUnless(GEOMETRY.exists() and importlib.util.find_spec("mujoco"),
                         "optional MuJoCo or EX001 geometry missing")
    def test_four_color_sim(self):
        for color in COLORS:
            with self.subTest(color=color):
                c, _ = settings(target=color)
                c.update(stage="grasp", scene={})
                geometry = load_sim(GEOMETRY, c)
                result = evaluate(c, candidates(c), geometry)
                self.assertEqual(result["status"], "simulation_passed")
                self.assertEqual(result["attempts"][-1]["check"]["target"], color.title()+"Bottle")
