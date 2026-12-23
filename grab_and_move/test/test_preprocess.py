"""离线分段测试，覆盖停顿、补转、航向跨界以及实录的六条路线。"""

from contextlib import redirect_stdout
from io import StringIO
import json
from math import cos, degrees, dist, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from grab_and_move.tools.preprocess import split_stages
from grab_and_move.routes import angle
from grab_and_move.tools.preprocess_demo import DEFAULT_DIR, export, load_demo


def example():
    rows = [[0., 0., 0., radians(100)]]

    def add(count, turn=0., distance=0.):
        for _ in range(count):
            t, x, y, a = rows[-1]
            rows.append([t+.1, x+distance*cos(a), y+distance*sin(a), angle(a + radians(turn))])

    add(10)
    add(14, turn=5)
    add(30)
    add(4, turn=5)  # 补转，跨过 180°
    add(30, distance=.02)
    add(20)
    add(20, distance=.02)
    add(18, turn=-5)
    add(25, distance=.02)
    add(2, turn=-3)
    add(25, distance=.02)
    add(18, turn=-5)
    add(10)
    return rows


class PreprocessTest(TestCase):
    def test_pauses_minor_steering_and_wrapped_yaw(self):
        stages = split_stages(example())
        self.assertEqual([s.kind for s in stages], ["ROTATE", "DRIVE", "ROTATE", "DRIVE", "ROTATE"])
        self.assertEqual([round(degrees(s.delta_yaw_rad)) for s in stages], [90, 0, -90, -6, -90])
        self.assertEqual([s.last_frame for s in stages], [58, 128, 146, 198, 226])
        self.assertAlmostEqual(stages[1].length_m, 1.)
        self.assertEqual(len(stages[1].reference), 21)

    def test_missing_frame_time_gap_and_incomplete_route(self):
        for change in ("null", "gap", "short", "moved_after_turn"):
            rows = example()
            if change == "null":
                rows[25] = None
            elif change == "gap":
                del rows[80:90]
            elif change == "short":
                rows = rows[:190]
            else:
                for _ in range(10):
                    t, x, y, a = rows[-1]
                    rows.append([t+.1, x+.02, y, a])
            with self.subTest(change=change), self.assertRaises(ValueError):
                split_stages(rows)

    def test_three_recorded_rounds(self):
        legs = load_demo(DEFAULT_DIR, 3)
        self.assertEqual(len(legs), 6)
        for n, route, samples, stages in legs:
            with self.subTest(round=n, route=route):
                self.assertEqual(stages[0].first_frame, 0)
                self.assertEqual(stages[-1].last_frame, len(samples)-1)
                for a, b in zip(stages, stages[1:]):
                    self.assertEqual(a.last_frame, b.first_frame)
                    self.assertEqual(a.goal, b.start)
                signs = [-1, 1, 1] if route == "to_tray_2" else [1, -1, -1]
                for s, sign in zip(stages[::2], signs):
                    self.assertLess(abs(degrees(s.delta_yaw_rad) - sign*90), 10)
                    self.assertLess(max(dist(p[1:3], s.start[:2])
                                        for p in samples[s.first_frame:s.last_frame+1]), .04)
                for s in stages[1::2]:
                    self.assertTrue(1.05 < s.length_m < 1.25)
                    self.assertEqual((s.reference[0], s.reference[-1]), (s.start, s.goal))
                    for a, b in zip(s.reference, s.reference[1:]):
                        self.assertLessEqual(dist(a[:2], b[:2]), .055)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp) / "stages.json"
            export(legs, path)
            result = json.loads(path.read_text())
            self.assertEqual(result["frame"], "map")
            self.assertEqual(sum(len(leg["stages"]) for leg in result["legs"]), 30)
