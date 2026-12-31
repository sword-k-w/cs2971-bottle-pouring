"""离线检查标准路线的坐标、衔接以及与人工示范的距离。"""

import json
from math import degrees, dist, pi, radians
from unittest import TestCase

from grab_and_move.routes import ROUTE_DIR, angle, load_route, route_path
from grab_and_move.tools.build_routes import combine, distances, mean_pose, standard_xy
from grab_and_move.tools.preprocess_demo import DEFAULT_DIR, load_demo


class StandardRouteTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.legs = load_demo(DEFAULT_DIR, 3)
        cls.routes = combine(cls.legs)

    def test_crossing_pi_and_missing_demo(self):
        mean = mean_pose([[0, 0, radians(179)], [2, 0, radians(-179)]])
        self.assertAlmostEqual(abs(mean[2]), pi)
        self.assertEqual(mean[0], 1)
        with self.assertRaises(ValueError):
            combine(self.legs[:-1])

    def test_shared_docks_and_stage_continuity(self):
        outbound, inbound = self.routes["to_tray_2"], self.routes["return_home"]
        self.assertEqual(outbound["goal"], inbound["start"])
        self.assertEqual(outbound["start"], inbound["goal"])
        self.assertAlmostEqual(degrees(outbound["start"][2]), 6.658, places=6)
        self.assertEqual(outbound["stages"][0]["goal"][2], -1.52550418)
        self.assertNotEqual(outbound["stages"][2]["start"][:2], inbound["stages"][2]["start"][:2])
        for route in self.routes.values():
            last = route["start"]
            stages = route["stages"]
            self.assertEqual([s["kind"] for s in stages], ["ROTATE", "DRIVE", "ROTATE", "DRIVE", "ROTATE"])
            for s in stages:
                self.assertEqual(s["start"], last)
                last = s["goal"]
                self.assertAlmostEqual(s["delta_yaw_rad"], angle(last[2]-s["start"][2]))
                if s["kind"] == "ROTATE":
                    self.assertEqual(last[:2], s["start"][:2])
                    self.assertLess(abs(abs(degrees(s["delta_yaw_rad"]))-90), 10)
                else:
                    ref = s["reference"]
                    self.assertEqual(ref[0], s["start"])
                    self.assertEqual(ref[-1], last)
                    for a, b in zip(ref, ref[1:]):
                        self.assertTrue(.04 < dist(a[:2], b[:2]) < .055)
            self.assertEqual(last, route["goal"])

    def test_saved_routes_and_original_samples(self):
        for name, route in self.routes.items():
            saved = json.loads(route_path(ROUTE_DIR, name).read_text())
            self.assertEqual(saved, route)
            with self.assertRaisesRegex(ValueError, "地图路线"):
                load_route(name, ROUTE_DIR)
        for _, name, samples, _ in self.legs:
            self.assertLess(distances(samples, standard_xy(self.routes[name])).max(), .05)
