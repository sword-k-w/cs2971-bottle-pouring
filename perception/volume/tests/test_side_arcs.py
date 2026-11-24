"""Side geometry should distinguish a tilted surface from a printed tick."""

import unittest

import numpy as np

from perception.volume.meniscus import detect_meniscus
from perception.volume.side_arcs import find_side_arcs


class SideArcTests(unittest.TestCase):
    def test_tilted_surface_with_a_central_tick(self):
        image = np.full((280, 360, 3), 210, np.uint8)
        for x in range(61, 300):
            ellipse = np.sqrt(1-((x-180)/120)**2)
            chord = 124+0.04*(x-180)
            upper = round(chord-30*ellipse)
            lower = round(chord+38*ellipse)
            image[upper:lower, x] = (185, 135, 100)
            image[lower:, x] = (160, 92, 44)
        image[108:111, 142:217] = (45, 30, 20)
        sides = []
        point, _, _, _ = detect_meniscus(image, (143, 10, 74, 250),
                                         tick_pitch=12, side_debug=sides)
        self.assertEqual(len(sides), 2)
        self.assertAlmostEqual(sides[0].junction[1], 119, delta=4)
        self.assertAlmostEqual(sides[1].junction[1], 129, delta=4)
        self.assertAlmostEqual(point[1], 162, delta=3)

    def test_occluded_side_does_not_supply_a_second_junction(self):
        image = np.full((280, 360, 3), 210, np.uint8)
        for x in range(61, 300):
            depth = np.sqrt(1-((x-180)/120)**2) if x < 220 else 0
            front = round(124+38*depth)
            image[round(124-30*depth):front, x] = (185, 135, 100)
            image[front:, x] = (160, 92, 44)
        pairs, _ = find_side_arcs(image, (143, 10, 74, 250), [95, 162], 12, 3)
        self.assertEqual(len(pairs), 1)
        self.assertLess(pairs[0].junction[0], 143)

    def test_level_edge_does_not_create_junctions(self):
        image = np.full((280, 360, 3), 210, np.uint8)
        image[155:, 61:300] = (160, 92, 44)
        sides = []
        point, _, _, _ = detect_meniscus(image, (143, 10, 74, 250),
                                         tick_pitch=12, side_debug=sides)
        self.assertFalse(sides)
        self.assertAlmostEqual(point[1], 155, delta=1)
