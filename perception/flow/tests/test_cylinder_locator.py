import unittest

import cv2
import numpy as np

from perception.flow.cylinder_locator import (
    AutomaticCylinderLocator,
    CylinderLocatorConfig,
)


class CylinderLocatorTests(unittest.TestCase):
    def test_hough_line_shapes_are_equivalent(self):
        locator = AutomaticCylinderLocator(
            CylinderLocatorConfig(min_body_length_px=10)
        )
        flat = np.array([[10, 10, 10, 100], [30, 10, 30, 100]], dtype=np.int32)
        nested = flat.reshape(-1, 1, 4)
        flat_sides = locator._sides(flat)
        nested_sides = locator._sides(nested)
        self.assertEqual(len(flat_sides), 2)
        self.assertEqual(len(nested_sides), 2)
        for left, right in zip(flat_sides, nested_sides):
            np.testing.assert_array_equal(left.top, right.top)
            np.testing.assert_array_equal(left.bottom, right.bottom)

    def test_locks_stable_ellipse_without_manual_coordinates(self):
        locator = AutomaticCylinderLocator(
            CylinderLocatorConfig(required_stable_frames=3)
        )
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.line(frame, (160, 50), (160, 210), (255, 255, 255), 2)
        cv2.line(frame, (200, 50), (200, 210), (255, 255, 255), 2)
        cv2.ellipse(frame, (180, 50), (20, 7), 0, 0, 360, (255, 255, 255), 2)
        rim = None
        for _ in range(3):
            rim, _ = locator.process(frame)
        self.assertIsNotNone(rim)
        self.assertAlmostEqual(rim.cx, 180, delta=5)
        self.assertAlmostEqual(rim.cy, 50, delta=6)

    def test_rejects_isolated_cable_ring(self):
        locator = AutomaticCylinderLocator(
            CylinderLocatorConfig(required_stable_frames=2)
        )
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.ellipse(frame, (80, 180), (45, 22), 0, 0, 360, (255, 255, 255), 4)
        for _ in range(3):
            rim, _ = locator.process(frame)
        self.assertIsNone(rim)

    def test_does_not_lock_single_transient_frame(self):
        locator = AutomaticCylinderLocator(
            CylinderLocatorConfig(required_stable_frames=3)
        )
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.line(frame, (160, 50), (160, 210), (255, 255, 255), 2)
        cv2.line(frame, (200, 50), (200, 210), (255, 255, 255), 2)
        cv2.ellipse(frame, (180, 50), (20, 7), 0, 0, 360, (255, 255, 255), 2)
        rim, _ = locator.process(frame)
        self.assertIsNone(rim)


if __name__ == "__main__":
    unittest.main()
