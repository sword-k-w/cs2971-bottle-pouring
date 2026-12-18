import unittest

import cv2
import numpy as np

from perception.flow.cylinder_locator import (
    AutomaticCylinderLocator,
    CylinderLocatorConfig,
)


class CylinderLocatorTests(unittest.TestCase):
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
