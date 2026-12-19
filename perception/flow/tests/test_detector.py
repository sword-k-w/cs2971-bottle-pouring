import unittest

import cv2
import numpy as np

from perception.flow.detector import FlowDetector, FlowDetectorConfig


class FlowDetectorTests(unittest.TestCase):
    def setUp(self):
        self.config = FlowDetectorConfig(
            cylinder_cx=100,
            cylinder_cy=100,
            cylinder_rx=40,
            cylinder_ry=20,
            cylinder_inner_diameter_mm=40,
            hsv_lower=(90, 80, 40),
            hsv_upper=(140, 255, 255),
            motion_threshold=10,
            min_stream_pixels=10,
        )
        self.background = np.zeros((200, 200, 3), dtype=np.uint8)

    def detect_line(self, end):
        detector = FlowDetector(self.config)
        detector.process(self.background)
        frame = self.background.copy()
        cv2.line(frame, (100, 20), end, (255, 0, 0), 5)
        return detector.process(frame)[0]

    def test_detects_stream_inside_safe_ellipse(self):
        result = self.detect_line((100, 100))
        self.assertTrue(result.flow_detected)
        self.assertTrue(result.inside_cylinder)
        self.assertAlmostEqual(result.error_x_mm, 0.0, delta=2.0)

    def test_detects_stream_outside_safe_ellipse(self):
        result = self.detect_line((138, 100))
        self.assertTrue(result.flow_detected)
        self.assertFalse(result.inside_cylinder)
        self.assertGreater(result.error_x_mm, 10.0)

    def test_static_colored_object_is_not_flow(self):
        detector = FlowDetector(self.config)
        frame = self.background.copy()
        cv2.line(frame, (100, 20), (100, 100), (255, 0, 0), 5)
        detector.process(frame)
        result, _ = detector.process(frame)
        self.assertFalse(result.flow_detected)


if __name__ == "__main__":
    unittest.main()
