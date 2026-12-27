import unittest
from dataclasses import replace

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
        cv2.ellipse(self.background, (100, 100), (40, 20), 0, 0, 360, (180, 180, 180), 2)

    def test_blank_or_obscured_frame_is_not_evidence_of_no_flow(self):
        detector = FlowDetector(self.config)
        covered = self.background.copy()
        covered[:, :115] = 0
        for frame in (np.zeros_like(covered), np.full_like(covered, 255), covered):
            detector.process(self.background)
            result, _ = detector.process(frame)
            self.assertEqual(result.status, "unreadable")
            self.assertEqual(result.confidence, 0)
            self.assertEqual(detector.process(self.background)[0].status, "unreadable")
            valid, _ = detector.process(self.background)
            self.assertEqual(valid.status, "ok")
            self.assertFalse(valid.flow_detected)

    def test_clipped_rim_is_unreadable(self):
        detector = FlowDetector(replace(self.config, cylinder_cx=20))
        self.assertEqual(detector.process(self.background)[0].status, "unreadable")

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
