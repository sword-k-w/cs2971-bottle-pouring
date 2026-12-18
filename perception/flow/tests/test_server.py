import unittest
from unittest.mock import patch

from perception.flow.detector import FlowDetection
from perception.flow.server import DetectionBuffer


class DetectionBufferTests(unittest.TestCase):
    def test_distinguishes_no_flow_flow_and_missing_observation(self):
        buffer = DetectionBuffer(3.0)
        self.assertEqual(buffer.payload()["status"], "unreadable")

        buffer.update(FlowDetection("ok", False, False, None, None, 0.9,
                                    reason="not_enough_stream_pixels"))
        no_flow = buffer.payload()
        self.assertEqual(no_flow["status"], "ok")
        self.assertFalse(no_flow["flow_detected"])
        self.assertGreaterEqual(no_flow["confidence"], 0.65)

        buffer.update(FlowDetection("ok", True, True, 0.0, 0.0, 0.9))
        buffer.update(FlowDetection("ok", False, False, None, None, 0.9,
                                    reason="flow_stopped_after_return"))
        flow = buffer.payload()
        self.assertTrue(flow["flow_detected"])
        self.assertTrue(flow["inside_cylinder"])

    def test_clear_removes_flow_and_observation(self):
        buffer = DetectionBuffer(3.0)
        buffer.update(FlowDetection("ok", True, True, 0.0, 0.0, 0.9))
        buffer.clear()
        payload = buffer.payload()
        self.assertEqual(payload["status"], "unreadable")
        self.assertEqual(payload["reason"], "no_recent_observation")

    def test_expired_flow_is_not_returned(self):
        buffer = DetectionBuffer(0.5)
        with patch("perception.flow.server.time.monotonic", side_effect=[1.0, 2.0]):
            buffer.update(FlowDetection("ok", True, True, 0.0, 0.0, 0.9))
            payload = buffer.payload()
        self.assertEqual(payload["status"], "unreadable")
        self.assertEqual(payload["reason"], "no_recent_observation")


if __name__ == "__main__":
    unittest.main()
