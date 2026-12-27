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

    def test_invalid_frame_invalidates_whole_probe_until_next_reset(self):
        buffer = DetectionBuffer(3.0)
        clear_view = FlowDetection("ok", False, False, None, None, 1.0)
        self.assertFalse(buffer.begin_probe())
        buffer.update(clear_view)
        self.assertTrue(buffer.begin_probe())
        buffer.update(FlowDetection("ok", True, True, 0.0, 0.0, 0.9))
        buffer.update(FlowDetection("unreadable", False, False, None, None, 0.0))
        self.assertFalse(buffer.begin_probe())
        self.assertEqual(buffer.payload()["status"], "unreadable")
        buffer.update(clear_view)
        self.assertEqual(buffer.payload()["status"], "unreadable")
        self.assertTrue(buffer.begin_probe())
        buffer.update(clear_view)
        self.assertEqual(buffer.payload()["status"], "ok")

    def test_late_read_keeps_flow_from_this_probe_only(self):
        buffer = DetectionBuffer(3.0)
        idle = FlowDetection("ok", False, False, None, None, 0.99)
        flow = FlowDetection("ok", True, True, 0.0, 0.0, 0.95)
        with patch("perception.flow.server.time.monotonic", return_value=1.0) as clock:
            buffer.update(idle)
            self.assertTrue(buffer.begin_probe())
            buffer.update(flow)
            for timestamp in (2.0, 3.0, 4.1):
                clock.return_value = timestamp
                buffer.update(idle)
            self.assertTrue(buffer.payload()["flow_detected"])
            self.assertEqual(buffer.payload()["age_ms"], 3100.0)
            self.assertTrue(buffer.begin_probe())
            self.assertEqual(buffer.payload()["status"], "unreadable")
            buffer.update(idle)
            self.assertEqual(buffer.payload()["status"], "ok")
            self.assertFalse(buffer.payload()["flow_detected"])

    def test_expired_camera_cannot_turn_into_no_flow_on_retry(self):
        buffer = DetectionBuffer(3.0)
        idle = FlowDetection("ok", False, False, None, None, 0.99)
        with patch("perception.flow.server.time.monotonic", return_value=1.0) as clock:
            buffer.update(idle)
            self.assertTrue(buffer.begin_probe())
            buffer.update(FlowDetection("ok", True, True, 0.0, 0.0, 0.99))
            clock.return_value = 4.1
            self.assertEqual(buffer.payload()["status"], "unreadable")
            buffer.update(idle)
            self.assertEqual(buffer.payload()["status"], "unreadable")
            self.assertTrue(buffer.begin_probe())

    def test_frame_received_before_reset_cannot_supply_the_new_result(self):
        buffer = DetectionBuffer(3.0)
        with patch("perception.flow.server.time.monotonic", return_value=2.0):
            buffer.update(FlowDetection("ok", False, False, None, None, 0.99))
            self.assertTrue(buffer.begin_probe())
            buffer.update(FlowDetection("ok", True, True, 0.0, 0.0, 0.99), received_s=1.9)
            self.assertEqual(buffer.payload()["status"], "unreadable")

    def test_probe_starts_at_reset_and_gap_limit_is_inclusive(self):
        buffer = DetectionBuffer(3.0)
        idle = FlowDetection("ok", False, False, None, None, 0.99)
        with patch("perception.flow.server.time.monotonic", return_value=1.0) as clock:
            buffer.update(idle)
            self.assertTrue(buffer.begin_probe())
            clock.return_value = 4.0
            buffer.update(idle)
            self.assertEqual(buffer.payload()["status"], "ok")
            self.assertTrue(buffer.begin_probe())
            clock.return_value = 7.2
            buffer.update(idle)
            self.assertEqual(buffer.payload()["reason"], "observation_gap")
            buffer.update(FlowDetection("ok", True, True, 0.0, 0.0, 0.98))
            self.assertEqual(buffer.payload()["status"], "unreadable")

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
