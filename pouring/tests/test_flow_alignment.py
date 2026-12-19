import unittest

from pouring.controller import PourProfile
from pouring.flow_alignment import (
    FlowAlignmentConfig,
    FlowAlignmentController,
    FlowAlignmentError,
    FlowReading,
)


class FakeFlowSource:
    def __init__(self, readings):
        self.readings = iter(readings)
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def read(self):
        return next(self.readings)


class FakeAlignmentRobot:
    def __init__(self):
        self.events = []

    def pour_pulse(self, profile):
        self.events.append(("pulse", profile))

    def return_upright(self):
        self.events.append(("upright", None))

    def apply_alignment_correction(self, x_mm, y_mm):
        self.events.append(("correct", (x_mm, y_mm)))

    def hold(self):
        self.events.append(("hold", None))


class FlowAlignmentTests(unittest.TestCase):
    def test_payload_validation(self):
        reading = FlowReading.from_payload(
            {
                "status": "ok",
                "flow_detected": True,
                "inside_cylinder": False,
                "error_x_mm": -4.0,
                "error_y_mm": 2.0,
                "confidence": 0.9,
            }
        )
        self.assertEqual(reading.error_x_mm, -4.0)
        with self.assertRaises(ValueError):
            FlowReading.from_payload(
                {
                    "status": "ok",
                    "flow_detected": False,
                    "inside_cylinder": True,
                    "confidence": 1.0,
                }
            )

        no_flow = FlowReading.from_payload({
            "status": "ok", "flow_detected": False,
            "inside_cylinder": False, "confidence": 0.9,
        })
        self.assertEqual(no_flow.outcome, "no_flow")
        unavailable = FlowReading.from_payload({
            "status": "unreadable", "confidence": 0.0,
            "reason": "cylinder_not_locked",
        })
        self.assertEqual(unavailable.outcome, "unreliable")

    def test_stops_flow_before_correction_and_converges(self):
        robot = FakeAlignmentRobot()
        source = FakeFlowSource(
            [
                FlowReading("ok", True, False, 10.0, -5.0, 0.9),
                FlowReading("ok", True, True, 0.5, 0.2, 0.9),
            ]
        )
        controller = FlowAlignmentController(
            robot,
            source,
            PourProfile(22.0, 0.1),
            FlowAlignmentConfig(settle_s=0.0),
            sleep=lambda _: None,
            log=lambda _: None,
        )
        result = controller.run()
        self.assertEqual(result.attempts, 2)
        self.assertEqual(source.reset_count, 2)
        correction_index = next(i for i, event in enumerate(robot.events) if event[0] == "correct")
        self.assertEqual(robot.events[correction_index - 1][0], "upright")
        self.assertEqual(robot.events[correction_index][1], (3.0, -3.0))

    def test_no_flow_holds_and_requires_separate_angle_search(self):
        robot = FakeAlignmentRobot()
        controller = FlowAlignmentController(
            robot,
            FakeFlowSource([FlowReading("ok", False, False, confidence=0.9)]),
            PourProfile(20.0, 0.1),
            FlowAlignmentConfig(settle_s=0.0),
            sleep=lambda _: None,
            log=lambda _: None,
        )
        with self.assertRaises(FlowAlignmentError):
            controller.run()
        self.assertIn(("hold", None), robot.events)

    def test_cumulative_correction_limit_stops(self):
        robot = FakeAlignmentRobot()
        controller = FlowAlignmentController(
            robot,
            FakeFlowSource([FlowReading("ok", True, False, 20.0, 20.0, 0.9)]),
            PourProfile(20.0, 0.1),
            FlowAlignmentConfig(max_total_correction_mm=2.0, settle_s=0.0),
            sleep=lambda _: None,
            log=lambda _: None,
        )
        with self.assertRaises(FlowAlignmentError):
            controller.run()
        self.assertNotIn("correct", [event for event, _ in robot.events])


if __name__ == "__main__":
    unittest.main()
