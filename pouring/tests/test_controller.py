import unittest

from pouring.controller import (
    PourLevel,
    PouringConfig,
    PouringController,
    PouringError,
)
from pouring.volume_client import VolumeReading


class FakeVolumeSource:
    def __init__(self, readings):
        self.readings = iter(readings)

    def read(self):
        value = next(self.readings)
        if isinstance(value, Exception):
            raise value
        return value


class FakeRobot:
    def __init__(self):
        self.events = []

    def pour_pulse(self, profile):
        self.events.append(("pulse", profile))

    def return_upright(self):
        self.events.append(("upright", None))

    def hold(self):
        self.events.append(("hold", None))

    def clear_action_queue(self):
        self.events.append(("clear", None))


class FakePlanner:
    def __init__(self, profile):
        self.profile = profile
        self.deltas = []

    def profile_for(self, level):
        return self.profile

    def observe(self, poured_delta_ml):
        self.deltas.append(poured_delta_ml)


class PouringControllerTests(unittest.TestCase):
    def make_controller(self, readings, **overrides):
        robot = FakeRobot()
        config = PouringConfig(settle_s=0.0, **overrides)
        controller = PouringController(
            robot,
            FakeVolumeSource(readings),
            config,
            sleep=lambda _: None,
            log=lambda _: None,
        )
        return controller, robot

    def test_selects_coarse_medium_fine_and_stops(self):
        readings = [
            VolumeReading("ok", 0.0),
            VolumeReading("ok", 20.0),
            VolumeReading("ok", 30.0),
            VolumeReading("ok", 33.0),
            VolumeReading("ok", 33.25),
        ]
        controller, robot = self.make_controller(readings)
        result = controller.run(35.0)

        pulse_profiles = [value for event, value in robot.events if event == "pulse"]
        self.assertEqual(len(pulse_profiles), 4)
        self.assertEqual(pulse_profiles[0], controller.config.profiles[PourLevel.COARSE])
        self.assertEqual(pulse_profiles[1], controller.config.profiles[PourLevel.COARSE])
        self.assertEqual(pulse_profiles[2], controller.config.profiles[PourLevel.MEDIUM])
        self.assertEqual(pulse_profiles[3], controller.config.profiles[PourLevel.FINE])
        self.assertEqual(result.final_volume_ml, 33.25)
        self.assertEqual(result.pulse_count, 4)

    def test_explicit_stop_margin_overrides_default_percentage(self):
        controller, _ = self.make_controller(
            [VolumeReading("ok", 38), VolumeReading("ok", 39.5)], stop_margin_ml=0.7,
        )
        self.assertEqual(controller.run(40).pulse_count, 1)

    def test_unreadable_retries_then_recovers(self):
        readings = [
            VolumeReading("unreadable", reason="scale_occluded"),
            VolumeReading("ok", 20.0),
            VolumeReading("ok", 29.5),
        ]
        controller, robot = self.make_controller(readings)
        result = controller.run(30.0)
        self.assertEqual(result.final_volume_ml, 29.5)
        self.assertEqual(result.pulse_count, 1)
        self.assertGreaterEqual(
            sum(event == "upright" for event, _ in robot.events), 3
        )

    def test_above_range_enters_safe_hold(self):
        controller, robot = self.make_controller([VolumeReading("above_range")])
        with self.assertRaises(PouringError):
            controller.run(50.0)
        self.assertIn(("clear", None), robot.events)
        self.assertIn(("hold", None), robot.events)

    def test_reader_failure_enters_safe_hold(self):
        controller, robot = self.make_controller([OSError("camera disconnected")])
        with self.assertRaises(PouringError):
            controller.run(20.0)
        self.assertIn(("clear", None), robot.events)
        self.assertIn(("hold", None), robot.events)

    def test_rejects_target_outside_cylinder_range(self):
        controller, _ = self.make_controller([])
        with self.assertRaises(ValueError):
            controller.run(51.0)

    def test_reports_measured_pulse_delta_to_adaptive_planner(self):
        robot = FakeRobot()
        profile = PouringConfig().profiles[PourLevel.FINE]
        planner = FakePlanner(profile)
        controller = PouringController(
            robot,
            FakeVolumeSource([VolumeReading("ok", 10.0), VolumeReading("ok", 11.0)]),
            PouringConfig(settle_s=0.0),
            profile_planner=planner,
            sleep=lambda _: None,
            log=lambda _: None,
        )
        controller.run(11.5)
        self.assertEqual(planner.deltas, [1.0])

    def test_decreasing_readings_are_clamped_to_last_confirmed_volume(self):
        controller, robot = self.make_controller(
            [
                VolumeReading("ok", 20.0),
                VolumeReading("ok", 10.0),
                VolumeReading("ok", 30.0),
            ],
            max_unreadable_retries=2,
        )
        result = controller.run(30.0)
        self.assertEqual(result.final_volume_ml, 30.0)
        self.assertTrue(any(event[0] == "pulse" for event in robot.events))


if __name__ == "__main__":
    unittest.main()
