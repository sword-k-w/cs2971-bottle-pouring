import unittest

from pouring.controller import DEFAULT_PROFILES, PourLevel
from pouring.source_level import (
    SourceLevelAnglePlanner,
    SourceLevelReading,
    estimate_start_angle,
)


class SourceLevelTests(unittest.TestCase):
    def test_more_liquid_estimates_smaller_onset_angle(self):
        self.assertGreater(estimate_start_angle(0.2), estimate_start_angle(0.8))

    def test_planner_starts_below_estimate_and_increments_without_flow(self):
        planner = SourceLevelAnglePlanner(
            SourceLevelReading(0.6),
            DEFAULT_PROFILES,
            safety_margin_deg=3.0,
            search_step_deg=1.0,
        )
        first = planner.profile_for(PourLevel.FINE)
        planner.observe(0.0)
        second = planner.profile_for(PourLevel.FINE)
        self.assertEqual(second.angle_deg, first.angle_deg + 1.0)

    def test_detected_flow_stops_angle_increment(self):
        planner = SourceLevelAnglePlanner(
            SourceLevelReading(0.8), DEFAULT_PROFILES
        )
        first = planner.profile_for(PourLevel.MEDIUM)
        planner.observe(1.0)
        second = planner.profile_for(PourLevel.MEDIUM)
        self.assertEqual(first, second)
        self.assertTrue(planner.onset_confirmed)

    def test_low_confidence_is_rejected(self):
        with self.assertRaises(ValueError):
            SourceLevelAnglePlanner(
                SourceLevelReading(0.5, confidence=0.2),
                DEFAULT_PROFILES,
                min_confidence=0.5,
            )

    def test_visual_flow_search_uses_unoffset_probe_angle(self):
        planner = SourceLevelAnglePlanner(
            SourceLevelReading(0.6), DEFAULT_PROFILES,
            safety_margin_deg=3.0, search_step_deg=1.0,
        )
        first = planner.probe_profile(DEFAULT_PROFILES[PourLevel.FINE])
        planner.observe_flow(False)
        second = planner.probe_profile(DEFAULT_PROFILES[PourLevel.FINE])
        planner.observe_flow(True)
        third = planner.probe_profile(DEFAULT_PROFILES[PourLevel.FINE])
        self.assertEqual(second.angle_deg, first.angle_deg + 1.0)
        self.assertEqual(third.angle_deg, second.angle_deg)
        self.assertTrue(planner.onset_confirmed)


if __name__ == "__main__":
    unittest.main()
