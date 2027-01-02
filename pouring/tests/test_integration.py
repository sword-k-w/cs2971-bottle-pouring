import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from controller.examples.grasp_example import DemoGrasp, DemoSession
from controller.examples.pour_example import DemoExecutor
from controller.examples.volume_example import DemoReader
from controller.types import MotionResult, PourResult, PourState, Task, VolumeReading
from pouring.controller import DEFAULT_PROFILES, PourLevel, PourProfile
from pouring.flow_alignment import FlowAlignmentConfig, FlowReading
from pouring.integration import (
    AdaptivePourConfig, AdaptivePourController, AlignmentRequest, ExecutorFlowAligner,
    VolumeAngleSearchConfig, VolumeAngleSearcher, VlaAlignmentCorrector, X2PourExecutor,
)

from pouring.source_level import (
    FixedStartAnglePlanner,
    SourceLevelAnglePlanner,
    SourceLevelReading,
)


class FakeFlowSource:
    def __init__(self, readings):
        self.readings = iter(readings)
        self.resets = 0

    def reset(self):
        self.resets += 1

    def read(self):
        return next(self.readings)


class FakeVlaBackend:
    def __init__(self, result=True):
        self.result = result
        self.requests = []

    def adjust_pour_pose(self, *, request):
        self.requests.append(request)
        return self.result


class AdaptivePourControllerTests(unittest.TestCase):
    def fresh_executor(self):
        session = DemoSession()
        ready = DemoGrasp().run(self.task, session).ready
        assert ready is not None
        session.transfer(ready, "pour")
        return session, ready, DemoExecutor(ready, session)

    def setUp(self):
        self.task = Task("blue", 40.0)
        self.session = DemoSession()
        self.ready = DemoGrasp().run(self.task, self.session).ready
        assert self.ready is not None
        self.session.transfer(self.ready, "pour")
        self.executor = DemoExecutor(self.ready, self.session)
        self.policy = AdaptivePourController(
            AdaptivePourConfig(settle_s=0.0), sleep_fn=lambda _: None
        )

    def test_uses_shared_types_and_reaches_target(self):
        result = self.policy.run(
            self.task, self.ready, self.executor,
            DemoReader([{"status": "ok", "volume_ml": 28.5},
                        {"status": "ok", "volume_ml": 40.0}]),
        )
        self.assertEqual(result, PourResult(True, 40.0, 40.0, 2))
        self.assertTrue(self.executor.get_state().upright)

    def test_wrong_color_never_moves(self):
        with unittest.mock.patch.object(self.executor, "tilt_to") as tilt:
            result = self.policy.run(Task("red", 40), self.ready, self.executor, DemoReader([]))
        self.assertFalse(result.success)
        self.assertEqual(result.attempts, 0)
        tilt.assert_not_called()

    def test_standalone_policy_still_retries_reader_errors_by_default(self):
        reader = DemoReader([{"status": "error"}, {"status": "ok", "volume_ml": 40}])
        result = self.policy.run(self.task, self.ready, self.executor, reader)
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.attempts, 1)

    def test_unreadable_retry_does_not_tilt_again(self):
        with unittest.mock.patch.object(
            self.executor, "tilt_to", wraps=self.executor.tilt_to
        ) as tilt:
            result = self.policy.run(
                self.task, self.ready, self.executor,
                DemoReader([{"status": "unreadable"},
                            {"status": "ok", "volume_ml": 40.0}]),
            )
        self.assertTrue(result.success)
        self.assertEqual(tilt.call_count, 1)

    def test_no_volume_change_increases_next_pulse_angle(self):
        config = AdaptivePourConfig(
            settle_s=0.0,
            profiles={
                PourLevel.COARSE: PourProfile(10.0, 0.0),
                PourLevel.MEDIUM: PourProfile(8.0, 0.0),
                PourLevel.FINE: PourProfile(4.0, 0.0),
            },
            no_change_angle_step_deg=0.1,
            max_angle_deg=20.0,
        )
        class CompletedOnsetSearch:
            def run(self, _executor, _reader):
                return SimpleNamespace(attempts=0)

        policy = AdaptivePourController(
            config, onset_searcher=CompletedOnsetSearch(), sleep_fn=lambda _: None
        )
        angles = []
        original = self.executor.tilt_to

        def record(angle, speed):
            angles.append(angle)
            return original(angle, speed)

        with unittest.mock.patch.object(self.executor, "tilt_to", side_effect=record):
            result = policy.run(
                self.task, self.ready, self.executor,
                DemoReader([
                    {"method": "cv", "status": "ok", "volume_ml": 5.0},
                    {"method": "cv", "status": "ok", "volume_ml": 5.0},
                    {"method": "cv", "status": "ok", "volume_ml": 5.0},
                    {"method": "cv", "status": "ok", "volume_ml": 40.0},
                ]),
            )

        self.assertTrue(result.success)
        self.assertAlmostEqual(angles[0], 10.0)
        self.assertAlmostEqual(angles[1], 10.1)
        self.assertAlmostEqual(angles[2], 10.2)

    def test_volume_cli_can_treat_a_lower_pulse_reading_as_noise(self):
        policy = AdaptivePourController(
            AdaptivePourConfig(tolerate_pulse_regression=True), sleep_fn=lambda _: None
        )
        reader = DemoReader([{"status": "ok", "volume_ml": v} for v in (5, 4, 40)])
        with unittest.mock.patch.object(self.executor, "tilt_to", wraps=self.executor.tilt_to) as tilt:
            result = policy.run(self.task, self.ready, self.executor, reader)
        self.assertTrue(result.success)
        angles = [call.args[0] for call in tilt.call_args_list]
        self.assertAlmostEqual(angles[2] - angles[1], 0.1)

    def test_no_volume_change_stops_instead_of_repeating_at_angle_limit(self):
        config = AdaptivePourConfig(
            settle_s=0.0,
            profiles={
                PourLevel.COARSE: PourProfile(10.0, 0.0),
                PourLevel.MEDIUM: PourProfile(8.0, 0.0),
                PourLevel.FINE: PourProfile(4.0, 0.0),
            },
            no_change_angle_step_deg=2.0,
            max_angle_deg=12.0,
        )
        class CompletedOnsetSearch:
            def run(self, _executor, _reader):
                return SimpleNamespace(attempts=0)

        policy = AdaptivePourController(
            config, onset_searcher=CompletedOnsetSearch(), sleep_fn=lambda _: None
        )
        result = policy.run(
            self.task, self.ready, self.executor,
            DemoReader([
                {"method": "cv", "status": "ok", "volume_ml": 5.0},
                {"method": "cv", "status": "ok", "volume_ml": 5.0},
                {"method": "cv", "status": "ok", "volume_ml": 5.0},
            ]),
        )
        self.assertEqual(result.error, "no_volume_change_at_max_angle")
        self.assertEqual(result.issue, "goal_unreached")

    def test_connection_error_only_retried_when_enabled(self):
        for retry in (False, True):
            with self.subTest(retry=retry):
                reader = Mock()
                reader.read.side_effect = [ConnectionError(), VolumeReading("ok", 40.0)]
                policy = AdaptivePourController(
                    AdaptivePourConfig(settle_s=0., retry_read_errors=retry), sleep_fn=lambda _: None
                )
                result = policy.run(self.task, self.ready, self.executor, reader)
                self.assertEqual(result.success, retry)
                self.assertEqual(reader.read.call_count, 2 if retry else 1)
                self.assertEqual(result.attempts, 1)
                if not retry:
                    self.assertEqual(result.issue, "reading_unavailable")
                    self.assertEqual(result.error, "ConnectionError")

    def test_failed_return_stops_without_reading(self):
        reader = Mock()
        self.executor.return_upright = Mock(
            return_value=MotionResult(False, error="tracking_lost")
        )
        result = self.policy.run(self.task, self.ready, self.executor, reader)
        self.assertEqual(result.error, "tracking_lost")
        reader.read.assert_not_called()

    def test_overshoot_is_goal_failure_not_reading_failure(self):
        result = self.policy.run(
            self.task, self.ready, self.executor,
            DemoReader([{"status": "ok", "volume_ml": 42.01}]),
        )
        self.assertEqual(result.error, "overshoot")
        self.assertEqual(result.issue, "goal_unreached")
        self.assertFalse(self.executor.stopped)

    def test_normal_failure_rechecks_hold_before_returning(self):
        original = self.executor.get_state
        self.executor.get_state = Mock(
            side_effect=[original(), replace(original(), grip_verified=False)]
        )
        result = self.policy.run(
            self.task, self.ready, self.executor,
            DemoReader([{"status": "ok", "volume_ml": 42.01}]),
        )
        self.assertEqual(result.error, "hold_changed")
        self.assertIsNone(result.issue)
        self.assertTrue(self.executor.stopped)

    def test_range_statuses_stop_without_reusing_history(self):
        for status in ("above_range", "below_range"):
            with self.subTest(status=status):
                _session, ready, executor = self.fresh_executor()
                result = self.policy.run(
                    self.task, ready, executor, DemoReader([{"status": status}]),
                )
                self.assertEqual(result.error, status)
                self.assertEqual(result.issue, "goal_unreached")
                self.assertFalse(executor.stopped)

    def test_decreasing_reading_is_treated_as_noise(self):
        result = self.policy.run(
            self.task, self.ready, self.executor,
            DemoReader([
                {"status": "ok", "volume_ml": 20.0},
                {"status": "ok", "volume_ml": 19.0},
                {"status": "ok", "volume_ml": 40.0},
            ]),
        )
        self.assertTrue(result.success)
        self.assertEqual(result.measured_ml, 40.0)
        self.assertFalse(self.executor.stopped)

    def test_reading_unavailable_rechecks_hold_before_pause(self):
        original = self.executor.get_state
        self.executor.get_state = Mock(
            side_effect=[original(), replace(original(), grip_verified=False)]
        )
        result = self.policy.run(
            self.task, self.ready, self.executor,
            DemoReader([{"status": "unreadable"}] * 3),
        )
        self.assertEqual(result.error, "hold_changed")
        self.assertIsNone(result.issue)
        self.assertTrue(self.executor.stopped)

    def test_hold_loss_stops(self):
        self.session.state = replace(self.session.state, grip_verified=False)
        result = self.policy.run(self.task, self.ready, self.executor, DemoReader([]))
        self.assertEqual(result.error, "hold_changed")
        self.assertTrue(self.executor.stopped)

    def test_resume_reads_before_another_tilt_and_preserves_attempts(self):
        previous = PourResult(
            False, 40.0, None, 2, "occlusion",
            issue="reading_unavailable", last_known_ml=28.5,
        )
        with unittest.mock.patch.object(self.executor, "tilt_to") as tilt:
            result = self.policy.resume_from_hold(
                self.task, self.ready, self.executor,
                DemoReader([{"status": "ok", "volume_ml": 40.0}]), previous,
            )
        self.assertEqual(result, PourResult(True, 40.0, 40.0, 2))
        tilt.assert_not_called()

    def test_legacy_executor_rejects_pause_and_old_epoch_after_resume(self):
        class Arm:
            def get_joint_states(self):
                return SimpleNamespace(position=[0.0] * 6)

        class Pourer:
            config = SimpleNamespace(arm="left", joint_index=5, direction=1)
            arm = Arm()
            upright = (0.0,) * 6

            def pour_pulse(self, _profile):
                raise AssertionError("paused executor must not dispatch")

            def return_upright(self):
                raise AssertionError("paused executor must not dispatch")

        session = SimpleNamespace(
            session_id=self.ready.robot.session_id,
            handoff_id=self.ready.robot.handoff_id,
            mode=self.ready.robot.mode,
            phase="pour",
            control_epoch=1,
            stop=lambda: None,
        )
        executor = X2PourExecutor(session, self.ready, Pourer(), hold_probe=lambda: (True, True))
        session.phase = "paused"
        session.control_epoch = 2
        self.assertFalse(executor.tilt_to(5.0, 5.0).success)
        self.assertFalse(executor.return_upright().success)
        session.phase = "pour"
        session.control_epoch = 3
        self.assertFalse(executor.tilt_to(5.0, 5.0).success)

    def test_alignment_runs_before_volume_control_and_probe_is_measured(self):
        source = FakeFlowSource([
            FlowReading("ok", True, False, 5.0, -2.0, 0.9),
            FlowReading("ok", True, True, 0.2, 0.1, 0.9),
        ])
        corrections = []
        aligner = ExecutorFlowAligner(
            source, PourProfile(10.0, 0.0),
            lambda x, y: corrections.append((x, y)),
            FlowAlignmentConfig(settle_s=0.0), sleep_fn=lambda _: None,
        )
        policy = AdaptivePourController(
            AdaptivePourConfig(settle_s=0.0), aligner=aligner,
            sleep_fn=lambda _: None,
        )
        with unittest.mock.patch.object(
            self.executor, "tilt_to", wraps=self.executor.tilt_to
        ) as tilt:
            result = policy.run(
                self.task, self.ready, self.executor,
                DemoReader([{"status": "ok", "volume_ml": 5.0},
                            {"status": "ok", "volume_ml": 40.0}]),
            )
        self.assertTrue(result.success)
        self.assertEqual(result.attempts, 3)
        self.assertEqual(tilt.call_count, 3)
        self.assertEqual(corrections, [(3.0, -1.4)])

    def test_alignment_failure_prevents_volume_pour(self):
        source = FakeFlowSource([FlowReading("ok", False, False, confidence=0.9)])
        aligner = ExecutorFlowAligner(
            source, PourProfile(10.0, 0.0), lambda _x, _y: None,
            FlowAlignmentConfig(settle_s=0.0), sleep_fn=lambda _: None,
        )
        policy = AdaptivePourController(
            AdaptivePourConfig(settle_s=0.0), aligner=aligner,
            sleep_fn=lambda _: None,
        )
        reader = Mock()
        result = policy.run(self.task, self.ready, self.executor, reader)
        self.assertFalse(result.success)
        self.assertIn("flow_alignment_failed", result.error)
        reader.read.assert_not_called()

    def test_alignment_searches_angle_until_flow_then_keeps_onset(self):
        source = FakeFlowSource([
            FlowReading("ok", False, False, confidence=0.9),
            FlowReading("ok", False, False, confidence=0.9),
            FlowReading("ok", True, False, 4.0, 0.0, 0.9),
            FlowReading("ok", True, True, 0.2, 0.1, 0.9),
        ])
        planner = SourceLevelAnglePlanner(
            SourceLevelReading(0.6), DEFAULT_PROFILES,
            safety_margin_deg=3.0, search_step_deg=1.0,
        )
        aligner = ExecutorFlowAligner(
            source, PourProfile(20.0, 0.0), lambda _x, _y: None,
            angle_planner=planner,
            config=FlowAlignmentConfig(settle_s=0.0), sleep_fn=lambda _: None,
        )
        angles = []
        original = self.executor.tilt_to

        def record(angle, speed):
            angles.append(angle)
            return original(angle, speed)

        with unittest.mock.patch.object(self.executor, "tilt_to", side_effect=record):
            result = aligner.run(self.executor)
        self.assertEqual(angles, [9.0, 10.0, 11.0, 11.0])
        self.assertEqual(result.onset_angle_deg, 11.0)
        self.assertTrue(planner.onset_confirmed)

    def test_formal_pour_uses_profiles_refreshed_from_detected_onset(self):
        source = FakeFlowSource([
            FlowReading("ok", False, False, confidence=0.9),
            FlowReading("ok", True, True, 0.1, 0.1, 0.9),
        ])
        planner = FixedStartAnglePlanner(10.0, 2.0, 30.0)
        profiles = planner.formal_profiles(DEFAULT_PROFILES)
        aligner = ExecutorFlowAligner(
            source,
            PourProfile(10.0, 0.0),
            lambda _x, _y: None,
            angle_planner=planner,
            config=FlowAlignmentConfig(settle_s=0.0),
            sleep_fn=lambda _: None,
        )
        policy = AdaptivePourController(
            AdaptivePourConfig(settle_s=0.0, profiles=profiles),
            aligner=aligner,
            sleep_fn=lambda _: None,
        )
        angles = []
        original = self.executor.tilt_to

        def record(angle, speed):
            angles.append(angle)
            return original(angle, speed)

        with unittest.mock.patch.object(self.executor, "tilt_to", side_effect=record):
            result = policy.run(
                self.task,
                self.ready,
                self.executor,
                DemoReader([
                    {"status": "ok", "volume_ml": 5.0},
                    {"status": "ok", "volume_ml": 40.0},
                ]),
            )

        self.assertTrue(result.success)
        self.assertEqual(angles, [10.0, 12.0, 14.0])
        self.assertEqual(profiles[PourLevel.FINE].angle_deg, 12.0)
        self.assertEqual(profiles[PourLevel.MEDIUM].angle_deg, 13.0)
        self.assertEqual(profiles[PourLevel.COARSE].angle_deg, 14.0)

    def test_volume_onset_search_increases_angle_until_reading_rises(self):
        _session, ready, executor = self.fresh_executor()
        planner = FixedStartAnglePlanner(20.0, 2.0, 30.0)
        reader = DemoReader([
            {"method": "cv", "status": "ok", "volume_ml": 10.0},
            {"method": "cv", "status": "ok", "volume_ml": 10.0},
            {"method": "cv", "status": "ok", "volume_ml": 10.7},
        ])
        angles = []
        original = executor.tilt_to

        def record(angle, speed):
            angles.append(angle)
            return original(angle, speed)

        searcher = VolumeAngleSearcher(
            planner, PourProfile(20.0, 0.0),
            VolumeAngleSearchConfig(max_attempts=5, settle_s=0.0),
            sleep_fn=lambda _: None,
        )
        with unittest.mock.patch.object(executor, "tilt_to", side_effect=record):
            result = searcher.run(executor, reader)

        self.assertEqual(angles, [20.0, 22.0])
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.onset_angle_deg, 22.0)
        self.assertTrue(planner.onset_confirmed)
        self.assertTrue(executor.get_state().upright)

    def test_volume_onset_search_uses_cumulative_delta_from_initial_reading(self):
        _session, ready, executor = self.fresh_executor()
        planner = FixedStartAnglePlanner(20.0, 2.0, 30.0)
        reader = DemoReader([
            {"method": "cv", "status": "ok", "volume_ml": 10.0},
            {"method": "cv", "status": "ok", "volume_ml": 10.3},
            {"method": "cv", "status": "ok", "volume_ml": 10.6},
        ])
        searcher = VolumeAngleSearcher(
            planner, PourProfile(20.0, 0.0),
            VolumeAngleSearchConfig(detectable_delta_ml=0.5, settle_s=0.0),
            sleep_fn=lambda _: None,
        )
        result = searcher.run(executor, reader)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.detected_ml, 10.6)

    def test_volume_onset_rejects_unverified_relative_return(self):
        _session, _ready, executor = self.fresh_executor()
        planner = FixedStartAnglePlanner(20.0, 2.0, 30.0)
        reader = DemoReader([
            {"method": "cv", "status": "ok", "volume_ml": 10.0},
            {"method": "cv", "status": "ok", "volume_ml": 10.6},
        ])
        searcher = VolumeAngleSearcher(
            planner, PourProfile(20.0, 0.0),
            VolumeAngleSearchConfig(max_attempts=2, settle_s=0.0),
            sleep_fn=lambda _: None,
        )
        with unittest.mock.patch.object(
            executor,
            "return_upright",
            return_value=MotionResult(True, PourState(3.0, False, True, True)),
        ):
            with self.assertRaisesRegex(RuntimeError, "probe_return_failed"):
                searcher.run(executor, reader)
        self.assertTrue(executor.stopped)

    def test_volume_unavailable_does_not_advance_or_repeat_motion(self):
        _session, _ready, executor = self.fresh_executor()
        planner = FixedStartAnglePlanner(20.0, 2.0, 30.0)
        searcher = VolumeAngleSearcher(
            planner, PourProfile(20.0, 0.0),
            VolumeAngleSearchConfig(
                max_attempts=2, read_retries=0, settle_s=0.0, poll_interval_s=0.0,
            ),
            sleep_fn=lambda _: None,
        )
        with unittest.mock.patch.object(executor, "tilt_to", wraps=executor.tilt_to) as tilt:
            with self.assertRaisesRegex(RuntimeError, "volume reading unavailable"):
                searcher.run(executor, DemoReader([{"status": "unreadable"}] * 2))
        tilt.assert_not_called()
        self.assertEqual(planner.search_base_deg, 20.0)

    def test_empty_baseline_can_search_until_mobile_reader_sees_liquid(self):
        _session, _ready, executor = self.fresh_executor()
        planner = FixedStartAnglePlanner(20.0, 2.0, 30.0)
        searcher = VolumeAngleSearcher(
            planner, PourProfile(20.0, 0.0),
            VolumeAngleSearchConfig(
                max_attempts=5, settle_s=0.0, empty_baseline_zero=True,
            ),
            sleep_fn=lambda _: None,
        )
        angles = []
        original = executor.tilt_to

        def record(angle, speed):
            angles.append(angle)
            return original(angle, speed)

        with unittest.mock.patch.object(executor, "tilt_to", side_effect=record):
            result = searcher.run(executor, DemoReader([
                {"status": "below_range"},
                {"status": "unreadable", "reason": "meniscus_not_visible"},
                {"method": "cv", "status": "ok", "volume_ml": 4.8},
            ]))
        self.assertEqual(angles, [20.0, 22.0])
        self.assertEqual(result.baseline_ml, 0.0)
        self.assertEqual(result.detected_ml, 4.8)

    def test_empty_baseline_does_not_mask_other_reader_failures(self):
        _session, _ready, executor = self.fresh_executor()
        planner = FixedStartAnglePlanner(20.0, 2.0, 30.0)
        searcher = VolumeAngleSearcher(
            planner, PourProfile(20.0, 0.0),
            VolumeAngleSearchConfig(
                read_retries=0, settle_s=0.0, empty_baseline_zero=True,
            ),
            sleep_fn=lambda _: None,
        )
        with self.assertRaisesRegex(RuntimeError, "camera_disconnected"):
            searcher.run(executor, DemoReader([
                {"status": "unreadable", "reason": "camera_disconnected"},
            ]))

    def test_volume_onset_search_treats_decreasing_reading_as_no_change(self):
        _session, _ready, executor = self.fresh_executor()
        planner = FixedStartAnglePlanner(20.0, 2.0, 30.0)
        searcher = VolumeAngleSearcher(
            planner, PourProfile(20.0, 0.0),
            VolumeAngleSearchConfig(
                max_attempts=2, read_retries=0, settle_s=0.0, poll_interval_s=0.0,
            ),
            sleep_fn=lambda _: None,
        )
        with unittest.mock.patch.object(executor, "tilt_to", wraps=executor.tilt_to) as tilt:
            with self.assertRaisesRegex(RuntimeError, "attempt limit"):
                searcher.run(executor, DemoReader([
                    {"method": "cv", "status": "ok", "volume_ml": 10.0},
                    {"method": "cv", "status": "ok", "volume_ml": 9.0},
                    {"method": "cv", "status": "ok", "volume_ml": 9.0},
                ]))
        self.assertEqual(tilt.call_count, 2)
        self.assertEqual(planner.search_base_deg, 24.0)

    def test_vla_alignment_is_bounded_updates_reference_and_reprobes(self):
        source = FakeFlowSource([
            FlowReading("ok", True, False, 20.0, -10.0, 0.9),
            FlowReading("ok", True, True, 0.1, 0.1, 0.9),
        ])
        backend = FakeVlaBackend()
        self.executor.update_upright_reference = Mock(
            return_value=MotionResult(True, PourState(0.0, True, True, True))
        )
        aligner = ExecutorFlowAligner(
            source, PourProfile(10.0, 0.0),
            corrector=VlaAlignmentCorrector(backend),
            config=FlowAlignmentConfig(settle_s=0.0, max_step_mm=3.0),
            sleep_fn=lambda _: None,
        )

        result = aligner.run(self.executor)

        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(backend.requests), 1)
        request = backend.requests[0]
        self.assertEqual((request.error_x_mm, request.error_y_mm), (3.0, -3.0))
        self.assertEqual(request.max_translation_mm, 3.0)
        self.assertIn("Do not pour", request.instruction)
        self.assertIn("current gripper opening", request.instruction)
        self.assertIn("other arm, base, lift and head still", request.instruction)
        self.executor.update_upright_reference.assert_called_once_with()

    def test_vla_failure_stops_before_formal_pour(self):
        source = FakeFlowSource([
            FlowReading("ok", True, False, 2.0, 0.0, 0.9),
        ])
        backend = FakeVlaBackend(False)
        self.executor.update_upright_reference = Mock()
        aligner = ExecutorFlowAligner(
            source, PourProfile(10.0, 0.0),
            corrector=VlaAlignmentCorrector(backend),
            config=FlowAlignmentConfig(settle_s=0.0), sleep_fn=lambda _: None,
        )
        policy = AdaptivePourController(
            AdaptivePourConfig(settle_s=0.0), aligner=aligner,
            sleep_fn=lambda _: None,
        )
        reader = Mock()

        result = policy.run(self.task, self.ready, self.executor, reader)

        self.assertFalse(result.success)
        self.assertIn("vla_motion_failed", result.error)
        self.assertTrue(self.executor.stopped)
        reader.read.assert_not_called()
        self.executor.update_upright_reference.assert_not_called()

    def test_vla_corrector_rejects_another_handoff(self):
        backend = FakeVlaBackend()
        corrector = VlaAlignmentCorrector(backend)
        other_ready = replace(
            self.ready,
            robot=replace(self.ready.robot, handoff_id="another-handoff"),
        )
        request = AlignmentRequest(other_ready, 1.0, 0.0, 3.0, "Do not pour")
        self.executor.update_upright_reference = Mock()

        result = corrector.correct(request, self.executor)

        self.assertFalse(result.success)
        self.assertEqual(result.error, "alignment_handoff_mismatch")
        self.assertEqual(backend.requests, [])


if __name__ == "__main__":
    unittest.main()
