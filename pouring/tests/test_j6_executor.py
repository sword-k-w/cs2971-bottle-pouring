"""Offline tests: real tilt geometry and policy, no SDK or console connection."""

from concurrent.futures import Future
from dataclasses import replace
from math import acos, cos, degrees, radians
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from controller.examples.site_pour import bind_pulses, build_pulses
from controller.interfaces import PourStopError
from controller.types import PourState, Task, VolumeReading
from pouring.controller import PourProfile
from pouring.integration import (
    AdaptivePourConfig,
    AdaptivePourController,
    VolumeAngleSearcher,
)
from pouring.j6_executor import J6PourExecutor
from pouring.pulse import VolumePulse
from pouring.source_level import FixedStartAnglePlanner
from pouring.volume_policy import VolumePlan
from pouring_api import J6Result


class J6ExecutorTests(TestCase):
    def setUp(self):
        self.devices = Mock(mode="live", session_id="s", handoff_id="h", phase="pour", observation_id="o")
        self.ready = NS(arm="left", preparation=NS(opening_rad=.4),
                        robot=NS(mode="live", session_id="s", handoff_id="h"),
                        bottle=NS(axis_local=(0., 0., 1.), color="red"))
        stationary = dict(is_moving=False, health="OK")
        self.feedback = NS(arms={"left": NS(positions_rad=[0.] * 5 + [radians(10)], **stationary)},
                           grippers={"left": NS(opening_rad=.4, contact="UNKNOWN", **stationary)},
                           session_id="s", health="OK", lift=NS(**stationary), head=NS(**stationary),
                           base=NS(is_navigating=False, **stationary))
        self.devices.get_state.return_value = self.feedback
        self.wrist = Mock(ready_deg=10.)
        self.wrist.rotate_j6_to.side_effect = self.move
        self.wrist.return_to_ready.side_effect = lambda speed: self.move(10., speed)
        self.result = NS(joints_deg=(0.,) * 5 + (10.,), angle_deg=20.,
                         pose=NS(frame="left_zero", rpy_deg=(20., 0., 0.)),
                         preview=NS(start_j6_deg=10., end_j6_deg=32.5, pour_tilt_deg=42.5, problem=None))
        self.hold = self.enterContext(patch("pouring.j6_executor._physical_hold"))
        self.hold.side_effect = lambda state, ready: PourState(
            abs(self.result.pose.rpy_deg[0] + degrees(state.arms["left"].positions_rad[5]) - 10.),
            False, True, True,
        )

    def move(self, target, speed, *, pulse_outbound=False):
        joints = self.feedback.arms[self.ready.arm].positions_rad
        start = degrees(joints[5])
        joints[5] = radians(target)
        future = Future()
        future.set_result(J6Result(start, target, target, speed, 1., 1))
        return future

    def bind(self):
        # Direct callers retain the absolute bottle-tilt API.
        return J6PourExecutor(self.devices, self.ready, self.result, self.wrist)

    def run_tracking(self, peaks, volumes, *, limit=55., budget=20):
        plan = VolumePlan.round_trip()
        plan.planner.max_angle_deg = limit
        plan = replace(plan, config=replace(plan.config, max_attempts=budget))
        self.result.sweep = NS(end_j6_deg=10. + limit)
        executor = bind_pulses(self.devices, self.ready, self.result, self.wrist)
        peaks = iter(peaks)
        self.commands = []
        self.log = []

        def outbound(target, speed, *, pulse_outbound):
            self.assertTrue(pulse_outbound)
            self.assertTrue(executor.get_state().upright)
            self.commands.append(target - 10.)
            peak = next(peaks)
            # A higher in-flight sample than the stationary endpoint matters.
            actual = 10. + peak - .3
            start = degrees(self.feedback.arms["left"].positions_rad[5])
            self.feedback.arms["left"].positions_rad[5] = radians(actual)
            future = Future()
            future.set_result(J6Result(start, target, actual, speed, 1., 1, 10. + peak))
            return future

        def progress(message):
            if message.startswith("pour returned"):
                self.assertTrue(executor.get_state().upright)
                self.log.append(message)

        self.wrist.rotate_j6_to.side_effect = outbound
        reader = Mock()
        reader.read.side_effect = [VolumeReading("ok", v) for v in volumes]
        policy = plan.build(progress, sleep_fn=lambda _: None)
        return policy.run(Task("red", 40.), self.ready, executor, reader)

    def test_peak_corrections_keep_original_and_reset_for_formal_pour(self):
        result = self.run_tracking([18.666, 19.166, 19.666, 21.5, 22.1],
                                   [0., 0., 0., 2., 2., 2., 40.])
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.attempts, 5)
        self.assertEqual(self.commands, [20., 20.5, 21., 22., 22.5])
        self.assertEqual(self.wrist.return_to_ready.call_count, 5)
        self.assertIn("target_deg=20 command_deg=21 correction=2/3 peak_deg=19.6660", self.log[2])
        self.assertIn("target_deg=22 command_deg=22 correction=0/3", self.log[3])

    def test_onset_search_counts_corrections_and_stops_at_100_probes(self):
        # Each target takes three pulses, as in an under-tracking wrist.
        peaks = [angle - gap for angle in range(20, 54) for gap in (1.2, .7, .2)]
        result = self.run_tracking(peaks, [0.] * 101, budget=100)
        self.assertEqual(result.error, "volume onset search attempt limit reached")
        self.assertEqual(result.attempts, 100)
        self.assertEqual(len(self.commands), 100)
        self.assertEqual(self.commands[-1], 53.)
        self.assertEqual(self.wrist.return_to_ready.call_count, 100)

    def test_three_corrections_max_even_at_exact_half_degree_shortfall(self):
        result = self.run_tracking([19.5] * 4, [0.] * 4)
        self.assertIn("j6_corrections_exhausted", result.error)
        self.assertEqual(self.commands, [20., 20.5, 21., 21.5])
        self.assertEqual(self.wrist.return_to_ready.call_count, 4)
        self.devices.stop.assert_called_once()

    def test_over_peak_is_checked_after_return_and_never_retried(self):
        result = self.run_tracking([20.5], [0.])
        self.assertIn("j6_peak_overshoot", result.error)
        self.wrist.return_to_ready.assert_called_once()
        self.assertEqual(self.commands, [20.])

    def test_no_correction_after_reaching_volume(self):
        result = self.run_tracking([18.7], [0., 38., 38.])
        self.assertTrue(result.success, result.error)
        self.assertEqual(self.commands, [20.])

    def test_unknown_motion_and_revoked_grant_preserve_first_error(self):
        self.wrist.rotate_j6_to.side_effect = TimeoutError("receipt lost")
        self.devices.stop.side_effect = RuntimeError("inactive_grant")
        executor = bind_pulses(self.devices, self.ready, self.result, self.wrist)
        policy = VolumePlan.round_trip().build(Mock(), sleep_fn=lambda _: None)
        reader = Mock()
        reader.read.return_value = VolumeReading("ok", 0.)
        with self.assertRaises(PourStopError) as caught:
            policy.run(Task("red", 40.), self.ready, executor, reader)
        self.assertEqual(caught.exception.result.error, "receipt lost")
        self.assertEqual(caught.exception.result.last_known_ml, 0.)
        self.assertEqual(str(caught.exception.stop_error), "inactive_grant")
        self.wrist.rotate_j6_to.assert_called_once()
        self.wrist.return_to_ready.assert_not_called()

    def test_no_correction_on_missing_motion_or_regressed_reading(self):
        result = self.run_tracking([.4], [0.])
        self.assertIn("j6_motion_unverified", result.error)
        self.assertEqual(self.commands, [20.])
        result = self.run_tracking([19.], [5., 4.])
        self.assertIn("j6_correction_reading_regressed", result.error)
        self.assertEqual(self.commands, [20.])

    def test_no_correction_past_limits(self):
        result = self.run_tracking([19.], [0.], limit=20.)
        self.assertIn("j6_correction_exceeds_limit", result.error)
        self.assertEqual(self.commands, [20.])
        result = self.run_tracking([19.], [0., 0.], budget=1)
        self.assertEqual(result.attempts, 1)
        self.assertEqual(self.commands, [20.])

    def test_failed_return_prevents_peak_decision(self):
        self.wrist.return_to_ready.side_effect = lambda speed: self.move(11., speed)
        result = self.run_tracking([19.], [0.])
        self.assertIn("unverified_j6_receipt", result.error)
        self.assertEqual(self.commands, [20.])
        self.assertEqual(self.log, [])

    def return_with_offset(self, offset):
        def back(speed):
            start = degrees(self.feedback.arms["left"].positions_rad[5])
            self.feedback.arms["left"].positions_rad[5] = radians(10. + offset)
            future = Future()
            future.set_result(J6Result(start, 10., 10. + offset, speed, 3., 2))
            return future
        self.wrist.return_to_ready.side_effect = back

    def test_verified_return_uses_two_degrees_but_peak_stays_strict(self):
        for offset in (2., -2., .6994):
            self.feedback.arms["left"].positions_rad[5] = radians(10.)
            self.return_with_offset(offset)
            result = self.run_tracking([19.5, 20.1], [0., 0., 40., 40.])
            self.assertTrue(result.success, result.error)
            self.assertEqual(self.commands, [20., 20.5])
        self.feedback.arms["left"].positions_rad[5] = radians(10.)
        self.return_with_offset(2.001)
        result = self.run_tracking([20.], [0.])
        self.assertIn("unverified_j6_receipt", result.error)

    def test_pulse_drift_does_not_abort_feedback_or_next_pulse(self):
        def back(speed):
            self.feedback.arms["left"].positions_rad[3] = radians(.6776)
            return self.move(10., speed)

        self.wrist.return_to_ready.side_effect = back
        with self.assertLogs("robot.j6_limits", "WARNING") as log:
            result = self.run_tracking([19.5, 20.1], [0., 0., 40., 40.])
        self.assertTrue(result.success, result.error)
        self.assertEqual(self.commands, [20., 20.5])
        self.assertTrue(any("stage=after_return J4" in line for line in log.output))
        self.devices.stop.assert_not_called()

    def test_return_offset_alone_does_not_prove_next_tilt(self):
        self.return_with_offset(1.5)
        result = self.run_tracking([19., 1.5], [0., 0.])
        self.assertIn("j6_motion_unverified", result.error)
        self.assertEqual(self.commands, [20., 20.5])

    def test_site_targets_match_calibrated_forward_kinematics(self):
        self.check_site_targets("left")

    def test_right_site_pulses_and_return_with_no_left_feedback(self):
        self.check_site_targets("right")

    def check_site_targets(self, side):
        from grab_and_move.pivot import ArmModel, preview_j6, vector
        from grab_and_move.pivot_control import ApproachResult
        from grab_and_move.pivot_gpt import Reference, reference_directory
        from grab_and_move.prepare_pour import pour_targets
        from grab_and_move.test.live_pivot import DEFAULT_CAL, calibration

        common = calibration(DEFAULT_CAL)
        bottle = Reference.load(reference_directory(DEFAULT_CAL.parent, side), common).bottle
        model = ArmModel(vector(common["neutral_origin_m"][side]),
                         vector(common["tcp_offset_m"][side]), common["lift_m"], (0., 0.), side)
        q = pour_targets(side)[side]
        joints = list(map(radians, q))
        pose = model.fk(joints)
        plan = build_pulses(Task("red", 40.))
        lip = preview_j6(model, bottle, q).pour_lip_m

        def approach(height):
            rim = vector(lip) - [0., 0., height]
            preview = preview_j6(model, bottle, q, rim)
            self.assertIsNone(preview.problem)
            return ApproachResult(pose, bottle.angle(pose), 0, preview, tuple(rim.tolist()), q, bottle)

        aligned = approach(.09)
        limit = plan.planner.max_angle_deg
        self.result = aligned.with_j6_sweep(model, limit)
        self.assertIs(self.result.preview, aligned.preview)
        self.assertEqual(self.result.preview.pour_tilt_deg, 70.)
        expected_travel = -21.17 if side == "right" else 21.27
        self.assertAlmostEqual(self.result.preview.end_j6_deg - q[5], expected_travel, places=2)
        at_onset = joints[:5] + [radians(self.result.preview.end_j6_deg)]
        self.assertAlmostEqual(bottle.angle(model.fk(at_onset)), 70.)
        available = abs(self.result.sweep.end_j6_deg - q[5])
        self.assertAlmostEqual(available, 47.5)
        self.assertLess(available, limit)
        self.assertIn("关节超出参考限位", self.result.sweep.obstruction)
        self.ready.bottle.axis_local = bottle.axis_local
        self.ready.arm = side
        self.feedback.arms = {side: NS(positions_rad=joints)}
        self.feedback.grippers = {side: NS(opening_rad=.4)}
        self.wrist.ready_deg = q[5]
        self.wrist.return_to_ready.side_effect = lambda speed: self.move(q[5], speed)
        self.hold.side_effect = lambda *_: PourState(bottle.angle(model.fk(joints)), False, True, True)
        executor = bind_pulses(self.devices, self.ready, self.result, self.wrist)
        for delta in (plan.probe.angle_deg, 43., 44., available):
            speed = delta / plan.probe.motion_s
            motion = executor.tilt_to(delta, speed)
            self.assertTrue(motion.success, motion.error)
            self.assertAlmostEqual(motion.state.angle_deg, delta)
            self.assertAlmostEqual(degrees(joints[5]), q[5] + (-delta if side == "right" else delta))
            self.assertGreater(bottle.angle(model.fk(joints)), delta)
            self.assertTrue(executor.return_upright().success)
            self.wrist.return_to_ready.assert_called_with(speed)
            self.assertAlmostEqual(degrees(joints[5]), q[5])
        motion = executor.tilt_to(available + .5, 19.)
        self.assertFalse(motion.success)
        self.assertIn("tilt_outside_j6_sweep", motion.error)
        self.assertEqual(self.wrist.rotate_j6_to.call_count, 4)

        # The same onset alignment is valid with a higher rim, but the bottle
        # would intersect it later. Keep the earlier part of the path usable.
        restricted = approach(.04).with_j6_sweep(model, limit)
        self.assertIn("净空不足", restricted.sweep.obstruction)
        executor = bind_pulses(self.devices, self.ready, restricted, self.wrist)
        blocked_delta = 37.
        self.assertTrue(executor.tilt_to(blocked_delta - 1., 18.).success)
        self.assertTrue(executor.return_upright().success)
        failed = executor.tilt_to(blocked_delta, 18.)
        self.assertFalse(failed.success)
        self.assertIn("净空不足", failed.error)
        self.assertEqual(self.wrist.rotate_j6_to.call_count, 5)

        # A smaller policy budget can stop the sweep before the joint limit.
        short = aligned.with_j6_sweep(model, 40.)
        executor = bind_pulses(self.devices, self.ready, short, self.wrist)
        self.assertFalse(executor.tilt_to(41., 14.).success)
        self.assertEqual(self.wrist.rotate_j6_to.call_count, 5)
        executor = bind_pulses(self.devices, self.ready, short, self.wrist)
        pulse = VolumePulse(plan.probe, correction=1)
        self.assertTrue(pulse.run(executor, lambda _: None).success)
        self.assertAlmostEqual(pulse.peak_deg, 20.5)
        self.assertTrue(executor.get_state().upright)

    def test_formal_pulses_continue_past_onset_up_to_policy_limit(self):
        from grab_and_move.pivot_control import J6Sweep

        task = Task("red", 40.)
        plan = build_pulses(task)
        self.result.sweep = J6Sweep(self.wrist.ready_deg + plan.planner.max_angle_deg)
        executor = plan.bind(self.devices, self.ready, self.result, self.wrist)
        policy = plan.make_pour(AdaptivePourConfig(), Mock(), setup=Mock()).policy
        policy.sleep = policy.onset_searcher.sleep = lambda _: None
        reader = Mock()
        # Detect onset on the first probe, then increase each formal pulse
        # until the reading finally changes at 55 degrees.
        reader.read.side_effect = [VolumeReading("below_range")] + [
            VolumeReading("ok", ml) for ml in [5.] * 35 + [40.]
        ]
        result = policy.run(task, self.ready, executor, reader)
        self.assertTrue(result.success, result.error)
        angles = [call.args[0] - self.wrist.ready_deg for call in self.wrist.rotate_j6_to.call_args_list]
        self.assertEqual(angles, [20, *range(22, 56)])
        self.assertEqual(self.wrist.return_to_ready.call_count, len(angles))
        self.devices.stop.assert_not_called()

    def test_absolute_tilt_and_single_return_to_nonzero_reference(self):
        executor = self.bind()
        self.assertIs(executor.ready, self.ready)
        self.assertEqual(executor.get_state().angle_deg, 0.)
        self.assertTrue(executor.tilt_to(35., 10.).success)
        self.assertAlmostEqual(self.wrist.rotate_j6_to.call_args.args[0], 25.)
        self.assertAlmostEqual(executor.get_state().angle_deg, 35.)
        self.assertTrue(executor.return_upright().state.upright)
        self.wrist.return_to_ready.assert_called_once()
        self.assertAlmostEqual(degrees(self.feedback.arms["left"].positions_rad[5]), 10.)

    def test_decreasing_joint_increases_tilt(self):
        self.result.pose.rpy_deg = (-20., 0., 0.)
        self.result.preview.end_j6_deg = -12.5
        self.assertTrue(self.bind().tilt_to(35., 10.).success)
        self.assertAlmostEqual(self.wrist.rotate_j6_to.call_args.args[0], -5.)

    def test_off_axis_bottle_requires_nonlinear_solution(self):
        pitch = radians(12.)
        self.result.pose.rpy_deg = (20., 12., 0.)
        self.result.angle_deg = degrees(acos(cos(pitch) * cos(radians(20.))))
        self.result.preview.end_j6_deg = degrees(acos(cos(radians(42.5)) / cos(pitch))) - 10.
        self.hold.side_effect = lambda state, ready: PourState(
            degrees(acos(cos(pitch) * cos(state.arms["left"].positions_rad[5] + radians(10.)))),
            False, True, True,
        )
        self.assertTrue(self.bind().tilt_to(35., 10.).success)
        expected = degrees(acos(cos(radians(35.)) / cos(pitch))) - 10.
        self.assertAlmostEqual(self.wrist.rotate_j6_to.call_args.args[0], expected)
        self.assertAlmostEqual(self.wrist.rotate_j6_to.call_args.args[1],
                               10. * (expected - 10.) / (35. - self.result.angle_deg))

    def test_invalid_geometry_or_request_never_dispatches(self):
        for angle, speed in [(19., 10.), (45., 10.), (30., 25.), (float("nan"), 10.)]:
            self.assertFalse(self.bind().tilt_to(angle, speed).success)
        self.result.angle_deg = 27.
        with self.assertRaisesRegex(ValueError, "inconsistent_bottle_axis"):
            self.bind()
        self.wrist.rotate_j6_to.assert_not_called()

    def test_trip_pulses_use_live_opening_and_preserve_signal_history(self):
        from grab_and_move.console_feedback import CarryMonitor

        self.wrist.carry_monitor = CarryMonitor("left")
        grip = self.feedback.grippers["left"]
        grip.contact = "UNKNOWN"
        executor = self.bind()
        grip.opening_rad = .543
        self.assertTrue(executor.tilt_to(35., 10.).success)
        grip.contact = "CANDIDATE"
        self.assertTrue(executor.return_upright().success)
        grip.contact = "UNKNOWN"
        failed = executor.tilt_to(35., 10.)
        self.assertIn("hold_changed stage=before_tilt", failed.error)
        self.assertIn("持物反馈丢失", failed.error)
        self.assertIn("contact=UNKNOWN", failed.error)
        self.wrist.rotate_j6_to.assert_called_once()

    def test_paused_or_changed_hold_blocks_motion(self):
        executor = self.bind()
        self.devices.phase = "paused"
        self.assertFalse(executor.tilt_to(35., 10.).success)
        self.devices.phase = "pour"
        executor = self.bind()
        self.feedback.grippers["left"].opening_rad += .1
        failure = executor.tilt_to(35., 10.)
        self.assertIn("hold_changed stage=before_tilt", failure.error)
        self.assertIn("baseline=0.4 drift=0.1 limit=0.04 rad", failure.error)
        self.assertIn("opening_rad=0.5", failure.error)
        self.wrist.rotate_j6_to.assert_not_called()

    def test_trip_reports_failing_base_sample_and_last_reading_before_return(self):
        from controller.adapters.vision import physical_hold

        executor = bind_pulses(self.devices, self.ready, self.result, self.wrist)

        def settle(seconds):
            if self.wrist.rotate_j6_to.call_count == 2:
                self.feedback.base.is_moving = True
                self.hold.side_effect = lambda state, ready: physical_hold(
                    state, ready.robot.session_id, ready.bottle.axis_local, ready.arm)

        reader = Mock()
        reader.read.side_effect = [VolumeReading("ok", v) for v in (0., 24., 24.)]
        policy = VolumePlan.round_trip().build(Mock(), sleep_fn=settle)
        result = policy.run(Task("red", 30.), self.ready, executor, reader)
        self.assertIn("hold_changed stage=before_return", result.error)
        self.assertIn("failed=idle", result.error)
        self.assertIn("J6=31.0000°", result.error)
        self.assertIn("base_moving=True navigating=False", result.error)
        self.assertEqual(result.last_known_ml, 24.)
        self.assertIsNone(result.measured_ml)
        self.wrist.return_to_ready.assert_called_once()
        self.devices.stop.assert_called_once()

    def test_unknown_future_result_does_not_retry_or_return(self):
        future = Future()
        future.set_exception(TimeoutError("receipt lost"))
        self.wrist.rotate_j6_to.side_effect = None
        self.wrist.rotate_j6_to.return_value = future
        executor = self.bind()
        self.assertFalse(executor.tilt_to(35., 10.).success)
        self.assertFalse(executor.return_upright().success)
        executor.stop()
        self.devices.stop.assert_called_once()
        self.wrist.return_to_ready.assert_not_called()

    def test_receipt_alone_does_not_prove_motion(self):
        self.wrist.rotate_j6_to.side_effect = None
        self.wrist.rotate_j6_to.return_value.result.return_value = NS(target_deg=25., actual_deg=25.)
        self.assertFalse(self.bind().tilt_to(35., 10.).success)

    def test_search_and_formal_pulse_each_return_once(self):
        planner = FixedStartAnglePlanner(28., 1., 35.)
        profiles = {k: replace(v, motion_s=3.) for k, v in AdaptivePourConfig().profiles.items()}
        search = VolumeAngleSearcher(planner, PourProfile(28., .2, 3.), sleep_fn=lambda _: None)
        policy = AdaptivePourController(
            AdaptivePourConfig(profiles=planner.formal_profiles(profiles)),
            onset_searcher=search, sleep_fn=lambda _: None,
        )
        reader = Mock()
        reader.read.side_effect = [VolumeReading("ok", v) for v in (0., 0., 2., 2., 40.)]
        outcome = policy.run(Task("red", 40.), self.ready, self.bind(), reader)
        self.assertTrue(outcome.success, outcome.error)
        self.assertEqual(outcome.attempts, 3)
        self.assertEqual(self.wrist.return_to_ready.call_count, 3)
        self.devices.stop.assert_not_called()

    def test_site_builds_fresh_policy_for_each_task(self):
        from controller.x1_site import Pulses

        task = Task("red", 40.)
        first, second = build_pulses(task), build_pulses(task)
        self.assertIsInstance(first, Pulses)
        self.assertIsNot(first.planner, second.planner)
        self.assertIsInstance(first.bind(self.devices, self.ready, self.result, self.wrist).get_state(), PourState)

    def test_site_cycle_uses_relative_angles_and_returns_to_pretilt(self):
        from controller.adapters.approach import volume_pour
        from controller.adapters.vision import J6Hold

        task = Task("red", 40.)
        plan = build_pulses(task)
        preview = self.result.preview
        preview.pour_tilt_deg = 70.
        preview.end_j6_deg = self.wrist.ready_deg + (preview.pour_tilt_deg - self.result.angle_deg)
        monitor = J6Hold(self.devices, self.ready)
        self.return_with_offset(.6994)
        reader = Mock()
        reader.read.side_effect = [VolumeReading("ok", v) for v in (0., 2., 2., 40.)]
        policy = volume_pour(
            plan.policy, lambda _: None,
            prepare=lambda devices, ready: plan.bind(devices, ready, self.result, self.wrist),
            planner=plan.planner, probe=plan.probe, search=plan.search, sleep_fn=lambda _: None,
        )
        with patch(
            "controller.adapters.vision.physical_hold", return_value=PourState(20., False, True, True)
        ):
            result = policy.run(task, self.ready, monitor, reader)
            self.assertTrue(result.success, result.error)
            self.assertEqual(monitor.get_state().angle_deg, 20.)
        self.assertEqual(self.wrist.return_to_ready.call_count, 2)
        for call, expected in zip(self.wrist.rotate_j6_to.call_args_list, (30., 32.), strict=True):
            self.assertAlmostEqual(call.args[0], expected)
