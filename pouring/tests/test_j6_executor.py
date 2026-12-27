"""Offline tests: real tilt geometry and policy, no SDK or console connection."""

from concurrent.futures import Future
from dataclasses import replace
from math import acos, cos, degrees, radians
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from controller.examples.site_pour import bind_pulses, build_pulses
from controller.types import PourState, Task, VolumeReading
from pouring.controller import PourProfile
from pouring.integration import AdaptivePourConfig, AdaptivePourController, VolumeAngleSearcher
from pouring.source_level import FixedStartAnglePlanner
from pouring_api import J6Result


class J6ExecutorTests(TestCase):
    def setUp(self):
        self.devices = Mock(mode="live", session_id="s", handoff_id="h", phase="pour", observation_id="o")
        self.ready = NS(arm="left", preparation=NS(opening_rad=.4),
                        robot=NS(mode="live", session_id="s", handoff_id="h"),
                        bottle=NS(axis_local=(0., 0., 1.), color="red"))
        self.feedback = NS(arms={"left": NS(positions_rad=[0.] * 5 + [radians(10)])},
                           grippers={"left": NS(opening_rad=.4)})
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

    def move(self, target, speed):
        joints = self.feedback.arms[self.ready.arm].positions_rad
        start = degrees(joints[5])
        joints[5] = radians(target)
        future = Future()
        future.set_result(J6Result(start, target, target, speed, 1., 1))
        return future

    def bind(self):
        return bind_pulses(self.devices, self.ready, self.result, self.wrist)

    def test_site_targets_match_calibrated_forward_kinematics(self):
        self.check_site_targets("left")

    def test_right_site_pulses_and_return_with_no_left_feedback(self):
        self.check_site_targets("right")

    def check_site_targets(self, side):
        from grab_and_move.pivot import ArmModel, preview_j6, vector
        from grab_and_move.pivot_gpt import Reference
        from grab_and_move.prepare_pour import pour_targets
        from grab_and_move.test.live_pivot import DEFAULT_CAL, DEFAULT_REFERENCE, calibration

        common = calibration(DEFAULT_CAL)
        bottle = Reference.load(DEFAULT_REFERENCE, common).for_arm(side).bottle
        model = ArmModel(vector(common["neutral_origin_m"][side]),
                         vector(common["tcp_offset_m"][side]), common["lift_m"], (0., 0.), side)
        q = pour_targets(side)[side]
        joints = list(map(radians, q))
        pose = model.fk(joints)
        self.result = NS(joints_deg=q, angle_deg=bottle.angle(pose), pose=pose,
                         preview=preview_j6(model, bottle, q))
        self.ready.bottle.axis_local = bottle.axis_local
        self.ready.arm = side
        self.feedback.arms = {side: NS(positions_rad=joints)}
        self.feedback.grippers = {side: NS(opening_rad=.4)}
        self.wrist.ready_deg = q[5]
        self.wrist.return_to_ready.side_effect = lambda speed: self.move(q[5], speed)
        self.hold.side_effect = lambda *_: PourState(bottle.angle(model.fk(joints)), False, True, True)
        executor = self.bind()
        plan = build_pulses(Task("red", 40.))
        for tilt in (plan.probe.angle_deg, plan.planner.max_angle_deg):
            motion = executor.tilt_to(tilt, 10.)
            self.assertTrue(motion.success, motion.error)
            self.assertAlmostEqual(bottle.angle(model.fk(joints)), tilt)
            self.assertEqual(degrees(joints[5]) < q[5], side == "right")
            self.assertTrue(executor.return_upright().success)
            self.assertAlmostEqual(degrees(joints[5]), q[5])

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
        self.assertFalse(executor.tilt_to(35., 10.).success)
        self.wrist.rotate_j6_to.assert_called_once()

    def test_paused_or_changed_hold_blocks_motion(self):
        executor = self.bind()
        self.devices.phase = "paused"
        self.assertFalse(executor.tilt_to(35., 10.).success)
        self.devices.phase = "pour"
        executor = self.bind()
        self.feedback.grippers["left"].opening_rad += .1
        self.assertFalse(executor.tilt_to(35., 10.).success)
        self.wrist.rotate_j6_to.assert_not_called()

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

    def test_pr58_cycle_uses_absolute_angles_and_returns_to_pretilt(self):
        from controller.adapters.approach import volume_pour
        from controller.adapters.vision import J6Hold

        task = Task("red", 40.)
        plan = build_pulses(task)
        monitor = J6Hold(self.devices, self.ready)
        reader = Mock()
        reader.read.side_effect = [VolumeReading("ok", v) for v in (0., 2., 2., 40.)]
        policy = volume_pour(
            AdaptivePourConfig(), lambda _: None,
            prepare=lambda devices, ready: plan.bind(devices, ready, self.result, self.wrist),
            planner=plan.planner, probe=plan.probe, search=plan.search, sleep_fn=lambda _: None,
        )
        with patch.object(monitor, "verify_start"), patch(
            "controller.adapters.vision.physical_hold", return_value=PourState(20., False, True, True)
        ):
            result = policy.run(task, self.ready, monitor, reader)
            self.assertTrue(result.success, result.error)
            self.assertEqual(monitor.get_state().angle_deg, 20.)
        self.assertEqual(self.wrist.return_to_ready.call_count, 2)
        for call, expected in zip(self.wrist.rotate_j6_to.call_args_list, (18., 20.), strict=True):
            self.assertAlmostEqual(call.args[0], expected)
