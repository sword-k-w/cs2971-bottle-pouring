"""Legacy X2 joint adapter checks with synthetic SDK feedback only."""

import math
import time
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from controller.examples.grasp_example import DemoGrasp, DemoSession
from controller.examples.module_fixtures import TASK
from controller.interfaces import PourStopError
from controller.types import Task, VolumeReading
from pouring.controller import (
    DEFAULT_PROFILES,
    PouringController,
    PouringError,
    PourLevel,
    PourProfile,
)
from pouring.flow_alignment import FlowAlignmentError
from pouring.integration import (
    AdaptivePourConfig,
    AdaptivePourController,
    ExecutorFlowAligner,
    X2HoldSample,
    X2PourExecutor,
)
from pouring.robot import X2JointConfig, X2JointPourer
from pouring.pulse import VolumePulse


class RpcError(Exception):
    """SDK-style transport failure outside the built-in I/O exception hierarchy."""


class X2ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.session = DemoSession()
        self.ready = DemoGrasp().run(TASK, self.session).ready
        self.session.transfer(self.ready, "pour")
        self.arm = Mock()
        self.reading = self.arm.get_joint_states.return_value
        self.reading.position = [0.0] * 6
        sdk = SimpleNamespace(JointPositions=SimpleNamespace)
        with patch.dict(sys.modules, {"x2robot.sdk": sdk}):
            self.pourer = X2JointPourer(
                SimpleNamespace(left_arm=self.arm), X2JointConfig(), log=lambda _: None,
                clock=lambda: time.monotonic(), sleep=lambda t: time.sleep(t),
            )
        self.executor = self.bind()
        sleep = patch("pouring.robot.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def bind(self):
        return X2PourExecutor(
            self.session, self.ready, self.pourer, hold_probe=lambda: (True, True),
        )

    def test_revoked_stop_cannot_command_or_revoke_resumed_session(self):
        self.session.transfer(self.ready, "paused")
        self.session.transfer(self.ready, "pour")
        with self.assertRaisesRegex(RuntimeError, "executor_handoff_mismatch"):
            self.executor.stop()
        self.arm.set_joint_positions.assert_not_called()
        self.assertEqual(self.session.phase, "pour")
        self.assertTrue(self.bind().get_state().upright)

    def test_paused_stop_does_not_send_a_pose(self):
        self.session.transfer(self.ready, "paused")
        self.bind().stop()
        self.arm.set_joint_positions.assert_not_called()
        self.assertTrue(self.session.stopped)

    def test_active_stop_revokes_even_if_hold_fails(self):
        self.arm.set_joint_positions.return_value.is_success = False
        with self.assertRaisesRegex(RuntimeError, "joint_command_rejected"):
            self.executor.stop()
        self.assertTrue(self.session.stopped)
        self.executor.stop()
        self.arm.set_joint_positions.assert_called_once()

    def test_unreached_target_is_not_success(self):
        self.assertIn("joint_target_unverified", self.executor.tilt_to(10, 10).error)
        with patch.object(self.pourer, "pour_pulse"):
            self.assertEqual(self.executor.tilt_to(10, 10).error, "target_angle_unverified")
        self.reading.position[5] = 0.2
        self.assertFalse(self.executor.return_upright().success)
        self.assertFalse(self.executor.update_upright_reference().success)
        self.assertEqual(self.pourer.upright, (0.0,) * 6)

    def test_spill_rebind_requires_all_six_visual_joints(self):
        self.reading.position[0] = math.radians(1.)
        rejected = self.executor.update_upright_reference(expected_deg=(0.,) * 6)
        self.assertEqual(rejected.error, "visual_reference_mismatch")
        self.assertEqual(self.pourer.upright, (0.,) * 6)
        self.assertTrue(self.executor.update_upright_reference(expected_deg=(1.,) + (0.,) * 5).success)
        self.assertEqual(self.pourer.upright, tuple(self.reading.position))

    def test_volume_j6_tracks_turnaround_then_verifies_all_joints_at_home(self):
        pulse = VolumePulse(PourProfile(20., .5, 3.))
        commands = []

        def follow(command, *, timeout):
            commands.append(math.degrees(command.positions[5]))
            self.reading.position = list(command.positions)
            if commands[-1] == 20.:
                self.reading.position[5] = math.radians(18.666)

        def hold(seconds):
            self.assertAlmostEqual(commands[-1], 20.)
            self.assertAlmostEqual(pulse.peak_deg, 18.666)
            self.reading.position[5] = math.radians(19.7)

        self.arm.set_joint_positions.side_effect = follow
        result = pulse.run(self.executor, hold)
        self.assertTrue(result.success, result.error)
        self.assertAlmostEqual(commands[-1], 0.)
        self.assertAlmostEqual(pulse.peak_deg, 19.7)
        self.assertIsNone(pulse.after_return(35., None))

    def test_pulse_drift_warns_through_reversal_and_next_pulse(self):
        def follow(command, *, timeout):
            self.reading.position = list(command.positions)
            self.reading.position[0] = math.radians(1.)
            self.reading.position[3] = math.radians(.6776)

        self.arm.set_joint_positions.side_effect = follow
        with self.assertLogs("robot.j6_limits", "WARNING") as log:
            for _ in range(2):
                result = VolumePulse(PourProfile(20., 0., 3.)).run(self.executor, lambda _: None)
                self.assertTrue(result.success, result.error)
                self.assertTrue(result.state.upright)
        self.assertEqual(self.pourer.upright, (0.,) * 6)
        for stage in ("before_tilt", "after_tilt", "before_return", "after_return"):
            self.assertTrue(any(f"stage={stage} J1" in line and "J4" in line and
                                "error=+0.6776°" in line for line in log.output))

    def test_volume_j6_still_rejects_failed_home(self):
        def follow(command, *, timeout):
            self.reading.position = list(command.positions)
            if abs(command.positions[5]) < 1e-8:
                self.reading.position[5] += math.radians(2.001)

        self.arm.set_joint_positions.side_effect = follow
        result = VolumePulse(PourProfile(20., 0., 3.)).run(self.executor, lambda _: None)
        self.assertFalse(result.success)
        self.assertIn("joint_target_unverified stage=after_return", result.error)
        self.assertIn("J6 target=0.0000° actual=2.0010° error=+2.0010° tolerance=2°", result.error)

    def test_return_uses_first_sample_without_waiting_or_resending(self):
        home = math.radians(52.7954)
        self.reading.position[5] = home
        self.pourer.upright = tuple(self.reading.position)
        readings = []

        def follow(command, *, timeout):
            self.reading.position = list(command.positions)

        def feedback(*, timeout):
            if self.arm.set_joint_positions.called and abs(self.reading.position[5] - home) < 1e-8:
                readings.append(timeout)
                return SimpleNamespace(position=[0.] * 5 + [home + math.radians(.6994)])
            return self.reading

        self.arm.set_joint_positions.side_effect = follow
        self.arm.get_joint_states.side_effect = feedback
        result = VolumePulse(PourProfile(20., 0., 3.)).run(self.executor, lambda _: None)
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.state.upright)
        self.assertEqual(len(readings), 1)
        self.assertEqual(self.arm.set_joint_positions.call_count, 90)

    def test_two_degree_return_does_not_shift_next_pulse(self):
        home = math.radians(52.7954)
        self.reading.position[5] = home
        self.pourer.upright = tuple(self.reading.position)
        errors = iter([2., -2., .6994])

        def follow(command, *, timeout):
            self.reading.position = list(command.positions)
            if abs(command.positions[5] - home) < 1e-9:
                self.reading.position[5] += math.radians(next(errors))

        self.arm.set_joint_positions.side_effect = follow
        for _ in range(3):
            pulse = VolumePulse(PourProfile(20., 0., 3.))
            result = pulse.run(self.executor, lambda _: None)
            self.assertTrue(result.success, result.error)
            self.assertTrue(self.executor.get_state().upright)
            self.assertAlmostEqual(pulse.peak_deg, 20.)
            self.assertEqual(self.pourer.upright[5], home)

    def test_pulse_reports_drift_before_dispatch_and_before_reversal(self):
        profile = PourProfile(20., .5, 3.)
        self.reading.position[5] = math.radians(-.7)
        result = VolumePulse(profile).run(self.executor, lambda _: None)
        self.assertIn("stage=before_tilt", result.error)
        self.assertIn("J6 target=0.0000° actual=-0.7000° error=-0.7000°", result.error)
        self.arm.set_joint_positions.assert_not_called()

        def follow(command, *, timeout):
            self.reading.position = list(command.positions)

        def drift(_seconds):
            self.reading.position[0] = math.radians(.6)
            self.reading.position[3] = math.radians(-.8)

        self.reading.position[5] = 0.
        self.arm.set_joint_positions.side_effect = follow
        with self.assertLogs("robot.j6_limits", "WARNING") as log:
            result = VolumePulse(profile).run(self.executor, drift)
        self.assertTrue(result.success, result.error)
        self.assertIn("stage=before_return", log.output[0])
        self.assertIn("J1 target=", log.output[0])
        self.assertIn("J4 target=", log.output[0])
        self.assertNotIn("J6 ", log.output[0])
        self.assertAlmostEqual(math.degrees(self.reading.position[5]), 0.)

    def test_malformed_feedback_and_out_of_range_targets_do_not_dispatch(self):
        self.assertFalse(self.executor.tilt_to(110, 10).success)
        for sample in ([0] * 5, [float("nan")] + [0] * 5):
            self.reading.position = sample
            self.assertFalse(self.executor.tilt_to(10, 10).success)
        self.arm.set_joint_positions.assert_not_called()

    def test_verified_tilt_and_return(self):
        def follow(command, *, timeout):
            self.reading.position = command.positions

        self.arm.set_joint_positions.side_effect = follow
        self.reading.position[5] = math.radians(10)
        self.pourer.upright = tuple(self.reading.position)
        self.assertTrue(self.executor.tilt_to(10, 10).success)
        self.assertTrue(self.executor.return_upright().success)
        self.assertAlmostEqual(math.degrees(self.reading.position[5]), 10)
        self.reading.position[0] = 0.1
        self.assertTrue(self.executor.update_upright_reference().success)
        self.assertEqual(self.pourer.upright[0], 0.1)

    def test_joint_feedback_does_not_extend_controller_pulses(self):
        for probe_s in (0.0, 0.08):
            with self.subTest(probe_s=probe_s):
                self.check_pulse_times(probe_s)

    def check_pulse_times(self, probe_s):
        now = 0.0
        commands = []

        def advance(seconds):
            nonlocal now
            now += seconds

        def feedback(*, timeout):
            advance(0.08)
            return self.reading

        def follow(command, *, timeout):
            commands.append((now, math.degrees(command.positions[5])))
            self.reading.position = command.positions

        def check_hold():
            advance(probe_s)
            return True, True

        self.executor.hold_probe = check_hold
        self.arm.get_joint_states.side_effect = feedback
        self.arm.set_joint_positions.side_effect = follow
        reader = Mock()
        reader.read.side_effect = [VolumeReading("ok", v) for v in (27, 33, 33.25)]
        policy = AdaptivePourController(AdaptivePourConfig(), sleep_fn=advance)
        with patch("pouring.robot.time.sleep", advance), patch("time.monotonic", lambda: now):
            result = policy.run(Task(TASK.color, 35), self.ready, self.executor, reader)
        self.assertTrue(result.success, result.error)
        self.assertEqual(len(commands), 3 * (20 + 30))
        # Each return trajectory also samples its start pose (80 ms).
        for index, (angle, duration) in enumerate(((12, 1.88), (8, 1.48), (4, 1.28))):
            pulse = commands[50 * index:50 * (index + 1)]
            self.assertAlmostEqual(pulse[19][1], angle)
            self.assertAlmostEqual(pulse[-1][1], 0)
            self.assertAlmostEqual(pulse[20][0] - pulse[0][0], duration + probe_s + 0.08)

    def test_direct_pulse_counts_feedback_toward_hold(self):
        self.arm.set_joint_positions.side_effect = lambda cmd, *, timeout: setattr(
            self.reading, "position", cmd.positions,
        )
        for latency in (0.08, 0.3):
            with self.subTest(latency=latency), patch.object(
                self.pourer, "_move_joint_in_steps", side_effect=lambda target, duration: (
                    self.pourer._command(target), time.sleep(duration)
                ),
            ), patch(
                "pouring.robot.time.monotonic", side_effect=[1.0, 1.0 + latency],
            ), patch("pouring.robot.time.sleep") as sleep:
                self.pourer.pour_pulse(DEFAULT_PROFILES[PourLevel.FINE])
                waits = [call.args[0] for call in sleep.call_args_list]
                self.assertEqual(waits[0], 1.0)
                self.assertAlmostEqual(sum(waits), 1.0 + max(0, 0.2 - latency))

    def test_lost_grip_still_blocks_return(self):
        self.executor.hold_probe = lambda: (False, True)
        self.assertEqual(self.executor.return_upright().error,
                         "hold_changed stage=before_return grip_verified=False base_stopped=True")
        self.arm.set_joint_positions.assert_not_called()

    def test_grip_diagnostics_use_existing_samples_at_each_stage(self):
        ok = X2HoldSample(0., .1, .1, (-.001, 0., .001))
        bad = X2HoldSample(.5, .601, .1, (0., 0., 0.))
        for index, stage in enumerate(("before_tilt", "after_tilt", "before_return", "after_return")):
            with self.subTest(stage=stage):
                executor = self.bind()
                executor.hold_probe = Mock(side_effect=[ok] * index + [bad])
                with patch.object(self.pourer, "pour_pulse", return_value=(0.,) * 5 + (math.radians(19.),)), \
                        patch.object(self.pourer, "return_upright", return_value=(0.,) * 6) as back:
                    result = VolumePulse(PourProfile(20., 0., 3.)).run(executor, lambda _: None)
                self.assertIn(f"hold_changed stage={stage}", result.error)
                self.assertIn("gripper=FAILED baseline=0.5 current=0.601 drift=0.101 limit=0.1", result.error)
                self.assertIn("chassis=OK", result.error)
                if stage == "before_return":
                    self.assertIn("last_J6=19.0000°", result.error)
                self.assertEqual(executor.hold_probe.call_count, index + 1)
                self.assertEqual(back.call_count, int(stage == "after_return"))

    def test_standalone_partial_tilt_holds_actual_angle_and_exits(self):
        def move(command, *, timeout):
            joints = list(command.positions)
            if math.isclose(math.degrees(joints[5]), 12):
                joints[5] = math.radians(11)
            self.reading.position = joints

        self.arm.set_joint_positions.side_effect = move
        reader = Mock()
        reader.read.return_value = VolumeReading("ok", 10)
        controller = PouringController(self.pourer, reader, log=lambda _: None)
        with self.assertRaisesRegex(PouringError, "joint_target_unverified"):
            controller.run(40)
        # Initial upright, attempted pulse, hold at measured angle. No blind return.
        angles = [round(math.degrees(call.args[0].positions[5]))
                  for call in self.arm.set_joint_positions.call_args_list]
        self.assertEqual(angles[:30], [0] * 30)
        self.assertEqual(angles[-2:], [12, 11])
        self.assertEqual(len(angles), 51)
        reader.read.assert_called_once()

    def test_revocation_during_hold_prevents_return_dispatch(self):
        def pause(_seconds):
            self.session.transfer(self.ready, "paused")

        result = self.executor.return_upright(hold_s=0.2, sleep_fn=pause)
        self.assertFalse(result.success)
        self.arm.set_joint_positions.assert_not_called()

    def fail_before_return(self, failure):
        def follow(command, *, timeout):
            self.reading.position = command.positions

        self.arm.set_joint_positions.side_effect = follow
        self.executor.hold_probe = Mock(side_effect=[(True, True)] * 3 + [failure])

    def test_rpc_error_at_probe_return_stops_without_further_motion(self):
        self.fail_before_return(RpcError("connection lost"))
        source = Mock()
        aligner = ExecutorFlowAligner(
            source, PourProfile(20, 0.2), lambda *_: None, sleep_fn=lambda _: None,
        )
        with self.assertRaisesRegex(FlowAlignmentError, "connection lost") as caught:
            aligner.run(self.executor)
        self.assertEqual(caught.exception.attempts, 1)
        self.assertTrue(self.session.stopped)
        self.assertIsNone(caught.exception.stop_error)
        source.read.assert_not_called()
        angles = [round(math.degrees(c.args[0].positions[5]))
                  for c in self.arm.set_joint_positions.call_args_list]
        self.assertEqual(angles[-2:], [20, 20])
        self.assertEqual(angles, sorted(angles))
        for rpc in (self.arm.get_joint_states, self.arm.set_joint_positions):
            for call in rpc.call_args_list:
                self.assertGreater(call.kwargs["timeout"], 0)
                self.assertTrue(math.isfinite(call.kwargs["timeout"]))

    def test_interrupt_before_return_preserves_motion_and_stop_failure(self):
        self.fail_before_return(KeyboardInterrupt())
        reader = Mock()
        policy = AdaptivePourController(sleep_fn=lambda _: None)
        with patch.object(self.pourer, "hold", side_effect=RpcError("hold unavailable")) as hold, \
                self.assertRaises(PourStopError) as caught:
            policy.run(TASK, self.ready, self.executor, reader)
        self.assertIn("KeyboardInterrupt", caught.exception.result.error)
        self.assertEqual(caught.exception.result.attempts, 1)
        self.assertIn("hold unavailable", str(caught.exception.stop_error))
        self.assertTrue(self.session.stopped)
        hold.assert_called_once()
        reader.read.assert_not_called()
        self.assertEqual(self.arm.set_joint_positions.call_count, 20)

    def test_queue_failure_does_not_skip_hold_or_session_stop(self):
        with patch.object(self.pourer, "clear_action_queue", side_effect=RpcError("queue failed")), \
                patch.object(self.pourer, "hold") as hold, self.assertRaisesRegex(RuntimeError, "queue failed"):
            self.executor.stop()
        hold.assert_called_once()
        self.assertTrue(self.session.stopped)
