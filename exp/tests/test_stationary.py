"""Offline chassis feedback sequences. No SDK commands."""
from unittest import TestCase
from unittest.mock import Mock, patch

from execution.supervisor import StationaryPause, StationaryReference, stationary


def verified():
    return StationaryReference(dict(stationary_noise=dict(xy_m=.001, yaw_rad=.00001, basis="synthetic")))


def status(w=0., moving=False, nav=False, v=0.):
    return dict(motion=dict(is_moving=moving, is_navigating=nav, angular_velocity=w,
                            linear_velocity=dict(x=v, y=0., resultant=abs(v))),
                safety=dict(emergency_stop_active=False, fault_alerts=[]),
                health=dict(active_error_count=0), execution=dict(control_owner="sdk"))


def odom(t, x=0., y=0.):
    message = Mock()
    message.header.stamp.sec = t
    message.header.stamp.nanosec = 0
    pose = message.pose.pose
    pose.position.x, pose.position.y = x, y
    pose.orientation.z, pose.orientation.w = 0., 1.
    return message


@patch("execution.supervisor.time.sleep")
class StationaryTest(TestCase):
    def setUp(self):
        self.c = Mock()
        self.c.robot.imu = None
        self.read = self.c.robot.chassis.get_odometry
        self.read.side_effect = [odom(i) for i in range(1,8)]
        self.flag = status(.019606882706284523, True)

    def test_normal_no_extra_io(self, sleep):
        ok = status()
        self.assertIs(stationary(ok, self.c), ok)
        self.assertFalse(self.c.mock_calls)

    def test_small_velocity_and_wrapped_yaw_noise(self, sleep):
        # q and -q denote the same heading, plus 2 microradians of jitter.
        second = odom(2, .0001)
        second.pose.pose.orientation.w = -1.
        second.pose.pose.orientation.z = 1e-6
        self.read.side_effect = [odom(1), second, odom(3)]
        final = status(w=1e-6, v=.0001)
        self.c.check_health.return_value = final
        self.assertIs(stationary(self.flag, self.c, reference=verified()), final)
        self.assertEqual(self.read.call_count, 3)

    def test_isolated_translation_and_rotation(self, sleep):
        log = Mock()
        self.c.check_health.return_value = status()
        spike = status(w=-.009803441353142262, v=-.0020342140924185514)
        self.assertEqual(stationary(spike, self.c, record=log), status())
        self.assertEqual(self.read.call_count, 3)
        self.assertEqual(log.call_args_list[0].args[0], "stationary_warning")
        self.assertEqual(log.call_args.args[0], "stationary_confirmed")
        self.c.robot.chassis.set_velocity.assert_not_called()

    def test_duplicate_stamp_does_not_count(self, sleep):
        self.read.side_effect = [odom(t) for t in (1, 1, 2, 2, 3)]
        self.c.check_health.return_value = status()
        stationary(status(v=.002), self.c)
        self.assertEqual(self.read.call_count, 5)

    def test_imu_rate_only_logged_during_confirmation(self, sleep):
        samples = [odom(i) for i in range(1, 5)]
        for m, rate in zip(samples, (0., .01, float("nan"), 0.)):
            m.angular_velocity.z = rate
        self.c.robot.imu = Mock()
        self.c.robot.imu.get_chassis_imu.side_effect = samples
        self.c.check_health.return_value = status()
        log = Mock()
        stationary(self.flag, self.c, record=log)
        self.assertEqual(self.read.call_count, 3)
        self.assertEqual([c.kwargs["imu_rate_rad_s"] for c in log.call_args_list
                          if c.args[0] == "stationary_recheck"], [0., .01, None])

    def test_zero_speed_cannot_hide_drift_across_actions(self, sleep):
        ref = verified()
        log = Mock()
        self.c.check_health.return_value = status()
        self.read.side_effect = [odom(i, i*.0001) for i in range(1, 10)]
        stationary(status(), self.c, reference=ref)
        stationary(status(), self.c, reference=ref, record=log)
        self.assertEqual(log.call_args.kwargs["reason"], "odometry")
        with self.assertRaises(StationaryPause):
            stationary(status(), self.c, reference=ref)
        self.assertAlmostEqual(ref.pose[0], .0001)

    def test_drive_requires_new_baseline_and_two_fresh_samples(self, sleep):
        ref = verified()
        self.c.check_health.return_value = status()
        self.read.side_effect = [odom(1), odom(2, .1), odom(3, .1)]
        stationary(status(), self.c, reference=ref)
        ref.reset_after_drive()
        stationary(status(), self.c, reference=ref)
        self.assertEqual(ref.pose[0], .1)
        self.assertEqual(self.read.call_count, 3)

    def test_stale_imu_cannot_confirm_standstill(self, sleep):
        self.c.robot.imu = Mock()
        samples = [odom(i) for i in range(1, 8)]
        for m in samples:
            m.angular_velocity.z = 0.
        self.c.robot.imu.get_chassis_imu.side_effect = samples
        self.read.side_effect = [odom(t) for t in range(10, 17)]
        self.c.check_health.return_value = status()
        with self.assertRaises(StationaryPause):
            stationary(self.flag, self.c)

    def test_emergency_and_lease_loss_are_not_noise(self, sleep):
        for reason in ("emergency", "lease", "owner", "fault"):
            with self.subTest(reason=reason):
                lease = Mock()
                bad = status()
                if reason == "emergency":
                    bad["safety"]["emergency_stop_active"] = True
                elif reason == "lease":
                    lease.check.side_effect = RuntimeError("lease")
                elif reason == "owner":
                    bad["execution"]["control_owner"] = "other"
                else:
                    bad["safety"]["fault_alerts"] = ["collision"]
                self.c.check_health.return_value = bad
                with self.assertRaises(RuntimeError) as raised:
                    stationary(status(v=.002), self.c, lease=lease)
                self.assertNotIsInstance(raised.exception, StationaryPause)
                self.c.robot.chassis.set_velocity.assert_not_called()

    def test_unverified_offset_requires_recovery(self, sleep):
        self.c.check_health.return_value = status()
        self.read.side_effect = [odom(1)] + [odom(i, .0001) for i in range(2, 8)]
        with self.assertRaises(StationaryPause):
            stationary(self.flag, self.c)

    def test_bounds_require_evidence_and_cannot_relax_interlock(self, sleep):
        for xy, yaw, basis in ((.001001, 0., "test"), (0., .000011, "test"), (0., 0., " "),
                               (float("nan"), 0., "test")):
            with self.assertRaises(ValueError):
                StationaryReference(dict(stationary_noise=dict(xy_m=xy, yaw_rad=yaw, basis=basis)))

    def test_repeated_flags_then_stable(self, sleep):
        lease, log = Mock(), Mock()
        final = status()
        self.c.check_health.side_effect = [status(), status(-.019606882706284523, True), status(), final]
        self.assertIs(stationary(self.flag, self.c, lease=lease, record=log), final)
        self.assertEqual(lease.check.call_count, 4)
        self.assertEqual(sum(c.args[0] == "stationary_recheck" for c in log.call_args_list), 5)
        self.c.robot.chassis.set_velocity.assert_not_called()

    def test_stale_feedback(self, sleep):
        self.read.side_effect = None
        self.read.return_value = odom(1)
        self.c.check_health.return_value = status()
        with self.assertRaises(StationaryPause):
            stationary(self.flag, self.c)

    def test_persistent_flag(self, sleep):
        self.c.check_health.return_value = self.flag
        with self.assertRaises(StationaryPause):
            stationary(self.flag, self.c)

    def test_planar_jitter_up_to_one_mm(self, sleep):
        final = status()
        self.c.check_health.return_value = final
        for dx, dy in ((.0000652, 0.), (0., -.00013), (.001, 0.), (.0006, -.0008)):
            with self.subTest(dx=dx, dy=dy):
                self.read.side_effect = [
                    odom(1, .267, -.12), odom(2, .267+dx, -.12+dy), odom(3, .267, -.12)]
                self.assertIs(stationary(self.flag, self.c, reference=verified()), final)

    def test_roundoff_still_requires_two_fresh_stopped_samples(self, sleep):
        # X-coordinate jitter observed during the 17:45 stationary recheck.
        x = .26697009801864624
        self.read.side_effect = [odom(1, x), odom(2, .26697012782096863), odom(3, x), odom(4, x)]
        final = status()
        self.c.check_health.side_effect = [self.flag, status(), final]
        self.assertIs(stationary(self.flag, self.c, reference=verified()), final)
        self.assertEqual(self.read.call_count, 4)

    def test_small_steps_do_not_reset_baseline(self, sleep):
        self.read.side_effect = [odom(1), odom(2, .0006), odom(3, .0012)]
        self.c.check_health.return_value = status()
        with self.assertRaisesRegex(RuntimeError, 'Odometry changed'):
            stationary(self.flag, self.c)
        self.assertEqual(self.read.call_count, 3)

    def test_larger_transient_and_rotation_still_interrupt(self, sleep):
        turn = odom(2)
        turn.pose.pose.orientation.z = 1e-5
        self.c.check_health.return_value = status()
        for changed in (odom(2, .001001), odom(2, .0008, .0008), turn):
            self.read.side_effect = [odom(1), changed, odom(3)]
            with self.assertRaisesRegex(RuntimeError, 'Odometry changed'):
                stationary(self.flag, self.c)

    def test_log_translation_before_interrupt(self, sleep):
        log = Mock()
        self.c.check_health.return_value = status(v=.002)
        with self.assertRaises(StationaryPause):
            stationary(self.flag, self.c, record=log)
        self.assertEqual(log.call_args.args[0], 'stationary_recheck')
        self.assertEqual(self.read.call_count, 7)
        self.assertEqual(log.call_args.kwargs['motion']['linear_velocity']['x'], .002)

    def test_safety_fault_or_navigation(self, sleep):
        fault = status()
        fault['safety']['emergency_stop_active'] = True
        for bad in (fault, status(nav=True), status(moving=True, v=.02)):
            self.read.side_effect = [odom(i) for i in range(1, 8)]
            self.c.check_health.return_value = bad
            with self.assertRaises(RuntimeError):
                stationary(self.flag, self.c)
