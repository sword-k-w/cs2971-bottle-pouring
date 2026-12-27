"""Offline chassis feedback sequences. No SDK commands."""
from unittest import TestCase
from unittest.mock import Mock, patch

from execution.supervisor import stationary
from navigation.station_motion import Blocked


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
        self.assertIs(stationary(self.flag, self.c), final)
        self.assertEqual(self.read.call_count, 3)

    def test_moving_velocity_overrides_false_flag(self, sleep):
        with self.assertRaisesRegex(RuntimeError, "translation"):
            stationary(status(v=.002), self.c)

    def test_repeated_flags_then_stable(self, sleep):
        lease, log = Mock(), Mock()
        final = status()
        self.c.check_health.side_effect = [status(), status(-.019606882706284523, True), status(), final]
        self.assertIs(stationary(self.flag, self.c, lease=lease, record=log), final)
        self.assertEqual(lease.check.call_count, 4)
        self.assertEqual(log.call_count, 5)
        self.c.robot.chassis.set_velocity.assert_not_called()

    def test_stale_feedback(self, sleep):
        self.read.side_effect = None
        self.read.return_value = odom(1)
        self.c.check_health.return_value = status()
        with self.assertRaises(Blocked):
            stationary(self.flag, self.c)

    def test_persistent_flag(self, sleep):
        self.c.check_health.return_value = self.flag
        with self.assertRaises(Blocked):
            stationary(self.flag, self.c)

    def test_planar_jitter_up_to_one_mm(self, sleep):
        final = status()
        self.c.check_health.return_value = final
        for dx, dy in ((.0000652, 0.), (0., -.00013), (.001, 0.), (.0006, -.0008)):
            with self.subTest(dx=dx, dy=dy):
                self.read.side_effect = [
                    odom(1, .267, -.12), odom(2, .267+dx, -.12+dy), odom(3, .267, -.12)]
                self.assertIs(stationary(self.flag, self.c), final)

    def test_roundoff_still_requires_two_fresh_stopped_samples(self, sleep):
        # X-coordinate jitter observed during the 17:45 stationary recheck.
        x = .26697009801864624
        self.read.side_effect = [odom(1, x), odom(2, .26697012782096863), odom(3, x), odom(4, x)]
        final = status()
        self.c.check_health.side_effect = [self.flag, status(), final]
        self.assertIs(stationary(self.flag, self.c), final)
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
        with self.assertRaisesRegex(RuntimeError, 'Chassis translation'):
            stationary(self.flag, self.c, record=log)
        self.assertEqual(log.call_args.args[0], 'stationary_rejected')
        self.assertEqual(log.call_args.kwargs['motion']['linear_velocity']['x'], .002)

    def test_safety_fault_or_navigation(self, sleep):
        fault = status()
        fault['safety']['emergency_stop_active'] = True
        for bad in (fault, status(nav=True), status(moving=True, v=.02)):
            self.c.check_health.return_value = bad
            with self.assertRaises(RuntimeError):
                stationary(self.flag, self.c)
