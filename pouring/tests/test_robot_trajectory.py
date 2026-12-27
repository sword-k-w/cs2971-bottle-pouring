import unittest

from pouring.robot import X2JointConfig, X2JointPourer


class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class _JointPositions:
    def __init__(self, *, positions):
        self.positions = positions


class _Result:
    def __init__(self, success=True):
        self.is_success = success
        self.error_message = "fake rejection"


class _Arm:
    def __init__(self, positions, *, success=True):
        self.positions = list(positions)
        self.commands = []
        self.success = success
        self.read_count = 0

    def get_joint_states(self, *, timeout):
        self.read_count += 1
        return type("JointState", (), {"position": list(self.positions)})()

    def set_joint_positions(self, message, *, timeout):
        self.positions = list(message.positions)
        self.commands.append(list(self.positions))
        return _Result(self.success)


def _pourer(arm, clock, *, trajectory_hz=10.0):
    pourer = X2JointPourer.__new__(X2JointPourer)
    pourer._JointPositions = _JointPositions
    pourer.arm = arm
    pourer.config = X2JointConfig(arm="left", joint_index=5)
    pourer.log = lambda _message: None
    pourer.trajectory_hz = trajectory_hz
    pourer.max_command_step_deg = 2.0
    pourer._clock = clock.monotonic
    pourer._sleep = clock.sleep
    return pourer


class RobotTrajectoryTests(unittest.TestCase):
    def test_trapezoid_eases_in_and_out_with_linear_middle(self):
        fraction = X2JointPourer._trapezoid_fraction
        self.assertAlmostEqual(fraction(0.0), 0.0)
        self.assertAlmostEqual(fraction(0.2), 0.125)
        self.assertAlmostEqual(fraction(0.5), 0.5)
        self.assertAlmostEqual(fraction(0.8), 0.875)
        self.assertAlmostEqual(fraction(1.0), 1.0)

    def test_joint_targets_are_time_spaced_and_each_step_is_small(self):
        clock = _FakeClock()
        arm = _Arm([0.0] * 6)
        pourer = _pourer(arm, clock)

        pourer._move_joint_in_steps([0.0] * 5 + [0.2], 1.0)

        values = [command[5] for command in arm.commands]
        self.assertEqual(len(values), 10)
        self.assertEqual(arm.read_count, 1)
        self.assertAlmostEqual(values[-1], 0.2)
        self.assertTrue(all(abs(b - a) <= 0.035 for a, b in zip(values, values[1:])))
        self.assertAlmostEqual(clock.now, 1.0)
        deltas = [b - a for a, b in zip([0.0] + values[:-1], values)]
        self.assertLess(deltas[0], deltas[4])
        self.assertLess(deltas[-1], deltas[-2])

    def test_rpc_rejection_stops_the_trajectory(self):
        clock = _FakeClock()
        arm = _Arm([0.0] * 6, success=False)
        pourer = _pourer(arm, clock)

        with self.assertRaisesRegex(RuntimeError, "fake rejection"):
            pourer._move_joint_in_steps([0.0] * 5 + [0.1], 1.0)

        self.assertEqual(len(arm.commands), 1)

    def test_feedback_disconnect_is_reported_without_motion(self):
        class BrokenFeedbackArm(_Arm):
            def get_joint_states(self, *, timeout):
                raise OSError("recvmsg: Connection reset by peer")

        clock = _FakeClock()
        arm = BrokenFeedbackArm([0.0] * 6)
        pourer = _pourer(arm, clock)

        with self.assertRaisesRegex(RuntimeError, "motion state is unknown"):
            pourer._move_joint_in_steps([0.0] * 5 + [0.1], 1.0)

        self.assertEqual(arm.commands, [])


if __name__ == "__main__":
    unittest.main()
