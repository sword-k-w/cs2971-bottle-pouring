import unittest
from dataclasses import replace
from unittest.mock import patch

from controller.examples.module_fixtures import prepare_pour
from pouring.arm_executor import ArmRobotPourExecutor, _add, _rotate
from robot.errors import RobotError


class ArmRobotPourExecutorTests(unittest.TestCase):
    def setUp(self):
        self.runtime, self.arm, self.ready = prepare_pour()

    def test_uses_ready_arm_and_preserves_bottle_mouth(self):
        executor = ArmRobotPourExecutor(self.arm, self.ready)
        start = self.arm.get_state(timeout_s=1).arms[self.ready.arm].tcp_pose
        distance = self.ready.bottle.height_m - self.ready.bottle.grasp_offset_m
        local = tuple(value * distance for value in self.ready.bottle.axis_local)
        mouth_before = _add(start.position_m, _rotate(start.quaternion_xyzw, local))

        result = executor.tilt_to(20, 20)

        self.assertTrue(result.success)
        end = self.arm.get_state(timeout_s=1).arms[self.ready.arm].tcp_pose
        mouth_after = _add(end.position_m, _rotate(end.quaternion_xyzw, local))
        for before, after in zip(mouth_before, mouth_after, strict=True):
            self.assertAlmostEqual(before, after)
        self.assertAlmostEqual(executor.get_state().angle_deg, 20)

    def test_tilt_cannot_become_the_new_upright(self):
        executor = ArmRobotPourExecutor(self.arm, self.ready)
        self.assertTrue(executor.tilt_to(10, 10).success)
        self.assertFalse(executor.update_upright_reference().success)
        self.assertAlmostEqual(executor.get_state().angle_deg, 10)
        with self.assertRaisesRegex(ValueError, "unverified_upright_hold"):
            ArmRobotPourExecutor(self.arm, self.ready)
        with self.assertRaisesRegex(RobotError, "unverified_mock_hold"):
            self.runtime.reset()
        self.assertTrue(executor.return_upright().success)
        self.assertTrue(executor.update_upright_reference().success)

    def test_reference_uses_one_stationary_healthy_sample(self):
        executor = ArmRobotPourExecutor(self.arm, self.ready)
        state = self.arm.get_state(timeout_s=1)
        for sample in (replace(state, health="UNKNOWN"),
                       replace(state, session_id="other"),
                       replace(state, base=replace(state.base, is_moving=None)), state):
            with patch.object(self.arm, "get_state", return_value=sample) as read:
                self.assertEqual(executor.update_upright_reference().success, sample is state)
                read.assert_called_once()

    def test_successful_command_still_requires_measured_angle(self):
        executor = ArmRobotPourExecutor(self.arm, self.ready)
        stale = self.arm.get_state(timeout_s=1)
        with patch.object(self.arm, "get_state", return_value=stale):
            result = executor.tilt_to(10, 10)
        self.assertEqual(result.error, "target_angle_unverified")

    def test_outer_layer_returns_once_for_tilt_only_path(self):
        executor = ArmRobotPourExecutor(self.arm, self.ready)
        with patch.object(self.arm.arm, "execute_trajectory",
                          wraps=self.arm.arm.execute_trajectory) as execute:
            self.assertTrue(executor.tilt_to(10, 10).success)
            self.assertTrue(executor.return_upright().success)
        self.assertEqual(execute.call_count, 2)
        self.assertTrue(executor.get_state().upright)

    def test_complete_cycle_does_not_send_second_return_trajectory(self):
        executor = ArmRobotPourExecutor(self.arm, self.ready, complete_cycle_trajectory=True)
        with patch.object(self.arm.arm, "execute_trajectory",
                          wraps=self.arm.arm.execute_trajectory) as execute:
            self.assertTrue(executor.tilt_to(10, 10).success)
            self.assertTrue(executor.return_upright().success)
        self.assertEqual(execute.call_count, 1)
        self.assertTrue(executor.get_state().upright)


if __name__ == "__main__":
    unittest.main()
