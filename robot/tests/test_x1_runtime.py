"""Offline staged-runtime tests over a fake X1 connection. No SDK, hardware or sockets."""

import unittest
from dataclasses import replace
from math import atan2, cos, pi, sin
from unittest.mock import Mock, patch

from robot.errors import ObservationError, RobotError, StopUnconfirmed
from robot.fixtures import sample_frames
from robot.supervision import SupervisionLimits, SupervisionPolicy
from robot.tests.test_x1_offline import (
    LEFT_POSITIONS,
    make_round,
    odom_msg,
    status_msg,
    synthetic_pinch,
)
from robot.trajectory import (
    CartesianPoint,
    CartesianTrajectory,
    JointPoint,
    JointTrajectory,
)
from robot.types import Pose
from robot.x1_offline import (
    REFERENCE_GRIPPER_RANGE,
    REFERENCE_JOINT_LOWER,
    REFERENCE_JOINT_UPPER,
    AdapterLimits,
)
from robot.x1_runtime import X1Runtime, X1RuntimeConfig

LIVE_LIMITS = AdapterLimits(
    sync_tolerance_s=1.0, joint_tolerance_rad=0.01, lift_tolerance_m=0.005,
    joint_lower=REFERENCE_JOINT_LOWER, joint_upper=REFERENCE_JOINT_UPPER,
    gripper_min_rad=REFERENCE_GRIPPER_RANGE[0], gripper_max_rad=REFERENCE_GRIPPER_RANGE[1],
    benign_component_faults=("body", "left_gripper", "right_gripper"),
    accepted_missing_health=("lift",),
)
LIMITS = SupervisionLimits(
    heartbeat_s=.01, lease_timeout_s=2, sample_s=.01, feedback_timeout_s=3,
    stop_timeout_s=.3, io_timeout_s=.5,
)
POLICY = SupervisionPolicy(measured_only=True)
CONFIG = X1RuntimeConfig(calibration_id="site-v1", arrival_tolerance_rad=0.01,
                         closed_opening_rad=0.2)


def shift(values, delta=0.05):
    """Keep J3 inside the reference zero zone while shifting the other joints."""
    return tuple(v + (delta if index != 2 else 0.0) for index, v in enumerate(values))


TARGET = shift(LEFT_POSITIONS)


def fake_ik(side, pose, seed):
    return seed


class FakeX1:
    """One connection whose commands update the archived round like the robot would."""

    def __init__(self, round_data, *, now=None):
        self.round_data = round_data
        self.frames = sample_frames()
        self.calls: list[str] = []
        self.now = now if now is not None else [101.0]
        self.moves = True
        self.connect_hook = Mock()
        self.acquire_hook = Mock()
        self.heartbeat_hook = Mock()
        self.release_hook = Mock()
        self.close_hook = Mock()
        self.stop_hook = Mock(return_value=True)
        self.frame_hook = Mock()
        self.command_hook = Mock()

    def _joints(self):
        msg = self.round_data["joints"]["msg"]
        return msg["name"], msg["position"]

    def set_joints(self, side, positions):
        names, values = self._joints()
        for index, name in enumerate(names):
            for joint, value in zip(range(1, 7), positions):
                if name == f"{side}_arm_joint{joint}":
                    values[index] = value

    def connect(self, timeout_s):
        self.calls.append("connect")
        self.connect_hook(timeout_s)

    def read_state(self, timeout_s, devices=None):
        self.calls.append(f"read_state:{sorted(devices)}" if devices else "read_state")
        return self.round_data

    def read_frame(self, source, timeout_s):
        self.calls.append(f"read_frame:{source}")
        self.frame_hook(source, timeout_s)
        return self.frames[source]

    def acquire(self, timeout_s):
        self.calls.append("acquire")
        self.acquire_hook(timeout_s)

    def heartbeat(self, timeout_s):
        self.calls.append("heartbeat")
        self.heartbeat_hook(timeout_s)

    def stop(self, device, timeout_s):
        self.calls.append(f"stop:{device}")
        return self.stop_hook(device, timeout_s)

    def move_joint(self, side, positions, timeout_s):
        self.calls.append(f"move_joint:{side}")
        self.command_hook(side, positions, timeout_s)
        if self.moves:
            self.set_joints(side, positions)

    def set_gripper(self, side, opening_rad, timeout_s):
        self.calls.append(f"set_gripper:{side}")
        self.command_hook(side, opening_rad, timeout_s)
        if self.moves:
            names, values = self._joints()
            for index, name in enumerate(names):
                if name == f"{side}_arm_gripper":
                    values[index] = opening_rad

    def set_lift(self, height_m, timeout_s):
        self.calls.append("set_lift")
        self.command_hook("lift", height_m, timeout_s)
        if self.moves:
            names, values = self._joints()
            for index, name in enumerate(names):
                if name == "lift_joint":
                    values[index] = height_m
            self.round_data["lift"]["msg"]["position"] = height_m

    def set_head(self, yaw_rad, pitch_rad, timeout_s):
        self.calls.append("set_head")
        self.command_hook("head", (yaw_rad, pitch_rad), timeout_s)
        if self.moves:
            self.round_data["head"]["msg"]["yaw"] = yaw_rad
            self.round_data["head"]["msg"]["pitch"] = pitch_rad

    def move_base(self, distance_m, angle_rad, timeout_s):
        self.calls.append("move_base")
        self.command_hook("base", (distance_m, angle_rad), timeout_s)
        if self.moves and self.round_data.get("odom"):
            pose = self.round_data["odom"]["msg"]["pose"]["pose"]
            q = pose["orientation"]
            yaw = 2 * atan2(q["z"], q["w"])
            pose["position"]["x"] += distance_m * cos(yaw)
            pose["position"]["y"] += distance_m * sin(yaw)
            q.update(z=sin((yaw + angle_rad) / 2), w=cos((yaw + angle_rad) / 2))

    def release(self, timeout_s):
        self.calls.append("release")
        self.release_hook(timeout_s)

    def close(self, timeout_s):
        self.calls.append("close")
        self.close_hook(timeout_s)


def build(connection=None, *, clock=None, limits=LIMITS):
    connection = connection or FakeX1(make_round())
    return X1Runtime(connection, pinch_pose=synthetic_pinch, ik=fake_ik,
                     adapter_limits=LIVE_LIMITS, supervision_limits=limits,
                     policy=POLICY, config=CONFIG, clock=clock or (lambda: 101.0))


def observe(runtime):
    robot = runtime.grasp()
    return robot, robot.get_observation(required=("head_rgb",), timeout_s=5)


class RuntimeTests(unittest.TestCase):
    """Exiting a live session stops the robot; honest unconfirmed evidence surfaces."""

    def test_enter_and_grasp(self):
        with self.assertRaises(StopUnconfirmed), build() as runtime:
            robot = runtime.grasp()
            self.assertEqual(runtime.session_id, robot.session_id)
            self.assertEqual(runtime.mode, "live")
            state = robot.get_state(timeout_s=5)
            self.assertEqual(state.health, "OK")
            self.assertEqual(state.grippers["left"].contact, "UNKNOWN")

    def test_joint_trajectory_moves_point_by_point(self):
        connection = FakeX1(make_round())
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=10)
            path = JointTrajectory("left", (JointPoint(0, LEFT_POSITIONS), JointPoint(1, TARGET),
                                            JointPoint(2, shift(LEFT_POSITIONS, 0.1))))
            self.assertTrue(robot.arm.validate_trajectory(path, context=ctx).valid)
            result = robot.arm.execute_trajectory(path, context=ctx)
            self.assertEqual(result.status, "SUCCEEDED")
            self.assertEqual(result.last_confirmed_index, 2)
            self.assertEqual(connection.calls.count("move_joint:left"), 2)
            self.assertEqual(result.state.positions_rad, shift(LEFT_POSITIONS, 0.1))

    def test_stop_during_first_segment_prevents_second_command(self):
        connection = FakeX1(make_round())
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=10)
            path = JointTrajectory("left", (JointPoint(0, LEFT_POSITIONS), JointPoint(1, TARGET),
                                            JointPoint(2, shift(LEFT_POSITIONS, 0.1))))
            connection.command_hook.side_effect = lambda *_: runtime.stop(reason="operator_stop")
            result = robot.arm.execute_trajectory(path, context=ctx)
            self.assertEqual(result.status, "UNKNOWN")
            self.assertEqual(runtime.phase, "stopped")
            # Drain the single SDK worker before closing the fake connection.
            runtime._pool.submit(lambda: None).result(timeout=1)
            self.assertEqual(connection.calls.count("move_joint:left"), 1)

    def test_cartesian_trajectory_uses_ik(self):
        connection = FakeX1(make_round())
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=10)
            start = Pose((0.5, 0.1, 0.9), (0, 0, 0, 1))
            end = Pose((0.55, 0.1, 0.9), (0, 0, 0, 1))
            path = CartesianTrajectory("right", (CartesianPoint(0, start), CartesianPoint(2, end)))
            self.assertTrue(robot.arm.validate_trajectory(path, context=ctx).valid)
            result = robot.arm.execute_trajectory(path, context=ctx)
            self.assertEqual(result.status, "SUCCEEDED")
            self.assertEqual(connection.calls.count("move_joint:right"), 1)

    def test_missing_arrival_polls_until_deadline_and_stops(self):
        long_limits = SupervisionLimits(
            heartbeat_s=.01, lease_timeout_s=10, sample_s=.01, feedback_timeout_s=10,
            stop_timeout_s=.3, io_timeout_s=.5,
        )
        connection = FakeX1(make_round())
        connection.moves = False  # the robot reports it never reached the target
        connection.command_hook.side_effect = lambda *args: connection.now.__setitem__(0, 106.1)
        with self.assertRaises(StopUnconfirmed), build(
            connection, clock=lambda: connection.now[0], limits=long_limits,
        ) as runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=5)
            path = JointTrajectory("left", (JointPoint(0, LEFT_POSITIONS), JointPoint(1, TARGET)))
            result = robot.arm.execute_trajectory(path, context=ctx)
            self.assertEqual(result.status, "UNKNOWN")
            self.assertEqual(result.error.code, "deadline")
            self.assertIsNone(result.last_confirmed_index)
            runtime.wait_for_stop(2)
            self.assertEqual(runtime.motion_state, "FAULT")

    def test_deadline_mid_trajectory_is_unknown(self):
        long_limits = SupervisionLimits(
            heartbeat_s=.01, lease_timeout_s=10, sample_s=.01, feedback_timeout_s=10,
            stop_timeout_s=.3, io_timeout_s=.5,
        )
        connection = FakeX1(make_round())
        connection.command_hook.side_effect = lambda *args: connection.now.__setitem__(0, 106.1)
        with self.assertRaises(StopUnconfirmed), build(
            connection, clock=lambda: connection.now[0], limits=long_limits,
        ) as runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=5)
            path = JointTrajectory("left", (JointPoint(0, LEFT_POSITIONS), JointPoint(1, TARGET),
                                            JointPoint(2, shift(LEFT_POSITIONS, 0.1))))
            result = robot.arm.execute_trajectory(path, context=ctx)
            self.assertEqual(result.status, "UNKNOWN")
            self.assertEqual(result.error.code, "deadline")

    def test_device_commands(self):
        connection = FakeX1(make_round())
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot, _ = observe(runtime)

            def fresh():
                obs = robot.get_observation(required=("head_rgb",), timeout_s=5)
                return robot.create_action_context(observation_id=obs.observation_id, timeout_s=10)

            self.assertEqual(robot.gripper.open("left", 0.3, context=fresh()).status, "SUCCEEDED")
            opened = robot.gripper.open("left", 0.3, context=fresh())
            self.assertEqual(opened.status, "SUCCEEDED")
            self.assertEqual(opened.state.opening_rad, 0.3)
            lift = robot.lift.move_to(0.9, context=fresh())
            self.assertEqual(lift.status, "SUCCEEDED")
            self.assertEqual(lift.state.height_m, 0.9)
            head = robot.head.move_to(yaw_rad=0.1, pitch_rad=-0.2, context=fresh())
            self.assertEqual(head.status, "SUCCEEDED")
            base = robot.base.move(0.5, context=fresh())
            self.assertEqual(base.status, "SUCCEEDED")
            self.assertAlmostEqual(base.state.odometry[0], 1.0)
            closed = robot.gripper.close("right", context=fresh())
            self.assertEqual(closed.state.opening_rad, 0.2)

    def test_relative_move_without_odometry_reports_sdk_completion_only(self):
        connection = FakeX1(make_round(odom=None))
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=1)
            result = robot.base.move(0.5, context=ctx)
            self.assertEqual(result.status, "SUCCEEDED")
            self.assertIsNone(result.state.odometry)
            self.assertIn("odometry missing", runtime.latest_sample.warnings)
            self.assertEqual(connection.calls.count("move_base"), 1)
            self.assertNotIn("stop:base", connection.calls)

    def test_split_base_reads_limits_rounds_during_base_motion(self):
        connection = FakeX1(make_round())
        split = replace(LIVE_LIMITS, split_base_reads=True)
        runtime = X1Runtime(connection, pinch_pose=synthetic_pinch, ik=fake_ik,
                            adapter_limits=split, supervision_limits=LIMITS,
                            policy=POLICY, config=CONFIG, clock=lambda: 101.0)
        with self.assertRaises(StopUnconfirmed), runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=1)
            result = robot.base.move(0.5, context=ctx)
            self.assertEqual(result.status, "SUCCEEDED")
        rounds = [c for c in connection.calls if c.startswith("read_state")]
        self.assertIn("read_state:['odom', 'start']", rounds)
        self.assertIn("read_state", rounds)  # the first chassis round is full

    def test_base_uses_start_heading_and_wraps_yaw(self):
        connection = FakeX1(make_round())
        connection.round_data["odom"]["msg"] = odom_msg(z_quat=sin(pi / 4), w_quat=cos(pi / 4))
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=1)
            move = robot.base.move(-0.3, context=ctx)
            self.assertEqual(move.status, "SUCCEEDED")
            self.assertAlmostEqual(move.state.odometry[0], 0.5)
            self.assertAlmostEqual(move.state.odometry[1], -0.3)
            obs = robot.get_observation(required=(), timeout_s=1)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=1)
            turn = robot.base.rotate(0.75 * pi, context=ctx)
            self.assertEqual(turn.status, "SUCCEEDED")
            self.assertAlmostEqual(turn.state.odometry[2], -0.75 * pi)

    def test_base_waits_for_measured_arrival_without_resending(self):
        connection = FakeX1(make_round())
        connection.moves = False

        def advance(_):
            connection.round_data["odom"]["msg"] = odom_msg(x=0.999)

        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=1)
            with patch("robot.x1_runtime.sleep", side_effect=advance) as wait:
                result = robot.base.move(0.5, context=ctx)
            self.assertEqual(result.status, "SUCCEEDED")
            self.assertEqual(wait.call_count, 1)
            self.assertEqual(connection.calls.count("move_base"), 1)
            self.assertEqual(result.state.odometry[0], 0.999)

    def test_base_misses_deadline_if_odometry_does_not_reach_target(self):
        for cmd, amount, odom in (
            ("move", 0.5, odom_msg()), ("rotate", 0.3, odom_msg()),
            ("move", 0.001, odom_msg()), ("rotate", -0.001, odom_msg()),
            ("rotate", 2 * pi, odom_msg()), ("move", 0.5, odom_msg(x=1, y=0.2)),
            ("move", 0.5, odom_msg(x=1, z_quat=sin(0.1), w_quat=cos(0.1))),
        ):
            with self.subTest(cmd=cmd, amount=amount, odom=odom):
                self.assert_base_timeout(cmd, amount, odom)

    def assert_base_timeout(self, cmd, amount, odom):
        connection = FakeX1(make_round())
        connection.moves = False
        connection.command_hook.side_effect = lambda *_: connection.round_data["odom"].update(msg=odom)

        def advance(seconds):
            connection.now[0] += seconds

        with self.assertRaises(StopUnconfirmed), build(connection, clock=lambda: connection.now[0]) as runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=0.5)
            with patch("robot.x1_runtime.sleep", side_effect=advance):
                result = getattr(robot.base, cmd)(amount, context=ctx)
            self.assertEqual(result.status, "UNKNOWN")
            self.assertIsNone(result.state)
            self.assertIsNotNone(runtime.wait_for_stop(2))
            self.assertEqual(connection.calls.count("move_base"), 1)
            self.assertIn("stop:base", connection.calls)

    def test_base_tolerates_transient_odometry_gap_without_resending(self):
        connection = FakeX1(make_round())
        connection.moves = False
        odom = connection.round_data["odom"]
        connection.command_hook.side_effect = lambda *_: connection.round_data.pop("odom")

        def restore(_):
            odom["msg"] = odom_msg(x=1.0)
            connection.round_data["odom"] = odom

        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=1)
            with patch("robot.x1_runtime.sleep", side_effect=restore):
                result = robot.base.move(0.5, context=ctx)
            self.assertEqual(result.status, "SUCCEEDED")
            self.assertEqual(connection.calls.count("move_base"), 1)
            self.assertNotIn("stop:base", connection.calls)

    def test_observation_frames_and_warnings(self):
        connection = FakeX1(make_round())
        del connection.frames["left_wrist_rgb"]
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot = runtime.grasp()
            obs = robot.get_observation(required=("head_rgb", "head_depth"),
                                        optional=("left_wrist_rgb",), timeout_s=5)
            self.assertEqual(set(obs.frames), {"head_rgb", "head_depth"})
            self.assertEqual(obs.warnings, ("missing:left_wrist_rgb",))
            self.assertTrue(robot.confirms_observation(obs.observation_id))

    def test_required_frame_missing_raises(self):
        connection = FakeX1(make_round())
        del connection.frames["head_rgb"]
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot = runtime.grasp()
            with self.assertRaisesRegex(ObservationError, "head_rgb"):
                robot.get_observation(required=("head_rgb",), timeout_s=5)

    def test_full_staged_flow(self):
        connection = FakeX1(make_round())
        with build(connection) as runtime:
            robot, obs = observe(runtime)
            ctx = robot.create_action_context(observation_id=obs.observation_id, timeout_s=10)
            path = JointTrajectory("left", (JointPoint(0, LEFT_POSITIONS), JointPoint(1, TARGET)))
            self.assertEqual(robot.arm.execute_trajectory(path, context=ctx).status, "SUCCEEDED")
            # A fresh capture verifies the hold before the handoff is bound.
            hold_obs = robot.get_observation(required=("head_rgb",), timeout_s=5)
            runtime.handoff(arm="left", handoff_id="h1", observation_id=hold_obs.observation_id)
            runtime.pause()
            runtime.resume()
            runtime.reset()
            runtime.finish()
            self.assertEqual(runtime.phase, "finished")
        self.assertFalse(any(c.startswith("stop:") for c in connection.calls))
        self.assertIn("release", connection.calls)

    def test_handoff_blocks_measured_hold(self):
        round_data = make_round()
        execution = status_msg()["execution"]
        round_data["start"]["msg"] = status_msg(
            execution={**execution, "is_holding_object": False})
        connection = FakeX1(round_data)
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            _robot, obs = observe(runtime)
            with self.assertRaisesRegex(RobotError, "unverified_hold"):
                runtime.handoff(arm="left", handoff_id="h1", observation_id=obs.observation_id)

    def test_view_stop_reports_unconfirmed(self):
        connection = FakeX1(make_round())
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot = runtime.grasp()
            with self.assertRaises(StopUnconfirmed):
                robot.stop()
            self.assertEqual(runtime.motion_state, "FAULT")
            self.assertTrue(sum(c.startswith("stop:") for c in connection.calls) >= 7)

    def test_base_stop_escalates_when_unconfirmed(self):
        connection = FakeX1(make_round())
        with self.assertRaises(StopUnconfirmed), build(connection) as runtime:
            robot = runtime.grasp()
            result = robot.base.stop()
            self.assertEqual(result.scope, "base")
            self.assertFalse(result.confirmed)
            self.assertIn("stop:base", connection.calls)
            self.assertEqual(runtime.motion_state, "FAULT")


class ConfigTests(unittest.TestCase):
    def test_base_tolerances(self):
        for value in (True, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                replace(CONFIG, base_position_tolerance_m=value)
            with self.assertRaises(ValueError):
                replace(CONFIG, base_heading_tolerance_rad=value)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            X1RuntimeConfig(calibration_id="", arrival_tolerance_rad=0.01,
                            closed_opening_rad=0.2)
        with self.assertRaises(ValueError):
            X1RuntimeConfig(calibration_id="site", arrival_tolerance_rad=-1,
                            closed_opening_rad=0.2)


if __name__ == "__main__":
    unittest.main()
