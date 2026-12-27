"""Offline behavior at the phase, observation and dispatch boundaries."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from math import pi
from threading import Event

from robot.control import ControlManager
from robot.errors import ObservationError, RobotError, StopUnconfirmed
from robot.fixtures import sample_feedback
from robot.interfaces import ArmRobot
from robot.mock import MockRobot
from robot.results import Device
from robot.trajectory import (
    CartesianPoint,
    CartesianTrajectory,
    JointPoint,
    JointTrajectory,
)
from robot.types import ActionContext, Arm


def request(view: ArmRobot, timeout: float = 10) -> ActionContext:
    obs = view.get_observation(required=(), timeout_s=1)
    return view.create_action_context(observation_id=obs.observation_id, timeout_s=timeout,
                                      capture_seq=obs.capture_seq)


def path(view: ArmRobot, arm: Arm = "left") -> JointTrajectory:
    start = view.arm.get_state(arm).positions_rad
    return JointTrajectory(arm, (JointPoint(0, start), JointPoint(1, (1, 2, 3, 4, 5, 6))))


class AuthorityTests(unittest.TestCase):
    def test_dispatch_requires_stationary_feedback_before_closing(self) -> None:
        state = sample_feedback("preflight")
        for feedback in (
            replace(state, base=replace(state.base, is_moving=True)),
            replace(state, base=replace(state.base, is_navigating=None)),
            replace(state, lift=replace(state.lift, is_moving=None)),
            sample_feedback("preflight", holding="left"),
        ):
            calls: list[ActionContext] = []
            g = MockRobot(feedback, on_dispatch=calls.append).grasp()
            with self.subTest(feedback=feedback):
                self.assertEqual(g.gripper.close("left", context=request(g)).status, "REJECTED")
                self.assertEqual(calls, [])

    def test_capture_identity_and_failed_capture(self) -> None:
        g = MockRobot().grasp()
        obs = g.get_observation(required=("head_rgb",), optional=("lidar",), timeout_s=1)
        self.assertEqual(obs.warnings, ("missing:lidar",))
        self.assertEqual(obs.frames["head_rgb"].shape, (2, 2, 3))
        self.assertGreater(g.get_state(timeout_s=1).sample_seq, obs.state.sample_seq)
        with self.assertRaises(ObservationError):
            g.get_observation(required=("lidar",), timeout_s=1)
        with self.assertRaises(ObservationError):
            g.get_observation(required=("head_rgb",), optional=("head_rgb",), timeout_s=1)
        self.assertEqual(g.observation_id, obs.observation_id)
        with self.assertRaises(RobotError):
            g.create_action_context(observation_id=obs.observation_id, capture_seq=0, timeout_s=1)
        with self.assertRaises(ValueError):
            g.create_action_context(observation_id=obs.observation_id, timeout_s=float("nan"))
        ctx = g.create_action_context(observation_id=obs.observation_id, timeout_s=1)
        g.get_observation(required=(), timeout_s=1)
        self.assertEqual(g.lift.move_to(1, context=ctx).status, "REJECTED")

    def test_only_issued_requests_are_accepted_once(self) -> None:
        g = MockRobot().grasp()
        ctx = request(g)
        other = MockRobot().grasp()
        for forged in (replace(ctx), replace(ctx, deadline=ctx.deadline + 10), request(other)):
            self.assertEqual(g.gripper.close("left", context=forged).status, "REJECTED")
        self.assertEqual(g.gripper.close("left", context=ctx).status, "SUCCEEDED")
        self.assertEqual(g.gripper.open("left", 1, context=ctx).status, "REJECTED")
        with self.assertRaises(RobotError):
            g.create_action_context(observation_id=ctx.observation_id, timeout_s=1)
        self.assertEqual(g.gripper.get_state("left").contact, "CANDIDATE")
        self.assertEqual(g.gripper.open("left", 0.7, context=request(g)).status, "SUCCEEDED")
        self.assertEqual(g.gripper.get_state("left").opening_rad, 0.7)

    def test_transfer_requires_latest_frame_and_contact(self) -> None:
        rt = MockRobot()
        g = rt.grasp()
        old = request(g)
        with self.assertRaises(RobotError):
            rt.handoff(arm="left", handoff_id="h", observation_id=old.observation_id)
        g.gripper.close("left", context=old)
        with self.assertRaises(RobotError):
            rt.handoff(arm="left", handoff_id="h", observation_id=old.observation_id)
        obs = request(g)
        with self.assertRaises(RobotError):
            rt.handoff(arm="right", handoff_id="h", observation_id=obs.observation_id)
        self.assertEqual(rt.phase, "grasp")

    def test_pause_resume_revokes_views_and_cached_devices(self) -> None:
        rt = MockRobot(sample_feedback("demo", holding="right"))
        g = rt.grasp()
        cached = g.base
        old = request(g)
        pour = rt.handoff(arm="right", handoff_id="h", observation_id=old.observation_id)
        self.assertEqual(cached.move(1, context=old).status, "REJECTED")
        self.assertFalse(hasattr(pour.base, "move"))
        self.assertFalse(hasattr(pour.gripper, "open"))
        self.assertFalse(hasattr(pour, "transfer"))
        ctx = request(pour)
        right_path = path(pour, "right")
        wrong = pour.arm.execute_trajectory(path(pour), context=ctx)
        self.assertEqual(wrong.status, "REJECTED")
        self.assertEqual(pour.arm.execute_trajectory(right_path, context=ctx).status, "REJECTED")
        ctx = request(pour)
        paused = rt.pause()
        self.assertFalse(hasattr(paused, "create_action_context"))
        self.assertFalse(hasattr(paused.arm, "execute_trajectory"))
        self.assertEqual(paused.get_observation(required=(), timeout_s=1).session_id, g.session_id)
        with self.assertRaises(RobotError):
            pour.get_observation(required=(), timeout_s=1)
        resumed = rt.resume()
        self.assertEqual((resumed.session_id, resumed.handoff_id), ("demo", "h"))
        new = request(resumed)
        self.assertGreater(new.epoch, ctx.epoch)
        self.assertEqual(pour.arm.execute_trajectory(right_path, context=new).status, "REJECTED")
        self.assertEqual(resumed.arm.execute_trajectory(right_path, context=ctx).status, "REJECTED")
        self.assertEqual(resumed.arm.execute_trajectory(right_path, context=new).status, "SUCCEEDED")
        rt.pause()
        reset = rt.reset()
        with self.assertRaises(RobotError):
            resumed.stop()
        self.assertEqual(reset.handoff_id, "h")
        with self.assertRaises(RobotError):
            rt.finish()
        reset.gripper.open("right", 0.8, context=request(reset))
        rt.finish()
        self.assertEqual(rt.phase, "finished")
        with self.assertRaises(RobotError):
            reset.get_state(timeout_s=1)
        with self.assertRaises(RobotError):
            rt.grasp()

    def test_manager_rejects_skips_and_late_publication(self) -> None:
        control = ControlManager("s")
        grant = control.grant
        with self.assertRaises(RobotError):
            control.transfer(grant, "reset")
        frame, _ = control.publish(grant)
        p = control.transfer(grant, "pour", handoff_id="h", arm="left", observation_id=frame)
        with self.assertRaises(RobotError):
            control.publish(grant)
        with self.assertRaises(RobotError):
            control.transfer(p, "reset", handoff_id="another")
        paused = control.transfer(p, "paused")
        with self.assertRaises(RobotError):
            control.issue(paused, observation_id=frame, timeout_s=1)


class DeviceTests(unittest.TestCase):
    def test_preflight_and_execution(self) -> None:
        g = MockRobot().grasp()
        trajectory = path(g)
        ctx = request(g)
        self.assertTrue(g.arm.validate_trajectory(trajectory, context=ctx).valid)
        self.assertEqual(g.arm.get_state("left").positions_rad[0], 0)
        result = g.arm.execute_trajectory(trajectory, context=ctx)
        self.assertEqual((result.status, result.last_confirmed_index), ("SUCCEEDED", 1))
        self.assertEqual(g.arm.get_state("left").positions_rad, trajectory.points[-1].positions_rad)
        stale_start = request(g)
        self.assertFalse(g.arm.validate_trajectory(trajectory, context=stale_start).valid)
        self.assertEqual(g.arm.execute_trajectory(trajectory, context=stale_start).status, "REJECTED")
        self.assertEqual(g.arm.execute_trajectory(path(g), context=stale_start).status, "REJECTED")

    def test_cannot_handoff_while_tilted(self) -> None:
        rt = MockRobot(sample_feedback("demo", holding="left"))
        frame = request(rt.grasp()).observation_id
        p = rt.handoff(arm="left", handoff_id="h", observation_id=frame)
        start = p.arm.get_state("left").tcp_pose
        end = replace(start, quaternion_xyzw=(1, 0, 0, 0))
        tilt = CartesianTrajectory("left", (CartesianPoint(0, start), CartesianPoint(1, end)))
        self.assertEqual(p.arm.execute_trajectory(tilt, context=request(p)).status, "SUCCEEDED")
        self.assertEqual(p.arm.get_state("left").tcp_pose, end)
        with self.assertRaises(RobotError):
            rt.reset()
        with self.assertRaises(RobotError):
            rt.pause()
        self.assertEqual(rt.phase, "pour")

    def test_lift_translates_both_tools_without_changing_joints(self) -> None:
        g = MockRobot().grasp()
        start = g.get_state(timeout_s=1)
        for height in (.40, .50, .40):
            self.assertEqual(g.lift.move_to(height, context=request(g)).status, "SUCCEEDED")
            for side, arm in start.arms.items():
                current = g.arm.get_state(side)
                self.assertEqual(current.positions_rad, arm.positions_rad)
                self.assertEqual(current.tcp_pose.quaternion_xyzw, arm.tcp_pose.quaternion_xyzw)
                x, y, z = arm.tcp_pose.position_m
                self.assertEqual(current.tcp_pose.position_m[:2], (x, y))
                self.assertAlmostEqual(current.tcp_pose.position_m[2], z + height - start.lift.height_m)

    def test_head_lift_base_and_scope(self) -> None:
        rt = MockRobot()
        g = rt.grasp()
        g.head.move_to(yaw_rad=1, pitch_rad=-0.2, context=request(g))
        g.lift.move_to(0.5, context=request(g))
        g.base.rotate(pi / 2, context=request(g))
        g.base.move(-0.25, context=request(g))
        self.assertEqual(g.head.get_state().pitch_rad, -0.2)
        self.assertEqual(g.lift.get_state().height_m, 0.5)
        odom = g.base.get_state().odometry
        assert odom is not None
        self.assertAlmostEqual(odom[0], 0)
        self.assertAlmostEqual(odom[1], -0.25)
        self.assertEqual(g.base.stop().scope, "base")
        self.assertEqual(rt.phase, "grasp")
        self.assertEqual(g.head.move_to(yaw_rad=float("nan"), pitch_rad=0,
                                        context=request(g)).status, "REJECTED")
        self.assertEqual(g.head.get_state().yaw_rad, 1)

    def test_deadline_before_and_after_dispatch(self) -> None:
        now = [1.0]
        rt = MockRobot(clock=lambda: now[0], on_dispatch=lambda _: now.append(1.0))
        g = rt.grasp()
        ctx = request(g, 0.5)
        self.assertFalse(g.arm.validate_trajectory(path(g), context=ctx).valid)
        now[0] = 2
        self.assertEqual(g.base.move(1, context=ctx).status, "REJECTED")
        self.assertEqual(len(now), 1)
        rt = MockRobot(clock=lambda: now[0], on_dispatch=lambda _: now.__setitem__(0, 100))
        g = rt.grasp()
        self.assertEqual(g.base.move(1, context=request(g)).status, "UNKNOWN")
        self.assertEqual(rt.phase, "stopped")
        self.assertEqual(rt.motion_state, "FAULT")

    def test_inflight_stop_is_independent_and_idempotent(self) -> None:
        started, release = Event(), Event()

        def pending(_: ActionContext) -> None:
            started.set()
            release.wait(3)

        rt = MockRobot(on_dispatch=pending)
        g = rt.grasp()
        first = request(g)
        second = g.create_action_context(observation_id=first.observation_id, timeout_s=1)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(g.base.move, 1, context=first)
            try:
                self.assertTrue(started.wait(2))
                self.assertEqual(rt.motion_state, "EXECUTING")
                self.assertTrue(g.base.get_state().is_moving)
                self.assertFalse(g.lift.get_state().is_moving)
                busy = g.lift.move_to(1, context=second)
                self.assertEqual(busy.status, "REJECTED")
                self.assertEqual(busy.error.code if busy.error else None, "busy")
                result = rt.stop(reason="cancel")
                self.assertTrue(result.confirmed)
                self.assertEqual(result.request_id, first.request_id)
                self.assertIs(rt.stop(reason="again"), result)
            finally:
                release.set()
            self.assertEqual(future.result(timeout=1).status, "INTERRUPTED")
        self.assertEqual(rt.phase, "stopped")
        with self.assertRaises(RobotError):
            request(g)

    def test_base_stop_does_not_commit_pending_target(self) -> None:
        def cancel(_: ActionContext) -> None:
            self.assertTrue(g.base.stop().confirmed)

        rt = MockRobot(on_dispatch=cancel)
        g = rt.grasp()
        result = g.base.move(1, context=request(g))
        self.assertEqual(result.status, "INTERRUPTED")
        self.assertEqual(g.base.get_state().odometry, (0, 0, 0))
        self.assertFalse(g.base.get_state().is_moving)
        self.assertEqual(rt.phase, "grasp")

    def test_unconfirmed_stop_and_lost_acknowledgement(self) -> None:
        unknown: tuple[Device, ...] = ("right_arm",)
        rt = MockRobot(unconfirmed=unknown)
        with self.assertRaises(StopUnconfirmed):
            rt.grasp().stop()
        self.assertEqual(rt.motion_state, "FAULT")
        result = rt.stop(reason="again")
        self.assertFalse(result.confirmed)
        self.assertIsNone(result.devices["right_arm"].confirmed)

        def fail(_: ActionContext) -> None:
            raise TimeoutError("no ack")

        rt = MockRobot(on_dispatch=fail)
        g = rt.grasp()
        self.assertEqual(g.base.move(1, context=request(g)).status, "UNKNOWN")
        self.assertEqual(rt.phase, "stopped")
