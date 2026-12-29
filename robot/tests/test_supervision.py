"""Offline fault injection. No SDK imports, hardware, sockets or calibration."""

import unittest
from collections import Counter
from collections.abc import Collection
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from time import sleep
from typing import get_args
from unittest.mock import Mock, patch

from robot.control import ControlManager
from robot.errors import ConnectionLost, RobotError, RobotTimeout, StopUnconfirmed
from robot.feedback import RobotFeedback
from robot.fixtures import sample_feedback
from robot.results import Device, DeviceStop, Failure
from robot.stopping import collect_stop
from robot.supervision import SupervisedSession, SupervisionLimits, SupervisionPolicy
from robot.types import ActionContext

LIMITS = SupervisionLimits(
    heartbeat_s=.01, lease_timeout_s=2, sample_s=.01, feedback_timeout_s=3,
    stop_timeout_s=.3, io_timeout_s=.5,
)


class FakeSDK:
    """Independent signals let tests block one RPC without stalling other channels."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.devices: list[Device] = []
        self.device_rounds: list[Collection[str] | None] = []
        self.pulse = Mock()
        self.claim = Mock()
        self.release_lease = Mock()
        self.stopping = Event()
        self.sample = 0
        self.state = sample_feedback("pending")
        self.sample_hook = Mock()
        self.stop_hook = Mock(return_value=DeviceStop(True, True))

    def connect(self, session_id: str, timeout_s: float) -> None:
        self.calls.append("connect")
        self.state = replace(self.state, session_id=session_id)

    def feedback(self, timeout_s: float, devices=None) -> RobotFeedback:
        self.sample_hook()
        self.sample += 1
        self.device_rounds.append(devices)
        return replace(self.state, sample_seq=self.sample)

    def acquire(self, timeout_s: float) -> None:
        self.calls.append("acquire")
        self.claim()

    def heartbeat(self, timeout_s: float) -> None:
        self.pulse()

    def stop_device(self, device: Device, timeout_s: float) -> DeviceStop:
        self.devices.append(device)
        self.stopping.set()
        return self.stop_hook(device, timeout_s)

    def release(self, timeout_s: float) -> None:
        self.calls.append("release")
        self.release_lease()

    def close(self, timeout_s: float) -> None:
        self.calls.append("close")


def reserve(control: ControlManager, timeout_s: float = 10) -> ActionContext:
    grant = control.grant
    frame, seq = control.publish(grant)
    ctx = control.issue(grant, observation_id=frame, capture_seq=seq, timeout_s=timeout_s)
    if error := control.check(grant, ctx, "left_arm", submit=True):
        raise AssertionError(error)
    return ctx


class SupervisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 0.
        self.sdk = FakeSDK()
        self.session = SupervisedSession(self.sdk, LIMITS, clock=lambda: self.now)

    def test_limits(self) -> None:
        for changes in ({"stop_timeout_s": 0}, {"sample_s": 3}, {"heartbeat_s": 2},
                        {"io_timeout_s": float("nan")}, {"feedback_timeout_s": float("inf")}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(LIMITS, **changes)

    def test_read_only_does_not_acquire_or_stop(self) -> None:
        with self.session as session:
            self.assertTrue(session.preflight().empty_grippers)
            with self.assertRaises(RobotError):
                session.stop(reason="no_owner")
        self.assertEqual(self.sdk.calls, ["connect", "close"])
        self.assertFalse(self.sdk.devices)
        with self.assertRaises(RobotError), self.session:
            self.fail("must not reconnect")

    def test_foreground_sample_cannot_overtake_monitor_feedback(self) -> None:
        entered, finish = Event(), Event()
        with self.session as session, ThreadPoolExecutor(max_workers=1) as pool:
            def blocked():
                entered.set()
                finish.wait(1.)

            self.sdk.sample_hook.side_effect = blocked
            pending = pool.submit(session._sample)
            try:
                self.assertTrue(entered.wait(.5))
                with self.assertRaisesRegex(RobotTimeout, "feedback_timeout"):
                    session.sample(.01)
            finally:
                finish.set()
            pending.result(timeout=1.)
            self.assertEqual(session.sample(.1).sample_seq, self.sdk.sample)

    def test_bad_initial_feedback_closes_without_claim(self) -> None:
        self.sdk.state = replace(self.sdk.state, base=replace(self.sdk.state.base, is_moving=None))
        with self.assertRaisesRegex(RobotError, "initial_state"), self.session:
            self.fail("should fail preflight")
        self.assertEqual(self.sdk.calls, ["connect", "close"])

    def test_conflict_never_releases_another_owners_lease(self) -> None:
        self.sdk.claim.side_effect = ConnectionLost("busy")
        with self.session as session:
            with self.assertRaisesRegex(ConnectionLost, "busy"):
                session.acquire()
            with self.assertRaises(RobotError):
                session.acquire()
        self.assertEqual(self.sdk.calls, ["connect", "acquire", "close"])
        self.assertFalse(self.sdk.devices)

    def test_post_acquisition_failure_preserves_cause_and_cleans_up_once(self) -> None:
        self.sdk.pulse.side_effect = ConnectionLost("missing_owner")
        self.sdk.release_lease.side_effect = OSError("release failed")
        with self.assertRaisesRegex(ConnectionLost, "missing_owner"), self.session as session:
            session.acquire()
        self.assertEqual(self.sdk.calls, ["connect", "acquire", "release", "close"])
        self.assertCountEqual(self.sdk.devices, get_args(Device))
        self.assertIsInstance(self.session.cleanup_errors[0], OSError)
        self.assertEqual(self.session.motion_state, "FAULT")

    def test_normal_completion_releases_without_stop(self) -> None:
        with self.session as session:
            control = session.acquire()
            ctx = reserve(control)
            result: Future[int] = Future()
            result.set_result(42)
            self.assertEqual(session.run_step(ctx, lambda: result), 42)
            self.assertEqual(control.active_device, "left_arm")
            control.complete(ctx)
            self.assertIsNone(control.active_device)
            with self.assertRaises(RobotError):
                session.run_step(ctx, lambda: result)
            frame, _ = control.publish(control.grant)
            control.transfer(control.grant, "pour", handoff_id="h", arm="left", observation_id=frame)
            control.transfer(control.grant, "reset")
            control.transfer(control.grant, "finished")
        self.assertEqual(self.sdk.calls, ["connect", "acquire", "release", "close"])
        self.assertFalse(self.sdk.devices)

    def test_background_lease_failure_during_idle_revokes_immediately(self) -> None:
        with self.session as session:
            control = session.acquire()
            old = control.grant
            self.sdk.pulse.side_effect = OSError("no response")
            notification = session.wait_for_stop(2)
            self.assertIsNotNone(notification)
            with self.assertRaises(RobotError):
                control.publish(old)
            result = session.stop(reason="later")
            self.assertIs(result, notification)
            self.assertEqual(result.reason, "lease_failed")
            self.assertTrue(result.confirmed)
            self.assertEqual(control.motion_state, "FAULT")
        self.sdk.claim.assert_called_once()

    def test_watchdog_survives_blocked_heartbeat(self) -> None:
        entered, unblock = Event(), Event()

        def blocked() -> None:
            entered.set()
            unblock.wait(3)

        with self.session as session:
            session.acquire()
            self.sdk.pulse.side_effect = blocked
            try:
                self.assertTrue(entered.wait(2))
                self.now = 2
                self.assertTrue(self.sdk.stopping.wait(2))
                self.assertEqual(session.stop(reason="later").reason, "lease_expired")
            finally:
                unblock.set()

    def test_blocked_feedback_does_not_block_heartbeats_or_watchdog(self) -> None:
        entered, unblock, renewed = Event(), Event(), Event()

        def blocked() -> None:
            entered.set()
            unblock.wait(3)

        limits = replace(LIMITS, lease_timeout_s=5)
        with SupervisedSession(self.sdk, limits, clock=lambda: self.now) as session:
            session.acquire()
            self.sdk.sample_hook.side_effect = blocked
            try:
                self.assertTrue(entered.wait(2))
                self.now = 1.5
                self.sdk.pulse.side_effect = renewed.set
                self.assertTrue(renewed.wait(2))
                self.now = 3
                self.assertTrue(self.sdk.stopping.wait(2))
                self.assertEqual(session.stop(reason="later").reason, "feedback_expired")
            finally:
                unblock.set()

    def test_feedback_stale_on_one_device(self) -> None:
        with self.session as session:
            session.acquire()
            self.sdk.state = replace(self.sdk.state, head=replace(self.sdk.state.head, sampled_at_s=-4))
            self.assertTrue(self.sdk.stopping.wait(2))
            self.assertEqual(session.stop(reason="later").reason, "feedback_expired")

    def test_pause_still_supervises_the_gripper(self) -> None:
        with self.session as session:
            control = session.acquire()
            frame, _ = control.publish(control.grant)
            control.transfer(control.grant, "pour", handoff_id="h", arm="left", observation_id=frame)
            control.transfer(control.grant, "paused")
            self.assertTrue(self.sdk.stopping.wait(2))
            self.assertEqual(session.stop(reason="later").reason, "hold_lost")

    def test_revocation_during_validation_blocks_submission(self) -> None:
        enqueue = Mock()
        with self.session as session:
            control = session.acquire()
            ctx = reserve(control)
            stopped = session.stop(reason="operator")
            self.assertEqual(stopped.request_id, ctx.request_id)
            with self.assertRaises(RobotError):
                session.run_step(ctx, enqueue)
            enqueue.assert_not_called()
            self.assertIsNone(control.active_device)

    def test_deadline_rechecked_at_submission(self) -> None:
        with self.session as session:
            control = session.acquire()
            ctx = reserve(control, timeout_s=.5)
            enqueue = Mock()
            with control.lock:
                self.now = .5
                with self.assertRaisesRegex(RobotTimeout, "action_timeout"):
                    session.run_step(ctx, enqueue)
            enqueue.assert_not_called()
            self.assertEqual(session.stop(reason="late").request_id, ctx.request_id)
            self.assertEqual(control.motion_state, "FAULT")

    def test_blocked_motion_is_interrupted_and_late_completion_cannot_restart(self) -> None:
        sent = Event()
        blocked: Future[int] = Future()

        def enqueue() -> Future[int]:
            sent.set()
            return blocked

        with self.session as session, ThreadPoolExecutor(max_workers=3) as pool:
            control = session.acquire()
            ctx = reserve(control)
            motion = pool.submit(session.run_step, ctx, enqueue)
            self.assertTrue(sent.wait(2))
            another = Mock()
            with self.assertRaises(RobotError):
                session.run_step(ctx, another)
            stops = [pool.submit(session.stop, reason=why) for why in ("operator", "task")]
            first = stops[0].result(timeout=2)
            self.assertIs(first, stops[1].result(timeout=2))
            with self.assertRaisesRegex(RobotError, "interrupted"):
                motion.result(timeout=2)
            self.assertEqual(first.request_id, ctx.request_id)
            self.assertFalse(blocked.done())
            blocked.set_result(1)
            control.complete(ctx)
            with self.assertRaises(RobotError):
                session.run_step(ctx, another)
            another.assert_not_called()
            self.assertEqual(control.grant.phase, "stopped")
            self.assertIs(first, session.stop_result)
        self.assertEqual(Counter(self.sdk.devices), Counter(get_args(Device)))

    def test_unexpected_other_arm_motion_stops_blocked_step(self) -> None:
        def enqueue() -> Future[None]:
            state = self.sdk.state
            self.sdk.state = replace(state, arms={
                **state.arms, "right": replace(state.arms["right"], is_moving=True),
            })
            return Future()

        with self.session as session:
            ctx = reserve(session.acquire())
            with self.assertRaisesRegex(RobotError, "interrupted"):
                session.run_step(ctx, enqueue)
            self.assertEqual(session.stop(reason="late").reason, "unverified_motion")

    def test_transport_error_after_submission_preserves_request_and_locks_session(self) -> None:
        with self.session as session:
            control = session.acquire()
            ctx = reserve(control)
            result: Future[int] = Future()
            result.set_exception(OSError("ack lost"))
            with self.assertRaisesRegex(OSError, "ack lost"):
                session.run_step(ctx, lambda: result)
            stopped = session.stop(reason="later")
            self.assertEqual(stopped.request_id, ctx.request_id)
            self.assertTrue(stopped.confirmed)
            self.assertEqual(stopped.reason, "action_failed")
            self.assertEqual(control.motion_state, "FAULT")

    def test_unavailable_stop_worker_does_not_leave_waiters_blocked(self) -> None:
        with self.assertRaises(StopUnconfirmed), self.session as session:
            control = session.acquire()
            ctx = reserve(control)
            with patch("robot.supervision.Thread.start", side_effect=RuntimeError("thread limit")):
                result = session.stop(reason="operator")
            self.assertIs(session.stop(reason="retry"), result)
            self.assertEqual(result.request_id, ctx.request_id)
            self.assertFalse(result.confirmed)
            self.assertTrue(all(d.confirmed is None for d in result.devices.values()))
            self.assertEqual(control.motion_state, "FAULT")

    def test_motion_timeout_interrupts_pending_result(self) -> None:
        with self.session as session:
            sent = Event()
            control = session.acquire()
            ctx = reserve(control, timeout_s=1)
            pending: Future[None] = Future()

            def enqueue() -> Future[None]:
                sent.set()
                return pending

            with ThreadPoolExecutor(max_workers=1) as worker:
                motion = worker.submit(session.run_step, ctx, enqueue)
                self.assertTrue(sent.wait(2))
                self.now = 1
                with self.assertRaises(RobotError):
                    motion.result(timeout=2)
            self.assertFalse(pending.done())
            self.assertEqual(session.stop(reason="later").reason, "action_timeout")
            self.assertEqual(control.motion_state, "FAULT")

    def test_multiple_stop_failures_preserve_evidence_and_share_one_deadline(self) -> None:
        unblock = Event()

        def stop(device: Device, timeout: float) -> DeviceStop:
            if device == "left_arm":
                unblock.wait(3)
            if device == "right_arm":
                raise OSError("offline")
            if device == "lift":
                return DeviceStop(True, False, Failure("moving", "Lift still moving"))
            return DeviceStop(True, True)

        self.sdk.stop_hook.side_effect = stop
        try:
            with self.assertRaises(StopUnconfirmed), self.session as session:
                control = session.acquire()
                result = session.stop(reason="operator")
                self.assertEqual(control.motion_state, "FAULT")
                self.assertFalse(result.confirmed)
                self.assertIsNone(result.devices["left_arm"].confirmed)
                self.assertIsNone(result.devices["right_arm"].confirmed)
                self.assertFalse(result.devices["lift"].confirmed)
                self.assertTrue(result.devices["head"].confirmed)
                self.assertIs(result, session.stop(reason="late"))
        finally:
            unblock.set()
        self.assertCountEqual(self.sdk.devices, get_args(Device))

    def test_base_stop_does_not_report_robot_stop(self) -> None:
        with self.session as session:
            control = session.acquire()
            base = collect_stop(self.sdk.stop_device, session_id=session.session_id, reason="base_stop",
                                request_id=None, timeout_s=.3, scope="base")
            self.assertTrue(base.confirmed)
            self.assertEqual(base.scope, "base")
            self.assertEqual(self.sdk.devices, ["base"])
            self.assertIsNone(session.stop_result)
            self.assertEqual(control.grant.phase, "grasp")


class LenientPolicyTests(unittest.TestCase):
    """Measured-only acceptance for a human-supervised site.

    Unknown standstill, unknown contact and unknown health pass; only measured
    bad states block. Operators stay next to the robot with an e-stop, which
    the policy relies on and never replaces.
    """

    def setUp(self) -> None:
        self.now = 0.
        self.sdk = FakeSDK()
        self.session = SupervisedSession(self.sdk, LIMITS, policy=SupervisionPolicy(measured_only=True),
                                         clock=lambda: self.now)

    def unknown_state(self) -> None:
        state = self.sdk.state
        self.sdk.state = replace(state,
            arms={side: replace(arm, is_moving=None) for side, arm in state.arms.items()},
            grippers={side: replace(g, contact="UNKNOWN", is_moving=None)
                      for side, g in state.grippers.items()},
            lift=replace(state.lift, is_moving=None),
            head=replace(state.head, is_moving=None),
        )

    def test_unknown_readings_pass_preflight(self) -> None:
        self.unknown_state()
        with self.session as session:
            state = session.preflight()
            self.assertTrue(state.stationary)
            self.assertFalse(state.strictly_stationary)
            self.assertEqual(state.grippers["left"].contact, "UNKNOWN")
        self.assertEqual(self.sdk.calls, ["connect", "close"])

    def test_unknown_health_does_not_mask_a_device_fault(self) -> None:
        self.sdk.state = replace(self.sdk.state, health="UNKNOWN",
                                 head=replace(self.sdk.state.head, health="FAULT"))
        with self.assertRaisesRegex(RobotError, "unverified_feedback"), self.session:
            self.fail("device fault passed preflight")

    def test_measured_navigation_blocks_start(self) -> None:
        self.unknown_state()
        self.sdk.state = replace(self.sdk.state, base=replace(self.sdk.state.base,
                                                              is_navigating=True))
        with self.assertRaisesRegex(RobotError, "initial_state"), self.session:
            self.fail("should fail preflight")

    def test_measured_motion_blocks_start(self) -> None:
        self.unknown_state()
        arm = replace(self.sdk.state.arms["left"], is_moving=True)
        self.sdk.state = replace(self.sdk.state,
                                 arms={**self.sdk.state.arms, "left": arm})
        with self.assertRaisesRegex(RobotError, "initial_state"), self.session:
            self.fail("should fail preflight")

    def test_measured_hold_blocks_start(self) -> None:
        self.unknown_state()
        gripper = replace(self.sdk.state.grippers["left"], contact="CANDIDATE")
        self.sdk.state = replace(self.sdk.state,
                                 grippers={**self.sdk.state.grippers, "left": gripper})
        with self.assertRaisesRegex(RobotError, "initial_state"), self.session:
            self.fail("should fail preflight")

    def test_unknown_contact_does_not_stop_but_measured_loss_does(self) -> None:
        with self.session as session:
            control = session.acquire()
            self.unknown_state()
            frame, _ = control.publish(control.grant)
            control.transfer(control.grant, "pour", handoff_id="h", arm="left",
                             observation_id=frame)
            control.transfer(control.grant, "paused")
            sleep(.15)
            self.assertFalse(self.sdk.stopping.is_set())
            gripper = replace(self.sdk.state.grippers["left"], contact="NONE")
            self.sdk.state = replace(self.sdk.state,
                                     grippers={**self.sdk.state.grippers, "left": gripper})
            self.assertTrue(self.sdk.stopping.wait(2))
            self.assertEqual(session.stop(reason="later").reason, "hold_lost")

    def test_health_fault_still_blocks(self) -> None:
        self.unknown_state()
        self.sdk.state = replace(self.sdk.state, health="FAULT")
        with self.assertRaisesRegex(RobotError, "unverified_feedback"), self.session:
            self.fail("should fail preflight")


class SplitReadTests(unittest.TestCase):
    """Optional chassis-only rounds during base motion (visual assembly)."""

    def setUp(self) -> None:
        self.now = 0.
        self.sdk = FakeSDK()
        self.session = SupervisedSession(self.sdk, LIMITS, clock=lambda: self.now,
                                         split_base_reads=True)

    def base_action(self, control: ControlManager, timeout_s: float = 10) -> ActionContext:
        grant = control.grant
        frame, seq = control.publish(grant)
        ctx = control.issue(grant, observation_id=frame, capture_seq=seq, timeout_s=timeout_s)
        if error := control.check(grant, ctx, "base", submit=True):
            raise AssertionError(error)
        return ctx

    def test_base_motion_reads_only_status_and_odom(self) -> None:
        with self.session as session:
            control = session.acquire()
            ctx = self.base_action(control)
            result: Future[int] = Future()
            result.set_result(42)
            self.assertEqual(session.run_step(ctx, lambda: result), 42)
            for self.now in (0.1, 0.2):
                session.sample(.5)
            self.assertEqual(self.sdk.device_rounds[-2:], [("start", "odom")] * 2)
            self.now = 2.3  # past the full-round interval
            session.sample(.5)
            self.assertIsNone(self.sdk.device_rounds[-1])
            self.now = 2.4
            session.sample(.5)
            self.assertEqual(self.sdk.device_rounds[-1], ("start", "odom"))

    def test_idle_and_other_devices_never_split(self) -> None:
        with self.session as session:
            control = session.acquire()
            session.sample(.5)  # idle
            self.assertIsNone(self.sdk.device_rounds[-1])
            ctx = self.base_action(control, timeout_s=20)
            result: Future[int] = Future()
            result.set_result(42)
            self.assertEqual(session.run_step(ctx, lambda: result), 42)
            control.complete(ctx)
            self.now = 1.0
            session.sample(.5)  # no active device after completion
            self.assertIsNone(self.sdk.device_rounds[-1])

    def test_split_disabled_reads_everything_during_base_motion(self) -> None:
        sdk = FakeSDK()
        plain = SupervisedSession(sdk, LIMITS, clock=lambda: self.now)
        with plain as session:
            control = session.acquire()
            ctx = self.base_action(control)
            result: Future[int] = Future()
            result.set_result(42)
            self.assertEqual(session.run_step(ctx, lambda: result), 42)
            self.now = 0.1
            session.sample(.5)
            self.assertIsNone(sdk.device_rounds[-1])
