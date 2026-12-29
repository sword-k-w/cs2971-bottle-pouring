"""Offline backend tests over a fake vendor connection. No SDK, hardware or sockets."""

import unittest
from unittest.mock import Mock

from robot.errors import RobotError
from robot.tests.test_x1_offline import (
    LIMITS,
    STALE_LIMITS,
    device,
    make_round,
    status_msg,
    synthetic_pinch,
)
from robot.x1_backend import PreflightConfig, X1Backend, preflight
from robot.x1_offline import (
    REFERENCE_GRIPPER_RANGE,
    REFERENCE_JOINT_LOWER,
    REFERENCE_JOINT_UPPER,
    AdapterLimits,
)

BENIGN_LIMITS = AdapterLimits(
    sync_tolerance_s=1.0, joint_tolerance_rad=0.01, lift_tolerance_m=0.005,
    joint_lower=REFERENCE_JOINT_LOWER, joint_upper=REFERENCE_JOINT_UPPER,
    gripper_min_rad=REFERENCE_GRIPPER_RANGE[0], gripper_max_rad=REFERENCE_GRIPPER_RANGE[1],
    benign_component_faults=("body", "left_gripper", "right_gripper"),
)


class FakeX1Connection:
    """Records every call and injects failures through hooks."""

    def __init__(self, round_data) -> None:
        self.round_data = round_data
        self.calls: list[str] = []
        self.connect_hook = Mock()
        self.read_hook = Mock()
        self.acquire_hook = Mock()
        self.heartbeat_hook = Mock()
        self.release_hook = Mock()
        self.close_hook = Mock()
        self.stop_hook = Mock(return_value=True)

    def connect(self, timeout_s: float) -> None:
        self.calls.append("connect")
        self.connect_hook(timeout_s)

    def read_state(self, timeout_s: float, devices=None) -> dict:
        self.calls.append(f"read_state:{sorted(devices)}" if devices else "read_state")
        self.read_hook(timeout_s)
        return self.round_data

    def acquire(self, timeout_s: float) -> None:
        self.calls.append("acquire")
        self.acquire_hook(timeout_s)

    def heartbeat(self, timeout_s: float) -> None:
        self.calls.append("heartbeat")
        self.heartbeat_hook(timeout_s)

    def stop(self, device: str, timeout_s: float) -> bool:
        self.calls.append(f"stop:{device}")
        return self.stop_hook(device, timeout_s)

    def move_joint(self, side: str, positions: tuple[float, ...], timeout_s: float) -> None:
        self.calls.append(f"move_joint:{side}")

    def release(self, timeout_s: float) -> None:
        self.calls.append("release")
        self.release_hook(timeout_s)

    def close(self, timeout_s: float) -> None:
        self.calls.append("close")
        self.close_hook(timeout_s)


def build(round_data=None, *, limits=BENIGN_LIMITS, clock=lambda: 105.0):
    return X1Backend(FakeX1Connection(round_data or make_round()),
                     synthetic_pinch, limits, clock=clock)


class BackendTests(unittest.TestCase):
    def lift_backend(self, *, request=lambda: "lifting", check_load=None):
        data = make_round(lift=device({"position": .786}, 100.12))
        connection = FakeX1Connection(data)
        connection.read_lift_pair = Mock(return_value=make_round(100.25))
        backend = X1Backend(connection, synthetic_pinch, BENIGN_LIMITS, clock=lambda: 101.,
                            lift_request=request, check_load=check_load)
        backend.connect("session", 1.)
        return backend, connection

    def test_lift_retry_requires_an_active_job_and_no_other_rejections(self):
        for active in (False, True):
            with self.subTest(active=active):
                request = Mock(return_value="lifting" if active else None)
                backend, connection = self.lift_backend(request=request)
                if active:
                    del connection.round_data["head"]
                with self.assertRaisesRegex(RobotError, "contradictory_lift_readings"):
                    backend.feedback(1.)
                connection.read_lift_pair.assert_not_called()
                event, = backend.drain_lift_checks()
                self.assertAlmostEqual(event["original"]["skew_ms"], 120.)
                self.assertEqual(event["outcome"], "rejected")

    def test_lift_retry_never_discards_a_load_fault(self):
        check = Mock(side_effect=RobotError("hold_lost"))
        backend, connection = self.lift_backend(check_load=check)
        with self.assertRaisesRegex(RobotError, "hold_lost"):
            backend.feedback(1.)
        connection.read_lift_pair.assert_not_called()

    def test_emergency_stop_does_not_wait_for_a_second_read(self):
        backend, connection = self.lift_backend()
        connection.round_data["start"]["msg"]["safety"]["emergency_stop_active"] = True
        with self.assertRaisesRegex(RobotError, "contradictory_lift_readings"):
            backend.feedback(1.)
        connection.read_lift_pair.assert_not_called()

    def test_lift_retry_must_be_fresh_complete_and_consistent(self):
        for values in (make_round(100.25, lift=device({"position": .79}, 100.27)),
                       make_round(100.25, lift=None), make_round(), make_round(102.), {}):
            with self.subTest(times=values.get("lift")):
                backend, connection = self.lift_backend()
                connection.read_lift_pair.return_value = values
                with self.assertRaisesRegex(RobotError, "contradictory_lift_readings"):
                    backend.feedback(1.)
                self.assertFalse(backend.latest_sample.usable)
                connection.read_lift_pair.assert_called_once()

    def test_lift_retry_cannot_outlive_job_or_io_budget(self):
        for reason in ("job_changed", "timeout", "read_failed"):
            with self.subTest(reason=reason):
                request = Mock(return_value="lift")
                backend, connection = self.lift_backend(request=request)
                backend._clock = Mock(side_effect=[101., 101.25, 101.25, 101.25, 101.5,
                                                   102. if reason == "timeout" else 101.5])
                if reason == "job_changed":
                    request.side_effect = ["lift", "lift", None]
                elif reason == "read_failed":
                    connection.read_lift_pair.side_effect = TimeoutError
                with self.assertRaisesRegex(RobotError, "contradictory_lift_readings"):
                    backend.feedback(1.)
                connection.read_lift_pair.assert_called_once_with(.75)
                event, = backend.drain_lift_checks()
                self.assertEqual(event["outcome"], reason)

    def test_connect_and_feedback(self):
        connection = FakeX1Connection(make_round())
        backend = X1Backend(connection, synthetic_pinch, BENIGN_LIMITS, clock=lambda: 105.0)
        backend.connect("session-1", 5.0)
        first = backend.feedback(2.0)
        second = backend.feedback(2.0)
        self.assertEqual(first.session_id, "session-1")
        self.assertEqual(first.sample_seq, 1)
        self.assertEqual(second.sample_seq, 2)
        self.assertIn("connect", connection.calls)
        self.assertEqual(connection.calls.count("read_state"), 2)

    def test_feedback_before_connect_raises(self):
        with self.assertRaises(RobotError):
            build().feedback(2.0)

    def test_feedback_rejects_unusable_round(self):
        unsynced = make_round()
        unsynced["head"]["received"] = 105.0
        backend = build(unsynced)
        backend.connect("session-1", 5.0)
        with self.assertRaisesRegex(RobotError, "unverified_feedback.*sampling_out_of_sync"):
            backend.feedback(2.0)
        self.assertEqual(backend._sample_seq, 0)

    def test_stale_round_raises(self):
        backend = X1Backend(FakeX1Connection(make_round()), synthetic_pinch, STALE_LIMITS,
                            clock=lambda: 200.0)
        backend.connect("session-1", 5.0)
        with self.assertRaisesRegex(RobotError, "stale_sample"):
            backend.feedback(2.0)

    def test_read_failure_propagates(self):
        connection = FakeX1Connection(make_round())
        connection.read_hook.side_effect = RobotError("read_failed")
        backend = X1Backend(connection, synthetic_pinch, BENIGN_LIMITS, clock=lambda: 105.0)
        backend.connect("session-1", 5.0)
        with self.assertRaisesRegex(RobotError, "read_failed"):
            backend.feedback(2.0)

    def test_partial_round_reuses_accepted_readings(self):
        backend = build()
        backend.connect("session-1", 5.0)
        backend.feedback(2.0)  # full round seeds the cache
        fresh = make_round(101.0)
        del fresh["joints"], fresh["lift"], fresh["head"]
        backend._connection.round_data = fresh
        state = backend.feedback(2.0, devices=("start", "odom"))
        self.assertEqual(state.sample_seq, 2)
        self.assertEqual(backend.latest_sample.cached, frozenset({"joints", "lift", "head"}))
        self.assertTrue(any(w.startswith("cached readings")
                            for w in backend.latest_sample.warnings))
        self.assertEqual(state.base.sampled_at_s, 101.03)
        self.assertEqual(state.arms["left"].sampled_at_s, 100.0)

    def test_partial_round_requires_a_seeded_cache(self):
        backend = build()
        backend.connect("session-1", 5.0)
        fresh = make_round(101.0)
        del fresh["joints"], fresh["lift"], fresh["head"]
        backend._connection.round_data = fresh
        with self.assertRaisesRegex(RobotError, "missing_cached_state"):
            backend.feedback(2.0, devices=("start", "odom"))

    def test_partial_round_rejects_a_missing_requested_entry(self):
        backend = build()
        backend.connect("session-1", 5.0)
        backend.feedback(2.0)
        backend._connection.round_data = {"start": make_round(101.0)["start"]}
        with self.assertRaisesRegex(RobotError, "missing_requested_state:odom"):
            backend.feedback(2.0, devices=("start", "odom"))

    def test_rejected_round_never_updates_the_cache(self):
        backend = build()
        backend.connect("session-1", 5.0)
        backend.feedback(2.0)
        fresh = make_round(101.0)
        del fresh["joints"], fresh["lift"], fresh["head"]
        fresh["odom"]["received"] = 106.0  # future sample rejects the round
        backend._connection.round_data = fresh
        with self.assertRaisesRegex(RobotError, "future_sample"):
            backend.feedback(2.0, devices=("start", "odom"))
        self.assertEqual(backend._last_round["joints"]["received"], 100.0)

    def test_cached_entries_are_exempt_from_stale_checks(self):
        clock = iter([101.0, 101.5, 106.0, 106.0]).__next__
        backend = X1Backend(FakeX1Connection(make_round(100.5)), synthetic_pinch, STALE_LIMITS,
                            clock=clock)
        backend.connect("session-1", 5.0)
        backend.feedback(2.0)  # fresh under max_age_s=5 at now=101.5
        fresh = make_round(101.2)
        del fresh["joints"], fresh["lift"], fresh["head"]
        backend._connection.round_data = fresh
        state = backend.feedback(2.0, devices=("start", "odom"))  # cached joints 5.5 s old
        self.assertEqual(backend.latest_sample.cached, frozenset({"joints", "lift", "head"}))
        self.assertIn("cached readings: head, joints, lift", backend.latest_sample.warnings)
        self.assertEqual(state.arms["left"].sampled_at_s, 100.5)

    def test_acquire_release_flow(self):
        connection = FakeX1Connection(make_round())
        backend = X1Backend(connection, synthetic_pinch, BENIGN_LIMITS, clock=lambda: 105.0)
        backend.connect("session-1", 5.0)
        backend.acquire(5.0)
        with self.assertRaisesRegex(RobotError, "invalid_acquisition"):
            backend.acquire(5.0)
        backend.release(5.0)
        backend.release(5.0)  # idempotent once released
        self.assertEqual(connection.calls.count("acquire"), 1)
        self.assertEqual(connection.calls.count("release"), 1)

    def test_acquire_failure_rolls_back(self):
        connection = FakeX1Connection(make_round())
        connection.acquire_hook.side_effect = RobotError("acquire_failed")
        backend = X1Backend(connection, synthetic_pinch, BENIGN_LIMITS, clock=lambda: 105.0)
        backend.connect("session-1", 5.0)
        with self.assertRaisesRegex(RobotError, "acquire_failed"):
            backend.acquire(5.0)
        self.assertIn("release", connection.calls)

    def test_heartbeat_delegates(self):
        connection = FakeX1Connection(make_round())
        backend = X1Backend(connection, synthetic_pinch, BENIGN_LIMITS, clock=lambda: 105.0)
        backend.heartbeat(3.0)
        connection.heartbeat_hook.assert_called_once_with(3.0)

    def test_stop_device_evidence(self):
        connection = FakeX1Connection(make_round())
        backend = X1Backend(connection, synthetic_pinch, BENIGN_LIMITS, clock=lambda: 105.0)
        stop = backend.stop_device("left_arm", 3.0)
        self.assertTrue(stop.requested)
        self.assertIsNone(stop.confirmed)
        self.assertIsNotNone(stop.error)
        self.assertEqual(stop.error.code, "unverified_stop")

        connection.stop_hook.side_effect = RobotError("stop_failed")
        stop = backend.stop_device("left_arm", 3.0)
        self.assertFalse(stop.requested)
        self.assertIsNone(stop.confirmed)
        self.assertIsNotNone(stop.error)
        self.assertEqual(stop.error.code, "stop_failed")

        connection.stop_hook.side_effect = None
        connection.stop_hook.return_value = False
        stop = backend.stop_device("left_arm", 3.0)
        self.assertFalse(stop.requested)
        self.assertIsNotNone(stop.error)
        self.assertEqual(stop.error.code, "stop_rejected")

    def test_supervised_session_accepts_live_policy(self):
        """The live assembly: benign and accepted-missing health in the adapter
        config plus measured-only acceptance in the supervision policy."""
        from robot.supervision import (
            SupervisedSession,
            SupervisionLimits,
            SupervisionPolicy,
        )

        live_limits = AdapterLimits(
            sync_tolerance_s=1.0, joint_tolerance_rad=0.01, lift_tolerance_m=0.005,
            joint_lower=REFERENCE_JOINT_LOWER, joint_upper=REFERENCE_JOINT_UPPER,
            gripper_min_rad=REFERENCE_GRIPPER_RANGE[0],
            gripper_max_rad=REFERENCE_GRIPPER_RANGE[1],
            benign_component_faults=("body", "left_gripper", "right_gripper"),
            accepted_missing_health=("lift",),
        )
        safety = status_msg()["safety"]
        safety["component_health"] = {**safety["component_health"], "body": "error",
                                      "left_gripper": "error", "right_gripper": "error"}
        round_data = make_round(start=device(status_msg(safety=safety), 99.98))
        connection = FakeX1Connection(round_data)
        backend = X1Backend(connection, synthetic_pinch, live_limits, clock=lambda: 101.0)
        session = SupervisedSession(backend, SupervisionLimits(
            heartbeat_s=.01, lease_timeout_s=2, sample_s=.01, feedback_timeout_s=3,
            stop_timeout_s=.3, io_timeout_s=.5,
        ), policy=SupervisionPolicy(measured_only=True), clock=lambda: 101.0)
        with session as active:
            state = active.preflight()
            self.assertEqual(state.health, "OK")
            self.assertEqual(state.grippers["left"].contact, "UNKNOWN")
        self.assertIn("close", connection.calls)

    def test_strict_policy_still_refuses_real_data(self):
        from robot.supervision import SupervisedSession, SupervisionLimits

        connection = FakeX1Connection(make_round())
        backend = X1Backend(connection, synthetic_pinch, LIMITS, clock=lambda: 101.0)
        session = SupervisedSession(backend, SupervisionLimits(
            heartbeat_s=.01, lease_timeout_s=2, sample_s=.01, feedback_timeout_s=3,
            stop_timeout_s=.3, io_timeout_s=.5,
        ), clock=lambda: 101.0)
        with self.assertRaisesRegex(RobotError, "unverified"), session:
            pass
        self.assertIn("close", connection.calls)

    def test_close_is_safe_after_partial_setup(self):
        connection = FakeX1Connection(make_round())
        backend = X1Backend(connection, synthetic_pinch, BENIGN_LIMITS, clock=lambda: 105.0)
        backend.close(5.0)  # never connected
        connection.close_hook.assert_called_once_with(5.0)
        backend.connect("session-1", 5.0)
        backend.close(5.0)
        with self.assertRaisesRegex(RobotError, "not_connected"):
            backend.feedback(2.0)

    def test_benign_faults_do_not_block(self):
        safety = status_msg()["safety"]
        safety["component_health"] = {**safety["component_health"], "body": "error",
                                      "left_gripper": "error", "right_gripper": "error"}
        round_data = make_round(start=device(status_msg(safety=safety), 99.98))
        backend = build(round_data)
        backend.connect("session-1", 5.0)
        feedback = backend.feedback(2.0)
        self.assertEqual(feedback.grippers["left"].health, "OK")
        self.assertEqual(feedback.grippers["right"].health, "OK")
        self.assertEqual(feedback.arms["left"].health, "OK")

        strict = X1Backend(FakeX1Connection(round_data), synthetic_pinch, LIMITS,
                           clock=lambda: 105.0)
        strict.connect("session-1", 5.0)
        strict_feedback = strict.feedback(2.0)
        self.assertEqual(strict_feedback.grippers["left"].health, "FAULT")
        self.assertEqual(strict_feedback.health, "FAULT")

    def test_close_raises_on_cleanup_failure(self):
        connection = FakeX1Connection(make_round())
        connection.close_hook.side_effect = RobotError("close_failed")
        backend = X1Backend(connection, synthetic_pinch, BENIGN_LIMITS, clock=lambda: 105.0)
        with self.assertRaisesRegex(RobotError, "close_failed"):
            backend.close(5.0)


class PreflightTests(unittest.TestCase):
    def round_with(self, **status):
        return make_round(start=device(status_msg(**status), 99.98))

    def test_checks_over_a_benign_round(self):
        safety = status_msg()["safety"]
        safety["component_health"] = {**safety["component_health"], "body": "error",
                                      "left_gripper": "error"}
        round_data = self.round_with(safety=safety,
                                     energy={"battery_level": 51})
        config = PreflightConfig(min_battery_percent=20,
                                 required_files=(__file__, "/nonexistent/site.yaml"))
        checks = preflight(round_data, config, benign=("body", "left_gripper", "right_gripper"))
        by_name = {check.name: check for check in checks}
        self.assertEqual(by_name["emergency_stop"].status, "ok")
        self.assertEqual(by_name["active_errors"].status, "ok")
        self.assertEqual(by_name["component_health"].status, "warn")
        self.assertIn("body", by_name["component_health"].detail)
        self.assertEqual(by_name["battery"].status, "ok")
        self.assertEqual(by_name["site_files"].status, "fail")
        self.assertIn("site.yaml", by_name["site_files"].detail)

    def test_blocking_fault_and_estop_fail(self):
        safety = status_msg()["safety"]
        safety["component_health"] = {**safety["component_health"], "left_arm": "error"}
        safety["emergency_stop_active"] = True
        checks = preflight(self.round_with(safety=safety), PreflightConfig(20), benign=())
        by_name = {check.name: check for check in checks}
        self.assertEqual(by_name["emergency_stop"].status, "fail")
        self.assertEqual(by_name["component_health"].status, "fail")

    def test_unreported_readings_warn(self):
        checks = preflight(make_round(start=device({"safety": {}}, 99.98)),
                           PreflightConfig(20), benign=())
        by_name = {check.name: check for check in checks}
        self.assertEqual(by_name["emergency_stop"].status, "warn")
        self.assertEqual(by_name["battery"].status, "warn")

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            PreflightConfig(min_battery_percent=120)
        with self.assertRaises(ValueError):
            PreflightConfig(min_battery_percent=20, required_files=("",))


if __name__ == "__main__":
    unittest.main()
