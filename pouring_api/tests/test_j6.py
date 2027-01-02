"""Exercise the public J6 interface without connecting to hardware."""

from math import radians
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from pouring_api import J6Controller
from grab_and_move.test.test_prepare import ConsoleCase
from robot.errors import RobotError, RobotTimeout


def holding_status(status):
    status.setdefault("drive", {})["enabled"] = False
    r = status["readings"]
    h = r["health"]
    h["motion"]["is_moving"] = (status.get("job") or {}).get("state") == "running"
    h["execution"].update(arm_state_left="idle", arm_state_right="idle")
    h["energy"] = dict(has_power_fault=False)
    h["safety"]["component_health"] = dict.fromkeys(
        ("body", "head", "chassis", "left_arm", "right_arm", "left_gripper", "right_gripper"), "ok")
    for side in ("left", "right"):
        r[side + "_joints"]["velocity"] = [0.] * 6


class WristTests(ConsoleCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch("pouring_api.j6.monotonic", lambda: self.t))
        self.enterContext(patch("pouring_api.j6.sleep", self.advance))
        self.start = (1., 60., -50., 20., 5., 32.)
        self.positions["left"] = list(map(radians, self.start))
        self.hook = holding_status

    def test_all_methods_return_before_motion_and_reject_overlap(self):
        wrist = J6Controller("offline")
        for submit in (lambda: wrist.rotate_j6(3, 5), lambda: wrist.rotate_j6_to(37, 5),
                       lambda: wrist.return_to_ready(5)):
            entered, resume = Event(), Event()

            def pause(s):
                holding_status(s)
                if s["job"].get("state") == "running":
                    entered.set()
                    self.assertTrue(resume.wait(2))

            self.hook = pause
            task = submit()
            try:
                self.assertTrue(entered.wait(1))
                self.assertFalse(task.done())
                self.assertTrue(self.owned)
                with self.assertRaisesRegex(RobotError, "正在执行"):
                    wrist.rotate_j6(1, 5)
            finally:
                resume.set()
            task.result(timeout=2)
            self.assertFalse(self.owned)
        self.assertEqual(len(self.jobs), 3)

    def test_paired_j6_shortfall_preserves_peak_and_can_return_from_actual(self):
        def feedback(status):
            holding_status(status)
            if len(self.jobs) == 1 and self.polls >= 4:
                actual = 51.8 if self.polls == 4 else 50.666
                status["readings"]["left_joints"]["position"] = [
                    *self.positions["left"][:5], radians(actual),
                ]

        self.hook = feedback
        wrist = J6Controller("offline")
        result = wrist.rotate_j6_to(52, 10, pulse_outbound=True).result(timeout=2)
        self.assertAlmostEqual(result.peak_deg, 51.8)
        self.assertAlmostEqual(result.actual_deg, 50.666)
        returned = wrist.return_to_ready(10).result(timeout=2)
        self.assertAlmostEqual(returned.start_deg, 50.666)
        self.assertAlmostEqual(returned.actual_deg, 32.)
        self.assertNotIn("/api/stop", self.posts)

    def test_return_decides_on_first_stationary_sample_without_repolling(self):
        wrist = J6Controller("offline")
        wrist.rotate_j6_to(52., 10., pulse_outbound=True).result(timeout=2)
        samples = []

        def feedback(status):
            holding_status(status)
            if len(self.jobs) == 2 and self.polls >= 7:
                samples.append(self.t)
                status["readings"]["left_joints"]["position"] = [
                    *self.positions["left"][:5], radians(32.6994),
                ]

        self.hook = feedback
        returned = wrist.return_to_ready(10.).result(timeout=2)
        self.assertAlmostEqual(returned.actual_deg, 32.6994)
        self.assertEqual(len(samples), 1)
        self.assertEqual(len(self.jobs), 2)
        self.hook = holding_status
        self.positions["left"][5] = radians(34.)
        second = wrist.rotate_j6_to(52., 10., pulse_outbound=True).result(timeout=2)
        self.assertAlmostEqual(second.start_deg, 34.)
        self.assertAlmostEqual(second.target_deg, 52.)

    def test_pulse_reference_drift_warns_and_next_pulse_keeps_original_reference(self):
        self.positions["left"][3] = radians(-28.5124)
        wrist = J6Controller("offline")

        def drift(status):
            holding_status(status)
            if self.polls == 7:
                self.positions["left"][3] = radians(-28.0124 if len(self.jobs) == 1 else -27.8348)

        self.hook = drift
        with self.assertNoLogs("robot.j6_limits", "WARNING"):
            wrist.rotate_j6_to(52., 10., pulse_outbound=True).result(timeout=2)
        with self.assertLogs("robot.j6_limits", "WARNING") as log:
            wrist.return_to_ready(10.).result(timeout=2)
            wrist.rotate_j6_to(53., 10., pulse_outbound=True).result(timeout=2)
            wrist.return_to_ready(10.).result(timeout=2)
        for stage in ("after_return", "before_tilt"):
            self.assertTrue(any(f"stage={stage} J4 target=-28.5124° actual=-27.8348° error=+0.6776°"
                                in line for line in log.output))
        self.assertEqual(len(self.jobs), 4)
        self.assertNotIn("/api/stop", self.posts)

    def test_return_beyond_two_degrees_fails_without_resend(self):
        wrist = J6Controller("offline")
        wrist.rotate_j6_to(52., 10., pulse_outbound=True).result(timeout=2)

        def offset(status):
            holding_status(status)
            if len(self.jobs) == 2 and self.polls >= 7:
                status["readings"]["left_joints"]["position"][5] = radians(34.001)

        self.hook = offset
        with self.assertRaisesRegex(RobotError, "J6 实测.*容差 2.0"):
            wrist.return_to_ready(10.).result(timeout=2)
        self.assertEqual(len(self.jobs), 2)

    def test_refused_submission_rechecks_and_replays_fixed_absolute_angle(self):
        wrist = J6Controller("offline")
        submissions = []

        def refused(method, path, body, headers):
            if path == "/api/joints":
                submissions.append(body)
                if len(submissions) == 1:
                    self.positions["left"][5] = radians(32.1)
                    raise ConnectionRefusedError("offline")
            self.request(method, path, body, headers)

        self.http.return_value.request.side_effect = refused
        self.assertAlmostEqual(wrist.rotate_j6(2, 5).result(timeout=2).actual_deg, 34)
        self.assertEqual(len(submissions), 2)
        self.assertEqual(submissions[0], submissions[1])
        self.assertEqual(len(self.jobs), 1)
        self.assertNotIn("/api/stop", self.posts)

    def test_retry_before_acquire_never_creates_two_leases(self):
        wrist = J6Controller("offline")
        attempts = []

        def reconnect(method, path, body, headers):
            if path == "/api/control/acquire" and not attempts:
                attempts.append(self.t)
                raise ConnectionRefusedError("connect refused")
            self.request(method, path, body, headers)

        self.http.return_value.request.side_effect = reconnect
        wrist.rotate_j6(2, 5).result(timeout=2)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(self.posts.count("/api/control/acquire"), 1)

    def test_grip_change_while_reconnecting_blocks_resend(self):
        wrist = J6Controller("offline")
        attempts = []

        def reconnect(method, path, body, headers):
            if path == "/api/joints":
                attempts.append(self.t)
                self.grip += .1
                raise ConnectionRefusedError("connect refused")
            self.request(method, path, body, headers)

        self.http.return_value.request.side_effect = reconnect
        with self.assertRaisesRegex(RobotError, "开度"):
            wrist.rotate_j6(2, 5).result(timeout=2)
        self.assertEqual(len(attempts), 1)
        self.assertFalse(self.jobs)
        self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])

    def test_poll_reconnects_without_duplicate_motion(self):
        wrist = J6Controller("offline")
        attempts = []

        def reconnect(method, path, body, headers):
            if method == "GET" and self.job and len(attempts) < 2:
                attempts.append(self.t)
                raise ConnectionResetError("poll failed")
            self.request(method, path, body, headers)

        self.http.return_value.request.side_effect = reconnect
        self.assertAlmostEqual(wrist.rotate_j6(2, 5).result(timeout=2).actual_deg, 34)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(len(self.jobs), 1)
        self.assertNotIn("/api/stop", self.posts)

    def test_refused_submission_has_finite_retry_budget(self):
        wrist = J6Controller("offline")
        attempts = []

        def refused(method, path, body, headers):
            if path == "/api/joints":
                attempts.append(self.t)
                raise ConnectionRefusedError("offline")
            self.request(method, path, body, headers)

        self.http.return_value.request.side_effect = refused
        with self.assertRaises(ConnectionRefusedError):
            wrist.rotate_j6(2, 5).result(timeout=2)
        self.assertEqual(len(attempts), 4)
        self.assertAlmostEqual(attempts[-1]-attempts[0], .7)
        self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])

    def test_lost_response_with_no_identifiable_job_cannot_replay(self):
        wrist = J6Controller("offline")
        attempts = []

        def timeout(method, path, body, headers):
            if path == "/api/joints":
                attempts.append(self.t)
                raise TimeoutError("unknown submission outcome")
            self.request(method, path, body, headers)

        self.http.return_value.request.side_effect = timeout
        with self.assertRaisesRegex(RobotError, "无法确认"):
            wrist.rotate_j6(2, 5).result(timeout=2)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])

    def test_relative_absolute_return_and_zero(self):
        self.ack_only = True
        wrist = J6Controller("offline")
        self.assertEqual(wrist.ready_deg, 32)
        self.positions["left"][5] = radians(31.8)
        result = wrist.rotate_j6(delta_deg=10., speed_deg_s=5.).result(timeout=2)
        self.assertAlmostEqual(result.start_deg, 31.8)
        self.assertAlmostEqual(result.actual_deg, 41.8)
        self.assertGreater(self.polls, 6)
        self.assertEqual(result.job_id, "1")
        self.assertGreater(result.elapsed_s, 1.)
        self.assertIsNone(wrist.rotate_j6(0, 10).result(timeout=2).job_id)
        wrist.rotate_j6_to(target_deg=45., speed_deg_s=20.).result(timeout=2)
        self.assertAlmostEqual(wrist.return_to_ready(speed_deg_s=10.).result(timeout=2).actual_deg, 32.)
        self.assertEqual(len(self.jobs), 3)
        for job, target, speed in zip(self.jobs, (41.8, 45., 32.), (5, 20, 10)):
            self.assertEqual(job["side"], "left")
            self.assertEqual(job["speed"], radians(speed))
            for q, expected in zip(job["targets"][0], (*self.start[:5], target), strict=True):
                self.assertAlmostEqual(q, radians(expected))
        self.assertNotIn("/api/stop", self.posts)
        self.assertFalse(self.owned)

    def test_right_arm_named_joints(self):
        self.positions["right"] = self.positions["left"]

        def reversed_order(s):
            holding_status(s)
            s["readings"]["right_grip"]["position"] = .5
            joints = s["readings"]["right_joints"]
            joints["name"] = [f"right_arm_joint{i}" for i in range(6, 0, -1)]
            joints["position"] = joints["position"][::-1]

        self.hook = reversed_order
        result = J6Controller("offline", "right").rotate_j6(-8, 10).result(timeout=2)
        self.assertEqual(self.jobs[0]["side"], "right")
        self.assertAlmostEqual(result.actual_deg, 24.)

    def test_approach_uses_measured_baseline_and_limits_preview_segment(self):
        approach = SimpleNamespace(pose=SimpleNamespace(frame="left_zero"), joints_deg=self.start, preview=SimpleNamespace(
            problem=None, start_j6_deg=32., end_j6_deg=39.))
        self.positions["left"][5] = radians(32.1)
        wrist = J6Controller("offline", approach=approach)
        for target in (31., 39.1, 42.5):
            with self.assertRaises(ValueError):
                wrist.rotate_j6_to(target, 5).result(timeout=2)
        self.assertFalse(self.posts)
        wrist.rotate_j6_to(39, 5).result(timeout=2)
        self.assertAlmostEqual(wrist.return_to_ready(10).result(timeout=2).actual_deg, 32.)
        self.positions["left"][0] += .1
        with self.assertRaisesRegex(RobotError, "J1"):
            J6Controller("offline", approach=approach)

    def test_checked_sweep_can_continue_past_the_onset_prediction(self):
        approach = SimpleNamespace(
            pose=SimpleNamespace(frame="left_zero"), joints_deg=self.start,
            preview=SimpleNamespace(problem=None, start_j6_deg=32., end_j6_deg=75.),
            sweep=SimpleNamespace(end_j6_deg=87.),
        )
        wrist = J6Controller("offline", approach=approach)
        for target in (31., 87.5):
            with self.assertRaises(ValueError):
                wrist.rotate_j6_to(target, 18.)
        self.assertFalse(self.posts)
        self.assertAlmostEqual(wrist.rotate_j6_to(87., 18.).result(timeout=2).actual_deg, 87.)
        self.assertAlmostEqual(wrist.return_to_ready(18.).result(timeout=2).actual_deg, 32.)
        for end in (100., 30., float("nan")):
            approach.sweep.end_j6_deg = end
            with self.assertRaises(RobotError):
                J6Controller("offline", approach=approach)

    def test_validation(self):
        wrist = J6Controller("offline")
        for angle, speed in ((True, 5), (2, False), (float("nan"), 5), (1, float("inf")),
                             (1, 4.999), (1, 20.1), (99, 10), (-99, 10)):
            with self.subTest(angle=angle, speed=speed), self.assertRaises(ValueError):
                wrist.rotate_j6_to(angle, speed).result(timeout=2)
        self.assertFalse(self.posts)
        with self.assertRaises(ValueError):
            wrist.rotate_j6(80, 5).result(timeout=2)
        self.assertFalse(self.jobs)
        self.assertNotIn("/api/stop", self.posts)
        self.assertAlmostEqual(wrist.rotate_j6(3, 5).result(timeout=2).actual_deg, 35)

    def test_lost_reply_binds_new_job_without_replaying(self):
        wrist = J6Controller("offline")
        def drop_reply(method, path, body, headers):
            self.request(method, path, body, headers)
            if path == "/api/joints":
                raise TimeoutError("lost response")

        self.http.return_value.request.side_effect = drop_reply
        self.assertAlmostEqual(wrist.rotate_j6(2, 5).result(timeout=2).actual_deg, 34)
        self.assertEqual(len(self.jobs), 1)
        self.assertNotIn("/api/stop", self.posts)

    def test_trip_wrist_allows_drift_but_rejects_lost_signal_or_open_gripper(self):
        from grab_and_move.console_feedback import CarryMonitor

        carry = CarryMonitor("left")
        wrist = J6Controller("offline", carry=carry)
        self.grip = .41
        wrist.rotate_j6(2, 5).result(timeout=2)
        self.contact = True
        wrist.return_to_ready(5).result(timeout=2)
        self.contact = None
        with self.assertRaisesRegex(RobotError, "持物反馈丢失"):
            wrist.rotate_j6(2, 5).result(timeout=2)
        self.assertEqual(len(self.jobs), 2)
        self.grip = 1.526
        with self.assertRaisesRegex(RobotError, "夹持未确认"):
            J6Controller("offline", carry=CarryMonitor("left"))

    def test_drift_or_grip_loss_prevents_dispatch(self):
        wrist = J6Controller("offline")
        self.grip += .05
        with self.assertRaisesRegex(RobotError, "开度") as caught:
            wrist.rotate_j6(3, 5).result(timeout=2)
        self.assertIn("baseline=0.501 drift=0.05", str(caught.exception))
        self.assertIn("stage=console_before_motion arm=left J6=32.0000°", str(caught.exception))
        self.grip -= .05
        wrist = J6Controller("offline")
        self.positions["left"][4] += .02
        with self.assertRaisesRegex(RobotError, "J5"):
            wrist.rotate_j6(3, 5).result(timeout=2)
        self.assertFalse(self.jobs)

    def test_known_warning_requires_explicit_confirmation(self):
        def warning(s):
            holding_status(s)
            s["readings"]["health"]["safety"]["component_health"]["body"] = "error"

        self.hook = warning
        with self.assertRaisesRegex(RobotError, "body"):
            J6Controller("offline")
        J6Controller("offline", verified_warnings={"body"}).rotate_j6(1, 5).result(timeout=2)
        with self.assertRaises(ValueError):
            J6Controller("offline", verified_warnings={"left_arm"})

    def assert_abort(self, mutate, reason, error=RobotError):
        def fail(s):
            holding_status(s)
            if self.job:
                mutate(s)

        self.hook = fail
        wrist = J6Controller("offline")
        with self.assertRaisesRegex(error, reason):
            wrist.rotate_j6(5, 10).result(timeout=2)
        with self.assertRaisesRegex(RobotError, "失效"):
            wrist.return_to_ready(10).result(timeout=2)
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])

    def test_job_replaced(self):
        self.assert_abort(lambda s: s["job"].update(id="other"), "替换")

    def test_failed(self):
        self.assert_abort(lambda s: s["job"].update(state="failed"), "failed")

    def test_lost_lease(self):
        self.assert_abort(lambda s: s.update(mine=False), "控制权")

    def test_expired_gripper(self):
        self.assert_abort(lambda s: s["reading_times"].update(left_grip=self.t - 3), "过期")

    def test_poll_reports_lost_grip_and_missing_joint_without_other_requests(self):
        def lose_contact(status):
            status["readings"]["health"]["execution"]["is_holding_object"] = False
            status["arm_poll_paused"] = True

        self.assert_abort(lose_contact, r"夹持未确认.*stage=console_poll arm=left J6=unknown.*contact=False")

    def test_timeout_waiting_for_new_feedback(self):
        self.assert_abort(lambda s: s.update(arm_poll_paused=True), "超时", RobotTimeout)

    def test_off_target_after_success(self):
        self.assert_abort(lambda s: s["readings"]["left_joints"].update(position=[*self.positions["left"][:5], 0.]),
                          "J6 实测")
