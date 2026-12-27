"""移动前后姿态的离线 HTTP 契约与顺序检查。"""

from math import radians

from grab_and_move import HeldBottle, finish_move, prepare_move, prepare_pour_pose
from grab_and_move.console_feedback import CarryMonitor
from grab_and_move.pour_console import PourConsole
from grab_and_move.test.test_prepare import ConsoleCase
from robot.errors import RobotError, RobotTimeout


class MovePoseTests(ConsoleCase):
    def test_unknown_contact_from_pick_through_pour_pose_warns_once(self):
        held = HeldBottle("session", "red", "left", None, .543)
        warnings = []
        monitor = CarryMonitor("left", warnings.append)
        self.grip = .543
        self.hook = lambda s: s["readings"]["health"]["motion"].update(is_moving=False)
        prepare_move("offline", held, carry=monitor)
        self.grip = .43  # Normal transport drift, still in the live_trip holding range.
        finish_move("offline", held, carry=monitor)
        prepare_pour_pose("offline", held, wait_for_success=True, carry=monitor)
        self.assertEqual(len(self.jobs), 6)
        self.assertEqual(len(warnings), 1)
        self.assertIn("UNKNOWN", warnings[0])

    def test_positive_contact_cannot_disappear_between_pose_steps(self):
        held = HeldBottle("session", "red", "left", None, .543)
        monitor = CarryMonitor("left")
        self.contact = True
        prepare_move("offline", held, carry=monitor)
        self.contact = None
        with self.assertRaisesRegex(RobotError, "持物反馈丢失"):
            finish_move("offline", held, carry=monitor)
        self.assertEqual(len(self.jobs), 3)

    def test_hold_range_and_explicit_no_contact(self):
        for flag, value in ((False, .543), (None, .099), (None, 1.426), (True, .01)):
            with self.subTest(flag=flag, opening=value):
                self.grip, self.contact = value, flag
                with self.assertRaisesRegex(RobotError, "夹持未确认"):
                    prepare_move("offline", HeldBottle("session", "red", "left", None, .543))
                self.assertFalse(self.jobs)

    def test_lift_then_right_then_left_waits_for_success(self):
        self.ack_only = True
        self.contact = True
        self.assertIsNone(prepare_move("offline:8088", held="left"))
        self.assertEqual(self.jobs, [
            {"target": .50, "speed": .05},
            {"sides": ["right"], "targets": [[0.] * 6], "speed": radians(5)},
            {"sides": ["left"], "targets": [[0.] * 6], "speed": radians(5)},
        ])
        # 每项第 5 帧达到 100%，第 6 帧才 succeeded。
        self.assertAlmostEqual(self.t, 100. + 3 * 6 * .2)
        self.assertEqual(self.job["state"], "succeeded")
        self.assertEqual(self.posts.count("/api/control/acquire"), 1)
        self.assertIn("/api/control/heartbeat", self.posts)
        self.assertNotIn("/api/stop", self.posts)
        self.assertEqual(self.posts[-1], "/api/control/release")

    def test_finish_only_lowers_even_outside_joint_mode(self):
        self.height_m = .5
        self.hook = lambda s: s["readings"].pop("mode")
        self.assertIsNone(finish_move(PourConsole("offline")))
        self.assertEqual(self.jobs, [{"target": .40, "speed": .05}])
        self.assertEqual(self.height_m, .40)
        self.assertEqual(self.posts[-1], "/api/control/release")

    def test_waits_for_grip_before_takeover_and_mode_after_takeover(self):
        def delayed(status):
            if self.t < 100.5:
                self.assertFalse(self.owned)
                status["reading_times"]["left_grip"] -= 30.
            if self.owned and self.t < 102.:
                self.assertFalse(self.jobs)
                status["reading_times"]["mode"] -= 2.1
        self.hook = delayed
        prepare_move("offline", held="left")
        self.assertEqual(len(self.jobs), 3)
        self.assertEqual(self.posts.count("/api/control/acquire"), 1)
        self.assertNotIn("/api/stop", self.posts)

    def test_missing_mode_never_takes_control_for_prepare(self):
        self.hook = lambda s: s["readings"].pop("mode")
        with self.assertRaisesRegex(RobotTimeout, "mode"):
            prepare_move("offline")
        self.assertEqual(self.posts, [])

    def test_wrong_mode_or_moving_prevents_lift(self):
        for update in (
            lambda s: s["readings"]["mode"].update(mode=0),
            lambda s: s["readings"]["health"]["motion"].update(is_moving=True),
        ):
            self.hook = update
            with self.assertRaises(RobotError):
                prepare_move("offline")
            self.assertFalse(self.jobs)
            self.assertFalse(self.owned)

    def test_wrong_lift_feedback_prevents_homing(self):
        self.hook = lambda s: s["readings"]["lift"].update(position=.40)
        with self.assertRaises(RobotTimeout):
            prepare_move("offline")
        self.assertEqual(self.jobs, [{"target": .50, "speed": .05}])
        self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])

    def test_cached_lift_reading_waits_for_next_sample(self):
        def delayed(status):
            if self.polls == 6:
                status["reading_times"]["lift"] = self.t - 3.
        self.hook = delayed
        finish_move("offline")
        self.assertEqual(self.polls, 7)
        self.assertEqual(len(self.jobs), 1)

    def test_lost_lift_reply_stops_without_resending(self):
        def lost_reply(method, path, body, headers):
            self.request(method, path, body, headers)
            if path == "/api/lift":
                raise TimeoutError("no reply")
        self.http.return_value.request.side_effect = lost_reply
        with self.assertRaises(TimeoutError):
            prepare_move("offline")
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])

    def test_right_failure_or_replacement_never_starts_left(self):
        for update in (
            lambda s: s["job"].update(state="failed"),
            lambda s: s["job"].update(id="other"),
            lambda s: s["readings"]["left_grip"].update(position=.099),
            lambda s: s.update(mine=False),
        ):
            with self.subTest(update=update):
                self.jobs.clear()
                self.job = {}
                self.hook = lambda s: update(s) if len(self.jobs) == 2 else None
                with self.assertRaises(RobotError):
                    prepare_move("offline", held="left")
                self.assertEqual(len(self.jobs), 2)
                self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])
