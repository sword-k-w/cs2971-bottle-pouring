"""Run real console HTTP serialization against an in-memory controller."""

from io import BytesIO
import json
from math import radians
from unittest import TestCase
from unittest.mock import patch

from grab_and_move import HeldBottle, prepare_pour_pose
from grab_and_move.pour_console import PourConsole
from grab_and_move.prepare_pour import POUR_POSE_DEG, RIGHT_POUR_POSE_DEG
from robot.errors import RobotError, RobotTimeout


class ConsoleCase(TestCase):
    def setUp(self):
        self.t = 100.
        self.jobs = []
        self.posts = []
        self.owned = False
        self.contact = None
        self.grip = .501
        self.height_m = .40
        self.job = {}
        self.positions = {"left": [0.] * 6, "right": [0.] * 6}
        self.polls = 0
        self.ack_only = False
        self.hook = lambda status: None
        self.http = self.enterContext(patch("grab_and_move.pour_console.HTTPConnection"))
        self.http.return_value.request.side_effect = self.request
        for module in ("prepare_pour", "pour_console", "move_pose"):
            self.enterContext(patch(f"grab_and_move.{module}.monotonic", lambda: self.t))
            self.enterContext(patch(f"grab_and_move.{module}.sleep", self.advance))

    def advance(self, dt):
        self.t += dt

    def request(self, method, path, body, headers):
        if self.owned:
            self.assertEqual(headers["x-control-token"], "offline")
        data = {"ok": True}
        if method == "GET":
            self.assertIn(path, ("/api/status?page=arms", "/api/status?page=lift-head"))
            if self.job:
                self.polls += 1
                self.job["progress"] = min(self.polls / 5, 1.)
                if self.polls == 6:
                    self.job.update(state="succeeded", finished=self.t)
                    cmd = self.jobs[-1]
                    if self.job["kind"] == "lift":
                        self.height_m = cmd["target"]
                    else:
                        side = cmd["side"] if "side" in cmd else cmd["sides"][0]
                        self.positions[side] = cmd["targets"][0]
            readings = {
                "health": {"health": {"active_error_count": 0},
                           "safety": {"emergency_stop_active": False, "fault_alerts": []},
                           "motion": {"is_navigating": False, "is_moving": bool(self.job)},
                           "execution": {"is_holding_object": self.contact}},
                "left_grip": {"position": self.grip}, "right_grip": {"position": -.01},
                "lift": {"position": self.height_m}, "mode": {"mode": 1},
                "left_joints": {"position": self.positions["left"]},
                "right_joints": {"position": self.positions["right"]},
            }
            data = dict(owned=self.owned, mine=self.owned, connected=True, estopped=False,
                        drive={"active": False}, job=dict(self.job), time=self.t, readings=readings,
                        reading_times=dict.fromkeys(readings, self.t))
            self.hook(data)
        else:
            self.assertEqual(method, "POST")
            self.posts.append(path)
            if path == "/api/control/acquire":
                self.assertFalse(self.owned)
                self.owned = True
                data["token"] = "offline"
            elif path == "/api/control/release":
                self.owned = False
            elif path in ("/api/joints", "/api/lift"):
                self.assertTrue(self.owned)
                if self.jobs:
                    self.assertGreaterEqual(self.polls, 5)
                self.jobs.append(json.loads(body))
                self.polls = 0
                self.job = dict(kind=path.split("/")[-1], state="running", id=str(len(self.jobs)))
                if not self.ack_only:
                    data["job_id"] = self.job["id"]
            else:
                self.assertIn(path, ("/api/control/heartbeat", "/api/stop"))
        response = BytesIO(json.dumps(data).encode())
        response.status = 200
        self.http.return_value.getresponse.return_value = response


class PrepareTests(ConsoleCase):
    def test_ready_refreshes_the_page_with_missing_feedback(self):
        for missing, expected in (
            (("lift",), ["lift-head", "lift-head", "lift-head"]),
            (("right_grip", "left_joints"), ["lift-head", "arms", "arms"]),
            (("lift", "left_joints"), ["lift-head", "arms", "lift-head"]),
        ):
            pages = []

            def delayed(status):
                pages.append(self.http.return_value.request.call_args.args[1].split("=")[1])
                if len(pages) < 3:
                    for key in missing:
                        status["reading_times"][key] -= 3.

            with self.subTest(missing=missing):
                self.hook = delayed
                PourConsole("offline").ready(required=("lift", "right_grip", "left_joints"))
                self.assertEqual(pages, expected)
                self.assertFalse(self.posts)

    def test_left_then_right_despite_continuous_motion_flag(self):
        self.ack_only = True
        self.contact = True
        held = HeldBottle("test", "blue", "left", (0, 0, 0), .501)
        self.assertIsNone(prepare_pour_pose("offline:8088", held))
        self.assertEqual(self.jobs, [
            dict(side=side, targets=[list(map(radians, goals))], speed=radians(5))
            for side, goals in POUR_POSE_DEG.items()
        ])
        self.assertGreaterEqual(self.posts.count("/api/control/heartbeat"), 2)
        self.assertNotIn("/api/stop", self.posts)
        self.assertEqual(self.posts[-1], "/api/control/release")

    def test_right_bottle_sends_preparation_targets_holding_arm_first(self):
        self.contact = True

        def right_grip(status):
            status["readings"]["left_grip"]["position"] = -.004
            status["readings"]["right_grip"]["position"] = .520
        self.hook = right_grip
        held = HeldBottle("test", "green", "right", (0, 0, 0), .520)
        prepare_pour_pose("offline:8088", held)
        self.assertEqual(self.jobs, [
            dict(side=side, targets=[list(map(radians, RIGHT_POUR_POSE_DEG[side]))], speed=radians(5))
            for side in ("right", "left")
        ])

    def test_no_motion_without_confirmation(self):
        with self.assertRaises(RobotError):
            prepare_pour_pose("offline")
        self.http.assert_not_called()

    def test_no_takeover(self):
        self.hook = lambda s: s.update(owned=True)
        with self.assertRaises(RobotError):
            prepare_pour_pose("offline", "left")
        self.assertEqual(self.posts, [])

    def test_running_at_full_progress_starts_right_without_waiting_for_success(self):
        self.positions["left"] = list(map(radians, (-3.856, 125.561, -73.487, -57.014, .710, 21.912)))
        prepare_pour_pose("offline", "left")
        self.assertEqual([job["side"] for job in self.jobs], ["left", "right"])
        self.assertEqual(self.job["state"], "running")
        self.assertAlmostEqual(self.t, 102.)
        self.assertNotIn("/api/stop", self.posts)

    def test_paused_joint_readings_do_not_block_handover(self):
        def paused(status):
            if status["job"]:
                status["arm_poll_paused"] = True
                status["readings"].pop("left_joints")
                status["readings"].pop("right_joints")
        self.hook = paused
        prepare_pour_pose("offline", "left")
        self.assertEqual(len(self.jobs), 2)

    def test_failure_wins_even_at_full_progress(self):
        def failed(status):
            if status["job"].get("progress") == 1.:
                status["job"]["state"] = "cancelled"
        self.hook = failed
        with self.assertRaisesRegex(RobotError, "cancelled"):
            prepare_pour_pose("offline", "left")
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])

    def test_lost_submission_reply_stops_without_resending(self):
        def lost_reply(method, path, body, headers):
            self.request(method, path, body, headers)
            if path == "/api/joints":
                raise TimeoutError("no reply")
        self.http.return_value.request.side_effect = lost_reply
        with self.assertRaises(TimeoutError):
            prepare_pour_pose("offline", "left")
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])

    def test_explicit_conflict_waits_for_same_left_job_to_finish(self):
        conflicts = []

        def reject_busy(method, path, body, headers):
            if path == "/api/joints" and self.job.get("state") == "running":
                conflicts.append(json.loads(body)["side"])
                response = BytesIO()
                response.status = 409
                self.http.return_value.getresponse.return_value = response
                return
            self.request(method, path, body, headers)

        self.http.return_value.request.side_effect = reject_busy
        prepare_pour_pose("offline", "left")
        self.assertEqual(conflicts, ["right"])
        self.assertEqual([j["side"] for j in self.jobs], ["left", "right"])
        self.assertNotIn("/api/stop", self.posts)

    def test_incomplete_progress_does_not_start_right(self):
        def incomplete(status):
            if status["job"]:
                status["job"].update(state="running", progress=.9999)
        self.hook = incomplete
        with self.assertRaises(RobotTimeout):
            prepare_pour_pose("offline", "left")
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])

    def test_abort_conditions_during_left_job(self):
        for update in (
            lambda s: s.update(mine=False),
            lambda s: s.update(estopped=True),
            lambda s: s.update(fault="test"),
            lambda s: s["drive"].update(active=True),
            lambda s: s["job"].update(state="failed"),
            lambda s: s["job"].update(state="cancelled"),
            lambda s: s["job"].update(id="changed"),
            lambda s: s["readings"]["health"]["motion"].update(is_navigating=True),
            lambda s: s["readings"]["left_grip"].update(position=.099),
            lambda s: s["readings"]["health"]["execution"].update(is_holding_object=False),
        ):
            with self.subTest(update=update):
                self.job = {}
                self.jobs.clear()
                self.posts.clear()
                self.hook = lambda s: update(s) if s["job"] else None
                with self.assertRaises(RobotError):
                    prepare_pour_pose("offline", "left")
                self.assertEqual(len(self.jobs), 1)
                self.assertEqual(self.posts[-2:], ["/api/stop", "/api/control/release"])

    def test_port_selection(self):
        for server in ["offline", "offline:50051", "x2://offline:50051", "http://offline:8088"]:
            self.assertEqual(PourConsole(server).port, 8088)
        self.assertEqual(PourConsole("offline:50051", 9090).port, 9090)
