"""Unmodified pose routines over the actual runtime and fake console HTTP."""

import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import BytesIO, StringIO
from math import radians
from types import SimpleNamespace
from unittest.mock import Mock, patch

from controller.adapters.console import RuntimeConsoleAdapter, RuntimeJ6Adapter
from controller.adapters.grasp import GraspAdapter
from controller.examples.module_fixtures import TASK
from controller.live_status import LiveOutput
from controller.tests.test_live import LiveGrasp, upright_round
from controller.tests.test_live import build as build_controller
from grab_and_move import HeldBottle, finish_move, prepare_move, prepare_pour_pose
from grab_and_move.pour_console import JointJobConflict
from grab_and_move.prepare_pour import POUR_POSE_DEG
from pouring_api import J6Controller
from pouring_api.tests.test_j6 import holding_status
from robot.errors import RobotError, RobotTimeout
from robot.tests.test_x1_offline import device, make_round
from robot.tests.test_x1_runtime import LIMITS, FakeX1, build
from robot.tests.test_x1_sdk import build as sdk_build


class ConsoleCase(unittest.TestCase):
    """Vendor SDK stubs and an in-memory HTTP console sharing one simulated lease."""

    def setUp(self):
        self.now = 100.0
        self.job = {}
        self.height = 0.4
        self.posts = []
        self.requests = []
        self.polls = 0
        self.conflicts = 0
        self.lost_reply = False
        self.ack_only = False
        self.hook = lambda status: None
        self.connection, sdk, _ = sdk_build([])
        system = sdk.SystemStub(None)
        system.reply("get_model_type", SimpleNamespace(model_type="EX001"))
        sdk.SystemStub = lambda channel: system
        self.fake = FakeX1(make_round())
        self.connection.read_state = self.fake.read_state
        for target, value in (
            ("robot.x1_sdk.HTTPConnection", self.http),
            ("grab_and_move.pour_console.HTTPConnection", Mock(side_effect=AssertionError)),
            ("grab_and_move.prepare_pour.sleep", self.advance),
            ("grab_and_move.prepare_pour.monotonic", lambda: self.now),
            ("grab_and_move.move_pose.sleep", self.advance),
            ("grab_and_move.move_pose.monotonic", lambda: self.now),
            ("grab_and_move.pour_console.sleep", self.advance),
            ("grab_and_move.pour_console.monotonic", lambda: self.now),
        ):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def advance(self, seconds):
        self.now += seconds

    def http(self, host, port, timeout):
        # Each HTTP request gets its own response, including background pulses.
        conn = Mock()

        def request(method, path, body, headers):
            if path not in ("/api/status", "/api/control/acquire"):
                self.assertEqual(headers["x-control-token"], "shared")
            self.requests.append(path)
            data, code = {}, 200
            if path == "/api/status":
                data = {"connected": True, "owned": False, "estopped": False}
            elif path == "/api/control/acquire":
                data = {"token": "shared"}
            elif path in ("/api/status?page=arms", "/api/status?page=lift-head"):
                self.assertEqual(method, "GET")
                data = self.status()
            elif path in ("/api/joints", "/api/lift"):
                self.assertEqual(method, "POST")
                command = json.loads(body)
                self.posts.append(command)
                side = command.get("side") or command.get("sides", [None])[0]
                self.assertEqual(path, "/api/lift" if side is None else "/api/joints")
                if self.conflicts and side == "right":
                    self.conflicts -= 1
                    code = 409
                else:
                    self.polls = 0
                    self.job = {"id": len(self.posts), "kind": path.split("/")[-1], "state": "running"}
                    if self.lost_reply:
                        raise TimeoutError("reply lost")
                    if not self.ack_only:
                        data = {"job_id": self.job["id"]}
                    code = 202
            else:
                self.assertIn(path, ("/api/control/heartbeat", "/api/control/release", "/api/stop"))
            response = BytesIO(json.dumps(data).encode())
            response.status = code
            conn.getresponse.return_value = response

        conn.request.side_effect = request
        return conn

    def status(self):
        if self.job:
            self.polls += 1
            self.job["progress"] = min(self.polls / 2, 1.0)
            if self.polls > 2:
                self.job["state"] = "succeeded"
                self.job.setdefault("finished", self.now)
                if self.job["kind"] == "lift":
                    self.height = self.posts[-1]["target"]
        readings = {
            "health": {
                "health": {"active_error_count": 0},
                "safety": {"emergency_stop_active": False, "fault_alerts": []},
                "motion": {"is_navigating": False, "is_moving": False},
                "execution": {"is_holding_object": True},
            },
            "left_grip": {"position": 0.5},
            "mode": {"mode": 1},
            "lift": {"position": self.height},
            "left_joints": {"position": [0.0] * 6},
            "right_joints": {"position": [0.0] * 6},
        }
        data = {
            "mine": True,
            "owned": True,
            "connected": True,
            "estopped": False,
            "readings": readings,
            "reading_times": dict.fromkeys(readings, self.now),
            "time": self.now,
            "job": dict(self.job),
        }
        self.hook(data)
        return data

    def use_fake_devices(self):
        self.fake.round_data = upright_round()
        self.connection.read_frame = self.fake.read_frame
        self.connection.move_joint = self.fake.move_joint
        self.connection.set_gripper = self.fake.set_gripper


class ConsoleTests(ConsoleCase):
    def setUp(self):
        super().setUp()
        self.runtime = build(self.connection)

    def prepare(self):
        held = HeldBottle(self.runtime.session_id, "blue", "left", (0, 0, 0), 0.5)
        prepare_pour_pose(RuntimeConsoleAdapter(self.runtime.grasp()), held)

    def handoff(self):
        obs = self.runtime.grasp().get_observation(required=(), timeout_s=1)
        return self.runtime.handoff(arm="left", handoff_id="hold", observation_id=obs.observation_id)

    def finish(self):
        self.handoff()
        self.runtime.reset()
        self.runtime.finish()

    def test_lift_skew_resamples_once_without_replaying_motion(self):
        self.runtime = build(self.connection, limits=replace(LIMITS, sample_s=2.))
        self.connection.read_lift_pair = Mock(return_value=make_round(100.25))

        def during_lift(status):
            if self.job.get("kind") == "lift" and self.polls == 1:
                bad = make_round(lift=device({"position": .786}, 100.12))
                with patch.object(self.connection, "read_state", return_value=bad):
                    state = self.runtime._session.sample(.5)
                self.assertEqual(state.lift.height_m, .78)
                self.assertEqual(state.head.sampled_at_s, bad["head"]["received"])

        self.hook = during_lift
        stream = StringIO()
        with self.runtime, redirect_stdout(StringIO()):
            prepare_move(RuntimeConsoleAdapter(self.runtime.grasp()), "left")
            self.assertIsNone(self.runtime._lift_request())
            self.runtime._session.sample(.5)
            output = LiveOutput(stream)
            output.sample(self.runtime, "grasp")
            output.sample(self.runtime, "grasp")
            self.finish()
        self.assertEqual(self.requests.count("/api/lift"), 1)
        self.connection.read_lift_pair.assert_called_once()
        event, = [e for e in map(json.loads, stream.getvalue().splitlines()) if e["kind"] == "lift_check"]
        self.assertEqual(event["outcome"], "resampled")
        self.assertAlmostEqual(event["original"]["skew_ms"], 120.)
        self.assertAlmostEqual(event["retry"]["skew_ms"], 20.)
        self.assertEqual(event["original"]["lift_m"], .786)
        self.assertEqual(event["retry"]["joint_m"], .78)

    def test_move_and_pour_poses_share_one_lease_through_reset(self):
        self.ack_only = True
        with self.runtime:
            held = HeldBottle(self.runtime.session_id, "blue", "left", None, 0.5)
            console = RuntimeConsoleAdapter(self.runtime.grasp())
            prepare_move(console, held)
            finish_move(console, held)
            prepare_pour_pose(console, held, wait_for_success=True)
            self.handoff()
            with self.assertRaisesRegex(RobotError, "inactive_grant"):
                console.status(lift=True)
            reset = RuntimeConsoleAdapter(self.runtime.reset())
            prepare_move(reset, held)
            finish_move(reset, held)
            self.assertNotIn("/api/control/release", self.requests)
            self.runtime.finish()
        move = [
            {"target": 0.5, "speed": 0.05},
            {"sides": ["right"], "targets": [[0.0] * 6], "speed": radians(5)},
            {"sides": ["left"], "targets": [[0.0] * 6], "speed": radians(5)},
            {"target": 0.4, "speed": 0.05},
        ]
        self.assertEqual(self.posts[:4], move)
        self.assertEqual([cmd["side"] for cmd in self.posts[4:6]], ["left", "right"])
        self.assertEqual(self.posts[6:], move)
        self.assertEqual(self.requests.count("/api/control/acquire"), 1)
        self.assertEqual(self.requests.count("/api/control/release"), 1)
        self.assertNotIn("/api/stop", self.requests)

    def test_move_reservation_covers_stale_lift_feedback_and_both_home_jobs(self):
        active = []
        with self.runtime:
            devices = self.runtime.grasp()
            obs = devices.get_observation(required=(), timeout_s=1)
            ctx = devices.create_action_context(observation_id=obs.observation_id, timeout_s=1)

            def probe(data):
                if not self.job:
                    return
                active.append(self.runtime.status.device)
                if self.job["kind"] == "lift" and self.polls == 3:
                    data["reading_times"]["lift"] -= 1.0
                if self.job["kind"] == "lift" and self.polls == 4:
                    # The reservation remains active while waiting for measured arrival.
                    self.assertIsNone(self.runtime._lift_request())
                if self.job["state"] == "succeeded":
                    del data["job"]["progress"]  # Success does not require a progress value.
                result = devices.gripper.open("left", 0.5, context=ctx)
                self.assertEqual(result.error.code, "busy")
                with self.assertRaisesRegex(RobotError, "invalid_control_transfer"):
                    self.runtime.handoff(arm="left", handoff_id="hold", observation_id=obs.observation_id)

            self.hook = probe
            prepare_move(RuntimeConsoleAdapter(devices), "left")
            self.assertEqual(active, ["lift"] * 4 + ["right_arm"] * 3 + ["left_arm"] * 3)
            pages = [p for p in self.requests if p.startswith("/api/status?page=")]
            self.assertEqual(pages[2:6], ["/api/status?page=lift-head", "/api/status?page=arms"] * 2)
            self.finish()

    def test_wrong_lift_height_times_out_before_homing(self):
        self.hook = lambda data: data["readings"]["lift"].update(position=0.4)
        with self.assertRaises(RobotTimeout), self.runtime:
            prepare_move(RuntimeConsoleAdapter(self.runtime.grasp()), "left")
        self.assertEqual(self.posts, [{"target": 0.5, "speed": 0.05}])
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_full_progress_alone_cannot_unlock_motion_after_lift_or_home(self):
        with self.runtime:
            console = RuntimeConsoleAdapter(self.runtime.grasp())
            with console.control():
                for submit in (lambda: console.lift(0.5), lambda: console.joint_home("right")):
                    submit()
                    console.status()
                    job = console.status()["job"]
                    self.assertEqual((job["state"], job["progress"]), ("running", 1.0))
                    with self.assertRaisesRegex(RobotError, "console_not_ready"):
                        console.joint_home("left")
                    self.assertEqual(console.status()["job"]["state"], "succeeded")
            self.finish()
        self.assertEqual(len(self.posts), 2)

    def test_lost_lease_on_lift_page_blocks_homing(self):
        self.hook = lambda data: data.update(mine=False) if self.job else None
        with self.assertRaisesRegex(RobotError, "console_lease_lost"), self.runtime:
            prepare_move(RuntimeConsoleAdapter(self.runtime.grasp()), "left")
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_lift_reply_loss_never_resubmits(self):
        self.lost_reply = True
        with self.assertRaisesRegex(TimeoutError, "reply lost"), self.runtime:
            finish_move(RuntimeConsoleAdapter(self.runtime.grasp()), "left")
        self.assertEqual(self.posts, [{"target": 0.4, "speed": 0.05}])
        self.assertEqual(self.requests.count("/api/stop"), 1)
        self.assertEqual(self.requests[-1], "/api/control/release")

    def test_wrong_job_kind_cannot_complete_lift(self):
        self.hook = lambda data: data["job"].update(kind="joints") if self.job else None
        with self.assertRaisesRegex(RobotError, "console_job_replaced"), self.runtime:
            prepare_move(RuntimeConsoleAdapter(self.runtime.grasp()), "left")
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_home_conflict_is_not_a_pour_handover_retry(self):
        self.conflicts = 1
        with self.assertRaises(JointJobConflict), self.runtime:
            prepare_move(RuntimeConsoleAdapter(self.runtime.grasp()), "left")
        self.assertEqual(len(self.posts), 2)
        self.assertEqual(self.posts[-1]["sides"], ["right"])
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_stop_during_lift_prevents_both_home_commands(self):
        def stop(data):
            if data["job"].get("state") == "succeeded":
                self.runtime.stop(reason="operator_stop")

        self.hook = stop
        with self.assertRaisesRegex(RobotError, "inactive_grant"), self.runtime:
            prepare_move(RuntimeConsoleAdapter(self.runtime.grasp()), "left")
        self.assertEqual(self.runtime.stop_result.reason, "operator_stop")
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_invalid_move_targets_or_lease_options_do_not_send(self):
        with self.runtime:
            console = RuntimeConsoleAdapter(self.runtime.grasp())
            with (self.assertRaisesRegex(RobotError, "unsupported_console_lease_options"),
                  console.control(lease_timeout_s=2)):
                self.fail("independent lease")
            with self.assertRaisesRegex(RobotError, "console_not_ready"):
                console.lift(0.5)
            with console.control():
                for height in (-0.01, 0.79, float("nan"), True):
                    with self.assertRaises((RobotError, ValueError)):
                        console.lift(height)
                with self.assertRaisesRegex(RobotError, "invalid_console_target"):
                    console.joint_home("both")
            self.finish()
        self.assertEqual(self.posts, [])

    def test_task_switches_from_console_to_sdk_and_reset_with_one_lease(self):
        self.use_fake_devices()

        def prepare(devices):
            self.assertIn("set_gripper:left", self.fake.calls)
            prepare_pour_pose(RuntimeConsoleAdapter(devices), "left")

        runtime, controller = build_controller(
            self.connection, grasp_factory=lambda devices: GraspAdapter(LiveGrasp(devices, prepare))
        )
        with runtime:
            result = controller.run(TASK, initial_volume_ml=0)
            self.assertTrue(result.success, result.error)
            self.assertEqual(runtime.phase, "finished")
            self.assertEqual(result.pour.measured_ml, 40)
        self.assertEqual([cmd["side"] for cmd in self.posts], ["left", "right"])
        self.assertIn("move_joint:left", self.fake.calls)
        self.assertEqual(self.fake.calls.count("set_gripper:left"), 2)
        self.assertEqual(self.requests.count("/api/control/acquire"), 1)
        self.assertEqual(self.requests.count("/api/control/release"), 1)
        self.assertNotIn("/api/stop", self.requests)

    def test_running_at_full_progress_uses_single_lease_and_no_extra_poll(self):
        self.ack_only = True
        with self.runtime:
            self.prepare()
            self.assertEqual(
                self.posts,
                [
                    {"side": side, "targets": [list(map(radians, goals))], "speed": radians(5)}
                    for side, goals in POUR_POSE_DEG.items()
                ],
            )
            self.assertAlmostEqual(self.now, 100.8)
            self.assertEqual(self.job["state"], "running")
            self.assertEqual(self.runtime.motion_state, "IDLE")
            self.assertNotIn("/api/control/release", self.requests)
            self.finish()
        self.assertEqual(self.requests.count("/api/control/acquire"), 1)
        self.assertEqual(self.requests.count("/api/control/release"), 1)
        self.assertIn("/api/control/heartbeat", self.requests)
        self.assertNotIn("/api/stop", self.requests)

    def test_explicit_409_is_retried_only_after_left_succeeds(self):
        self.conflicts = 1
        with self.runtime:
            self.prepare()
            self.assertEqual([cmd["side"] for cmd in self.posts], ["left", "right", "right"])
            self.assertAlmostEqual(self.now, 101.0)
            self.finish()
        self.assertNotIn("/api/stop", self.requests)

    def test_paused_joint_readings_do_not_delay_switch(self):
        def pause(data):
            if data["job"]:
                data["arm_poll_paused"] = True
                del data["readings"]["left_joints"], data["readings"]["right_joints"]

        self.hook = pause
        with self.runtime:
            self.prepare()
            self.assertEqual(len(self.posts), 2)
            self.assertAlmostEqual(self.now, 100.8)
            self.finish()

    def test_hold_lost_during_left_job_stops_sequence(self):
        def lose_hold(data):
            if data["job"]:
                data["readings"]["health"]["execution"]["is_holding_object"] = False

        self.hook = lose_hold
        with self.assertRaisesRegex(RobotError, "夹持未确认"), self.runtime:
            self.prepare()
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_out_of_range_target_is_not_sent(self):
        with self.assertRaisesRegex(RobotError, "invalid_console_target"), self.runtime:
            console = RuntimeConsoleAdapter(self.runtime.grasp())
            with console.control():
                console.joints("left", (4.0,) * 6, 0.1)
        self.assertEqual(self.posts, [])

    def test_second_conflict_stops(self):
        self.conflicts = 2
        with self.assertRaises(JointJobConflict), self.runtime:
            self.prepare()
        self.assertEqual(len(self.posts), 3)
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_timeout_after_post_never_replays(self):
        self.lost_reply = True
        with self.assertRaisesRegex(TimeoutError, "reply lost"), self.runtime:
            self.prepare()
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.requests.count("/api/stop"), 1)
        self.assertEqual(self.requests[-1], "/api/control/release")

    def test_pour_j6_reuses_lease_and_waits_for_actual_success(self):
        def feedback(status):
            holding_status(status)
            if self.job and self.job["state"] == "succeeded":
                status["readings"]["left_joints"]["position"] = self.posts[-1]["targets"][0]

        self.hook = feedback
        self.ack_only = True
        with self.runtime, patch("pouring_api.j6.sleep", self.advance):
            with self.assertRaisesRegex(RobotError, "requires_pour"):
                RuntimeJ6Adapter(self.runtime.grasp())
            adapter = RuntimeJ6Adapter(self.handoff())
            with self.assertRaisesRegex(RobotError, "持瓶侧"):
                J6Controller(adapter, arm="right")
            wrist = J6Controller(adapter)
            self.assertAlmostEqual(wrist.rotate_j6(10, 5).result(timeout=2).actual_deg, 10)
            self.assertGreater(self.polls, 3)
            self.assertAlmostEqual(wrist.return_to_ready(10).result(timeout=2).actual_deg, 0)
            self.assertNotIn("/api/control/release", self.requests)
            self.runtime.reset()
            with self.assertRaisesRegex(RobotError, "inactive_grant"):
                adapter.status()
            self.runtime.finish()
        self.assertEqual(len(self.posts), 2)
        self.assertEqual(self.requests.count("/api/control/acquire"), 1)
        self.assertEqual(self.requests.count("/api/control/release"), 1)
        self.assertNotIn("/api/stop", self.requests)

    def test_j6_runtime_retries_refusal_then_recovers_lost_ack_under_one_lease(self):
        def feedback(status):
            holding_status(status)
            if self.job and self.job["state"] == "succeeded":
                status["readings"]["left_joints"]["position"] = self.posts[-1]["targets"][0]

        self.hook = feedback
        self.lost_reply = True
        submit = self.connection.submit_joints
        attempts = []

        def flaky(*args):
            attempts.append(args)
            if len(attempts) == 1:
                raise ConnectionRefusedError("connect refused")
            return submit(*args)

        with self.runtime, patch("pouring_api.j6.sleep", self.advance), \
                patch.object(self.connection, "submit_joints", side_effect=flaky):
            wrist = J6Controller(RuntimeJ6Adapter(self.handoff()))
            self.assertAlmostEqual(wrist.rotate_j6(8, 5).result(timeout=2).actual_deg, 8)
            self.runtime.reset()
            self.runtime.finish()
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0][:3], attempts[1][:3])
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.requests.count("/api/control/acquire"), 1)
        self.assertNotIn("/api/stop", self.requests)

    def test_pour_adapter_rejects_unrelated_commands(self):
        with self.runtime:
            adapter = RuntimeJ6Adapter(self.handoff())
            with adapter.control():
                status = adapter.status()
                status["readings"]["left_joints"]["position"][0] = .1
                with self.assertRaises(RobotError):
                    adapter.joints("left", (.1, 0., 0., 0., 0., .1), .1)
                with self.assertRaises(RobotError):
                    adapter.joints("right", (0.,) * 6, .1)
                with self.assertRaises(RobotError):
                    adapter.joints("left", (0.,) * 6, 1.)
                with self.assertRaises(RobotError):
                    adapter.joint_home("left")
                with self.assertRaises(RobotError):
                    adapter.lift(.5)
            self.runtime.reset()
            self.runtime.finish()
        self.assertFalse(self.posts)

    def test_stage_authority_and_reset(self):
        with self.runtime:
            old = RuntimeConsoleAdapter(self.runtime.grasp())
            with self.assertRaisesRegex(RobotError, "console_not_ready"):
                old.joints("left", (0.0,) * 6, 0.1)
            pour = self.handoff()
            with self.assertRaisesRegex(RobotError, "console_requires"):
                RuntimeConsoleAdapter(pour)
            with self.assertRaisesRegex(RobotError, "inactive_grant"):
                old.ready()
            with self.assertRaisesRegex(RobotError, "console_requires"):
                RuntimeConsoleAdapter(self.runtime.pause())
            prepare_pour_pose(RuntimeConsoleAdapter(self.runtime.reset()), "left")
            self.runtime.finish()
        self.assertEqual(len(self.posts), 2)

    def test_sdk_and_handoff_excluded_during_both_jobs(self):
        with self.runtime:
            devices = self.runtime.grasp()
            obs = devices.get_observation(required=(), timeout_s=1)
            ctx = devices.create_action_context(observation_id=obs.observation_id, timeout_s=1)
            arms = []

            def probe(data):
                if not data["job"]:
                    return
                arms.append(self.runtime.status.device)
                result = devices.gripper.open("left", 0.5, context=ctx)
                self.assertEqual(result.error.code, "busy")
                with self.assertRaisesRegex(RobotError, "invalid_control_transfer"):
                    self.runtime.handoff(arm="left", handoff_id="test", observation_id=obs.observation_id)

            self.hook = probe
            self.prepare()
            self.assertEqual(arms, ["left_arm"] * 2 + ["right_arm"] * 2)
            self.finish()

    def test_lost_lease_stops_before_second_arm(self):
        self.hook = lambda data: data.update(mine=False) if self.job else None
        with self.assertRaisesRegex(RobotError, "console_lease_lost"), self.runtime:
            self.prepare()
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_failed_job_at_full_progress_stops(self):
        def fail(data):
            if data["job"].get("progress") == 1.0:
                data["job"]["state"] = "cancelled"

        self.hook = fail
        with self.assertRaisesRegex(RobotError, "cancelled"), self.runtime:
            self.prepare()
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_incomplete_progress_times_out(self):
        self.hook = lambda data: data["job"].update(progress=0.9999) if self.job else None
        with self.assertRaises(RobotTimeout), self.runtime:
            self.prepare()
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_replacement_does_not_release_pending_job(self):
        self.hook = lambda data: data["job"].update(id="other", progress=1.0) if self.job else None
        with self.assertRaisesRegex(RobotError, "console_job_replaced"), self.runtime:
            self.prepare()
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_exit_without_polling_pending_job_stops(self):
        with self.assertRaisesRegex(RobotError, "console_job_incomplete"), self.runtime:
            console = RuntimeConsoleAdapter(self.runtime.grasp())
            with console.control():
                console.joints("left", (0.0,) * 6, 0.1)
        self.assertEqual(self.requests.count("/api/stop"), 1)

    def test_stop_during_poll_revokes_sequence(self):
        def stop(data):
            if data["job"]:
                self.runtime.stop(reason="operator_stop")

        self.hook = stop
        with self.assertRaisesRegex(RobotError, "inactive_grant"), self.runtime:
            self.prepare()
        self.assertEqual(self.runtime.stop_result.reason, "operator_stop")
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.requests.count("/api/stop"), 1)
