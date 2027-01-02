"""离线串联真实抓瓶状态机、升降/关节任务与五阶段路线跟踪。"""

from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from math import radians
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from grab_and_move import BaseGoal, load_standard_route
from grab_and_move.pour_console import ConsoleHTTPError
from grab_and_move.test import live_trip as live
from grab_and_move.test.pick_console import MODE_READ_PENDING, SIDES
from grab_and_move.test.test_live_pick import CAL, Console
from grab_and_move.test.test_live_round_trip import RoundTripRig
from grab_and_move.test.test_pick_vision import answer, unpack
from robot.errors import RobotError, StopUnconfirmed, TransientReadError


class TripRig(RoundTripRig, live.TripConsole):
    # 使用联测入口的实际负载和停稳检查，底盘和控制台命令由模拟器执行。
    motion_flags = live.TripConsole.motion_flags
    stationary = live.TripConsole.stationary
    _call = live.TripConsole._call

    def __init__(self, pick):
        super().__init__()
        self.pick = pick
        self.contact = None
        self.drive_opening = None
        self.drop_map = None
        self.restarts = []
        self.on_restart = None

    def map_sample(self):
        if self.drop_map and self.drop_map():
            raise TimeoutError("GetPoseStream")
        return self.pose()

    def get_pose_stream(self, timeout):
        yield json.loads(json.dumps(self.map_sample()), object_hook=lambda obj: NS(**obj))

    def _request_once(self, path, body=None, *, timeout_s=1.):
        if path == "rpc" and body["key"] == "ChassisController/GetPoseStream":
            raise AssertionError("联测必须经 SDK 读取位姿")
        if path == "rpc" and body["key"] == "Navigation/GetMapList":
            assert not self._token and not self.enabled and self.mode == 1
            assert not self.commands or self.commands[-1] == (0., 0.)
            return dict(header=dict(is_success=True), map_list=["tray_map_01"])
        if path == "rpc" and body["key"] == "Navigation/StartLocalization":
            assert self._token and not self.enabled and self.mode == 1
            assert body["data"] == dict(map_name="tray_map_01", use_init_pose=False)
            self.restarts.append(len(self.commands))
            self.drop_map = None
            if self.on_restart:
                self.on_restart()
            return dict(is_success=True)
        if path == "rpc" and body["key"] == "RobotStatus/GetRobotStatus":
            health = self.pick.readings()["readings"]["health"]
            health["execution"]["is_holding_object"] = self.contact
            health["motion"]["is_moving"] = bool(self.commands and any(self.commands[-1]))
            return {"json": json.dumps(health)}
        if path == "rpc" and body["key"] == "ChassisController/GetOdometry":
            odom = self.pose()
            odom["header"]["frame_id"] = "odom"
            odom["pose"] = {"pose": odom["pose"]}
            return odom
        if path == "control/acquire":
            assert not self.pick._token
        result = super()._call(path, body, timeout_s=timeout_s)
        if "readings" in result:
            result["readings"]["health"]["execution"]["is_holding_object"] = self.contact
            for arm in ("left", "right"):
                result["readings"][arm+"_grip"] = dict(position=self.pick.grips[arm])
                result["reading_times"][arm+"_grip"] = self.now
        return result

    def command(self, backend, v, w):
        super().command(backend, v, w)
        if self.drive_opening is not None and (v or w):
            self.pick.grips[self.arm] = self.drive_opening


class TripTests(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(self.output))
        self.enterContext(patch("builtins.input", side_effect=AssertionError("不应等待终端输入")))
        self.pick = Console()
        self.rig = r = TripRig(self.pick)
        self.enterContext(r.simulated_stream())
        self.connect = self.enterContext(patch.object(live, "TripConsole", return_value=r))
        self.pick_connect = self.enterContext(patch.object(live, "PickHTTP", return_value=self.pick))
        self.enterContext(patch("grab_and_move.test.pick_console.sleep"))
        for module in ("move_pose", "prepare_pour", "pour_console", "route_execution",
                       "test.live_round_trip", "test.live_compare", "test.live_trip", "test.route_recovery"):
            self.enterContext(patch(f"grab_and_move.{module}.monotonic", lambda: self.rig.now))
            self.enterContext(patch(f"grab_and_move.{module}.sleep", lambda seconds: self.rig.sleep(seconds)))
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="", OPENAI_MODEL=""))
        self.client = Mock()
        self.client.chat.completions.create.side_effect = self.model
        self.openai = Mock(return_value=nullcontext(self.client))
        sdk = NS(ChassisControllerStub=lambda ch: self.rig, ChassisControlMode=NS(VELOCITY=2),
                 ChassisVelocity=NS, ChassisControlModeParam=NS)
        self.enterContext(patch.dict("sys.modules", {
            "openai": NS(OpenAI=self.openai), "grpc": NS(insecure_channel=lambda *a, **kw: nullcontext()),
            "x2robot": NS(sdk=sdk), "x2robot.sdk": sdk}))
        (self.directory/"common.json").write_text(json.dumps(CAL))
        for side in ("left", "right"):
            slot = side + "_near"
            (self.directory/(slot + ".json")).write_text(json.dumps(dict(position=slot, calibration_id="test")))

    def model(self, **request):
        data = unpack(request)
        self.assertNotIn("checkpoint", data)
        if "target_color" in data:
            color = data["target_color"]
            slot = "right_near" if color == "red" else "left_near"
            return answer(dict(capture_seq=data["capture_seq"], target_color=color, position=slot,
                               bottle_center_pixel=[1, 2], bottle_top_pixel=[1, 0], bottle_bottom_pixel=[1, 3]))
        pose = data["arms"][data["arm"]]["endpoint"]
        if data["subtask"]["action"] == "lift":
            pose["position_m"][2] += .05
        else:
            pose["position_m"][0] += -.04 if data["subtask"]["action"] == "retreat" else .03
        return answer(dict(capture_seq=data["capture_seq"], is_final_step=True, **pose))

    def cli(self, direction, *options):
        return live.main([direction, "--server", "offline:8088", "--log-dir", str(self.directory/"logs"),
                          "--calibration-dir", str(self.directory), *options])

    def log(self):
        return json.loads(next((self.directory/"logs").glob("*.json")).read_text())

    def outbound(self, color):
        with patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_MODEL="offline"):
            return self.cli("outbound", "--color", color, "--execute")

    def test_console_motion_rejected_before_connecting(self):
        for direction in ("outbound", "carry", "return"):
            with self.subTest(direction=direction), self.assertRaises(SystemExit):
                self.cli(direction, "--backend", "console", "--execute")
        self.connect.assert_not_called()

    def test_missing_sdk_never_falls_back_to_console(self):
        self.rig.height = .50
        self.pick.grips["left"] = .517
        with patch.dict("sys.modules", {"x2robot": None, "x2robot.sdk": None}):
            self.assertEqual(self.cli("carry", "--execute"), 1)
        self.assertIn("无法加载底盘 SDK", self.output.getvalue())
        self.connect.assert_not_called()
        self.assertNotIn("control/acquire", self.rig.calls)
        self.assertFalse(self.rig.commands or self.rig.jobs or self.rig.restarts)

    def test_preview_and_check_are_read_only(self):
        self.assertEqual(self.cli("outbound", "--color", "red"), 0)
        self.assertEqual(self.cli("return"), 0)
        self.connect.assert_not_called()
        self.assertEqual(self.cli("outbound", "--color", "red", "--check"), 0, self.output.getvalue())
        self.assertFalse(self.pick.calls)
        self.assertNotIn("control/acquire", self.rig.calls)
        self.openai.assert_not_called()

    def test_localization_only_with_or_without_trip_arguments(self):
        with patch.object(live.live_compare, "start_localization") as start:
            self.assertEqual(self.cli("outbound", "--color", "blue", "--start-localization"), 0)
            start.assert_called_once_with(self.rig)
            start.reset_mock()
            self.assertEqual(live.main(["--server", "offline:8088", "--start-localization"]), 0)
            start.assert_called_once_with(self.rig)
        self.pick_connect.assert_not_called()
        self.openai.assert_not_called()
        self.assertFalse(self.rig.calls)

    def test_localization_cannot_run_with_check_or_execute(self):
        for mode in ("--check", "--execute"):
            with self.subTest(mode=mode), self.assertRaises(SystemExit):
                self.cli("outbound", "--color", "blue", "--start-localization", mode)
        with self.assertRaises(SystemExit):
            live.main(["--start-localization"])
        with self.assertRaises(SystemExit):
            live.main(["--server", "offline:8088", "--check"])
        self.connect.assert_not_called()

    def test_wrong_position_aborts_before_opening_gripper(self):
        with patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_MODEL="offline"):
            result = self.cli("outbound", "--color", "red", "--position", "left_near", "--execute")
        self.assertEqual(result, 1)
        self.assertIn("识别瓶位与指定原瓶位不一致", self.output.getvalue())
        self.assertFalse(any(key in ("pose", "gripper") for key, _ in self.pick.calls))
        self.assertFalse(self.rig.jobs or self.rig.commands)

    def test_right_outbound_free_then_final_pose(self):
        self.assertEqual(self.outbound("red"), 0, self.output.getvalue())
        log = self.log()
        self.assertTrue(log["ok"])
        self.assertEqual([s["trial"] for s in log["steps"]], ["pick", "prepare", "to_tray_2", "finish", "pour_pose"])
        self.assertEqual(log["steps"][0]["position"], "right_near")
        self.assertTrue(log["steps"][0]["table_regrasp"])
        self.assertEqual(log["right_opening_rad"], .42)
        self.assertEqual(len(log["steps"][2]["stages"]), 5)
        self.assertLess(self.rig.p.distance(load_standard_route("to_tray_2", arm="right").goal), .02)
        self.assertGreater(self.rig.p.distance(load_standard_route("to_tray_2", arm="left").goal), .20)
        self.assertEqual(self.pick.grips, {"left": 1.526, "right": .42})
        self.assertEqual([j.get("target") or j.get("side") or j["sides"][0] for j in self.rig.jobs],
                         [.5, "right", "left", .4, "right", "left"])
        self.assertEqual(self.rig.height, .4)
        self.assertIsNone(self.rig._token)

    def test_release_403_only_rechecks_completed_pose_steps(self):
        r = self.rig
        send = r._request_once
        denied = []

        def request(path, *a, **kw):
            reply = send(path, *a, **kw)
            if path == "control/release" and len(r.jobs) in (3, 4, 6) and len(r.jobs) not in denied:
                denied.append(len(r.jobs))
                raise ConsoleHTTPError(path, 403)
            return reply

        with patch.object(r, "_request_once", request):
            self.assertEqual(self.outbound("red"), 0, self.output.getvalue())
        self.assertEqual(denied, [3, 4, 6])
        self.assertEqual(len(r.jobs), 6)
        steps = self.log()["steps"]
        self.assertTrue(all(steps[i]["release_recovery"]["verified"] for i in (1, 3, 4)))
        self.assertNotIn("release_recovery", steps[2])

    def test_right_home_then_lost_control_and_release_403_skips_already_home_left(self):
        r = self.rig
        send = r._request_once
        lost = False

        def request(path, *a, **kw):
            nonlocal lost
            reply = send(path, *a, **kw)
            if len(r.jobs) == 2 and not lost and (reply.get("job") or {}).get("state") == "succeeded":
                reply["mine"] = False
                lost = True
            if path == "control/release" and len(r.jobs) == 2 and not r.commands:
                raise ConsoleHTTPError(path, 403)
            return reply

        with patch.object(r, "_request_once", request):
            self.assertEqual(self.outbound("red"), 0, self.output.getvalue())
        recovery = self.log()["steps"][1]["release_recovery"]
        self.assertIn("控制权已丢失", recovery["prior"])
        self.assertTrue(recovery["verified"])
        self.assertEqual([j.get("target") or j.get("side") or j["sides"][0] for j in r.jobs],
                         [.5, "right", .4, "right", "left"])

    def test_release_403_cannot_override_fault_or_failed_pose_checks(self):
        for fault in ("owned", "wrong_job", "angles", "height", "lost_grip", "failed"):
            with self.subTest(fault=fault):
                r = self.rig = TripRig(self.pick)
                self.connect.return_value = r
                send = r._request_once
                rejected = False

                def request(path, *a, **kw):
                    nonlocal rejected
                    reply = send(path, *a, **kw)
                    if len(r.jobs) == 3 and path == "control/release":
                        rejected = True
                        raise ConsoleHTTPError(path, 403)
                    if len(r.jobs) == 3 and "readings" in reply:
                        if fault == "failed" and reply["job"]["state"] == "succeeded" and not rejected:
                            reply["job"].update(state="failed", error="original failure")
                        elif rejected:
                            if fault == "owned":
                                reply["owned"] = True
                            elif fault == "wrong_job":
                                reply["job"]["id"] = "other"
                            elif fault == "angles":
                                reply["readings"]["left_joints"]["position"] = [.2]*6
                            elif fault == "height":
                                reply["readings"]["lift"]["position"] = .44
                            elif fault == "lost_grip":
                                reply["readings"]["right_grip"]["position"] = .01
                    return reply

                self.pick.grips = dict.fromkeys(SIDES, 1.526)
                with patch.object(r, "_request_once", request):
                    self.assertEqual(self.outbound("red"), 1, self.output.getvalue())
                self.assertTrue(rejected)
                self.assertFalse(r.commands)
                if fault == "failed":
                    self.assertIn("original failure", self.output.getvalue())

    def prepared_log(self):
        self.rig.height = .50
        self.rig.job = dict(id="home", kind="joints", state="succeeded", progress=1., started=88., finished=99.)
        self.pick.grips["right"] = .532
        path = self.directory/"prepared.json"
        data = dict(time="1970-01-01T00:00:00+00:00", direction="outbound", server="offline:50051",
                    backend="sdk", map_name="tray_map_01", color="blue", arm="right", right_opening_rad=.54,
                    steps=[dict(trial="pick", ok=True, arm="right", color="blue", position="right_near",
                                start=1., opening_rad=.54), dict(trial="prepare", start=80., ok=False)],
                    ok=False, error="ConsoleHTTPError 控制台 control/release HTTP 403")
        path.write_text(json.dumps(data))
        return ("--color", "blue", "--resume-prepared", str(path))

    def test_prepared_check_then_confirmed_resume_preserves_bottle_and_skips_pick_and_home(self):
        args = self.prepared_log()
        self.assertEqual(self.cli("outbound", *args, "--check"), 0, self.output.getvalue())
        self.assertFalse(self.rig.jobs or self.rig.commands or self.rig.restarts)
        self.assertNotIn("control/acquire", self.rig.calls)
        with patch("builtins.input", return_value="RESUME"):
            self.assertEqual(self.cli("outbound", *args, "--execute"), 0, self.output.getvalue())
        self.openai.assert_not_called()
        self.pick_connect.assert_not_called()
        self.assertEqual([j.get("target") or j.get("side") for j in self.rig.jobs], [.4, "right", "left"])
        steps = self.log()["steps"]
        self.assertEqual(steps[0]["position"], "right_near")
        self.assertEqual(len(steps[2]["stages"]), 5)
        self.assertEqual(steps[-1]["trial"], "pour_pose")
        self.assertTrue(steps[-1]["ok"])

    def test_prepared_resume_refuses_wrong_job_held_side_or_changed_pose(self):
        args = self.prepared_log()
        self.rig.job["started"] = 10.
        self.assertEqual(self.cli("outbound", *args, "--check"), 1)
        self.rig.job["started"] = 88.
        self.pick.grips["right"] = .12
        self.assertEqual(self.cli("outbound", *args, "--check"), 1)
        self.pick.grips["right"] = .54
        self.assertEqual(self.cli("outbound", *args, "--position", "left_near", "--check"), 1)
        self.rig.angles["left"][2] = .1
        self.assertEqual(self.cli("outbound", *args, "--check"), 1)
        self.assertFalse(self.rig.jobs or self.rig.commands or self.rig.restarts)
        self.assertNotIn("control/acquire", self.rig.calls)

    def test_prepared_cancel_never_starts_localization_or_acquires(self):
        args = self.prepared_log()
        self.rig.drop_map = lambda: True
        with patch("builtins.input", return_value="cancel"):
            self.assertEqual(self.cli("outbound", *args, "--execute"), 1)
        self.assertIn("取消续跑", self.output.getvalue())
        self.assertNotIn("control/acquire", self.rig.calls)
        self.assertFalse(self.rig.jobs or self.rig.commands or self.rig.restarts)

    def test_prepared_rejects_replacement_while_waiting_for_operator(self):
        args = self.prepared_log()

        def confirm(prompt):
            self.rig.job["id"] = "different"
            return "RESUME"

        with patch("builtins.input", side_effect=confirm):
            self.assertEqual(self.cli("outbound", *args, "--execute"), 1)
        self.assertIn("关节任务发生变化", self.output.getvalue())
        self.assertFalse(self.rig.jobs or self.rig.commands)

    def test_outbound_resume_mode_conflict_skips_grasp_and_initial_lift(self):
        self.pick.grips["left"] = .505
        self.pick.job = dict(kind="pose-left", id="prior", state="failed", phase="checking_scene",
                             side="left", progress=0., error=MODE_READ_PENDING, finished=99.)
        saved = dict(server="offline.invalid:8088", action="carry", is_final_step=False,
                     color="green", position="left_near", calibration_id="test", job=self.pick.job,
                     arms={a: vars(self.pick.positions[a]) for a in SIDES}, grips=self.pick.grips,
                     base=self.pick.readings()["readings"]["odom"]["pose"]["pose"],
                     joints={a: [0.]*6 for a in SIDES}, head=[0., 0.], lift=.4)
        path = self.directory/"carry.json"
        path.write_text(json.dumps(saved))
        args = ("--color", "green", "--resume-carry", str(path))
        self.assertEqual(self.cli("outbound", *args, "--check"), 0, self.output.getvalue())
        self.assertFalse(self.pick.calls or self.rig.commands or self.rig.jobs)
        self.openai.assert_not_called()
        actions = []
        def model(**request):
            data = unpack(request)
            if "target_color" in data:
                self.assertEqual(data["target_location"], "held_by_left_gripper")
                return answer(dict(capture_seq=data["capture_seq"], target_color="green", side="left",
                                   bottle_center_pixel=[1,2], bottle_top_pixel=None, bottle_bottom_pixel=[1,3]))
            actions.append(data["subtask"]["action"])
            return self.model(**request)
        self.client.chat.completions.create.side_effect = model
        with patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_MODEL="offline"):
            self.assertEqual(self.cli("outbound", *args, "--execute"), 0, self.output.getvalue())
        self.assertEqual(actions, ["stage", "lower", "retreat", "regrasp", "lift", "lift"])
        self.assertEqual([k for k, _ in self.pick.calls if k in ("pose", "gripper")][:3],
                         ["pose", "pose", "gripper"])
        self.assertEqual(self.log()["steps"][0]["position"], "left_near")
        self.assertEqual([s["trial"] for s in self.log()["steps"]],
                         ["pick", "prepare", "to_tray_2", "finish", "pour_pose"])

    def test_right_regrasp_before_single_move_preparation(self):
        self.pick.closures = iter([.38, .53])
        self.assertEqual(self.outbound("red"), 0, self.output.getvalue())
        step = self.log()["steps"][0]
        self.assertEqual((step["position"], step["opening_rad"], step["arm"]), ("right_near", .53, "right"))
        self.assertTrue(step["table_regrasp"])
        self.assertFalse(any(b["side"] != "right" for k, b in self.pick.calls if k in ("pose", "gripper")))
        self.assertEqual([j.get("target") or j.get("side") or j["sides"][0] for j in self.rig.jobs],
                         [.5, "right", "left", .4, "right", "left"])

    def test_wrong_position_stops_before_open(self):
        with patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_MODEL="offline"):
            self.assertEqual(self.cli("outbound", "--execute", "--color", "red", "--position", "left_near"), 1)
        self.assertFalse(any(k in ("pose", "gripper") for k, _ in self.pick.calls))
        self.assertFalse(self.rig.jobs)

    def test_missing_map_check_stays_read_only_execute_starts_before_pick(self):
        r = self.rig
        r.drop_map = lambda: True
        self.assertEqual(self.cli("outbound", "--color", "blue", "--check"), 1)
        self.assertNotIn("control/acquire", r.calls)
        r.on_restart = self.openai.assert_not_called
        self.assertEqual(self.outbound("blue"), 0, self.output.getvalue())
        self.assertEqual(r.restarts, [0])
        self.openai.assert_called_once()

    def test_yellow_pick_refreshes_mode_without_repeating_motion(self):
        read = self.pick.readings
        failures = []

        def intermittent():
            status = read()
            if self.pick.pose_count == 1 and len(failures) < 3:
                failures.append(status["time"])
                if len(failures) == 1:
                    status["reading_times"]["mode"] -= 2.1
                elif len(failures) == 2:
                    status["readings"].pop("mode")
                else:
                    status["errors"] = {"mode": "timeout"}
            return status

        with patch.object(self.pick, "readings", intermittent):
            self.assertEqual(self.outbound("yellow"), 0, self.output.getvalue())
        self.assertEqual(len(failures), 3)
        self.assertIn("只读复核 3/3", self.output.getvalue())
        self.assertEqual(self.pick.pose_count, 9)
        self.assertNotIn("mode", [path for path, _ in self.pick.calls])
        self.openai.assert_called_once()

    def test_missing_grip_and_health_during_pick_do_not_repeat_gripper_write(self):
        read = self.pick.readings
        failures = []

        def intermittent():
            status = read()
            if self.pick.calls and self.pick.calls[-1][0] == "gripper" and len(failures) < 2:
                key = ("left_grip", "health")[len(failures)]
                failures.append(key)
                status["reading_times"].pop(key)
            return status

        with patch.object(self.pick, "readings", intermittent):
            self.assertEqual(self.outbound("yellow"), 0, self.output.getvalue())
        self.assertEqual(failures, ["left_grip", "health"])
        self.assertEqual(sum(path == "gripper" for path, _ in self.pick.calls), 4)

    def test_stale_carry_feedback_stops_drive_before_rechecking(self):
        r = self.rig
        send = r._request_once
        interrupted = []

        def stale(path, body, *, timeout_s):
            reply = send(path, body, timeout_s=timeout_s)
            if (not interrupted and path == "status?page=arms" and r.mode == 2
                    and r.commands and any(r.commands[-1])):
                interrupted.append(len(r.commands))
                reply["reading_times"]["left_grip"] -= 3.
            return reply

        with patch.object(r, "_request_once", stale):
            self.assertEqual(self.outbound("yellow"), 0, self.output.getvalue())
        self.assertEqual(r.commands[interrupted[0]], (0., 0.))
        event, = self.log()["steps"][2]["recoveries"]
        self.assertTrue(event["verified"])
        self.assertIn("left_grip", event["error"])
        self.assertFalse(r.restarts)

    def test_missing_feedback_during_lift_rechecks_original_job(self):
        r = self.rig
        send = r._request_once
        failures = []

        def missing(path, body, *, timeout_s):
            reply = send(path, body, timeout_s=timeout_s)
            if path == "status?page=lift-head" and len(r.jobs) == 1 and not failures:
                failures.append(reply["job"]["id"])
                reply["readings"].pop("lift")
            return reply

        with patch.object(r, "_request_once", missing):
            self.assertEqual(self.outbound("yellow"), 0, self.output.getvalue())
        self.assertEqual(failures, ["1"])
        self.assertEqual([job["target"] for job in r.jobs if "target" in job], [.5, .4])

    def test_stale_odometry_restarts_the_whole_stationary_check(self):
        r = self.rig
        send = r._request_once
        samples = []

        def interrupted(path, body, *, timeout_s):
            reply = send(path, body, timeout_s=timeout_s)
            if path == "rpc" and body["key"] == "ChassisController/GetOdometry":
                samples.append(r.now)
                if len(samples) == 2:
                    reply["header"]["stamp"]["sec"] -= 1
                elif len(samples) == 3:
                    reply.pop("pose")
            return reply

        with patch.object(r, "_request_once", interrupted):
            r.stationary()
        # 第四帧才是重新取得的第一帧有效数据，不计入故障前的时间。
        self.assertGreaterEqual(samples[-1] - samples[3], .35)
        self.assertLess(samples[-2] - samples[3], .35)
        self.assertFalse(r.commands)

    def test_stationary_requires_one_continuous_stable_window(self):
        r = self.rig
        start = r.now
        count = 0

        def feedback(*, for_drive):
            nonlocal count
            count += 1
            # 开始减速、静止、位置偏移 6 mm、航向偏移约 0.57°，各次都要重新计时。
            pose = BaseGoal(.006 if count >= 5 else 0., 0., .01 if count >= 8 else 0.)
            return r.now, pose, (count == 1, False)

        with patch.object(r, "feedback", feedback):
            stamp, pose = r.stationary()
        self.assertAlmostEqual(stamp - start, 1.1)
        self.assertEqual((pose.x_m, pose.yaw_rad), (.006, .01))
        self.assertFalse(r.commands)

    def test_stationary_timeout_does_not_start_another_window(self):
        r = self.rig
        start = r.now
        with patch.object(r, "feedback", side_effect=lambda **kw: (r.now, r.p, (True, False))):
            with self.assertRaisesRegex(StopUnconfirmed, "未确认底盘停稳"):
                r.stationary()
        self.assertGreaterEqual(r.now-start, 3.)
        self.assertLess(r.now-start, 3.11)
        self.assertFalse(r.commands)

    def test_stationary_rejects_navigation_or_stale_stamp(self):
        r = self.rig
        for flags, reason in [((False, True), "导航"), ((False, False), "时间戳")]:
            with self.subTest(flags=flags), patch.object(r, "feedback", return_value=(r.now, r.p, flags)):
                with self.assertRaisesRegex(RobotError, reason):
                    r.stationary()
        self.assertFalse(r.commands)

    def test_map_lost_after_pick_before_drive_never_repeats_pick(self):
        r = self.rig
        r.drop_map = lambda: len(r.jobs) == 3
        self.assertEqual(self.outbound("red"), 0, self.output.getvalue())
        self.assertEqual(r.restarts, [0])
        self.assertTrue(self.log()["steps"][2]["precheck"]["localization_restart"])
        self.openai.assert_called_once()

    def test_map_loss_mid_drive_restarts_and_resumes_progress(self):
        r = self.rig
        r.drop_map = lambda: sum(v > 0 for v, w in r.commands) >= 12
        # 定位重启后沿原段前移超过跟踪器正常的 18 cm 搜索窗口。
        r.on_restart = lambda: setattr(r, "p", load_standard_route("to_tray_2").stages[1].reference[10])
        self.assertEqual(self.outbound("blue"), 0, self.output.getvalue())
        self.assertEqual(len(r.restarts), 1)
        self.openai.assert_called_once()
        drive = self.log()["steps"][2]
        event, = drive["map_interruptions"]
        self.assertEqual(event["stage"], 2)
        self.assertGreater(event["progress_m"], 0)
        self.assertGreater(drive["projected_progress_m"], event["progress_m"] + .3)
        self.assertEqual([s["stage"] for s in drive["stages"]], [1, 2, 3, 4, 5])
        self.assertEqual(len(r.jobs), 6)
        self.assertIsNone(r._token)

    def test_return_sdk_can_restart_mid_turn(self):
        r = self.rig
        r.p = load_standard_route("return_home").start
        r.drop_map = lambda: len(r.commands) >= 9
        self.pick.grips["left"] = .43
        feedback = r.feedback
        coasting = []

        def delayed_stop(*, for_drive):
            ts, pose, flags = feedback(for_drive=for_drive)
            if r.drop_map and r.drop_map() and len(coasting) < 2:
                self.assertEqual(r.commands[-1], (0., 0.))
                coasting.append(ts)
                return ts, pose, (True, False)
            return ts, pose, flags

        with patch.object(r, "feedback", delayed_stop):
            self.assertEqual(self.cli("return", "--execute", "--backend", "sdk"), 0, self.output.getvalue())
        self.assertEqual(len(coasting), 2)
        self.assertEqual(len(r.restarts), 1)
        self.assertEqual(len(r.jobs), 4)
        self.assertEqual(r.mode, 1)
        self.assertIsNone(r._token)

    def test_status_502_after_two_map_restarts_before_first_motion(self):
        r = self.rig
        send = r._request_once
        failures = []
        def intermittent(path, body, *, timeout_s):
            if r.mode == 2 and path == "rpc" and body["key"] == "RobotStatus/GetRobotStatus":
                if len(r.restarts) < 2:
                    r.drop_map = lambda: True
                elif not failures:
                    self.assertFalse(any(v or w for v, w in r.commands))
                    failures.append("502")
                    raise TransientReadError("控制台 RobotStatus/GetRobotStatus HTTP 502")
            return send(path, body, timeout_s=timeout_s)
        with patch.object(r, "_request_once", intermittent):
            self.assertEqual(self.outbound("blue"), 0, self.output.getvalue())
        drive = self.log()["steps"][2]
        self.assertEqual(len(r.restarts), 2)
        self.assertEqual(len(drive["map_interruptions"]), 2)
        event, = drive["read_interruptions"]
        self.assertIn("HTTP 502", event["error"])
        self.assertIsNone(event["reference"])
        self.assertEqual(len(drive["stages"]), 5)
        self.openai.assert_called_once()

    def test_read_timeout_mid_drive_stops_before_retry_then_resumes(self):
        r = self.rig
        send = r._request_once
        interrupted = []
        def delayed(path, body, *, timeout_s):
            if r.mode == 2 and path == "status?page=arms" and sum(v > 0 for v, w in r.commands) >= 12:
                if not interrupted:
                    self.assertLess(timeout_s, .15)
                    r.sleep(timeout_s)
                    interrupted.append(len(r.commands))
                    raise TimeoutError("timeout")
            return send(path, body, timeout_s=timeout_s)
        with patch.object(r, "_request_once", delayed):
            self.assertEqual(self.outbound("red"), 0, self.output.getvalue())
        self.assertEqual(r.commands[interrupted[0]], (0., 0.))
        self.assertFalse(r.restarts)
        drive = self.log()["steps"][2]
        event, = drive["recoveries"]
        self.assertTrue(event["verified"])
        self.assertEqual(event["stage"], 2)
        self.assertGreater(event["progress_m"], 0.)
        self.assertEqual([s["stage"] for s in drive["stages"]], [1, 2, 3, 4, 5])
        self.assertEqual(len(r.jobs), 6)

    def watchdog_trial(self, *, failure=None, outages=1, returning=False):
        """让真实监测线程观察模拟时钟越过截止时间，模拟控制台停车应答。"""
        r = self.rig
        r.p = load_standard_route("return_home" if returning else "to_tray_2").start
        r.height = .40 if returning else .50
        self.pick.grips["left"] = .52
        send, command = r._request_once, r.set_velocity
        expired, stops = [], []

        def delayed(path, body, *, timeout_s):
            reply = send(path, body, timeout_s=timeout_s)
            if path == "stop":
                stops.append(len(r.commands))
                if failure == "missing_ack":
                    return {}
                if failure == "stop_timeout":
                    raise TimeoutError("stop")
                if failure == "rejected":
                    return {"ok": True, "success": False}
                if failure == "late_ack":
                    r.sleep(.26)
                if failure == "mode":
                    r.mode = 1
                if failure == "grip":
                    r.contact = False
                if failure == "jump":
                    r.p = BaseGoal(r.p.x_m+.1, r.p.y_m, r.p.yaw_rad)
                if failure == "map":
                    r.drop_map = lambda: True
                return {"ok": True}
            if path == "status?page=arms" and len(expired) < outages and r.commands and r.commands[-1][0] > 0:
                expired.append(len(r.commands))
                # 在读反馈时超时，或先触发普通读故障，等 SDK 零速应答时才越过期限。
                if failure == "slow_zero":
                    r.sleep(timeout_s)
                    raise TimeoutError("status")
                r.sleep(.26)
            if stops and path == "status":
                if failure == "lease":
                    reply["mine"] = False
                if failure == "estop":
                    reply["estopped"] = True
                if failure == "interrupt" and r.mode == 2:
                    raise KeyboardInterrupt
                if failure == "expired" and r.mode == 2:
                    r.sleep(10.)
            return reply

        def velocity(msg, timeout):
            reply = command(msg, timeout)
            if expired and not stops and failure == "slow_zero" and not (msg.vel_x or msg.vel_yaw):
                r.sleep(.1)
            if stops and failure in ("zero_ack", "first_zero") and not (msg.vel_x or msg.vel_yaw):
                if failure == "first_zero" and len(r.commands) > stops[0]+1:
                    return reply
                raise TimeoutError("zero")
            return reply

        with patch.object(r, "_request_once", delayed), patch.object(r, "set_velocity", velocity):
            result = self.cli("return" if returning else "carry", "--execute")
        self.assertEqual(len(expired), outages)
        self.assertTrue(stops)
        self.assertIsNone(r._token)
        self.assertFalse(r.restarts)
        return result, self.log()["steps"][int(returning)], expired

    def test_resume_jump_waits_through_read_timeouts_and_aborts_on_grip_loss(self):
        r = self.rig
        sample = r.map_sample
        waiting = []
        stopped = []

        def report(message):
            if "控制权及模式复核通过" in message:
                stopped.append(len(r.commands))

        def delayed():
            frame = sample()
            if stopped:
                waiting.append(r.now)
                if len(waiting) == 1:
                    frame["pose"]["position"]["x"] += .08
                elif len(waiting) < 75:
                    raise TimeoutError("GetPoseStream")
                else:
                    r.contact = False
            return frame

        with patch.object(r, "report", report), patch.object(r, "map_sample", delayed):
            result, drive, _ = self.watchdog_trial(returning=True)
        self.assertEqual(result, 1)
        event, = drive["resume_waits"]
        self.assertFalse(event["moving"] or event["verified"])
        self.assertIn("持物反馈丢失", drive["trial_error"])
        self.assertGreater(waiting[-1]-waiting[0], 6.)
        self.assertFalse(any(v or w for v, w in r.commands[stopped[0]:]))

    def test_return_watchdog_recalculates_remaining_turn_after_coasting(self):
        r = self.rig
        r.p = load_standard_route("return_home").start
        r.height = .40
        self.pick.grips["left"] = .52
        send = r._request_once
        expired = []

        def delayed(path, body, *, timeout_s):
            reply = send(path, body, timeout_s=timeout_s)
            if path == "stop":
                # 模拟回程第三阶段沿转向方向滑行 3.18° 后停稳。
                r.p = BaseGoal(r.p.x_m, r.p.y_m, expired[0]-radians(3.18))
                return {"ok": True}
            if (path == "status?page=arms" and not expired and r.commands
                    and r.commands[-1][1] < -.1 and r.p.x_m < .4
                    and radians(129) < r.p.yaw_rad < radians(131)):
                expired.append(r.p.yaw_rad + .012)
                r.sleep(.26)
            return reply

        with patch.object(r, "_request_once", delayed):
            self.assertEqual(self.cli("return", "--execute"), 0, self.output.getvalue())
        drive = self.log()["steps"][1]
        event, = drive["recoveries"]
        self.assertTrue(event["watchdog"] and event["verified"])
        self.assertEqual(event["stage"], 3)
        self.assertAlmostEqual(event["pose"][2]-event["stopped_pose"][2], radians(3.18))
        self.assertEqual([s["stage"] for s in drive["stages"]], [1, 2, 3, 4, 5])

    def test_watchdog_resumes_return_on_original_lease_and_monitors_again(self):
        result, drive, expired = self.watchdog_trial(returning=True, outages=2)
        self.assertEqual(result, 0, self.output.getvalue())
        r = self.rig
        self.assertEqual([s["stage"] for s in drive["stages"]], [1, 2, 3, 4, 5])
        self.assertEqual(r.calls.count("stop"), 2)
        segment = r.calls[r.calls.index("sdk_mode"):len(r.calls)-r.calls[::-1].index("sdk_mode")]
        self.assertEqual(segment.count("sdk_mode"), 2)
        self.assertNotIn("control/release", segment)
        self.assertNotIn("control/acquire", segment)
        self.assertEqual(len(drive["recoveries"]), 2)
        for i, event in zip(expired, drive["recoveries"]):
            self.assertEqual(r.commands[i], (0., 0.))
            self.assertTrue(event["watchdog"] and event["stop_ack"] and event["zero_ack"] and event["verified"])
            self.assertEqual(event["stage"], 2)
            self.assertGreaterEqual(event["pause_s"], .7)
        self.assertTrue(drive["stopped"] and drive["released"])

    def test_watchdog_during_sdk_zero_ack_rechecks_before_resuming(self):
        result, drive, expired = self.watchdog_trial(failure="slow_zero")
        self.assertEqual(result, 0, self.output.getvalue())
        self.assertEqual(self.rig.commands[expired[0]:expired[0]+2], [(0., 0.)]*2)
        event, = drive["recoveries"]
        self.assertTrue(event["watchdog"] and event["verified"])
        self.assertEqual(self.rig.calls.count("control/acquire"), 1)

    def map_gap_trial(self, *, gap_ms=251, timeout_first=False, persistent=False):
        r = self.rig
        sample = r.map_sample
        frames = []

        def delayed():
            if not (r._guard and r._guard.rechecking):
                return sample()
            frames.append((r.now, len(r.commands)))
            if timeout_first and len(frames) == 1:
                raise TimeoutError("GetPoseStream")
            row = sample()
            index = len(frames) - int(timeout_first)
            if index == 1 or (persistent and index % 2 == 1):
                # 正常采样周期 100 ms。首帧仍新鲜，下一帧与它的间隔恰好为 gap_ms。
                stamp = row["header"]["stamp"]
                ns = stamp["sec"]*10**9 + stamp["nanosec"] - (gap_ms-100)*10**6
                stamp["sec"], stamp["nanosec"] = divmod(ns, 10**9)
            return row

        with patch.object(r, "map_sample", delayed):
            rc, drive, expired = self.watchdog_trial()
        event, = drive["recoveries"]
        self.assertTrue(all(count == expired[0]+1 for _, count in frames))
        self.assertEqual(r.calls.count("control/acquire"), 1)
        self.assertTrue(event["stop_ack"] and event["zero_ack"])
        return rc, drive, event, frames

    def test_map_timeout_then_gap_restarts_stationary_window_on_last_attempt(self):
        rc, drive, event, frames = self.map_gap_trial(timeout_first=True)
        self.assertEqual(rc, 0, self.output.getvalue())
        first, second, third = event["attempts"]
        self.assertIn("GetPoseStream", first["error"])
        self.assertEqual(second["map_gap_ms"], 251.)
        self.assertEqual(third["attempt"], 3)
        self.assertTrue(event["verified"])
        self.assertLess(event["pause_s"], 10.)
        # 第一轮超时、第二轮两帧，第三轮必须单独满足 4 帧和 350 ms。
        self.assertGreaterEqual(len(frames[3:]), 4)
        self.assertGreaterEqual(frames[-1][0]-frames[3][0], .35)
        self.assertEqual([s["stage"] for s in drive["stages"]], [1, 2, 3, 4, 5])

    def test_map_gap_exactly_250_ms_needs_no_retry(self):
        rc, _, event, _ = self.map_gap_trial(gap_ms=250)
        self.assertEqual(rc, 0, self.output.getvalue())
        self.assertTrue(event["verified"])
        self.assertEqual(len(event["attempts"]), 1)

    def test_persistent_map_gap_exhausts_shared_attempts_and_stays_stopped(self):
        rc, drive, event, frames = self.map_gap_trial(persistent=True)
        self.assertEqual(rc, 1)
        self.assertEqual([a["map_gap_ms"] for a in event["attempts"]], [251.]*3)
        self.assertFalse(event["verified"])
        self.assertFalse(any(v or w for v, w in self.rig.commands[frames[0][1]:]))
        self.assertTrue(drive["stopped"] and drive["released"])

    def heartbeat_trial(self, failure=None):
        """回程第二阶段看门狗停车，首次心跳超时后跟踪原会话的复核顺序。"""
        r = self.rig
        send = r._request_once
        calls, pulses = [], []

        def request(path, body, *, timeout_s):
            if not (r._guard and r._guard.rechecking):
                if pulses and failure in ("lost", "rejected", "persistent", "expired") and path == "control/heartbeat":
                    pulses.append((len(calls), len(r.commands), timeout_s))
                return send(path, body, timeout_s=timeout_s)
            if failure == "odometry" and not calls and path == "status":
                # 在里程计停稳采样时才让控制台的自动心跳到期。
                r._guard.next_heartbeat = r.now+1.
                r._next_pulse = 0.
            calls.append(body["key"] if path == "rpc" else path)
            if path == "control/heartbeat":
                pulses.append((len(calls)-1, len(r.commands), timeout_s))
                if failure == "rejected":
                    return {"ok": False}
                if len(pulses) == 1 or failure == "persistent":
                    r.sleep(timeout_s)
                    raise TimeoutError("heartbeat")
            if path == "status" and r.heartbeat_pending:
                if failure == "lost":
                    return dict(send(path, body, timeout_s=timeout_s), mine=False)
                if failure == "expired":
                    r.sleep(10.)
                if failure == "read" and calls[-2] == "control/heartbeat":
                    raise TimeoutError("status")
            return send(path, body, timeout_s=timeout_s)

        with patch.object(r, "_request_once", request):
            rc, drive, expired = self.watchdog_trial(returning=True)
        event, = drive["recoveries"]
        self.assertTrue(event["stop_ack"] and event["zero_ack"])
        self.assertEqual(event["stage"], 2)
        self.assertTrue(pulses)
        self.assertTrue(all(count == expired[0]+1 for _, count, _ in pulses))
        return rc, event, calls, pulses

    def test_heartbeat_timeout_checks_lease_then_restarts_full_recheck(self):
        rc, event, calls, pulses = self.heartbeat_trial()
        self.assertEqual(rc, 0, self.output.getvalue())
        self.assertEqual(calls[:4], ["status", "control/heartbeat", "status", "control/heartbeat"])
        self.assertEqual([p[2] for p in pulses], [.2, .2])
        self.assertIn("ChassisController/GetOdometry", calls[4:])
        self.assertEqual(event["heartbeat_timeouts"], 1)
        self.assertIn("control/heartbeat", event["attempts"][0]["error"])
        self.assertTrue(event["attempts"][1]["heartbeat_ack"] and event["verified"])
        self.assertLess(event["pause_s"], 10.)
        self.assertEqual(self.rig.calls.count("sdk_mode"), 2)

    def test_heartbeat_timeout_waits_for_fresh_status_before_retry(self):
        rc, event, calls, pulses = self.heartbeat_trial("read")
        self.assertEqual(rc, 0, self.output.getvalue())
        self.assertEqual(calls[pulses[0][0]+1:pulses[1][0]], ["status", "status"])
        self.assertEqual([a["attempt"] for a in event["attempts"]], [1, 2, 3])
        self.assertTrue(event["attempts"][-1]["heartbeat_ack"] and event["verified"])

    def test_heartbeat_timeout_during_odometry_recollects_map_samples(self):
        rc, event, calls, pulses = self.heartbeat_trial("odometry")
        self.assertEqual(rc, 0, self.output.getvalue())
        self.assertEqual([p[2] for p in pulses], [1., .2])
        self.assertEqual(calls[pulses[0][0]+1:pulses[1][0]], ["status"])
        self.assertGreaterEqual(calls[pulses[1][0]+1:].count("RobotStatus/GetRobotStatus"), 4)
        self.assertTrue(event["verified"])

    def test_heartbeat_recovery_never_moves_on_failure(self):
        for failure, count in (("lost", 1), ("rejected", 1), ("persistent", 3), ("expired", 1)):
            with self.subTest(failure=failure):
                self.rig = TripRig(self.pick)
                self.connect.return_value = self.rig
                with TemporaryDirectory() as logs, patch.object(self, "directory", Path(logs)):
                    rc, event, calls, pulses = self.heartbeat_trial(failure)
                self.assertEqual(rc, 1)
                self.assertFalse(event["verified"])
                self.assertEqual(len(pulses), count)
                self.assertFalse(any(v or w for v, w in self.rig.commands[pulses[0][1]:]))
                self.assertEqual(self.rig.calls.count("sdk_mode"), 2)

    def test_heartbeat_timeout_while_driving_is_not_retried(self):
        r = self.rig
        r.height = .50
        self.pick.grips["left"] = .52
        send = r._request_once
        failures = []

        def request(path, body, *, timeout_s):
            if path == "control/heartbeat" and r.mode == 2 and r.commands and any(r.commands[-1]):
                failures.append(len(r.commands))
                raise TimeoutError("heartbeat")
            return send(path, body, timeout_s=timeout_s)

        with patch.object(r, "_request_once", request):
            self.assertEqual(self.cli("carry", "--execute"), 1)
        index, = failures
        self.assertFalse(any(v or w for v, w in r.commands[index:]))
        self.assertNotIn("recoveries", self.log()["steps"][0])
        self.assertIsNone(r._token)

    def test_watchdog_recovers_one_missing_confirmation_zero(self):
        result, drive, expired = self.watchdog_trial(failure="first_zero")
        self.assertEqual(result, 0, self.output.getvalue())
        self.assertEqual(self.rig.commands[expired[0]:expired[0]+2], [(0., 0.)]*2)
        event, = drive["recoveries"]
        self.assertEqual(event["zero_errors"][0]["source"], "watchdog")
        self.assertTrue(event["sdk_reconnect"]["ready"])
        self.assertFalse(event["sdk_reconnect"]["rebuilt"])
        self.assertTrue(event["stop_ack"] and event["zero_ack"] and event["verified"])
        self.assertEqual(self.rig.calls.count("stop"), 1)

    def lost_zero_trial(self, *, failure=None, stage_end=False):
        """复现 status 超时后零速应答丢失，覆盖监测线程先触发、后触发两种顺序。"""
        r = self.rig
        r.height = .50
        self.pick.grips["right"] = .516
        send, command = r._request_once, r.set_velocity
        lost, stops = [], []

        class Deadline(Exception):
            def code(self):
                return NS(name="DEADLINE_EXCEEDED")

        def request(path, body, *, timeout_s):
            if (not stage_end and not lost and path == "status" and r.mode == 2
                    and r.commands and r.commands[-1][0] > 0):
                r.sleep(.1543 if failure == "expired" else .02)
                raise TransientReadError("控制台 status 通信失败，timed out")
            reply = send(path, body, timeout_s=timeout_s)
            if path == "stop":
                stops.append(len(r.commands))
                if failure == "stop":
                    return {}
                if failure == "grip":
                    r.contact = False
                return {"ok": True}
            if stops and path == "status" and failure == "lease":
                reply["mine"] = False
            return reply

        def velocity(msg, timeout):
            moving = bool(r.commands) and r.commands[-1][0] > 0
            reply = command(msg, timeout)
            if msg.vel_x or msg.vel_yaw:
                return reply
            if not lost and moving:
                lost.append(len(r.commands))
                if failure == "expired":
                    r._guard.worker.join(timeout=.35)
                if failure == "rejected":
                    return NS(is_success=False)
                r.sleep(.01)
                raise Deadline()
            if lost and failure == "twice":
                raise TimeoutError("zero")
            return reply

        with patch.object(r, "_request_once", request), patch.object(r, "set_velocity", velocity):
            rc = self.cli("carry", "--arm", "right", "--execute")
        self.assertEqual(len(lost), 1, self.output.getvalue())
        self.assertEqual(r.calls.count("control/acquire"), 1)
        self.assertFalse(r.restarts)
        self.assertIsNone(r._token)
        self.assertTrue(stops)
        return rc, self.log()["steps"][0], lost[0]

    def test_lost_feedback_zero_ack_forces_independent_stop_and_resumes(self):
        rc, drive, i = self.lost_zero_trial()
        self.assertEqual(rc, 0, self.output.getvalue())
        self.assertEqual(drive["feedback_errors"][0]["source"], "get_map_pose")
        event, = drive["recoveries"]
        self.assertTrue(event["verified"] and event["stop_ack"] and event["zero_ack"])
        error, = event["zero_errors"]
        self.assertEqual(error["source"], "feedback")
        self.assertEqual(error["error"], "DEADLINE_EXCEEDED")
        self.assertAlmostEqual(error["elapsed_ms"], 10.)
        self.assertEqual(self.rig.calls.count("stop"), 1)
        self.assertEqual(self.rig.commands[i], (0., 0.))
        self.assertGreater(self.rig.commands[i+1][0], 0.)
        self.assertEqual([s["stage"] for s in drive["stages"]], [1, 2, 3, 4, 5])

    def test_lost_zero_ack_reuses_already_triggered_watchdog(self):
        rc, drive, _ = self.lost_zero_trial(failure="expired")
        self.assertEqual(rc, 0, self.output.getvalue())
        self.assertEqual(self.rig.calls.count("stop"), 1)
        event, = drive["recoveries"]
        self.assertTrue(event["verified"])
        self.assertEqual(event["zero_errors"][0]["source"], "feedback")

    def reconnect_trial(self, outage, *, wrong_mode=False):
        r = self.rig
        opened, closed, probes = [], [], []
        _, sdk = live.live_compare.require_sdk()

        @contextmanager
        def channel(server, *, options):
            self.assertEqual(len(opened), len(closed))
            self.assertIn(("grpc.use_local_subchannel_pool", 1), options)
            self.assertIn(("grpc.enable_retries", 0), options)
            index = len(opened)
            opened.append(index)

            def mode(timeout):
                if "stop" in r.calls and r.mode == 2:
                    probes.append((index, r.now, len(r.commands)))
                    if r.now-probes[0][1] < outage:
                        raise ConnectionResetError("SDK offline")
                    if wrong_mode:
                        return NS(mode=1)
                return r.get_control_mode(timeout)

            try:
                yield NS(get_control_mode=mode, set_control_mode=r.set_control_mode,
                         set_velocity=r.set_velocity, get_pose_stream=r.get_pose_stream)
            finally:
                closed.append(index)

        grpc = NS(insecure_channel=channel)
        with (patch.object(live.live_compare, "require_sdk", return_value=(grpc, sdk)),
              patch.object(sdk, "ChassisControllerStub", lambda ch: ch)):
            rc, drive, i = self.lost_zero_trial()
        self.assertEqual(opened, closed)
        self.assertEqual(r.calls.count("sdk_mode"), 2)
        self.assertTrue(probes)
        self.assertEqual(probes[0][2], i)
        event, = drive["recoveries"]
        info = event["sdk_reconnect"]
        self.assertEqual(opened[-1]-probes[0][0], int(info["rebuilt"]))
        self.assertTrue(all(n == i for _, _, n in probes[:info["probes"]]))
        return rc, i, event, info

    def test_zero_reuses_original_channel_after_brief_outage(self):
        rc, i, event, info = self.reconnect_trial(.5)
        self.assertEqual(rc, 0, self.output.getvalue())
        self.assertTrue(event["verified"] and info["ready"])
        self.assertFalse(info["rebuilt"])
        self.assertGreater(info["probes"], 1)
        self.assertEqual(self.rig.commands[i], (0., 0.))

    def test_zero_rebuilds_channel_once_and_recovers_after_six_seconds(self):
        rc, i, event, info = self.reconnect_trial(6.5)
        self.assertEqual(rc, 0, self.output.getvalue())
        self.assertTrue(event["verified"] and info["ready"] and info["rebuilt"])
        self.assertGreater(event["pause_s"], 6.)
        self.assertLess(event["pause_s"], 10.)
        self.assertEqual(self.rig.commands[i], (0., 0.))

    def test_zero_permanent_disconnect_never_resumes(self):
        rc, i, event, info = self.reconnect_trial(float("inf"))
        self.assertEqual(rc, 1)
        self.assertTrue(info["rebuilt"])
        self.assertLessEqual(info["elapsed_ms"], 8000.)
        self.assertFalse(info["ready"] or event["verified"] or event["zero_ack"])
        self.assertFalse(any(v or w for v, w in self.rig.commands[i:]))

    def test_zero_rebuilt_channel_must_still_be_in_velocity_mode(self):
        rc, i, event, info = self.reconnect_trial(2.25, wrong_mode=True)
        self.assertEqual(rc, 1)
        self.assertTrue(info["rebuilt"])
        self.assertIn("chassis_velocity_mode_lost", event["zero_failure"])
        self.assertFalse(event["zero_ack"] or event["verified"])
        self.assertFalse(any(v or w for v, w in self.rig.commands[i:]))

    def test_lost_zero_at_goal_settles_without_chasing_again(self):
        rc, drive, i = self.lost_zero_trial(stage_end=True)
        self.assertEqual(rc, 0, self.output.getvalue())
        event, = drive["recoveries"]
        self.assertEqual(event["zero_errors"][0]["source"], "stage_end")
        self.assertTrue(event["verified"])
        row, = [s for s in drive["samples"] if s.get("zero_recovered")]
        self.assertEqual(row["stage"], 2)
        self.assertNotIn("write_ms", row)
        self.assertEqual(self.rig.commands[i], (0., 0.))
        self.assertEqual(self.rig.commands[i+1][0], 0.)
        self.assertEqual([s["stage"] for s in drive["stages"]], [1, 2, 3, 4, 5])

    def test_lost_zero_requires_both_acks_and_valid_session(self):
        for failure in ("stop", "twice", "lease", "grip", "rejected"):
            with self.subTest(failure=failure):
                self.rig = TripRig(self.pick)
                self.connect.return_value = self.rig
                with TemporaryDirectory() as logs, patch.object(self, "directory", Path(logs)):
                    rc, drive, i = self.lost_zero_trial(failure=failure)
                self.assertEqual(rc, 1)
                self.assertFalse(any(v or w for v, w in self.rig.commands[i:]))
                if failure == "rejected":
                    self.assertNotIn("recoveries", drive)
                else:
                    event, = drive["recoveries"]
                    self.assertFalse(event["verified"])
                    if failure == "twice":
                        self.assertEqual(len(event["zero_errors"]), 2)
                        self.assertFalse(event["zero_ack"])

    def test_watchdog_rejects_unconfirmed_stop_or_failed_recheck(self):
        for failure in ("missing_ack", "stop_timeout", "rejected", "late_ack", "zero_ack", "mode",
                        "grip", "jump", "map", "lease", "estop", "expired", "interrupt"):
            with self.subTest(failure=failure):
                self.rig = TripRig(self.pick)
                self.connect.return_value = self.rig
                with TemporaryDirectory() as logs, patch.object(self, "directory", Path(logs)):
                    result, drive, expired = self.watchdog_trial(failure=failure)
                self.assertEqual(result, 130 if failure == "interrupt" else 1)
                self.assertEqual(self.rig.calls.count("control/acquire"), 1)
                self.assertFalse(any(v or w for v, w in self.rig.commands[expired[0]:]))
                event, = drive["recoveries"]
                self.assertFalse(event["verified"])

    def test_watchdog_does_not_resume_an_unacknowledged_velocity_write(self):
        r = self.rig
        r.height = .50
        self.pick.grips["left"] = .52
        command, send = r.set_velocity, r._request_once
        stops = []

        def lost_ack(msg, timeout):
            reply = command(msg, timeout)
            if msg.vel_x or msg.vel_yaw:
                r.sleep(.26)
                r._guard.worker.join(timeout=.35)
                stops.append(r._guard.stop_ack)
                raise TimeoutError("set_velocity")
            return reply

        def stop_ok(path, body, *, timeout_s):
            reply = send(path, body, timeout_s=timeout_s)
            return {"ok": True} if path == "stop" else reply

        with patch.object(r, "set_velocity", lost_ack), patch.object(r, "_request_once", stop_ok):
            self.assertEqual(self.cli("carry", "--execute"), 1)
        self.assertEqual(stops, [True])
        self.assertEqual(sum(bool(v or w) for v, w in r.commands), 1)
        self.assertNotIn("recoveries", self.log()["steps"][0])
        self.assertEqual(r.commands[-1], (0., 0.))
        self.assertIsNone(r._token)

    def test_watchdog_resumes_after_four_verified_stops_within_30_seconds(self):
        result, drive, expired = self.watchdog_trial(outages=4)
        self.assertEqual(result, 0, self.output.getvalue())
        events = drive["recoveries"]
        self.assertEqual(len(events), 4)
        self.assertLess(events[-1]["t"] - events[0]["t"], 30.)
        self.assertTrue(all(e["stop_ack"] and e["zero_ack"] and e["verified"] for e in events))
        self.assertTrue(all(self.rig.commands[i] == (0., 0.) for i in expired))
        self.assertEqual([s["stage"] for s in drive["stages"]], [1, 2, 3, 4, 5])

    def test_stationary_and_precheck_gateway_failures_do_not_restart_map(self):
        r = self.rig
        send = r._request_once
        failures = {"ChassisController/GetOdometry": 502, "RobotStatus/GetRobotStatus": 503,
                    "status": 504, "status?page=lift-head": 502}
        def intermittent(path, body, *, timeout_s):
            key = body["key"] if path == "rpc" else path
            if key in failures:
                raise ConsoleHTTPError(key, failures.pop(key))
            return send(path, body, timeout_s=timeout_s)
        with patch.object(r, "_request_once", intermittent):
            self.assertEqual(self.outbound("red"), 0, self.output.getvalue())
        self.assertFalse(failures)
        self.assertFalse(r.restarts)
        self.assertEqual(len(r.jobs), 6)

    def test_recurrent_502_exhausts_read_budget_and_stops(self):
        r = self.rig
        r.p = load_standard_route("return_home").start
        send = r._request_once
        def unavailable(path, body, *, timeout_s):
            if r.mode == 2 and path == "rpc" and body["key"] == "RobotStatus/GetRobotStatus":
                raise ConsoleHTTPError(body["key"], 502)
            return send(path, body, timeout_s=timeout_s)
        with patch.object(r, "_request_once", unavailable):
            self.assertEqual(self.cli("return", "--execute", "--empty"), 1)
        self.assertIn("控制台反馈连续 3 次恢复失败", self.log()["error"])
        self.assertEqual(r.calls.count("sdk_mode"), 8)
        self.assertFalse(any(v or w for v, w in r.commands))
        self.assertFalse(r.restarts)
        self.assertIsNone(r._token)

    def test_two_read_outages_can_each_use_the_third_retry(self):
        r = self.rig
        send = r._request_once
        failures = [3, 3]

        def intermittent(path, body, *, timeout_s):
            if any(failures) and r.mode == 2 and path == "rpc" and body["key"] == "RobotStatus/GetRobotStatus":
                index = 1 if any(v or w for v, w in r.commands) else 0
                if failures[index]:
                    failures[index] -= 1
                    raise ConsoleHTTPError(body["key"], 502)
            return send(path, body, timeout_s=timeout_s)

        with patch.object(r, "_request_once", intermittent):
            self.assertEqual(self.outbound("blue"), 0, self.output.getvalue())
        self.assertEqual(failures, [0, 0])
        drive = self.log()["steps"][2]
        self.assertEqual([e["attempt"] for e in drive["read_interruptions"]], [1, 2, 3])
        recovery, = drive["recoveries"]
        self.assertTrue(recovery["verified"])
        self.assertEqual([e["attempt"] for e in recovery["attempts"]], [1, 2, 3])
        self.assertFalse(r.restarts)

    def test_drive_map_outage_without_progress_stops_after_three_retries(self):
        r = self.rig
        r.drop_map = lambda: r.mode == 2
        self.assertEqual(self.outbound("blue"), 1)
        self.assertIn("定位连续 3 次恢复失败", self.log()["error"])
        self.assertEqual(r.calls.count("sdk_mode"), 8)
        self.assertFalse(r.restarts)  # 停车后位姿流正常，无需重启定位。
        self.assertFalse(any(v or w for v, w in r.commands))
        self.assertIsNone(r._token)

    def test_spaced_map_losses_reset_attempts_after_progress(self):
        r = self.rig
        thresholds = [10, 170, 330, 490]
        def schedule():
            if thresholds:
                threshold = thresholds.pop(0)
                r.drop_map = lambda: len(r.commands) >= threshold
        schedule()
        r.on_restart = schedule
        self.assertEqual(self.outbound("blue"), 0, self.output.getvalue())
        events = self.log()["steps"][2]["map_interruptions"]
        self.assertEqual([e["attempt"] for e in events], [1]*4)
        self.assertGreater(events[-1]["t"] - events[0]["t"], 30.)
        self.assertEqual(len(r.restarts), 4)
        self.openai.assert_called_once()

    def test_alternating_map_and_console_losses_resume_after_progress(self):
        r = self.rig
        send = r._request_once
        failures = ["map", "read"] * 2

        def moving():
            return failures and r.mode == 2 and r.commands and any(r.commands[-1])

        def drop_pose():
            if moving() and failures[0] == "map":
                failures.pop(0)
                return True
            return False

        def intermittent(path, body, *, timeout_s):
            if moving() and failures[0] == "read" and path == "rpc" and body["key"] == "RobotStatus/GetRobotStatus":
                failures.pop(0)
                raise ConsoleHTTPError(body["key"], 502)
            return send(path, body, timeout_s=timeout_s)

        r.drop_map = drop_pose
        with patch.object(r, "_request_once", intermittent):
            self.assertEqual(self.outbound("blue"), 0, self.output.getvalue())
        self.assertFalse(failures)
        drive = self.log()["steps"][2]
        self.assertEqual([e["attempt"] for e in drive["map_interruptions"]], [1, 1])
        self.assertEqual([e["verified"] for e in drive["recoveries"]], [True, True])
        self.assertLess(drive["recoveries"][-1]["t"] - drive["map_interruptions"][0]["t"], 30.)
        self.assertEqual(len(drive["stages"]), 5)
        self.assertEqual(r.commands[-1], (0., 0.))
        self.assertIsNone(r._token)

    def test_sdk_timeout_after_velocity_write_never_replays(self):
        r = self.rig
        send = r.set_velocity

        def lost_ack(msg, timeout):
            reply = send(msg, timeout)
            if msg.vel_x or msg.vel_yaw:
                raise TimeoutError("SDK velocity")
            return reply

        with patch.object(r, "set_velocity", lost_ack):
            self.assertEqual(self.outbound("blue"), 1)
        self.assertEqual(sum(bool(v or w) for v, w in r.commands), 1)
        self.assertEqual(r.commands[-1], (0., 0.))
        self.assertNotIn("read_interruptions", self.log()["steps"][2])
        self.assertIsNone(r._token)

    def test_lost_control_after_502_does_not_reacquire(self):
        r = self.rig
        send = r._request_once
        claims = []
        def lost_control(path, body, *, timeout_s):
            if not claims and r.mode == 2 and path == "status" and r.commands and any(r.commands[-1]):
                claims.append(r.calls.count("control/acquire"))
                raise ConsoleHTTPError(path, 502)
            reply = send(path, body, timeout_s=timeout_s)
            if claims and path == "status?page=arms":
                reply["mine"] = False
            return reply
        with patch.object(r, "_request_once", lost_control):
            self.assertEqual(self.outbound("green"), 1)
        self.assertEqual(claims, [r.calls.count("control/acquire")])
        self.assertIn("持瓶监测失去遥测或控制权", self.log()["error"])
        self.assertEqual(r.commands[-1], (0., 0.))
        self.assertEqual(len(r.jobs), 3)

    def test_stationary_read_outage_is_bounded(self):
        start = self.rig.now
        with patch.object(self.rig, "_request_once", side_effect=TimeoutError("offline")) as send:
            with self.assertRaises(TransientReadError):
                self.rig.stationary()
        self.assertEqual(send.call_count, 31)  # 首次读取 + 30 次重试
        self.assertAlmostEqual(self.rig.now - start, 47.7)
        self.assertFalse(self.rig.commands)

    def test_pour_handover_wakes_idle_arms_during_lift_check(self):
        r = self.rig
        self.pick.grips["left"] = .475
        r.start_carry()
        send = r._request_once
        pages = []
        wake_at = None

        def idle_arms(path, body, *, timeout_s):
            nonlocal wake_at
            reply = send(path, body, timeout_s=timeout_s)
            if len(r.jobs) == 2 and not r._token and path.startswith("status?page="):
                pages.append(path)
                # 释放控制权后只刷新升降。首次访问 arms 也仍返回缓存，下一帧才更新。
                if path == "status?page=arms" and wake_at is None:
                    wake_at = r.now
                if wake_at is None or r.now <= wake_at:
                    for key in ("left_grip", "left_joints", "right_joints"):
                        reply["reading_times"][key] -= 15.
            return reply

        log = dict(steps=[])
        with patch.object(r, "_request_once", idle_arms):
            live.trip.run(r, "offline", log, steps=live.trip.OUTBOUND[-1:], held="left")
        self.assertEqual(pages[:3], ["status?page=lift-head", "status?page=arms", "status?page=lift-head"])
        self.assertTrue(log["steps"][0]["ok"])
        self.assertEqual([job["side"] for job in r.jobs], ["left", "right"])
        self.assertIsNone(r._token)

    def test_grip_refresh_cannot_reuse_lift_from_an_older_snapshot(self):
        r = self.rig
        self.pick.grips["left"] = .475
        r.start_carry()
        send = r._request_once
        pages = []

        def staggered(path, body, *, timeout_s):
            pages.append(path)
            reply = send(path, body, timeout_s=timeout_s)
            if len(pages) == 1:
                reply["reading_times"].pop("left_grip")
            elif len(pages) == 2:
                reply["reading_times"]["lift"] -= 3.
            return reply

        with patch.object(r, "_request_once", staggered):
            status = r.status(lift=True)
        self.assertEqual(pages, ["status?page=lift-head", "status?page=arms", "status?page=lift-head"])
        self.assertEqual(status["reading_times"]["lift"], r.now)
        self.assertFalse(r.jobs)

    def test_grip_refresh_aborts_on_loss_of_contact(self):
        r = self.rig
        self.pick.grips["left"] = .475
        r.start_carry()
        send = r._request_once
        pages = []

        def dropped(path, body, *, timeout_s):
            pages.append(path)
            reply = send(path, body, timeout_s=timeout_s)
            if path == "status?page=lift-head":
                reply["reading_times"]["left_grip"] -= 15.
            else:
                reply["readings"]["health"]["execution"]["is_holding_object"] = False
            return reply

        with patch.object(r, "_request_once", dropped), self.assertRaisesRegex(RobotError, "持物反馈丢失"):
            r.status(lift=True)
        self.assertEqual(pages, ["status?page=lift-head", "status?page=arms"])
        self.assertFalse(r.jobs)

    def test_stale_left_grip_recovers_on_thirtieth_retry_before_pour(self):
        r = self.rig
        self.pick.grips["left"] = .475
        r.start_carry()
        send = r._request_once
        times = []

        def stale(path, body, *, timeout_s):
            reply = send(path, body, timeout_s=timeout_s)
            if path == "status?page=arms" and len(times) < 31:
                times.append(r.now)
                if len(times) <= 30:
                    reply["reading_times"]["left_grip"] -= 6.122
            return reply

        log = dict(steps=[])
        with patch.object(r, "_request_once", stale):
            live.trip.run(r, "offline", log, steps=live.trip.OUTBOUND[-1:], held="left")
        self.assertEqual([round(b-a, 3) for a, b in zip(times, times[1:])],
                         [.1, .2, .4] + [1.] * 7 + [2.] * 20)
        self.assertIn("第 30/30 次重试", self.output.getvalue())
        self.assertTrue(log["steps"][0]["ok"])
        self.assertEqual([job["side"] for job in r.jobs], ["left", "right"])
        self.assertIsNone(r._token)

    def test_probe_retries_intermittent_map_without_restart(self):
        r = self.rig
        # 每轮 3 帧中丢 1 帧，直到第三次重试才收到完整的一组。
        drops = iter([True, False, False] * 3)
        r.drop_map = lambda: next(drops, False)
        self.assertEqual(self.outbound("blue"), 0, self.output.getvalue())
        self.assertFalse(r.restarts)

    def test_temporary_drop_needs_no_restart(self):
        r = self.rig
        r.drop_map = lambda: len(r.commands) == 9
        self.assertEqual(self.outbound("green"), 0, self.output.getvalue())
        self.assertFalse(r.restarts)
        self.assertEqual(len(self.log()["steps"][2]["map_interruptions"]), 1)

    def test_position_jump_after_restart_never_drives_again(self):
        r = self.rig
        r.drop_map = lambda: len(r.commands) >= 9
        r.on_restart = lambda: setattr(r, "p", load_standard_route("return_home").start)
        self.assertEqual(self.outbound("green"), 1)
        self.assertEqual(r.restarts, [len(r.commands)])
        self.assertIn("偏离当前转向区域", self.log()["error"])
        self.assertEqual(len(r.jobs), 3)
        self.assertIsNone(r._token)

    def test_ambiguous_restart_never_resent(self):
        r = self.rig
        r.drop_map = lambda: True
        r.on_restart = Mock(side_effect=TimeoutError("no reply"))
        self.assertEqual(self.outbound("blue"), 1)
        self.assertEqual(r.restarts, [0])
        self.assertIn("启动应答缺失", self.output.getvalue())
        self.assertIsNone(r._token)
        self.openai.assert_not_called()

    def test_stale_map_restarts_but_wrong_frame_does_not(self):
        r = self.rig
        original = r.map_sample
        def sample():
            row = original()
            if not r.restarts:
                row["header"]["stamp"]["sec"] -= 1
            else:
                row["header"]["frame_id"] = "odom"
            return row
        with patch.object(r, "map_sample", sample):
            self.assertEqual(self.outbound("red"), 1)
            self.assertIn("invalid_map_pose", self.output.getvalue())
            self.assertEqual(self.outbound("red"), 1)
        self.assertEqual(r.restarts, [0])
        self.openai.assert_not_called()

    def test_release_failure_after_map_loss_never_restarts(self):
        r = self.rig
        r.drop_map = lambda: len(r.commands) >= 9
        request = r._call
        def failed_release(path, *args, **kwargs):
            if path == "control/release" and r.commands:
                raise TimeoutError("release timeout")
            return request(path, *args, **kwargs)
        with patch.object(r, "_call", failed_release):
            self.assertEqual(self.outbound("green"), 1)
        self.assertIn("release timeout", self.log()["error"])
        self.assertFalse(r.restarts)
        self.assertEqual(len(r.jobs), 3)
        self.assertEqual(r.commands[-1], (0., 0.))

    def test_grip_loss_during_restart_prevents_resume(self):
        r = self.rig
        r.drop_map = lambda: len(r.commands) >= 9
        def slip():
            self.pick.grips["left"] = .099
        r.on_restart = slip
        self.assertEqual(self.outbound("green"), 1)
        self.assertEqual(r.restarts, [len(r.commands)])
        self.assertIn("爪开度异常", self.log()["error"])
        self.assertIsNone(r._token)

    def test_five_rapid_map_losses_can_restart_and_complete_route(self):
        r = self.rig
        def lose_again():
            if len(r.restarts) >= 5:
                return
            since = len(r.commands)
            r.drop_map = lambda: len(r.commands) >= since + 9
        lose_again()
        r.on_restart = lose_again
        self.assertEqual(self.outbound("blue"), 0, self.output.getvalue())
        self.assertEqual(len(r.restarts), 5)
        drive = self.log()["steps"][2]
        events = drive["map_interruptions"]
        self.assertEqual([e["attempt"] for e in events], [1]*5)
        self.assertLess(events[-1]["t"] - events[0]["t"], 30.)
        self.assertEqual(len(drive["stages"]), 5)
        self.assertEqual(r.commands[-1], (0., 0.))
        self.assertIsNone(r._token)

    def test_left_outbound(self):
        self.assertEqual(self.outbound("green"), 0, self.output.getvalue())
        self.assertEqual(self.log()["steps"][0]["position"], "left_near")
        self.assertEqual(self.pick.grips, {"left": .42, "right": 1.526})

    def drive_checkpoint(self):
        route = load_standard_route("to_tray_2")
        first = list(vars(route.stages[0].goal).values())
        origin = list(vars(route.start).values())
        pose = [.07942, -.25979, -1.51067]
        error = "StopUnconfirmed 独立停车请求失败，立即现场急停"
        common = dict(server="offline:50051", backend="sdk", map_name=route.map_name, ok=False)
        step = dict(**common, trial=route.name, trial_error=error, stopped=True, released=True,
                    origin=origin, stages=[dict(stage=1, actual=first, goal=first)],
                    samples=[dict(stage=2, pose=pose, v=.05, w=0., write_ms=9., progress_m=.2198)])
        log = dict(**common, direction="outbound", color="green", left_opening_rad=.527,
                   error=error, steps=[dict(trial="pick", ok=True), dict(trial="prepare", ok=True), step])
        path = self.directory / "interrupted.json"
        path.write_text(json.dumps(log))
        self.rig.p = BaseGoal(.08104, -.28881, -1.50349)
        self.rig.height = .50
        self.pick.grips["left"] = .517
        return path

    def test_legacy_frame_gap_checks_previous_motion_without_editing_log(self):
        path = self.drive_checkpoint()
        data = json.loads(path.read_text())
        step = data["steps"][-1]
        data["error"] = step["trial_error"] = "RobotError 地图位姿跳变或断帧"
        sent = step["samples"][-1]
        sent.update(t=12., stamp_ns=12_000_000_000)
        step["samples"].append(dict(stage=2, pose=sent["pose"], t=12.19, stamp_ns=12_259_676_357))
        path.write_text(json.dumps(data))
        before = path.read_bytes()
        args = ("carry", "--resume-drive", str(path), "--check")
        self.assertEqual(self.cli(*args), 0, self.output.getvalue())
        self.assertEqual(path.read_bytes(), before)
        sent.pop("write_ms")
        path.write_text(json.dumps(data))
        self.assertNotEqual(self.cli(*args), 0)
        self.assertNotIn("control/acquire", self.rig.calls)
        self.assertFalse(self.rig.commands)

    def test_legacy_stage_timeout_requires_acknowledged_motion(self):
        path = self.drive_checkpoint()
        data = json.loads(path.read_text())
        step = data["steps"][-1]
        data["error"] = step["trial_error"] = "RobotError 阶段超时"
        path.write_text(json.dumps(data))
        args = ("carry", "--resume-drive", str(path), "--check")
        self.assertEqual(self.cli(*args), 0, self.output.getvalue())
        step["samples"][-1].pop("write_ms")
        path.write_text(json.dumps(data))
        self.assertNotEqual(self.cli(*args), 0)
        self.assertNotIn("control/acquire", self.rig.calls)
        self.assertFalse(self.rig.commands)

    def test_manual_drive_confirmed_only_after_read_only_check(self):
        path = self.drive_checkpoint()
        args = ("carry", "--resume-drive", str(path))
        self.assertEqual(self.cli(*args, "--check"), 0, self.output.getvalue())
        with patch("builtins.input", return_value="NO"):
            self.assertEqual(self.cli(*args, "--execute"), 1)
        r = self.rig
        self.assertNotIn("control/acquire", r.calls)
        self.assertFalse(r.commands or r.jobs or r.restarts)
        request = r._request_once

        def stop_ok(path, body, *, timeout_s):
            reply = request(path, body, timeout_s=timeout_s)
            return {"ok": True} if path == "stop" else reply

        with patch("builtins.input", return_value="RESUME"), patch.object(r, "_request_once", stop_ok):
            self.assertEqual(self.cli(*args, "--execute"), 0, self.output.getvalue())
        drive, = self.log()["steps"]
        self.assertTrue(drive["stop_probe_ok"] and drive["stopped"] and drive["released"])
        self.assertAlmostEqual(drive["projected_progress_m"], .249, places=3)
        self.assertEqual([s["stage"] for s in drive["stages"]], [2, 3, 4, 5])
        self.assertLess(r.calls.index("stop"), r.calls.index("sdk_mode"))
        self.assertFalse(r.jobs or r.restarts or self.pick.calls)
        self.openai.assert_not_called()

    def slow_map_checkpoint(self):
        path = self.drive_checkpoint()
        log = json.loads(path.read_text())
        log["error"] = "RobotError 行驶前定位检查失败。1/3 帧无效，首个错误发生在地图位姿校验，RobotError slow_map_feedback"
        step = log["steps"][-1]
        del step["trial_error"]  # 复核失败时尚未重新接管
        stages = load_standard_route("to_tray_2").stages
        step["stages"] = []
        for i, stage in enumerate(stages[:3], 1):
            goal = list(vars(stage.goal).values())
            step["stages"].append(dict(stage=i, goal=goal, actual=goal))
        last = step["samples"][-1]
        last.update(stage=4, pose=[1.24816, -1.09071, .05026], progress_m=1.13027)
        step["map_interruptions"] = [dict(stage=4, reference=last["pose"], progress_m=last["progress_m"])]
        pose = [1.27071, -1.08883, .0594]
        self.rig.p = BaseGoal(*pose)
        step["precheck"] = dict(samples=[
            dict(pose=pose), dict(failed_at="地图位姿校验", error="RobotError slow_map_feedback",
                                 timeout=False, map_unavailable=False, read_ms=204.36), dict(pose=pose)])
        path.write_text(json.dumps(log))
        return path

    def test_slow_map_precheck_resumes_only_remaining_drive(self):
        args = ("carry", "--resume-drive", str(self.slow_map_checkpoint()))
        self.assertEqual(self.cli(*args, "--check"), 0, self.output.getvalue())
        r = self.rig
        self.assertNotIn("control/acquire", r.calls)
        request = r._request_once

        def stop_ok(path, body, *, timeout_s):
            reply = request(path, body, timeout_s=timeout_s)
            return {"ok": True} if path == "stop" else reply

        with patch("builtins.input", return_value="RESUME"), patch.object(r, "_request_once", stop_ok):
            self.assertEqual(self.cli(*args, "--execute"), 0, self.output.getvalue())
        drive, = self.log()["steps"]
        self.assertEqual([s["stage"] for s in drive["stages"]], [4, 5])
        self.assertTrue(drive["stop_probe_ok"] and drive["stopped"] and drive["released"])
        self.assertFalse(r.jobs or r.restarts or self.pick.calls)

    def test_manual_drive_legacy_watchdog_gap_requires_confirmed_matching_stop(self):
        path = self.slow_map_checkpoint()
        log = json.loads(path.read_text())
        drive = log["steps"][-1]
        del drive["map_interruptions"], drive["precheck"]
        last = drive["samples"][-1]
        log["error"] = drive["trial_error"] = "RobotError 恢复检查期间地图位姿断帧"
        event = dict(stage=4, pose=last["pose"], progress_m=last["progress_m"], watchdog=True,
                     verified=False, stop_ack=True, stop_ms=19., zero_ack=True,
                     attempts=[dict(attempt=1, error="GetPoseStream 超时"), dict(attempt=2)])
        args = ("carry", "--resume-drive", str(path))
        for change in (dict(stop_ack=False), dict(zero_ack=False), dict(stop_ms=250.),
                       dict(verified=True), dict(progress_m=0.), dict(stage=2), dict(attempts=[])):
            with self.subTest(change=change):
                drive["recoveries"] = [event | change]
                path.write_text(json.dumps(log))
                self.assertEqual(self.cli(*args, "--check"), 1)
                self.assertFalse(self.rig.calls)
        drive["recoveries"] = [event]
        path.write_text(json.dumps(log))
        self.assertEqual(self.cli(*args, "--check"), 0, self.output.getvalue())
        self.assertNotIn("control/acquire", self.rig.calls)
        self.assertFalse(self.rig.commands)

    def test_slow_map_resume_requires_consistent_fault_and_checkpoint(self):
        path = self.slow_map_checkpoint()
        original = path.read_text()
        for fault in ("other_error", "trial_error", "stop_error", "not_stopped", "not_released",
                      "mixed", "fast", "different_pose", "no_interruption", "no_ack"):
            with self.subTest(fault=fault):
                log = json.loads(original)
                step = log["steps"][-1]
                frames = step["precheck"]["samples"]
                if fault == "other_error":
                    log["error"] = "RobotError 其他故障"
                elif fault in ("trial_error", "stop_error"):
                    step[fault] = "其他故障"
                elif fault in ("not_stopped", "not_released"):
                    step[fault[4:]] = False
                elif fault == "mixed":
                    frames[0] = dict(error="地图位姿跳变")
                elif fault == "fast":
                    frames[1]["read_ms"] = 199.
                elif fault == "different_pose":
                    step["map_interruptions"][-1]["reference"][0] += .1
                elif fault == "no_interruption":
                    del step["map_interruptions"]
                else:
                    del step["samples"][-1]["write_ms"]
                path.write_text(json.dumps(log))
                self.assertEqual(self.cli("carry", "--resume-drive", str(path), "--execute"), 1)
                self.assertFalse(self.rig.calls or self.rig.commands)

    def test_manual_drive_rejects_stop_failure(self):
        path = self.drive_checkpoint()
        with patch("builtins.input", return_value="RESUME"):
            self.assertEqual(self.cli("carry", "--resume-drive", str(path), "--execute"), 1)
        self.assertIn("独立停车请求未明确成功", self.output.getvalue())
        self.assertNotIn("sdk_mode", self.rig.calls)
        self.assertFalse(self.rig.commands or self.rig.jobs or self.rig._token)

    def test_manual_drive_check_accepts_shifts_within_current_stage(self):
        path = self.drive_checkpoint()
        stage = load_standard_route("to_tray_2").stages[1]
        for pose in (stage.reference[1], stage.reference[13], BaseGoal(.112, -.26, -1.51)):
            with self.subTest(pose=pose):
                self.rig.p = pose
                self.assertEqual(self.cli("carry", "--resume-drive", str(path), "--check"), 0,
                                 self.output.getvalue())
                self.assertNotIn("control/acquire", self.rig.calls)
                self.assertFalse(self.rig.commands)

    def test_manual_drive_rejects_mismatch_or_lost_localization_before_control(self):
        for fault in ("grip", "lateral", "map", "released", "wrong_robot", "no_ack"):
            with self.subTest(fault=fault):
                path = self.drive_checkpoint()
                data = json.loads(path.read_text())
                self.rig.drop_map = lambda: fault == "map"
                if fault == "grip":
                    self.pick.grips["left"] = .65
                if fault == "lateral":
                    self.rig.p = BaseGoal(.18, -.26, -1.51)
                if fault == "released":
                    data["steps"][-1]["released"] = False
                if fault == "wrong_robot":
                    data["server"] = "other:50051"
                if fault == "no_ack":
                    del data["steps"][-1]["samples"][-1]["write_ms"]
                path.write_text(json.dumps(data))
                self.assertEqual(self.cli("carry", "--resume-drive", str(path), "--execute"), 1)
                self.assertNotIn("control/acquire", self.rig.calls)
                self.assertFalse(self.rig.commands or self.rig.jobs or self.rig.restarts)

    def test_carry_only_drives_to_tray_2_with_map_recovery(self):
        r = self.rig
        r.height = .50
        self.pick.grips["left"] = .517
        r.drop_map = lambda: True
        self.assertEqual(self.cli("carry", "--execute"), 0, self.output.getvalue())
        log = self.log()
        self.assertTrue(log["ok"])
        self.assertEqual(log["direction"], "carry")
        self.assertEqual(log["server"], "offline:50051")
        self.assertEqual(log["backend"], "sdk")
        self.assertIn("sdk", r.calls)
        self.assertEqual(log["left_opening_rad"], .517)
        self.assertEqual(log["start_pose"]["height_m"], .50)
        drive, = log["steps"]
        self.assertEqual(drive["trial"], "to_tray_2")
        self.assertEqual(len(drive["stages"]), 5)
        self.assertTrue(drive["stopped"] and drive["released"])
        self.assertEqual(r.restarts, [0])
        self.assertEqual(r.commands[-1], (0., 0.))
        self.assertIsNone(r._token)
        self.assertFalse(r.jobs)
        self.assertFalse(self.pick.calls)
        self.pick_connect.assert_not_called()
        self.openai.assert_not_called()

    def test_carry_finishes_slow_stages_with_continuous_progress(self):
        self.rig.height = .50
        self.pick.grips["left"] = .517
        # Half the normal displacement per tick, with timely feedback throughout.
        with patch("grab_and_move.test.simulate_tracking.DT", .05):
            self.assertEqual(self.cli("carry", "--execute"), 0, self.output.getvalue())
        drive, = self.log()["steps"]
        self.assertEqual([s["stage"] for s in drive["stages"]], [1, 2, 3, 4, 5])
        self.assertGreater(drive["stages"][3]["duration_s"], 45.)
        self.assertTrue(drive["stopped"] and drive["released"])

    def test_carry_still_stops_after_two_seconds_without_progress(self):
        r = self.rig
        r.height = .50
        self.pick.grips["left"] = .517
        with patch("grab_and_move.test.test_live_compare.advance", side_effect=[r.p] * 35):
            self.assertEqual(self.cli("carry", "--execute"), 1)
        self.assertIn("连续 2 秒无进展", self.output.getvalue())
        self.assertEqual(r.commands[-1], (0., 0.))
        self.assertIsNone(r._token)

    def test_carry_preview_and_check_never_start_localization_or_drive(self):
        r = self.rig
        self.assertEqual(self.cli("carry"), 0)
        self.connect.assert_not_called()
        r.height = .50
        self.pick.grips["left"] = .517
        self.assertEqual(self.cli("carry", "--check"), 0, self.output.getvalue())
        r.drop_map = lambda: True
        self.assertEqual(self.cli("carry", "--check"), 1)
        self.assertNotIn("control/acquire", r.calls)
        self.assertFalse(r.restarts or r.commands or r.jobs)
        self.pick_connect.assert_not_called()
        self.openai.assert_not_called()

    def test_carry_rejects_unprepared_pose_bad_load_or_wrong_start(self):
        r = self.rig
        for option in (["--empty"], ["--color", "yellow"]):
            with self.assertRaises(SystemExit):
                self.cli("carry", "--execute", *option)
        self.connect.assert_not_called()
        self.pick.grips["left"] = .517
        self.assertEqual(self.cli("carry", "--execute"), 1)
        self.assertIn("升降高度不符", self.output.getvalue())
        r.height = .50
        for side in ("left", "right"):
            r.angles[side][0] = .1
            self.assertEqual(self.cli("carry", "--execute"), 1)
            self.assertIn(f"{side} 臂未回零", self.output.getvalue())
            r.angles[side][0] = 0.
        self.pick.grips["left"] = .099
        self.assertEqual(self.cli("carry", "--execute"), 1)
        self.pick.grips["left"] = .517
        r.p = load_standard_route("return_home").start
        self.assertEqual(self.cli("carry", "--execute"), 1)
        self.assertIn("起点不符", self.output.getvalue())
        self.assertNotIn("control/acquire", r.calls)
        self.assertFalse(r.commands or r.jobs or self.pick.calls)

    def test_carry_stops_on_lost_grip(self):
        r = self.rig
        r.height = .50
        self.pick.grips["left"] = .517
        r.drive_opening = .099
        self.assertEqual(self.cli("carry", "--execute"), 1)
        self.assertIn("爪开度异常", self.log()["error"])
        self.assertEqual(r.commands[-1], (0., 0.))
        self.assertIsNone(r._token)
        self.assertFalse(r.jobs or self.pick.calls)

    def test_return_held_without_model_or_cameras(self):
        self.rig.p = load_standard_route("return_home").start
        self.pick.grips["left"] = .12
        self.rig.drive_opening = .489
        self.rig.contact = True
        self.assertEqual(self.cli("return", "--execute"), 0, self.output.getvalue())
        self.assertEqual([s["trial"] for s in self.log()["steps"]], ["prepare", "return_home", "finish"])
        self.assertEqual(self.rig.height, .4)
        self.assertEqual(len(self.rig.jobs), 4)
        self.assertEqual(self.pick.grips["left"], .489)
        self.pick_connect.assert_not_called()
        self.openai.assert_not_called()

    def return_checkpoint(self):
        route = load_standard_route("return_home", arm="right")
        completed = []
        for i, stage in enumerate(route.stages[:2], 1):
            goal = list(vars(stage.goal).values())
            completed.append(dict(stage=i, actual=goal, goal=goal))
        common = dict(server="offline:50051", backend="sdk", map_name=route.map_name, ok=False)
        error = "RobotError 起点不符，位置偏差 0.22 cm，航向差 +3.18°"
        checkpoint = dict(stage=3, progress_m=0., pose=[.176, -1.173, radians(130.45)])
        event = dict(**checkpoint, watchdog=True, verified=False, stop_ack=True, stop_ms=38.,
                     zero_ack=True, attempts=[dict(attempt=1)])
        drive = dict(**common, trial=route.name, trial_error=error, released=True, stopped=True,
                     origin=list(vars(route.start).values()), stages=completed, recoveries=[event],
                     samples=[dict(**checkpoint, v=0., w=-.12, write_ms=123.)])
        log = dict(**common, direction="return", arm="right", right_opening_rad=.512,
                   error=error, steps=[dict(trial="prepare", ok=True), drive])
        path = self.directory / "return.json"
        path.write_text(json.dumps(log))
        self.rig.p = BaseGoal(.176, -1.171, radians(127.27))
        self.rig.height = .50
        self.pick.grips.update(left=0., right=.511)
        return path

    def test_manual_return_resumes_only_remaining_stages_then_lowers(self):
        args = ("return", "--arm", "right", "--resume-drive", str(self.return_checkpoint()))
        r = self.rig
        self.assertEqual(self.cli(*args, "--check"), 0, self.output.getvalue())
        with patch("builtins.input", return_value="NO"):
            self.assertEqual(self.cli(*args, "--execute"), 1)
        self.assertNotIn("control/acquire", r.calls)
        self.assertFalse(r.commands or r.jobs)
        request = r._request_once

        def stop_ok(path, body, *, timeout_s):
            reply = request(path, body, timeout_s=timeout_s)
            return {"ok": True} if path == "stop" else reply

        with patch("builtins.input", return_value="RESUME"), patch.object(r, "_request_once", stop_ok):
            self.assertEqual(self.cli(*args, "--execute"), 0, self.output.getvalue())
        drive, finish = self.log()["steps"]
        self.assertEqual([s["stage"] for s in drive["stages"]], [3, 4, 5])
        self.assertLess(drive["samples"][0]["w"], 0.)
        self.assertTrue(drive["stop_probe_ok"] and drive["stopped"] and drive["released"])
        self.assertEqual(finish["trial"], "finish")
        self.assertEqual([j["target"] for j in r.jobs], [.40])
        self.assertFalse(r.restarts or self.pick.calls)

    def run_manual_trip(self, path, *, returning=True, rc=0, fail_probe=0):
        r = self.rig
        send = r._request_once
        probes = []

        def stop_ok(name, body, *, timeout_s):
            reply = send(name, body, timeout_s=timeout_s)
            if name != "stop":
                return reply
            probes.append(len(r.commands))
            return {} if len(probes) == fail_probe else {"ok": True}

        direction, arm = ("return", "right") if returning else ("carry", "left")
        with patch("builtins.input", return_value="RESUME") as confirm, patch.object(r, "_request_once", stop_ok):
            self.assertEqual(self.cli(direction, "--arm", arm, "--resume-drive", str(path), "--execute"),
                             rc, self.output.getvalue())
        confirm.assert_called_once()
        self.assertIsNone(r._token)
        return self.log()["steps"][0], probes

    def test_manual_return_recovers_502_at_goal_and_across_stages(self):
        path = self.return_checkpoint()
        r = self.rig
        flags = r.motion_flags
        faults = []

        def intermittent(*args, **kwargs):
            if r.mode == 2 and len(r.commands) >= 2:
                v, w = r.commands[-1]
                if ((not faults and not v and not w and r.commands[-2][1] < 0)
                        or (len(faults) == 1 and v > 0 and r.p.y_m > -.55)
                        or (len(faults) == 2 and r.p.y_m > -.1 and w < -.1 and not v)):
                    faults.append(len(r.commands))
                    raise TransientReadError("控制台 RobotStatus/GetRobotStatus HTTP 502")
            return flags(*args, **kwargs)

        with patch.object(r, "motion_flags", intermittent):
            drive, probes = self.run_manual_trip(path)
        self.assertEqual(len(probes), 1)
        self.assertEqual([e["stage"] for e in drive["recoveries"]], [3, 4, 5])
        self.assertTrue(all(e["verified"] for e in drive["recoveries"]))
        self.assertTrue(drive["recoveries"][0]["settle_only"])
        self.assertGreater(r.commands[faults[0]][0], 0)  # 验收通过后直接进入直行
        for i in faults[1:]:
            self.assertEqual(r.commands[i], (0., 0.))
        self.assertEqual([s["stage"] for s in drive["stages"]], [3, 4, 5])
        self.assertEqual([j["target"] for j in r.jobs], [.40])
        self.assertFalse(r.restarts)

    def test_manual_return_restarts_map_in_stages_four_and_five(self):
        path = self.return_checkpoint()
        r = self.rig
        r.drop_map = lambda: r.p.y_m > -.55
        def after_restart():
            if len(r.restarts) == 1:
                r.drop_map = lambda: r.p.y_m > -.1 and r.p.yaw_rad < 1.3
        r.on_restart = after_restart
        drive, probes = self.run_manual_trip(path)
        self.assertEqual(len(probes), 3)
        self.assertEqual([e["stage"] for e in drive["map_interruptions"]], [4, 5])
        self.assertEqual([s["stage"] for s in drive["stages"]], [3, 4, 5])
        self.assertEqual([j["target"] for j in r.jobs], [.40])
        self.assertEqual(self.log()["original_opening_rad"], .512)

    def test_manual_drive_map_loss_at_goal_does_not_repeat_stage(self):
        path = self.drive_checkpoint()
        r = self.rig
        r.drop_map = lambda: (len(r.commands) >= 2 and r.commands[-2][0] > 0
                              and r.commands[-1] == (0., 0.))
        drive, probes = self.run_manual_trip(path, returning=False)
        event, = drive["map_interruptions"]
        self.assertEqual(event["stage"], 2)
        self.assertEqual(len(probes), 2)
        self.assertEqual([s["stage"] for s in drive["stages"]], [2, 3, 4, 5])
        self.assertEqual(sum(s["stage"] == 2 and not (s["v"] or s["w"]) for s in drive["samples"]), 1)
        self.assertFalse(r.jobs or self.pick.calls)

    def test_manual_return_stops_if_second_stop_probe_fails(self):
        path = self.return_checkpoint()
        r = self.rig
        r.drop_map = lambda: r.p.y_m > -.55
        drive, probes = self.run_manual_trip(path, rc=1, fail_probe=2)
        self.assertFalse(drive["stop_probe_ok"])
        self.assertFalse(any(v or w for v, w in r.commands[probes[1]:]))
        self.assertFalse(r.jobs)

    def test_manual_drive_no_progress_exhausts_original_budget(self):
        path = self.drive_checkpoint()
        r = self.rig
        r.drop_map = lambda: r.mode == 2
        drive, probes = self.run_manual_trip(path, returning=False, rc=1)
        self.assertIn("定位连续 3 次恢复失败", self.log()["error"])
        self.assertEqual(len(probes), 4)
        self.assertTrue(all(e["stage"] == 2 for e in drive["map_interruptions"]))
        self.assertFalse(any(v or w for v, w in r.commands))

    def test_manual_drive_watchdog_recovers_with_initial_stop_probe(self):
        path = self.drive_checkpoint()
        r = self.rig
        send = r._request_once
        expired = []

        def slow(name, body, *, timeout_s):
            reply = send(name, body, timeout_s=timeout_s)
            if name == "status?page=arms" and r.commands and r.commands[-1][0] > 0 and not expired:
                expired.append(len(r.commands))
                r.sleep(.26)
            return reply

        with patch.object(r, "_request_once", slow):
            drive, stops = self.run_manual_trip(path, returning=False)
        event, = drive["recoveries"]
        self.assertTrue(event["watchdog"] and event["stop_ack"] and event["zero_ack"] and event["verified"])
        self.assertEqual(event["stage"], 2)
        self.assertEqual(len(stops), 2)
        self.assertEqual(r.commands[expired[0]], (0., 0.))
        self.assertEqual(r.calls.count("control/acquire"), 1)
        self.assertEqual([s["stage"] for s in drive["stages"]], [2, 3, 4, 5])

    def test_manual_return_persistent_502_after_zero_never_starts_next_stage(self):
        path = self.return_checkpoint()
        r = self.rig
        flags = r.motion_flags
        failures = []

        def offline(*args, **kwargs):
            if r.mode == 2 and len(r.commands) >= 2 and not any(r.commands[-1]):
                failures.append(len(r.commands))
                raise TransientReadError("控制台 RobotStatus/GetRobotStatus HTTP 502")
            return flags(*args, **kwargs)

        with patch.object(r, "motion_flags", offline):
            drive, _ = self.run_manual_trip(path, rc=1)
        event, = drive["recoveries"]
        self.assertTrue(event["settle_only"])
        self.assertEqual(len(event["attempts"]), 20)
        self.assertFalse(event["verified"] or drive["stages"] or r.jobs)
        self.assertFalse(any(v or w for v, w in r.commands[failures[0]:]))

    def test_manual_return_follows_legacy_502_chain_across_stages(self):
        original = self.return_checkpoint()
        route = load_standard_route("return_home", arm="right")
        error = "控制台 RobotStatus/GetRobotStatus HTTP 502"
        common = dict(server="offline:50051", backend="sdk", map_name=route.map_name, ok=False)
        def interrupted(parent, index, pose, progress, previous_progress):
            stage = route.stages[index-2]
            goal = list(vars(stage.goal).values())
            drive = dict(**common, trial=route.name, trial_error="TransientReadError "+error,
                         stopped=True, released=True, stop_probe_ok=True, stop_probe_ms=20.,
                         resume_stage=index-1, resume_progress_m=previous_progress, origin=goal,
                         stages=[dict(stage=index-1, actual=goal, goal=goal)],
                         samples=[dict(stage=index-1), dict(stage=index, t=5., pose=pose, write_ms=8.,
                                   v=.05 if index == 4 else 0., w=0. if index == 4 else -.12,
                                   progress_m=progress)],
                         feedback_errors=[dict(stage=index, t=5.1, source="guard.health", error=error)])
            log = dict(**common, direction="return", arm="right", right_opening_rad=.511,
                       error=drive["trial_error"], steps=[drive], operator_confirmed=True,
                       original_opening_rad=.512, resume_drive=str(parent))
            path = self.directory / f"interrupted-{index}.json"
            path.write_text(json.dumps(log))
            return path, log
        fourth, first = interrupted(original, 4, [.1193, -.5192, 1.671], .645, 0.)
        fifth, _ = interrupted(fourth, 5, [.0706, -.0402, 1.2], 0., .645)
        r = self.rig
        r.p = BaseGoal(.0706, -.0402, 1.2)
        drive, _ = self.run_manual_trip(fifth)
        self.assertEqual([s["stage"] for s in drive["stages"]], [5])
        self.assertEqual([j["target"] for j in r.jobs], [.40])

        r.calls.clear()
        # A legacy timer could also expire during a resumed run after the 502.
        latest = json.loads(fifth.read_text())
        drive = latest["steps"][0]
        latest["error"] = drive["trial_error"] = "RobotError 阶段超时"
        drive.pop("feedback_errors")
        fifth.write_text(json.dumps(latest))
        self.assertEqual(self.cli("return", "--arm", "right", "--resume-drive", str(fifth)), 0)
        for key, value in (("released", False), ("stopped", False), ("stop_probe_ok", False),
                           ("stages", []), ("resume_stage", 4), ("feedback_errors", [])):
            with self.subTest(field=key):
                broken = first | {"steps": [first["steps"][0] | {key: value}]}
                fourth.write_text(json.dumps(broken))
                self.assertEqual(self.cli("return", "--arm", "right", "--resume-drive", str(fifth)), 1)
        fourth.write_text(json.dumps(first | {"resume_drive": str(fifth)}))
        self.assertEqual(self.cli("return", "--arm", "right", "--resume-drive", str(fifth)), 1)
        self.assertFalse(r.calls)

    def test_manual_return_checks_direction_grip_and_watchdog_before_control(self):
        path = self.return_checkpoint()
        args = ("--arm", "right", "--resume-drive", str(path), "--execute")
        self.assertEqual(self.cli("carry", *args), 1)
        self.assertEqual(self.cli("return", "--arm", "left", "--resume-drive", str(path), "--execute"), 1)
        self.pick.grips["right"] = .65
        self.assertEqual(self.cli("return", *args), 1)
        self.pick.grips["right"] = .511
        log = json.loads(path.read_text())
        log["steps"][-1]["recoveries"][-1]["zero_ack"] = False
        path.write_text(json.dumps(log))
        self.assertEqual(self.cli("return", *args), 1)
        self.assertNotIn("control/acquire", self.rig.calls)
        self.assertFalse(self.rig.commands or self.rig.jobs)

    def test_return_detects_right_for_read_only_check(self):
        self.rig.p = load_standard_route("return_home", arm="right").start
        self.pick.grips.update(left=0., right=.42)
        self.assertEqual(self.cli("return", "--check"), 0, self.output.getvalue())
        self.assertEqual(self.rig.arm, "right")
        self.assertNotIn("control/acquire", self.rig.calls)

    def test_right_return_rejects_left_dock_before_motion(self):
        self.rig.p = load_standard_route("return_home", arm="left").start
        self.pick.grips.update(left=0., right=.42)
        self.assertEqual(self.cli("return", "--execute"), 1)
        self.assertIn("起点不符", self.output.getvalue())
        self.assertFalse(self.rig.jobs or self.rig.commands)

    def test_return_detects_right_for_execution(self):
        self.rig.p = load_standard_route("return_home", arm="right").start
        self.pick.grips.update(left=0., right=.42)
        self.rig.drive_opening = .41
        self.assertEqual(self.cli("return", "--execute"), 0, self.output.getvalue())
        self.assertEqual(self.pick.grips, {"left": 0., "right": .41})
        log = self.log()
        self.assertEqual(log["arm"], "right")
        self.assertEqual(log["right_opening_rad"], .42)
        self.assertNotIn("left_opening_rad", log)

    def test_return_rejects_ambiguous_grips_or_wrong_explicit_arm(self):
        self.rig.p = load_standard_route("return_home", arm="right").start
        self.pick.grips.update(left=.45, right=.42)
        self.assertEqual(self.cli("return", "--execute"), 1)
        self.assertIn("无法唯一判断回程持瓶侧", self.output.getvalue())
        self.pick.grips["left"] = 1.526
        self.assertEqual(self.cli("return", "--arm", "left", "--execute"), 1)
        self.assertNotIn("control/acquire", self.rig.calls)
        self.assertFalse(self.rig.jobs or self.rig.commands)

    def test_return_stops_on_detected_right_grip_loss(self):
        self.rig.p = load_standard_route("return_home", arm="right").start
        self.pick.grips.update(left=1.526, right=.42)
        self.rig.drive_opening = .01
        self.assertEqual(self.cli("return", "--execute"), 1)
        self.assertIn("right 爪开度异常", self.log()["error"])
        self.assertEqual(self.rig.commands[-1], (0., 0.))
        self.assertIsNone(self.rig._token)

    def test_right_return_monitors_only_holding_gripper(self):
        self.rig.p = load_standard_route("return_home", arm="right").start
        self.pick.grips.update(left=1.526, right=.42)
        self.rig.drive_opening = .41
        self.rig.contact = True
        self.assertEqual(self.cli("return", "--arm", "right", "--execute"), 0, self.output.getvalue())
        self.assertEqual(self.pick.grips, {"left": 1.526, "right": .41})
        self.assertEqual(self.log()["arm"], "right")

    def test_empty_return_via_sdk(self):
        self.rig.p = load_standard_route("return_home").start
        self.assertEqual(self.cli("return", "--execute", "--empty", "--backend", "sdk"), 0, self.output.getvalue())
        self.assertIn("sdk", self.rig.calls)
        self.assertFalse(self.pick.calls)

    def test_wrong_start_never_picks(self):
        self.rig.p = load_standard_route("return_home").start
        self.assertEqual(self.outbound("red"), 1)
        self.assertFalse(self.pick.calls)
        self.assertFalse(self.rig.jobs)
        self.openai.assert_not_called()

    def test_charging_allows_pick_and_prepare_but_blocks_drive(self):
        self.pick.energy["is_charging"] = True
        self.assertEqual(self.outbound("red"), 1)
        log = self.log()
        self.assertEqual([(s["trial"], s["ok"]) for s in log["steps"]],
                         [("pick", True), ("prepare", True), ("to_tray_2", False)])
        self.assertIn("充电", log["error"])
        self.assertEqual(self.rig.height, .50)
        self.assertFalse(self.rig.commands)
        self.assertNotIn("sdk_mode", self.rig.calls)

    def test_resume_finish_and_pour_while_charging(self):
        self.pick.energy["is_charging"] = True
        self.rig.height = .50
        self.pick.grips["left"] = .52
        self.rig.start_carry()
        live.check_carry_pose(self.rig)
        log = dict(steps=[])
        live.trip.run(self.rig, "offline", log, steps=live.trip.OUTBOUND[-2:], held="left")
        self.assertEqual([(s["trial"], s["ok"]) for s in log["steps"]],
                         [("finish", True), ("pour_pose", True)])
        self.assertEqual(self.rig.height, .40)
        self.assertFalse(self.rig.commands or self.pick.calls)
        self.assertIsNone(self.rig._token)

    def test_missing_charge_flag_only_blocks_drive_and_power_fault_still_blocks_both(self):
        self.pick.energy.pop("is_charging")
        self.rig.stationary(for_drive=False)
        with self.assertRaisesRegex(RobotError, "充电"):
            self.rig.stationary()
        self.pick.energy["has_power_fault"] = True
        for drive in (False, True):
            with self.subTest(drive=drive), self.assertRaisesRegex(RobotError, "健康"):
                self.rig.stationary(for_drive=drive)

    def test_identification_failure_never_prepares_or_drives(self):
        self.client.chat.completions.create.side_effect = RuntimeError("offline failure")
        self.assertEqual(self.outbound("red"), 1)
        self.assertFalse(self.rig.jobs)
        self.assertFalse(self.rig.commands)
        self.assertFalse(self.log()["ok"])
        self.assertIsNone(self.pick._token)

    def test_yellow_slip_during_transfer_and_drive_preserves_trip(self):
        self.pick.closures = iter([.54, .50])
        self.rig.drive_opening = .12
        def slip(**request):
            if unpack(request).get("subtask", {}).get("action") == "stage":
                self.pick.grips["left"] = .489
            return self.model(**request)
        self.client.chat.completions.create.side_effect = slip
        self.assertEqual(self.outbound("yellow"), 0, self.output.getvalue())
        self.assertEqual(self.pick.grips["left"], .12)
        self.assertEqual(self.log()["steps"][-1]["trial"], "pour_pose")
        self.assertEqual(self.pick.pose_count, 9)
        self.assertNotIn("stop", dict(self.pick.calls))
        self.assertNotIn("stop", self.rig.calls)
        plans = [unpack(c.kwargs) for c in self.client.chat.completions.create.call_args_list]
        self.assertTrue(any(p.get("arms", {}).get("left", {}).get("opening_rad") == .489 for p in plans))

    def test_grip_loss_during_drive_stops_before_lowering(self):
        self.rig.drive_opening = .099
        self.assertEqual(self.outbound("red"), 1)
        self.assertIn("爪开度异常", self.log()["error"])
        self.assertEqual(len(self.rig.jobs), 3)
        self.assertEqual(self.rig.commands[-1], (0., 0.))
        self.assertIsNone(self.rig._token)

    def test_return_wrong_load_or_explicit_loss_never_acquires(self):
        self.rig.p = load_standard_route("return_home").start
        self.assertEqual(self.cli("return", "--execute"), 1)
        self.rig.contact = True
        self.assertEqual(self.cli("return", "--execute", "--empty"), 1)
        self.pick.grips["left"] = .42
        self.rig.contact = False
        self.assertEqual(self.cli("return", "--execute"), 1)
        self.assertNotIn("control/acquire", self.rig.calls)

    def test_held_return_interrupt_never_lowers_or_opens(self):
        self.rig.p = load_standard_route("return_home").start
        self.pick.grips["left"] = .42
        self.rig.interrupt = True
        self.assertEqual(self.cli("return", "--execute"), 130)
        self.assertEqual(len(self.rig.jobs), 3)
        self.assertEqual(self.rig.commands[-1], (0., 0.))
        self.assertFalse(self.pick.calls)
        self.assertFalse(self.log()["ok"])
