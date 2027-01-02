"""SDK 行驶与只读定位对比均用模拟设备和时钟验证。"""

from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from math import cos, sin
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from grab_and_move.test import live_compare as live
from grab_and_move.route_execution import run_stage
from grab_and_move.test.chassis_console import ChassisConsole
from grab_and_move.test.simulate_tracking import advance
from robot.errors import MapStreamTimeout, MapStreamUnavailable, RobotError, StateReadError, TransientReadError


class PersistentPoseTests(TestCase):
    """Run the real subscriber with a blocking fake SDK, including channel cancellation."""

    def setUp(self):
        self.channels = []
        self.calls = []
        self.closed = []
        self.motion = []
        self.now = 100.

        @contextmanager
        def channel(*args, **kwargs):
            frames = Queue()
            self.channels.append(frames)

            def subscribe(timeout):
                self.calls.append(timeout)
                try:
                    while True:
                        frame = frames.get()
                        if frame is None:
                            return
                        if isinstance(frame, Exception):
                            raise frame
                        if isinstance(frame, Event):
                            frame.set()
                            continue
                        yield frame
                finally:
                    self.closed.append(frames)

            def send(msg, timeout):
                self.motion.append(msg.vel_x)
                return NS(is_success=True)

            try:
                yield NS(get_pose_stream=subscribe, set_velocity=send)
            finally:
                frames.put(None)

        grpc, sdk = NS(insecure_channel=channel), NS(ChassisControllerStub=lambda ch: ch, ChassisVelocity=NS)
        self.enterContext(patch.object(live, "require_sdk", return_value=(grpc, sdk)))
        self.console = Mock()
        self.console._call.return_value = dict(time=self.now, connected=True, estopped=False, mine=True,
                                              drive=dict(enabled=False, active=False))

    def transport(self):
        return live.sdk_transport(self.console, lambda: None, server="offline")

    def publish(self, ns, frame_id="map"):
        self.channels[-1].put(NS(header=NS(frame_id=frame_id, stamp=NS(sec=100, nanosec=ns)),
                                 pose=NS(position=NS(x=1., y=2.), orientation=NS(x=0., y=0., z=0., w=1.))))

    def flush(self):
        done = Event()
        self.channels[-1].put(done)
        self.assertTrue(done.wait(1))

    def test_one_subscription_latest_only_and_no_replay(self):
        with self.transport() as base:
            self.publish(1)
            self.assertEqual(base.get_map_pose().stamp_ns, 100000000001)
            self.publish(2)
            self.publish(3)
            self.flush()
            self.assertEqual(base.get_map_pose().stamp_ns, 100000000003)
            base.pose_timeout_s = .01
            with self.assertRaises(MapStreamTimeout):
                base.get_map_pose()
            self.assertIsNone(base._valid_until)
            self.assertEqual(self.calls, [None])
        self.assertEqual(self.closed, self.channels)

    def test_writes_discard_buffered_pose_and_validation_still_runs(self):
        with self.transport() as base:
            self.publish(1)
            base.get_map_pose()
            self.publish(2)
            self.flush()
            base._send(0., 0.)
            base.pose_timeout_s = .01
            with self.assertRaises(MapStreamTimeout):
                base.get_map_pose()
            base.pose_timeout_s = .2
            for ns, frame in ((1, "map"), (3, "odom"), (80000000, "map")):
                self.publish(ns, frame)
                with self.assertRaises(StateReadError):
                    base.get_map_pose()
                self.assertIsNone(base._valid_until)
            self.assertEqual(self.motion, [0.])

    def test_end_and_error_surface_before_resubscription(self):
        with self.transport() as base:
            self.channels[-1].put(None)
            with self.assertRaises(MapStreamUnavailable):
                base.get_map_pose()
            self.channels[-1].put(ConnectionError())
            with self.assertRaises(TransientReadError):
                base.get_map_pose()
            self.publish(1)
            base.get_map_pose()
            self.assertEqual(self.calls, [None] * 3)

    def test_reset_cancels_old_reader_and_invalidates_pose(self):
        with self.transport() as base:
            self.publish(1)
            base.get_map_pose()
            self.publish(2)
            self.flush()
            base.reset_channel()
            self.assertIsNone(base._valid_until)
            self.assertEqual(self.closed, self.channels[:1])
            self.publish(3)
            self.assertEqual(base.get_map_pose().stamp_ns, 100000000003)
        self.assertEqual(self.closed, self.channels)


class Rig(live.ChassisConsole):
    @staticmethod
    def simulated_stream():
        # The simulator advances only on explicit virtual-clock ticks. Sample it
        # synchronously, leaving thread timing to the separate stream tests.
        def stream(chassis):
            def read(timeout_s):
                return next(chassis.get_pose_stream(timeout=timeout_s))
            return NS(read=read, discard=lambda: None, stop=lambda: None, join=lambda: None)
        return patch.object(live, "LatestPoseStream", stream)

    def __init__(self):
        super().__init__("offline")
        self.now = 100.
        self.p = live.BaseGoal(0., 0., 0.)
        self.mode = 1
        self.enabled = self.stale = self.jump = self.interrupt = False
        self.calls, self.commands = [], []

    def sleep(self, seconds):
        self.now += seconds

    def stationary(self, *, for_drive=True):
        if self.enabled:
            raise RobotError("控制台不就绪")
        if self.motion_flags()[0]:
            raise RobotError("未停稳")

    def motion_flags(self):
        return bool(self.commands and any(self.commands[-1])), False

    def pose(self):
        sec, ns = divmod(round(self.now*1e9), 10**9)
        if self.stale:
            sec -= 2
        a = self.p.yaw_rad/2
        return dict(header=dict(frame_id="map", stamp=dict(sec=sec, nanosec=ns)),
                    pose=dict(position=dict(x=self.p.x_m, y=self.p.y_m),
                              orientation=dict(x=0., y=0., z=sin(a), w=cos(a))))

    def get_pose_stream(self, timeout):
        yield json.loads(json.dumps(self.pose()), object_hook=lambda obj: NS(**obj))

    def get_control_mode(self, timeout):
        return NS(mode=self.mode)

    def set_control_mode(self, msg, timeout):
        self.calls.append("sdk_mode")
        self.mode = msg.mode
        return NS(is_success=True)

    def set_velocity(self, msg, timeout):
        self.command("sdk", msg.vel_x, msg.vel_yaw)
        return NS(is_success=True)

    def command(self, backend, v, w):
        assert self._token and backend == "sdk" and self.mode == 2
        self.calls.append(backend)
        self.commands.append((v, w))
        self.p = advance(self.p, v, w)
        if v or w:
            if self.jump:
                self.p = live.BaseGoal(1., 1., 0.)
            if self.interrupt:
                raise KeyboardInterrupt

    def _call(self, path, body=None, *, timeout_s=1.):
        self.calls.append(path)
        if path in ("status", "status?page=arms"):
            return dict(time=self.now, mine=bool(self._token), owned=bool(self._token),
                        estopped=False, connected=True, drive=dict(enabled=self.enabled, active=False))
        if path == "rpc":
            assert body["key"] == "ChassisController/GetPoseStream"
            return self.pose()
        if path == "control/acquire":
            return {"token": "offline"}
        if path not in ("control/release", "control/heartbeat", "stop"):
            raise AssertionError(path)
        return {}


class LiveCompareTests(TestCase):
    def setUp(self):
        self.rig = r = Rig()
        self.enterContext(r.simulated_stream())
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.errors = self.enterContext(redirect_stderr(StringIO()))
        self.connect = self.enterContext(patch.object(live, "ChassisConsole", return_value=r))
        self.enterContext(patch.object(live, "monotonic", lambda: r.now))
        self.enterContext(patch("grab_and_move.route_execution.monotonic", lambda: r.now))
        self.enterContext(patch("grab_and_move.route_execution.sleep", r.sleep))
        self.enterContext(patch("grab_and_move.test.route_recovery.monotonic", lambda: r.now))
        self.enterContext(patch("grab_and_move.test.route_recovery.sleep", r.sleep))
        sdk = NS(ChassisControllerStub=lambda ch: r, ChassisControlMode=NS(VELOCITY=2),
                 ChassisVelocity=NS, ChassisControlModeParam=NS)
        grpc = NS(insecure_channel=lambda *a, **kw: nullcontext())
        self.enterContext(patch.dict("sys.modules", {"grpc": grpc, "x2robot": NS(sdk=sdk),
                                                      "x2robot.sdk": sdk}))

    def cli(self, *args, answers=("GO",)):
        with patch("builtins.input", side_effect=answers):
            return live.main(["--server", "offline:50051", "--log-dir", str(self.directory), *args])

    def logs(self):
        return [json.loads(p.read_text()) for p in sorted(self.directory.glob("*.json"))]

    def test_default_and_cancel_do_not_connect(self):
        self.assertEqual(self.cli(), 0)
        with self.assertRaises(SystemExit):
            self.cli("--execute-empty", "--trial", "drive")
        self.assertEqual(self.cli("--execute-empty", "--trial", "drive", "--backend", "sdk",
                                  answers=("NO",)), 1)
        self.connect.assert_not_called()
        self.assertFalse(self.logs())

    def test_probe_and_summary_are_read_only(self):
        self.assertEqual(self.cli("--check"), 0)
        self.rig.stale = True
        self.assertEqual(self.cli("--check", "--backend", "console"), 1)
        self.assertEqual([l["metrics"]["valid"] for l in self.logs()], [30, 30, 0])
        self.assertLessEqual(set(self.rig.calls), {"status", "status?page=arms", "rpc"})
        self.assertEqual(self.cli("--summary"), 0)
        self.assertIn("check console 1/2 30/60", self.output.getvalue())

    def test_recovery_discards_entire_probe_after_one_slow_frame(self):
        r = self.rig
        delays = iter([0., .204, 0., 0., 0., 0.])

        def read():
            r.sleep(next(delays))
            return r.pose()

        log = dict(start=r.now, samples=[])
        live.route_probe(r, NS(_read=read), log, auto_localize=True, recovering=True)
        failed, = log["failed_probes"]
        self.assertEqual(len(failed), 3)
        self.assertTrue(failed[1]["transient_read"])
        self.assertFalse(failed[1]["map_unavailable"])
        self.assertNotIn("pose", failed[1])
        self.assertEqual(len(log["samples"]), 3)
        self.assertGreater(log["samples"][0]["stamp_ns"], failed[-1]["stamp_ns"])
        self.assertNotIn("control/acquire", r.calls)

    def test_slow_map_retries_only_during_recovery_and_stops_after_three_groups(self):
        r = self.rig

        def slow():
            r.sleep(.204)
            return r.pose()

        for recovering, groups in ((False, 1), (True, 3)):
            with self.subTest(recovering=recovering):
                log = dict(start=r.now, samples=[])
                read = Mock(side_effect=slow)
                with self.assertRaisesRegex(RobotError, "slow_map_feedback"):
                    live.route_probe(r, NS(_read=read), log, auto_localize=True, recovering=recovering)
                self.assertEqual(read.call_count, groups * 3)
                self.assertNotIn("localization_restart", log)
                self.assertNotIn("control/acquire", r.calls)
                self.assertFalse(r.commands)

    def localization_rpc(self, key, *, timeout_s=1., **data):
        r = self.rig
        r.calls.append(key)
        if key == "Navigation/GetMapList":
            self.assertIsNone(r._token)
            return dict(header=dict(is_success=True), map_list=["tray_map_01"])
        if key == "Navigation/StartLocalization":
            self.assertEqual(r._token, "offline")
            self.assertEqual(timeout_s, 8.)
            self.assertEqual(data, dict(map_name="tray_map_01", use_init_pose=False))
            return dict(is_success=True)
        self.assertEqual(key, "ChassisController/GetPoseStream")
        self.assertIsNone(r._token)
        return r.pose()

    def test_localization_only_via_console_then_checks_after_release(self):
        with patch.object(self.rig, "rpc", self.localization_rpc):
            self.assertEqual(self.cli("--start-localization"), 0)
        self.assertEqual(self.rig.calls, ["status?page=arms", "Navigation/GetMapList",
                       "status?page=arms", "control/acquire", "Navigation/StartLocalization",
                       "control/release"] + ["ChassisController/GetPoseStream", "status?page=arms"]*3)
        self.assertFalse(self.rig.commands)
        self.assertFalse(self.logs())

    def test_localization_requires_available_lease_and_known_map(self):
        with patch.object(self.rig, "ready", return_value=dict(owned=True, drive=dict(enabled=False))):
            self.assertEqual(self.cli("--start-localization"), 1)
        with patch.object(self.rig, "rpc", return_value=dict(header=dict(is_success=True), map_list=[])):
            self.assertEqual(self.cli("--start-localization"), 1)
        self.assertNotIn("control/acquire", self.rig.calls)
        for other in ("--check", "--execute-empty", "--summary"):
            with self.assertRaises(SystemExit):
                self.cli("--start-localization", other)

    def test_localization_ambiguous_reply_releases_without_stop_or_retry(self):
        def delayed(key, **data):
            result = self.localization_rpc(key, **data)
            if key == "Navigation/StartLocalization":
                raise TimeoutError("timed out")
            return result

        with patch.object(self.rig, "rpc", delayed):
            self.assertEqual(self.cli("--start-localization"), 1)
        self.assertEqual(self.rig.calls.count("Navigation/StartLocalization"), 1)
        self.assertEqual(self.rig.calls.count("ChassisController/GetPoseStream"), 3)
        self.assertIn("定位流已可用", self.errors.getvalue())
        self.assertNotIn("stop", self.rig.calls)

    def test_release_timeout_checks_control_before_verifying_pose(self):
        request = self.rig._call

        def delayed(path, *args, **kwargs):
            result = request(path, *args, **kwargs)
            if path == "control/release":
                self.assertEqual(kwargs["timeout_s"], 5.)
                raise TimeoutError("timed out")
            return result

        with patch.object(self.rig, "_call", delayed), patch.object(self.rig, "rpc", self.localization_rpc):
            self.assertEqual(self.cli("--start-localization"), 0)
            with patch.object(self.rig, "ready", side_effect=[request("status"), request("status"),
                                                             {"owned": True}]):
                self.assertEqual(self.cli("--start-localization"), 1)
        self.assertIn("控制权释放未确认", self.errors.getvalue())
        self.assertEqual(self.rig.calls.count("control/release"), 2)
        self.assertEqual(self.rig.calls.count("ChassisController/GetPoseStream"), 3)

    def test_http_timeout_identifies_rpc(self):
        with patch("grab_and_move.pour_console.HTTPConnection") as http:
            http.return_value.getresponse.side_effect = TimeoutError("timed out")
            with self.assertRaisesRegex(TimeoutError, "Navigation/GetMapList.*3 秒"):
                ChassisConsole("offline").rpc("Navigation/GetMapList", timeout_s=3.)

    def test_localization_needs_fresh_pose_even_after_success_reply(self):
        self.rig.stale = True
        with patch.object(self.rig, "rpc", self.localization_rpc):
            self.assertEqual(self.cli("--start-localization"), 1)
        self.assertEqual(self.rig.calls.count("Navigation/StartLocalization"), 1)
        self.assertIsNone(self.rig._token)

    def test_missing_map_stream_reports_localization_for_both_transports(self):
        with patch.object(self.rig, "get_pose_stream", side_effect=RuntimeError("StatusCode.DEADLINE_EXCEEDED")), \
                patch.object(self.rig, "pose", side_effect=TimeoutError("timed out")):
            self.assertEqual(self.cli("--check"), 1)
        logs = self.logs()
        self.assertEqual(len(logs), 2)
        for log in logs:
            self.assertIn("tray_map_01", log["error"])
            self.assertEqual(log["metrics"]["valid"], 0)
            self.assertEqual(log["samples"][0]["failed_at"], "GetPoseStream")
        self.assertLessEqual(set(self.rig.calls), {"status?page=arms", "rpc"})

    def test_status_timeout_after_pose_does_not_report_missing_map(self):
        request = self.rig._call

        def delayed(path, *args, **kwargs):
            if path == "status":
                raise TimeoutError("timed out")
            return request(path, *args, **kwargs)

        with patch.object(self.rig, "_call", delayed):
            self.assertEqual(self.cli("--check", "--backend", "sdk"), 1)
        log = self.logs()[0]
        self.assertIn("控制台状态", log["error"])
        self.assertNotIn("tray_map_01", log["error"])
        self.assertIn("pose_ms", log["samples"][0])

    def test_turn_without_localization_never_claims_control(self):
        with patch.object(self.rig, "get_pose_stream", side_effect=RuntimeError("StatusCode.DEADLINE_EXCEEDED")), \
                patch.object(self.rig, "pose", side_effect=TimeoutError("timed out")):
            self.assertEqual(self.cli("--execute-empty", "--backend", "sdk", "--trial", "turn"), 1)
        for log in self.logs():
            self.assertIn("接管前定位检查失败", log["error"])
            self.assertIn("--start-localization", log["error"])
            self.assertEqual(len(log["precheck"]["samples"]), 3)
            self.assertFalse(log["samples"])
        self.assertLessEqual(set(self.rig.calls), {"status?page=arms", "rpc"})
        self.assertFalse(self.rig.commands)

    def test_position_lost_after_precheck_stops_before_turn(self):
        stream = self.rig.get_pose_stream

        def lose_stream(timeout):
            if self.rig._token:
                raise RuntimeError("StatusCode.DEADLINE_EXCEEDED")
            return stream(timeout)

        with patch.object(self.rig, "get_pose_stream", lose_stream):
            self.assertEqual(self.cli("--execute-empty", "--backend", "sdk", "--trial", "turn"), 1)
        log = self.logs()[0]
        self.assertIn("GetPoseStream 超时", log["error"])
        self.assertTrue(log["stopped"] and log["released"])
        self.assertNotIn("sdk_mode", self.rig.calls)
        self.assertFalse(self.rig.commands)

    def test_every_trial_drives_only_via_sdk(self):
        r = self.rig
        for trial in live.TRIALS:
            with self.subTest(trial=trial):
                with self.assertRaises(SystemExit):
                    self.cli("--execute-empty", "--backend", "console", "--trial", trial)
                r.p = (live.load_standard_route(trial).start if trial in live.ROUTES
                       else live.BaseGoal(0., 0., 3.1))
                r.commands.clear()
                r.calls.clear()
                rc = self.cli("--execute-empty", "--backend", "sdk", "--trial", trial)
                log = self.logs()[-1]
                self.assertEqual(rc, 0, log.get("error"))
                self.assertTrue(log["stopped"])
                self.assertEqual(len(log["stages"]), 5 if trial in live.ROUTES else 1)
                self.assertIn("sdk", r.calls)
                self.assertEqual(r.calls[-1], "control/release")
                self.assertFalse(r.enabled)
                self.assertEqual(r.mode, 1)
                self.assertEqual(r.commands[-1], (0., 0.))
                self.assertEqual(any(v or w for v, w in r.commands), trial != "zero")
                self.assertTrue(all(0 <= v <= .050001 and abs(w) <= .120001 for v,w in r.commands))

    def test_ground_measurement(self):
        self.assertEqual(self.cli("--execute-empty", "--backend", "sdk", "--trial", "drive",
                                  "--measure", answers=("GO", "3 -4 -2")), 0)
        m = self.logs()[0]["metrics"]
        self.assertEqual((m["ground_cm"], m["ground_deg"]), (5., 2.))

    def test_wrong_start_never_enters_mode(self):
        self.assertEqual(self.cli("--execute-empty", "--backend", "sdk", "--trial", "to_tray_2"), 1)
        self.assertNotIn("sdk_mode", self.rig.calls)
        self.assertFalse(self.rig.commands)

    def test_502_is_transient_only_for_read_requests(self):
        with patch("grab_and_move.pour_console.HTTPConnection") as http:
            http.return_value.getresponse.return_value.status = 502
            c = ChassisConsole("offline")
            with self.assertRaisesRegex(TransientReadError, "RobotStatus/GetRobotStatus HTTP 502"):
                c.motion_flags()
            for name in ("drive", "control/heartbeat", "control/acquire", "stop"):
                with self.assertRaises(RobotError) as failure:
                    c._call(name, {})
                self.assertNotIsInstance(failure.exception, TransientReadError)

    def run_interruption(self, effect, *, straight=False):
        r = self.rig
        r.p = live.load_standard_route("return_home").start
        flags = r.motion_flags
        attempts = []

        def intermittent():
            if r.commands and not attempts:
                v, w = r.commands[-1]
                if (straight and v > 0 and r.p.x_m < .75) or (not straight and w < -.1 and r.p.x_m < .4):
                    attempts.append(len(r.commands))
                    raise TransientReadError("控制台 RobotStatus/GetRobotStatus HTTP 502")
            elif attempts:
                effect(r, len(attempts))
                attempts.append(len(r.commands))
            return flags()

        with patch.object(r, "motion_flags", intermittent):
            result = self.cli("--execute-empty", "--backend", "sdk", "--trial", "return_home")
        self.assertTrue(attempts)
        self.assertEqual(r.commands[attempts[0]], (0., 0.))
        self.assertEqual(r.calls.count("control/acquire"), 1)
        return result, self.logs()[-1], r.commands[attempts[0]:]

    def test_retry_during_turn_and_drive_retains_progress(self):
        for straight in (False, True):
            with self.subTest(straight=straight):
                self.rig.commands.clear()
                self.rig.calls.clear()
                failures = [1, 2]

                def transient(r, n):
                    if failures:
                        failures.pop()
                        self.assertFalse(any(r.commands[-1]))
                        raise TransientReadError("HTTP 502")

                rc, log, tail = self.run_interruption(transient, straight=straight)
                self.assertEqual(rc, 0, log.get("error"))
                event, = log["recoveries"]
                self.assertTrue(event["verified"])
                self.assertEqual(event["stage"], 2 if straight else 3)
                if straight:
                    self.assertGreater(event["progress_m"], .4)
                self.assertEqual(len(event["attempts"]), 3)
                self.assertTrue(any(v or w for v, w in tail))
                self.assertEqual([s["stage"] for s in log["stages"]], [1, 2, 3, 4, 5])

    def test_ordinary_stop_rechecks_map_gap_on_original_lease(self):
        def gap(r, n):
            if n == 2:
                r.sleep(.151)

        rc, log, _ = self.run_interruption(gap)
        self.assertEqual(rc, 0, self.errors.getvalue())
        event, = log["recoveries"]
        first, second = event["attempts"]
        self.assertEqual(first["map_gap_ms"], 251.)
        self.assertEqual(second["attempt"], 2)
        self.assertTrue(event["verified"])
        self.assertLess(event["pause_s"], 6.)
        self.assertNotIn("map_interruptions", log)

    def test_recovery_reprojects_behind_old_progress_without_driving_back_to_checkpoint(self):
        stage = live.load_standard_route("return_home").stages[1]

        def shifted(r, n):
            if n == 1:
                r.p = stage.reference[4]

        rc, log, tail = self.run_interruption(shifted, straight=True)
        self.assertEqual(rc, 0, log.get("error"))
        event, = log["recoveries"]
        self.assertLess(event["projected_progress_m"], event["progress_m"]-.25)
        self.assertGreater(tail[1][0], 0)
        self.assertEqual([s["stage"] for s in log["stages"]], [1, 2, 3, 4, 5])

    def test_recovery_at_turn_goal_sends_zero_and_advances_once(self):
        stage = live.load_standard_route("return_home").stages[2]

        def at_goal(r, n):
            if n == 1:
                r.p = stage.goal

        rc, log, tail = self.run_interruption(at_goal)
        self.assertEqual(rc, 0, log.get("error"))
        self.assertEqual(tail[1], (0., 0.))
        self.assertGreater(tail[2][0], 0)
        self.assertEqual([s["stage"] for s in log["stages"]], [1, 2, 3, 4, 5])

    def test_driving_gap_stops_and_rechecks_before_continuing(self):
        r = self.rig
        r.p = live.load_standard_route("return_home").start
        pose = r.pose
        at_gap = []

        def delayed():
            # Map time catches up while the 100 ms command cycle stays on schedule.
            frame = pose()
            if sum(v > 0 for v, w in r.commands) < 12:
                sec, ns = divmod(round(r.now*1e9) - 159_676_357, 10**9)
                frame["header"]["stamp"].update(sec=sec, nanosec=ns)
            elif not at_gap:
                at_gap.append(len(r.commands))
            return frame

        with patch.object(r, "pose", delayed):
            self.assertEqual(self.cli("--execute-empty", "--backend", "sdk", "--trial", "return_home"),
                             0, self.errors.getvalue())
        log, = self.logs()
        error, = log["feedback_errors"]
        event, = log["recoveries"]
        self.assertAlmostEqual(error["map_gap_ms"], 259.676357)
        self.assertNotIn(error["stamp_ns"], [s["stamp_ns"] for s in log["samples"]])
        self.assertTrue(event["verified"])
        self.assertEqual(event["stage"], 2)
        self.assertEqual(r.commands[at_gap[0]], (0., 0.))
        self.assertGreater(r.commands[at_gap[0]+1][0], 0)
        self.assertEqual([s["stage"] for s in log["stages"]], [1, 2, 3, 4, 5])

    def test_gap_never_masks_jump_or_reversed_time(self):
        stage = live.load_standard_route("to_tray_2").stages[3]
        for ns, dx, yaw in [(0, 0, 0), (-1, 0, 0), (251_000_000, .06, 0), (2_000_000_000, 0, .12)]:
            with self.subTest(ns=ns):
                base, guard, recover = Mock(), Mock(), Mock()
                guard.health.side_effect = [False, True]
                p = stage.start
                base.get_map_pose.side_effect = [
                    NS(**vars(p), stamp_ns=0),
                    NS(x_m=p.x_m+dx, y_m=p.y_m, yaw_rad=p.yaw_rad+yaw, stamp_ns=ns)]
                with self.assertRaisesRegex(RobotError, "跳变|未递增"):
                    run_stage(base, guard, None, 4, stage, standard_route=True, recover=recover)
                base.set_base_velocity.assert_called_once()
                recover.assert_not_called()

    def test_separate_sdk_outages_reset_after_verified_motion(self):
        r = self.rig
        r.p = live.load_standard_route("return_home").start
        flags = r.motion_flags
        thresholds = [10, 170, 330, 490]

        def intermittent():
            if thresholds and len(r.commands) >= thresholds[0] and any(r.commands[-1]):
                thresholds.pop(0)
                raise TransientReadError("HTTP 502")
            return flags()

        with patch.object(r, "motion_flags", intermittent):
            self.assertEqual(self.cli("--execute-empty", "--backend", "sdk", "--trial", "return_home"),
                             0, self.errors.getvalue())
        events = self.logs()[-1]["recoveries"]
        self.assertEqual([e["attempts"][0]["attempt"] for e in events], [1]*4)
        self.assertTrue(all(e["verified"] for e in events))

    def test_last_read_retry_can_recover_before_six_seconds(self):
        failures = 19

        def unavailable(r, n):
            nonlocal failures
            if failures:
                failures -= 1
                raise TransientReadError("HTTP 502")

        rc, log, tail = self.run_interruption(unavailable)
        self.assertEqual(rc, 0, self.errors.getvalue())
        event, = log["recoveries"]
        self.assertEqual([a["attempt"] for a in event["attempts"]], list(range(1, 21)))
        self.assertTrue(event["verified"])
        self.assertLess(event["pause_s"], 6.)
        self.assertTrue(any(v or w for v, w in tail))

    def test_slow_status_reads_exhaust_time_before_twenty_retries(self):
        def unavailable(r, n):
            r.sleep(.55)
            raise TransientReadError("HTTP 502")

        rc, log, tail = self.run_interruption(unavailable)
        self.assertEqual(rc, 1)
        event, = log["recoveries"]
        self.assertTrue(3 < len(event["attempts"]) < 20)
        self.assertTrue(all(a["elapsed_s"] < 6. for a in event["attempts"]))
        self.assertFalse(event["verified"])
        self.assertFalse(any(v or w for v, w in tail))

    def test_persistent_status_outage_never_restarts(self):
        def unavailable(r, n):
            raise TransientReadError("HTTP 502")

        rc, log, tail = self.run_interruption(unavailable)
        self.assertEqual(rc, 1)
        self.assertEqual(len(log["recoveries"][0]["attempts"]), 20)
        self.assertFalse(any(v or w for v, w in tail))

    def test_stale_map_after_502_never_restarts(self):
        rc, log, tail = self.run_interruption(lambda r, n: setattr(r, "stale", True))
        self.assertEqual(rc, 1)
        self.assertIn("stale_map_pose", log["error"])
        self.assertFalse(any(v or w for v, w in tail))

    def test_lost_control_after_502_never_reacquires(self):
        request = self.rig._call
        lost = False

        def revoke(r, n):
            nonlocal lost
            lost = True

        def no_lease(path, *args, **kwargs):
            result = request(path, *args, **kwargs)
            if path == "status" and lost:
                result["mine"] = False
            return result

        with patch.object(self.rig, "_call", no_lease):
            rc, log, tail = self.run_interruption(revoke)
        self.assertEqual(rc, 1)
        self.assertIn("base_control_unavailable", log["error"])
        self.assertFalse(any(v or w for v, w in tail))

    def test_no_replay_when_velocity_write_response_lost(self):
        send = self.rig.set_velocity
        self.rig.p = live.load_standard_route("return_home").start

        def ambiguous(msg, timeout):
            result = send(msg, timeout)
            if msg.vel_x or msg.vel_yaw:
                raise TimeoutError("missing write response")
            return result

        with patch.object(self.rig, "set_velocity", ambiguous):
            self.assertEqual(self.cli("--execute-empty", "--backend", "sdk", "--trial", "return_home"), 1)
        self.assertNotIn("recoveries", self.logs()[0])
        self.assertEqual(sum(bool(v or w) for v, w in self.rig.commands), 1)
        self.assertEqual(self.rig.commands[-1], (0., 0.))

    def test_off_route_after_502_never_restarts(self):
        rc, log, tail = self.run_interruption(lambda r, n: setattr(r, "p", live.BaseGoal(1., 1., 0.)))
        self.assertEqual(rc, 1)
        self.assertIn("偏离当前转向区域", log["error"])
        self.assertFalse(any(v or w for v, w in tail))

    def test_resume_from_interrupted_log_and_reject_wrong_location(self):
        # Synthetic older log, with the same schema as the recorded stage 3 failure.
        route = live.load_standard_route("return_home")
        self.rig.p = route.start
        args = ["--backend", "sdk", "--trial", "return_home"]
        self.assertEqual(self.cli("--execute-empty", *args), 0)
        log = self.logs()[0]
        log.update(ok=False, trial_error="RobotError 控制台 rpc HTTP 502",
                   stages=log["stages"][:2],
                   samples=[s for s in log["samples"] if s["stage"] <= 3][:-70])
        path = self.directory / "interrupted.json"
        path.write_text(json.dumps(log))
        args.extend(["--resume-from", str(path)])
        self.rig.calls.clear()
        self.assertEqual(self.cli(*args), 0)
        self.assertFalse(self.rig.calls)
        self.assertEqual(self.cli("--execute-empty", *args), 1)
        self.assertNotIn("control/acquire", self.rig.calls)
        self.rig.p = live.BaseGoal(*log["samples"][-1]["pose"])
        self.assertEqual(self.cli("--execute-empty", *args), 0)
        resumed = [r for r in self.logs() if r.get("resume_from") and r["ok"]][0]
        self.assertEqual([s["stage"] for s in resumed["stages"]], [3,4,5])
        self.assertLess(resumed["samples"][0]["w"], 0)
        self.assertEqual(self.rig.calls.count("control/acquire"), 1)
        for key, value in (("trial_error", "stop"), ("server", "other"), ("released", False)):
            path.write_text(json.dumps(dict(log, **{key: value})))
            with self.assertRaises(SystemExit):
                self.cli("--execute-empty", *args)
        self.assertEqual(self.rig.calls.count("control/acquire"), 1)

    def test_release_timeout_does_not_hide_failed_sdk_enable(self):
        request = self.rig._call

        def delayed(path, *args, **kwargs):
            result = request(path, *args, **kwargs)
            if path == "control/release":
                raise TimeoutError(path)
            return result

        with patch.object(self.rig, "_call", delayed), patch.object(
                self.rig, "set_control_mode", side_effect=TimeoutError("SDK enable")) as enable:
            self.assertEqual(self.cli("--execute-empty", "--backend", "sdk", "--trial", "zero"), 1)
        log = self.logs()[0]
        self.assertIn("SDK enable", log["error"])
        self.assertIn("control/release", log["release_error"])
        enable.assert_called_once()
        self.assertEqual(self.rig.calls.count("control/release"), 1)
        self.assertFalse(self.rig.commands)
        self.assertTrue(log["stopped"] and log["released"])
        self.assertFalse(log["ok"])

    def test_unconfirmed_release_does_not_turn_into_success(self):
        request = self.rig._call

        def no_release(path, *args, **kwargs):
            result = request(path, *args, **kwargs)
            if path == "control/release":
                raise TimeoutError(path)
            if path == "status?page=arms" and "control/release" in self.rig.calls:
                result["owned"] = True
            return result

        with patch.object(self.rig, "_call", no_release):
            self.assertEqual(self.cli("--execute-empty", "--backend", "sdk", "--trial", "zero"), 1)
        log = self.logs()[0]
        self.assertFalse(log["released"])
        self.assertIn("recheck_error", log)
        self.assertNotIn("trial_error", log)
        self.assertIn("control/release", log["release_error"])

    def test_jump_aborts_and_stops_without_fallback(self):
        self.rig.jump = True
        self.assertEqual(self.cli("--execute-empty", "--backend", "sdk", "--trial", "drive"), 1)
        self.assertIn("跳变", self.logs()[0]["error"])
        self.assertIn("stop", self.rig.calls)
        self.assertIn("sdk_mode", self.rig.calls)
        self.assertEqual(self.rig.commands[-1], (0., 0.))
        self.assertEqual(self.rig.calls[-2:], ["control/release", "status?page=arms"])

    def test_interrupt_is_logged_after_stopping(self):
        self.rig.interrupt = True
        with self.assertRaises(KeyboardInterrupt):
            self.cli("--execute-empty", "--backend", "sdk", "--trial", "turn")
        self.assertEqual(self.rig.commands[-1], (0., 0.))
        self.assertEqual(self.rig.calls[-2:], ["control/release", "status?page=arms"])
        self.assertTrue(self.logs()[0]["stopped"])
        self.assertFalse(self.logs()[0]["ok"])

    def test_turn_position_is_checked_after_stopping(self):
        trial = "return_home"
        route = live.load_standard_route(trial)
        for persistent in (False, True):
            self.rig.p = route.start
            self.rig.commands.clear()
            offsets = iter([.003] * 20 + ([] if persistent else [-.003] * 20))

            def drift(pose, v, w, step=advance):
                p = step(pose, v, w)
                dx = next(offsets, 0.) if w and not v else 0.
                return live.BaseGoal(p.x_m + dx, p.y_m, p.yaw_rad)

            with self.subTest(persistent=persistent), patch(__name__ + ".advance", drift):
                rc = self.cli("--execute-empty", "--backend", "sdk", "--trial", trial)
                log = self.logs()[-1]
                self.assertTrue(log["stopped"] and log["released"])
                self.assertEqual(self.rig.commands[-1], (0., 0.))
                if persistent:
                    self.assertEqual(rc, 1)
                    self.assertIn("阶段 1 停稳后位置或航向超差", log["error"])
                    self.assertAlmostEqual(log["stages"][0]["distance_cm"], 6.)
                else:
                    self.assertEqual(rc, 0, log.get("error"))
                    self.assertEqual(len(log["stages"]), 5)

    def test_wrong_turn_direction_stops_early(self):
        with patch(__name__ + ".advance", lambda pose, v, w, step=advance: step(pose, v, -w)):
            self.assertEqual(self.cli("--execute-empty", "--backend", "sdk", "--trial", "turn"), 1)
        self.assertIn("转向反向", self.logs()[0]["error"])
        self.assertLess(abs(self.rig.p.yaw_rad), .07)
        self.assertEqual(self.rig.commands[-1], (0., 0.))

    def test_watchdog_latches_on_timeout(self):
        guard = live.Guard(self.rig)
        guard.deadline = self.rig.now
        guard.quit.wait = Mock(return_value=False)
        guard._watch()
        self.assertEqual(self.rig.calls, ["stop"])
        guard.deadline = float("inf")
        with self.assertRaises(RobotError):
            guard.check()
