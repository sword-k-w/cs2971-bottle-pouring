"""Run the staged visual routes against live_trip's in-memory chassis and console."""

import json
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from controller.adapters.live_trip import VisualTravel
from controller.adapters.vision import Vision
from controller.live_status import LiveOutput
from grab_and_move import HeldBottle, load_standard_route
from grab_and_move.console_feedback import CarryMonitor
from grab_and_move.test import live_pivot
from grab_and_move.test.test_live_pick import Console
from grab_and_move.test.test_live_trip import TripRig
from robot.errors import ConsoleReadError, RobotError, StopUnconfirmed
from robot.tests.test_x1_runtime import FakeX1, build, make_round
from robot.tests.test_x1_sdk import build as sdk_build
from robot.x1_route import manual_pour_control


class TripRecoveryTests(TestCase):
    def setUp(self):
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.pick = Console()
        self.rig = r = TripRig(self.pick)
        self.route_stream = StringIO()
        self.enterContext(patch("controller.adapters.live_trip.monotonic", lambda: r.now))
        self.fail_release = False
        self.events = []
        self.leases = []
        self.connection, sdk, _ = sdk_build([], console=self.http)
        system = sdk.SystemStub(None)
        system.reply("get_model_type", NS(model_type="EX001"))
        sdk.SystemStub = lambda channel: system
        self.fake = FakeX1(make_round())
        self.fake.round_data["start"]["msg"]["energy"] = dict(has_power_fault=False, is_charging=False)
        self.connection.read_state = self.fake.read_state
        for name in ("move_pose", "prepare_pour", "pour_console", "route_execution",
                     "test.live_round_trip", "test.live_compare", "test.live_trip", "test.route_recovery"):
            self.enterContext(patch(f"grab_and_move.{name}.monotonic", lambda: r.now))
            if name != "test.live_compare":
                self.enterContext(patch(f"grab_and_move.{name}.sleep", r.sleep))
        chassis = NS(ChassisControllerStub=lambda ch: r, ChassisControlMode=NS(VELOCITY=2),
                     ChassisVelocity=NS, ChassisControlModeParam=NS)
        grpc = NS(insecure_channel=lambda *a, **kw: nullcontext())
        self.enterContext(patch("grab_and_move.test.live_compare.require_sdk", return_value=(grpc, chassis)))
        self.enterContext(patch("controller.adapters.live_trip.PickHTTP", return_value=self.pick))
        self.pivot = self.enterContext(patch.object(live_pivot, "precheck", wraps=live_pivot.precheck))
        readings = self.pick.readings

        def synchronized():
            status = readings()
            status.update(job=r.job.copy(), time=r.now, owned=bool(r._token))
            status["reading_times"] = dict.fromkeys(status["readings"], r.now)
            for side in ("left", "right"):
                status["readings"][side + "_joints"]["position"] = r.angles[side]
            return status

        self.pick.readings = synchronized
        self.travel = VisualTravel("offline:50051", 8088, Vision(None, "offline"),
                                   CarryMonitor("left", self.events.append), self.events.append,
                                   LiveOutput(self.route_stream).route_feedback)
        self.runtime = build(self.connection)
        self.held = HeldBottle(self.runtime.session_id, "red", "left", None, .533)

    def http(self, path, method, token, body):
        r = self.rig
        if path == "control/acquire":
            self.assertIsNone(r._token)
            self.leases.append("acquire")
            r._token = str(len(self.leases))
            return {"token": r._token}
        if path in ("control/heartbeat", "stop", "lift", "joints"):
            self.assertIsNotNone(token, path)
        self.assertEqual(token, r._token, path)
        if path == "control/release":
            self.assertIsNotNone(token)
            self.leases.append("release")
            r._token = None
            if self.fail_release:
                raise TimeoutError("lost release")
            return {}
        return r._request_once(path, body)

    def outbound(self):
        self.pick.grips["left"] = .533
        self.travel(self.runtime.grasp(), self.held, "to_tray_2", self.events.append)

    def returning(self):
        obs = self.runtime.grasp().get_observation(required=(), timeout_s=1.)
        self.runtime.handoff(arm="left", handoff_id="bottle", observation_id=obs.observation_id)
        self.travel(self.runtime.reset(), self.held, "return_home", self.events.append)

    def pour_view(self):
        obs = self.runtime.grasp().get_observation(required=(), timeout_s=1.)
        return self.runtime.handoff(arm="left", handoff_id="bottle", observation_id=obs.observation_id)

    def test_manual_pour_uses_a_new_console_token_under_same_handoff(self):
        with self.runtime:
            arm = self.pour_view()
            old = self.rig._token
            with manual_pour_control(arm):
                self.assertIsNone(self.rig._token)
                self.assertFalse(self.runtime.status.lease_active)
                self.assertEqual(self.runtime.status.device, "left_arm")
                self.runtime._session._pulse()
                self.assertIsNone(self.rig._token)
                with self.assertRaisesRegex(RobotError, "invalid_control_transfer"):
                    self.runtime.reset()
            self.assertTrue(self.runtime.status.lease_active)
            self.assertNotEqual(old, self.rig._token)
            self.assertEqual(self.runtime.reset().handoff_id, "bottle")
            self.runtime.finish()
        self.assertEqual(self.leases, ["acquire", "release", "acquire", "release"])
        self.assertFalse(self.rig.jobs)

    def test_manual_lost_release_does_not_prompt_or_retry(self):
        self.fail_release = True
        with self.assertRaisesRegex(TimeoutError, "lost release"), self.runtime:
            with manual_pour_control(self.pour_view()):
                self.fail("release was not confirmed")
        self.assertEqual(self.leases, ["acquire", "release"])

    def test_manual_stop_during_console_ownership_never_reacquires(self):
        with self.assertRaisesRegex(RobotError, "action_interrupted"), self.runtime:
            with manual_pour_control(self.pour_view()):
                self.runtime.stop(reason="operator_stop")
        self.assertEqual(self.leases, ["acquire", "release"])

    def test_map_out_before_pick_and_again_after_lift(self):
        r = self.rig
        with self.assertRaises(StopUnconfirmed), self.runtime:
            r.drop_map = lambda: True
            self.travel.before_pick(self.runtime.grasp())
            self.assertEqual(r.restarts, [0])
            self.assertFalse(r.jobs)
            r.drop_map = lambda: len(r.jobs) == 3
            self.outbound()
            self.assertEqual(r.restarts, [0, 0])
            self.assertEqual(len(r.jobs), 6)
            self.pivot.assert_called_once()
            self.assertTrue(self.runtime.status.lease_active)
        self.assertEqual(self.leases, ["acquire", "release"] * (len(self.leases)//2))

    def test_resume_both_directions_without_repeating_arm_jobs(self):
        r = self.rig
        with self.runtime:
            r.drop_map = lambda: sum(v > 0 for v, w in r.commands) >= 12
            self.outbound()
            start = len(r.commands)
            r.drop_map = lambda: True  # Return preflight, before lifting.
            def interrupt_return():
                r.on_restart = None
                r.drop_map = lambda: sum(v > 0 for v, w in r.commands[start:]) >= 12

            r.on_restart = interrupt_return
            self.returning()
            self.assertEqual(len(r.restarts), 3)
            self.assertTrue(0 < r.restarts[0] < start < r.restarts[2])
            self.assertEqual(start, r.restarts[1])
            self.assertEqual(len(r.jobs), 10)
            self.assertEqual(self.events.count("prepare_move"), 2)
            self.assertEqual(self.events.count("finish_move"), 2)
            self.assertEqual(self.events.count("prepare_pour_pose"), 1)
            self.assertLess(r.p.distance(load_standard_route("return_home").goal), .02)
            self.assertTrue(self.runtime.status.lease_active)
            self.assertEqual(sum("断点复核通过" in msg for msg in self.events), 2)
            self.runtime.finish()
        records = list(map(json.loads, self.route_stream.getvalue().splitlines()))
        self.assertEqual([row["route"] for row in records], ["to_tray_2", "return_home"])
        for row in records:
            self.assertTrue(row["ok"])
            self.assertEqual(row["map_interruptions"][0]["attempt"], 1)
            self.assertEqual(row["feedback_errors"][0]["source"], "get_map_pose")

    def test_unconfirmed_release_never_acquires_or_moves_again(self):
        self.fail_release = True
        with self.assertRaisesRegex(TimeoutError, "lost release"), self.runtime:
            self.outbound()
        self.assertEqual(self.leases, ["acquire", "release"])
        self.assertFalse(self.rig.commands or self.rig.jobs)

    def test_grip_lost_during_localization_aborts_before_drive(self):
        r = self.rig
        r.drop_map = lambda: True
        r.on_restart = lambda: self.pick.grips.update(left=.01)
        with self.assertRaisesRegex(RobotError, "夹持未确认"), self.runtime:
            self.outbound()
        self.assertEqual(r.restarts, [0])
        self.assertFalse(r.commands)

    def test_pose_jump_after_restart_blocks_resume(self):
        r = self.rig
        r.drop_map = lambda: sum(v > 0 for v, w in r.commands) >= 12
        r.on_restart = lambda: setattr(r, "p", load_standard_route("to_tray_2").goal)
        with self.assertRaisesRegex(RobotError, "无法跟踪当前行驶段"), self.runtime:
            self.outbound()
        self.assertEqual(r.restarts, [len(r.commands)])
        self.assertEqual(r.commands[-1], (0., 0.))
        self.assertNotIn("finish_move", self.events)

    def test_recovery_budget_without_progress(self):
        r = self.rig
        r.drop_map = lambda: r.mode == 2
        with self.assertRaisesRegex(RobotError, "定位连续 3 次恢复失败"), self.runtime:
            self.outbound()
        self.assertEqual(r.calls.count("sdk_mode"), 8)
        self.assertFalse(any(v or w for v, w in r.commands))
        self.assertFalse(r.restarts)

    def test_velocity_ack_lost_never_replays(self):
        r = self.rig
        send = r.set_velocity

        def lost(msg, timeout):
            response = send(msg, timeout)
            if msg.vel_x or msg.vel_yaw:
                raise TimeoutError("unknown velocity delivery")
            return response

        with patch.object(r, "set_velocity", lost), self.assertRaisesRegex(TimeoutError, "velocity"), self.runtime:
            self.outbound()
        self.assertEqual(sum(bool(v or w) for v, w in r.commands), 1)
        self.assertEqual(r.commands[-1], (0., 0.))
        self.assertFalse(r.restarts)

    def test_stop_while_released_revokes_grant_and_prevents_acquisition(self):
        with self.assertRaisesRegex(RobotError, "action_interrupted"), self.runtime:
            with self.travel.checks(self.runtime.grasp()):
                self.assertFalse(self.runtime.status.lease_active)
                self.runtime.stop(reason="operator_stop")
        self.assertEqual(self.leases, ["acquire", "release"])
        self.assertFalse(self.rig.commands)
        self.assertEqual(self.runtime.stop_result.reason, "operator_stop")

    def test_read_interruption_stops_and_recovers_without_restart(self):
        r = self.rig
        original = r._request_once
        indexes = []

        def lost(path, body):
            if (not indexes and r.mode == 2 and path == "status?page=arms"
                    and sum(v > 0 for v, w in r.commands) >= 12):
                indexes.append(len(r.commands))
                raise TimeoutError("arms")
            return original(path, body)

        with patch.object(r, "_request_once", lost), self.assertRaises(StopUnconfirmed), self.runtime:
            self.outbound()
            self.assertEqual(r.commands[indexes[0]], (0., 0.))
            self.assertFalse(r.restarts)
            self.assertTrue(any("模式复核通过" in msg for msg in self.events))
            self.assertIn("finish_move", self.events)
        row = json.loads(self.route_stream.getvalue())
        self.assertEqual(row["kind"], "route_feedback")
        self.assertEqual(row["console_errors"][0]["endpoint"], "status?page=arms")
        self.assertTrue(row["recoveries"][0]["verified"])
        self.assertIn("TimeoutError arms", row["recoveries"][0]["error"])

    def test_zero_ack_lost_during_feedback_interruption_recovers_in_controller(self):
        r = self.rig
        original, command = r._request_once, r.set_velocity
        interrupted = []

        def request(path, body):
            if (not interrupted and path == "status?page=arms" and r.mode == 2
                    and r.commands and r.commands[-1][0] > 0):
                interrupted.append(len(r.commands))
                raise TimeoutError("arms")
            if path == "stop":
                return {"ok": True}
            return original(path, body)

        def velocity(msg, timeout):
            reply = command(msg, timeout)
            if interrupted and len(r.commands) == interrupted[0]+1:
                self.assertEqual(r.commands[-1], (0., 0.))
                raise ConnectionResetError("zero")
            return reply

        with patch.object(r, "_request_once", request), patch.object(r, "set_velocity", velocity), self.runtime:
            self.outbound()
            self.assertTrue(self.runtime.status.lease_active)
            self.returning()
            self.runtime.finish()
        outbound, returning = map(json.loads, self.route_stream.getvalue().splitlines())
        self.assertTrue(outbound["ok"] and returning["ok"])
        event, = outbound["recoveries"]
        self.assertEqual(event["zero_errors"][0]["error"], "ConnectionResetError")
        self.assertTrue(event["stop_ack"] and event["zero_ack"] and event["verified"])
        self.assertFalse(r.restarts)
        self.assertEqual(self.events.count("prepare_move"), 2)
        self.assertEqual(self.events.count("finish_move"), 2)

    def test_watchdog_heartbeat_timeout_rechecks_original_lease_before_resuming(self):
        r = self.rig
        original = r._request_once
        stops, calls = [], []

        def request(path, body):
            if path == "stop":
                stops.append((r._token, len(r.commands)))
                return {"ok": True}
            if not stops and r.commands and r.commands[-1][0] > 0 and path == "status?page=arms":
                r.sleep(.26)
            if stops and len(r.commands) == stops[0][1]+1:
                calls.append((path, r._token))
                if path == "control/heartbeat" and len(calls) == 2:
                    r.sleep(.2)
                    raise TimeoutError("heartbeat")
            return original(path, body)

        with patch.object(r, "_request_once", request), self.runtime:
            self.outbound()
            self.returning()
            self.runtime.finish()
        (token, index), = stops
        self.assertEqual(r.commands[index], (0., 0.))
        self.assertEqual(calls[:4], [("status", token), ("control/heartbeat", token)]*2)
        outbound, returning = map(json.loads, self.route_stream.getvalue().splitlines())
        self.assertTrue(outbound["ok"] and returning["ok"])
        event, = outbound["recoveries"]
        self.assertEqual(event["heartbeat_timeouts"], 1)
        self.assertTrue(event["attempts"][-1]["heartbeat_ack"] and event["verified"])
        self.assertFalse(r.restarts)

    def test_stale_grip_is_distinguished_from_arms_request_timeout(self):
        r = self.rig
        original = r._request_once
        stale = False

        def delayed(path, body):
            nonlocal stale
            reply = original(path, body)
            if (not stale and path == "status?page=arms" and r.mode == 2
                    and r.commands and any(r.commands[-1])):
                stale = True
                reply["reading_times"]["left_grip"] -= 3
            return reply

        with patch.object(r, "_request_once", delayed), self.assertRaises(StopUnconfirmed), self.runtime:
            self.outbound()
        row = json.loads(self.route_stream.getvalue())
        error, = row["console_errors"]
        self.assertEqual(error["endpoint"], "status?page=arms")
        self.assertIn("left_grip", error["error"])
        self.assertIn("帧龄", error["error"])
        self.assertEqual(row["recoveries"][0]["error"], error["error"])

    def test_four_rapid_interruptions_log_each_stop_and_resume(self):
        r = self.rig
        original = r._request_once
        indexes = []

        def lost(path, body):
            if (r.mode == 2 and r.commands and any(r.commands[-1]) and len(indexes) < 4
                    and path == "rpc" and body["key"] == "RobotStatus/GetRobotStatus"):
                indexes.append(len(r.commands))
                r.sleep(.025)
                if len(indexes) == 1:
                    self.connection.last_status_read = (r.now - .01, None)
                    raise ConsoleReadError("rpc", 502, "read_pending")
                self.connection.last_status_read = (r.now - .01, r.now)
                raise TimeoutError("simulated")
            return original(path, body)

        with patch.object(r, "_request_once", lost), self.runtime:
            self.outbound()
            self.returning()
            self.runtime.finish()
        row, returning = map(json.loads, self.route_stream.getvalue().splitlines())
        self.assertTrue(row["ok"] and returning["ok"])
        self.assertEqual([e["verified"] for e in row["recoveries"]], [True]*4)
        self.assertLess(row["recoveries"][-1]["t"] - row["recoveries"][0]["t"], 30.)
        self.assertEqual(len(row["feedback_errors"]), 4)
        self.assertEqual(len(row["console_errors"]), 4)
        first = row["console_errors"][0]
        self.assertEqual((first["http_status"], first["category"]), (502, "read_pending"))
        self.assertAlmostEqual(first["sdk_status_started_s"] - first["started_s"], .015)
        self.assertIsNone(first["sdk_status_finished_s"])
        self.assertIsNotNone(row["console_errors"][-1]["sdk_status_finished_s"])
        for error in row["console_errors"]:
            self.assertEqual(error["endpoint"], "RobotStatus/GetRobotStatus")
            self.assertAlmostEqual(error["elapsed_ms"], 25.)
            self.assertTrue(0 < error["timeout_ms"] < 1000)
        self.assertNotIn("trial_error", row)
        self.assertTrue(row["stopped"] and row["released"])
        self.assertTrue(all(r.commands[index] == (0., 0.) for index in indexes))
        self.assertTrue(any(v or w for v, w in r.commands[indexes[-1]:]))

    def test_pivot_opening_drift_is_relative_to_pivot_entry(self):
        self.pick.grips["left"] = .533
        self.pick._token = "owned"
        driver = live_pivot.LiveDriver(self.pick, {}, None, None, self.pick.readings(), frozenset(),
                                       carry=self.travel.carry)
        self.pick.grips["left"] = .584
        with self.assertRaisesRegex(RobotError, "开度异常"):
            driver._held(self.pick.readings())

    def test_bad_sdk_flags_block_an_otherwise_healthy_console(self):
        self.fake.round_data["start"]["msg"]["motion"]["is_path_blocked"] = True
        with self.assertRaisesRegex(RobotError, "unverified_velocity_feedback"), self.runtime:
            self.outbound()
        self.assertFalse(self.rig.commands)
        self.assertNotIn("finish_move", self.events)

    def test_token_lost_after_claim_never_reacquires(self):
        request = self.connection._console_client

        def lost(path, method, token, body):
            result = request(path, method, token, body)
            if len(self.leases) >= 3 and path.startswith("status"):
                result["mine"] = False
            return result

        self.connection._console_client = lost
        with self.assertRaisesRegex(RobotError, "控制权已丢失"), self.runtime:
            self.outbound()
        self.assertEqual(self.leases.count("acquire"), 2)
        self.assertFalse(self.rig.commands or self.rig.jobs)

    def test_start_localization_ack_lost_does_not_replay(self):
        request = self.connection._console_client
        self.rig.drop_map = lambda: True

        def lost(path, method, token, body):
            result = request(path, method, token, body)
            if path == "rpc" and body["key"] == "Navigation/StartLocalization":
                raise TimeoutError("lost")
            return result

        self.connection._console_client = lost
        with self.assertRaisesRegex(RobotError, "启动应答缺失"), self.runtime:
            self.outbound()
        self.assertEqual(self.rig.restarts, [0])
        self.assertFalse(self.rig.commands)
