"""Run the staged visual routes against live_trip's in-memory chassis and console."""

import json
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
from math import radians
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from controller.adapters.live_trip import VisualTravel, _RouteConsole
from controller.adapters.vision import Vision
from controller.live_status import LiveOutput
from controller.records import stop_record
from controller.drive_resume import read_resume
from controller.live_runner import LiveConfig
from controller.tests.test_live_runner import EXAMPLE
from controller.types import PourResult, Task
from grab_and_move.pick_gpt import BottleDetection
from grab_and_move.prepare_pour import pour_targets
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
        self.enterContext(r.simulated_stream())
        self.route_stream = StringIO()
        self.enterContext(patch("controller.adapters.live_trip.monotonic", lambda: r.now))
        self.fail_release = False
        self.events = []
        self.leases = []
        self.connection, sdk, _ = sdk_build([], console=self.http)
        system = sdk.SystemStub(None)
        system.reply("get_model_type", NS(model_type="EX001"))
        sdk.SystemStub = lambda channel: system
        self.fake = FakeX1(make_round(t=100.9))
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
            status["readings"]["lift"]["position"] = r.height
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

    def test_driving_gap_does_not_restart_after_grip_loss(self):
        r = self.rig
        r.p = load_standard_route("return_home").start
        self.pick.grips.update(left=.533, right=0.)
        sample = r.map_sample
        stopped = []

        def delayed():
            frame = sample()
            if sum(v > 0 for v, w in r.commands) < 12:
                sec, ns = divmod(round(r.now*1e9) - 159_676_357, 10**9)
                frame["header"]["stamp"].update(sec=sec, nanosec=ns)
            elif not stopped:
                stopped.append(len(r.commands))
                self.pick.grips["left"] = 0.
            return frame

        with patch.object(r, "map_sample", delayed), self.assertRaises(RobotError), self.runtime:
            self.returning()
        record = json.loads(self.route_stream.getvalue())
        self.assertAlmostEqual(record["feedback_errors"][0]["map_gap_ms"], 259.676357)
        self.assertFalse(record["recoveries"][0]["verified"])
        self.assertTrue(r.commands[stopped[0]:])
        self.assertFalse(any(v or w for v, w in r.commands[stopped[0]:]))

    def test_resume_wait_keeps_zero_across_motion_and_jump_until_both_sources_stable(self):
        r = self.rig
        r.p = load_standard_route("return_home").start
        self.pick.grips.update(left=.533, right=0.)
        original, sample = r._request_once, r.map_sample
        stopped, reads = [], []

        def status(path, body):
            if (not stopped and r.mode == 2 and r.commands and r.commands[-1][0] > 0
                    and path == "status?page=arms"):
                stopped.append(len(r.commands))
                raise ConsoleReadError("status?page=arms", 502, "read_pending")
            result = original(path, body)
            if path == "rpc" and body["key"] == "ChassisController/GetOdometry" and len(reads) == 82:
                result["pose"]["pose"]["position"]["x"] += .03
            return result

        motion_flags = _RouteConsole.motion_flags

        def moving(console, *, for_drive=True):
            flags = motion_flags(console, for_drive=for_drive)
            if any("控制权及模式复核通过" in e for e in self.events) and len(reads) < 100:
                reads.append(len(r.commands))
                if len(reads) < 65:
                    return True, flags[1]
            return flags

        self.enterContext(patch.object(_RouteConsole, "motion_flags", moving))

        def jumped():
            frame = sample()
            if 65 <= len(reads) < 80:
                frame["pose"]["position"]["x"] += .1
            return frame

        with patch.object(r, "_request_once", status), patch.object(r, "map_sample", jumped), self.runtime:
            self.returning()
            self.runtime.finish()
        record = json.loads(self.route_stream.getvalue())
        event, = record["resume_waits"]
        self.assertTrue(event["verified"] and record["ok"])
        self.assertGreater(event["pause_s"], 8.)
        self.assertEqual(r.commands[stopped[0]], (0., 0.))
        self.assertEqual(reads[:87], [stopped[0]+1]*87)
        self.assertTrue(any(v or w for v, w in r.commands[stopped[0]+1:]))

    def interrupted_drive(self, returning=False, *, at_goal=False, stage_timeout=False, reacquire=False,
                          legacy_gap=False):
        self.task = Task("red", 40.)
        self.config = replace(LiveConfig.load(EXAMPLE), server=self.travel.server, site_module="pouring.site_pour")
        self.path = Path(self.enterContext(TemporaryDirectory())) / "live.jsonl"
        detection = BottleDetection(1, "red", "left", (1, 2), (1, 0), (1, 3), "left_near")
        self.held = replace(self.held, initial_detection=detection)
        self.pick.grips.update(left=.533, right=0.)
        r = self.rig
        if returning:
            r.p = load_standard_route("return_home").start
        if at_goal:
            from grab_and_move.test import live_round_trip

            check = live_round_trip.check_pose

            def check_until_arrival(*args, **kwargs):
                if r.commands and r._token is None:
                    raise RobotError("action_interrupted")
                return check(*args, **kwargs)

            fault = patch.object(live_round_trip, "check_pose", check_until_arrival)
            expected = "action_interrupted"
        elif reacquire:
            # Let live_compare park, release, and collect three fresh frames.
            # Fail only the new claim, before the guard enters velocity mode.
            r.drop_map = lambda: r.mode == 2 and sum(v > 0 for v, w in r.commands) >= 12
            original = self.connection.acquire_route

            def fail_claim(timeout):
                if r.commands:
                    raise RobotError("console_control_acquire_failed")
                original(timeout)

            fault = patch.object(self.connection, "acquire_route", fail_claim)
            expected = "console_control_acquire_failed"
        elif legacy_gap:
            from grab_and_move import route_execution

            command = route_execution.stage_command
            expected = "地图位姿跳变或断帧"

            def reject_before_command(stage, pose, progress):
                # The old loop logged the observed pose before the continuity check.
                if stage.kind == "DRIVE" and progress is not None and progress > .045:
                    raise RobotError(expected)
                return command(stage, pose, progress)

            fault = patch.object(route_execution, "stage_command", reject_before_command)
        elif stage_timeout:
            from grab_and_move import route_execution

            wait = route_execution.wait_period
            stage = load_standard_route("return_home" if returning else "to_tray_2").stages[3]

            def timeout_after_write(t):
                wait(t)
                if r.mode == 2 and r.commands and r.commands[-1][0] > 0 and r.p.distance(stage.goal) < .025:
                    raise RobotError("阶段超时")

            fault = patch.object(route_execution, "wait_period", timeout_after_write)
            expected = "阶段超时"
        else:
            r.drop_map = lambda: r.mode == 2 and sum(v > 0 for v, w in r.commands) >= 12
            fault = nullcontext()
            expected = "连续 3 次恢复失败"
        with fault, self.assertRaisesRegex(RobotError, expected) as failure, self.runtime:
            self.returning() if returning else self.outbound()
        r.drop_map = None
        row = json.loads(self.route_stream.getvalue())
        if legacy_gap:
            sent, rejected = row["drive"]["samples"][-2:]
            rejected["stamp_ns"] = sent["stamp_ns"] + 259_676_357
        meta = dict(mode="live", run_id=row["run_id"], task=asdict(self.task), scenario="test",
                    manual_pour=False, volume_source="operator")
        start = dict(meta, kind="start", server=self.config.server, console_port=self.config.console_port,
                     calibration_id=self.config.runtime.calibration_id, site_module=self.config.site_module,
                     expected_position="left_near")
        end = dict(meta, kind="result", failed_step=row["route"], error=str(failure.exception),
                   failed_at="RETURNING" if returning else "GRASPING", session_id=self.held.session_id,
                   completed=False, stop=dict(reason=self.runtime.stop_result.reason),
                   route_stopped=row["stopped"], route_released=row["released"],
                   pour=asdict(PourResult(True, 40., 38., 3)) if returning else None)
        self.rows = [start, row, end]
        if returning:
            self.rows.insert(1, dict(meta, kind="route_feedback", route="to_tray_2", ok=True))
        if reacquire:
            end["stop"] = stop_record(self.runtime.stop_result)
        if at_goal:
            self.feedback_failure(end)
        return self.load_interruption()

    @staticmethod
    def feedback_failure(end):
        end.update(error="action_interrupted", stop=dict(
            reason="feedback_failed", session_id=end["session_id"], scope="robot", request_status="no_lease"))

    def settled_in_new_session(self):
        # The preceding run acknowledged zero. Only the restart verified the end pose.
        self.interrupted_drive(at_goal=True)
        start, row, end = self.rows
        drive = row["drive"]
        last = drive["samples"][-1]
        final = drive["stages"].pop()
        drive["read_interruptions"] = [dict(stage=last["stage"], reference=last["pose"],
                                            progress_m=last["progress_m"], t=last["t"] + .1)]
        pose = final["actual"]
        retry = dict(drive, samples=[], stages=[final], resume_stage=last["stage"],
                     resume_progress_m=last["progress_m"], stop_probe_ok=True, stop_probe_ms=32.,
                     origin=pose, resume_pose=pose, projected_progress_m=last["progress_m"],
                     precheck=dict(samples=[dict(pose=pose) for _ in range(3)]), read_interruptions=[])
        next_end = dict(end, run_id="second", session_id="next")
        self.feedback_failure(next_end)
        self.rows.extend([dict(start, run_id="second", resume_run_id=start["run_id"]),
                          dict(row, run_id="second", sample_count=0, drive=retry,
                               held=dict(row["held"], session_id="next")), next_end])
        end.update(stop=dict(reason="route_failed"), error="控制台反馈连续 3 次恢复失败，保持停车。超时")
        return self.load_interruption()

    def load_interruption(self):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        return read_resume(self.path, self.config, self.task, position="left_near", scenario="test", source="operator")

    def alignment_timeout(self, *, first_run=False):
        # Old arrival-only logs inherit the original bottle from a preceding drive.
        previous = self.settled_in_new_session()
        start = dict(self.rows[0], run_id="alignment", resume_run_id=previous.run_id)
        row = dict(kind="route_feedback", route="to_tray_2", ok=True, stopped=True, released=True,
                   arrival_recheck=True, stop_probe_ok=True, sample_count=0,
                   precheck=self.rows[-2]["drive"]["precheck"])
        if first_run:
            self.rows.clear()
            start["resume_run_id"] = None
            row.update(arrival_recheck=False, sample_count=25, held=asdict(previous.bind("aligned")),
                       seen_contact=False)
        r = self.rig
        r.height = .40
        r.angles = {side: list(map(radians, q)) for side, q in pour_targets("left").items()}
        r.job = dict(kind="joints", state="succeeded", progress=1., finished=r.now-1.)
        feedback = dict(health="OK", arms={side: dict(positions_rad=q) for side, q in r.angles.items()},
                        lift=dict(height_m=.40), grippers={
                            side: dict(opening_rad=self.pick.grips[side], contact="UNKNOWN") for side in r.angles})
        sample = dict(kind="sample", session_id="aligned", feedback=feedback,
                      status=dict(motion="VALIDATING", phase="grasp", device="left_arm", request_id="wait"))
        stop = dict(reason="module_stop", request_status="sent", confirmed=False, scope="robot",
                    session_id="aligned", request_id="wait")
        events = [dict(progress=p, state="GRASPING") for p in (
            "picked position=left_near", "to_tray_2", "prepare_pour_pose", "observe_hold", "approach")]
        end = dict(start, kind="result", failed_step="approach", failed_at="GRASPING", session_id="aligned",
                   completed=False, events=events, stop=stop, error="Request timed out.", pour=None)
        self.rows.append(start)
        for item in (row, dict(kind="event", progress="approach"), sample,
                     dict(sample, status=dict(motion="FAULT"), stop_reason="module_stop"), end):
            self.rows.append(dict(item, run_id="alignment", mode="live"))
        self.enterContext(patch("controller.drive_resume.PickHTTP", return_value=self.pick))
        return self.load_interruption()

    def test_alignment_timeout_reads_legacy_parent_and_skips_outbound_jobs(self):
        resume = self.alignment_timeout()
        self.assertTrue(resume.approach)
        self.assertEqual(resume.held.initial_detection.position, "left_near")
        self.assertEqual(resume.held.session_id, "aligned")
        self.runtime = build(self.connection)
        self.held = resume.bind(self.runtime.session_id)
        self.travel = replace(self.travel, resume=resume)
        r = self.rig
        r.calls.clear()
        commands, jobs = list(r.commands), list(r.jobs)
        request = r._request_once

        def reply(path, body):
            return {"ok": True} if path == "stop" else request(path, body)

        with patch.object(r, "_request_once", reply), self.runtime:
            self.outbound()
            self.pour_view()
            self.runtime.reset()
            self.runtime.finish()
        self.assertNotIn("sdk_mode", r.calls)
        self.assertEqual((r.commands, r.jobs), (commands, jobs))
        self.assertNotIn("prepare_pour_pose", self.events)
        row = json.loads(self.route_stream.getvalue().splitlines()[-1])
        self.assertTrue(row["ok"] and row["stop_probe_ok"] and row["released"])
        self.assertEqual(row["held"]["session_id"], self.runtime.session_id)

        # Another timeout before the first adjustment must remain resumable.
        start, _, event, sample, final, end = self.rows[-6:]
        row["run_id"] = "retry"
        end = dict(end, events=[e for e in end["events"] if e["progress"] != "prepare_pour_pose"],
                   stop=dict(end["stop"], session_id=self.runtime.session_id))
        self.rows.extend([dict(start, run_id="retry", resume_run_id=resume.run_id), row])
        self.rows.extend(dict(item, run_id="retry", session_id=self.runtime.session_id)
                         for item in (event, sample, final, end))
        self.assertTrue(self.load_interruption().approach)

    def test_alignment_timeout_checks_prepared_pose_without_acquiring(self):
        from controller.run import main

        self.alignment_timeout(first_run=True)
        r = self.rig
        r.calls.clear()
        before = self.path.read_bytes()
        with patch("grab_and_move.test.live_trip.TripConsole", return_value=r), \
                patch("controller.live_runner._execute") as execute, \
                patch("builtins.input", side_effect=AssertionError("unexpected prompt")):
            args = self.resume_args() + ["--check"]
            self.assertEqual(main(args), 0)
            r.height = .50
            self.assertEqual(main(args), 1)
            r.height = .40
            r.angles["right"][1] += radians(5)
            self.assertEqual(main(args), 1)
            r.angles["right"][1] -= radians(5)
            self.pick.grips["left"] = 0.
            self.assertEqual(main(args), 1)
            execute.assert_not_called()
        self.assertNotIn("control/acquire", r.calls)
        self.assertEqual(self.path.read_bytes(), before)

    def test_alignment_rejects_motion_bad_grip_missing_evidence_and_pour(self):
        self.alignment_timeout()
        _, route, _, sample, final, end = self.rows[-6:]
        for item, key, value in [
            (route, "released", False), (route, "stop_probe_ok", False),
            (end, "pour", {}), (end, "before_pour", {}), (end, "error", "hold_changed"),
            (end["stop"], "request_status", "unknown"), (end["stop"], "reason", "feedback_failed"),
            (sample["status"], "motion", "EXECUTING"), (sample, "session_id", "different"),
            (final["feedback"]["grippers"]["left"], "contact", "NONE"),
            (final["feedback"]["lift"], "height_m", .5),
            (final["feedback"]["arms"]["right"], "positions_rad", [0.] * 6),
        ]:
            with self.subTest(key=key), patch.dict(item, {key: value}), self.assertRaises(ValueError):
                self.load_interruption()

    def resume_args(self):
        site = self.path.with_suffix(".json")
        site.write_text(json.dumps(asdict(self.config)))
        return ["--mode", "live", "--config", str(site), "--manual-volume", "--color", "red",
                "--target-ml", "40", "--scenario", "test", "--position", "left_near",
                "--resume-drive", str(self.path)]

    def test_offline_drive_resume_and_cancel_never_acquire(self):
        from controller.run import main

        self.interrupted_drive()
        args = self.resume_args()
        leases = list(self.leases)
        commands = list(self.rig.commands)
        with patch("controller.live_runner.X1SdkConnection") as sdk, \
                patch("grab_and_move.test.live_trip.TripConsole", return_value=self.rig) as console, \
                patch("builtins.input", return_value="NO"):
            self.assertEqual(main(args), 0)
            console.assert_not_called()
            self.assertEqual(main(args + ["--check"]), 0)
            self.assertEqual(main(args + ["--execute"]), 1)
            sdk.assert_not_called()
        self.assertEqual(self.leases, leases)
        self.assertEqual(self.rig.commands, commands)

    def test_missing_map_check_and_cancel_do_not_acquire_or_append(self):
        from controller.run import main

        self.settled_in_new_session()
        args = self.resume_args()
        before = self.path.read_bytes()
        r = self.rig
        r.calls.clear()
        r.drop_map = lambda: True
        with patch("grab_and_move.test.live_trip.TripConsole", return_value=r), \
                patch("builtins.input", return_value="NO") as confirm, \
                patch("controller.live_runner._execute") as execute:
            self.assertEqual(main(args + ["--check"]), 1)
            confirm.assert_not_called()
            self.assertEqual(main(args + ["--execute"]), 1)
            confirm.assert_called_once()
            execute.assert_not_called()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertNotIn("control/acquire", r.calls)
        self.assertFalse(r.restarts)

    def test_arrival_restarts_only_after_two_new_empty_probes_under_confirmation(self):
        from controller.run import main

        resume = self.settled_in_new_session()
        r = self.rig
        r.calls.clear()
        commands, jobs = list(r.commands), list(r.jobs)
        missing = r.drop_map = Mock(return_value=True)

        def confirm(_):
            self.assertEqual(missing.call_count, 3)
            self.assertNotIn("control/acquire", r.calls)
            missing.reset_mock()
            return "RESUME"

        with patch("grab_and_move.test.live_trip.TripConsole", return_value=r), \
                patch("builtins.input", side_effect=confirm), \
                patch("controller.live_runner._execute", return_value=0) as execute:
            self.assertEqual(main(self.resume_args() + ["--execute"]), 0, self.output.getvalue())
            execute.assert_called_once()
            self.assertEqual(execute.call_args.args[-1].run_id, resume.run_id)
        self.assertEqual(missing.call_count, 6)
        self.assertEqual(r.restarts, [len(commands)])
        self.assertEqual(r.calls.count("control/acquire"), 1)
        self.assertIsNone(r._token)
        self.assertEqual((r.commands, r.jobs), (commands, jobs))

    def test_changed_checkpoint_blocks_localization_before_acquire(self):
        from controller.run import main

        self.interrupted_drive()
        r = self.rig
        r.calls.clear()
        r.drop_map = lambda: True

        def confirm(_):
            for row in self.rows:
                row["run_id"] = "other"
            self.load_interruption()
            return "RESUME"

        with patch("grab_and_move.test.live_trip.TripConsole", return_value=r), \
                patch("builtins.input", side_effect=confirm) as prompt, \
                patch("controller.live_runner._execute") as execute:
            self.assertEqual(main(self.resume_args() + ["--execute"]), 1)
            prompt.assert_called_once()
            execute.assert_not_called()
        self.assertNotIn("control/acquire", r.calls)
        self.assertFalse(r.restarts)

    def test_one_empty_round_after_confirmation_does_not_restart(self):
        from controller.run import main

        self.interrupted_drive(True)
        r = self.rig
        r.calls.clear()
        drops = iter([True] * 6)
        r.drop_map = lambda: next(drops, False)
        with patch("grab_and_move.test.live_trip.TripConsole", return_value=r), \
                patch("builtins.input", return_value="RESUME"), \
                patch("controller.live_runner._execute", return_value=0) as execute:
            self.assertEqual(main(self.resume_args() + ["--execute"]), 0)
            execute.assert_called_once()
        self.assertNotIn("control/acquire", r.calls)
        self.assertFalse(r.restarts)

    def test_localization_timeout_is_not_reported_as_log_failure(self):
        from controller.run import main

        self.interrupted_drive()
        before = self.path.read_bytes()
        self.rig.drop_map = lambda: True
        with patch("grab_and_move.test.live_trip.TripConsole", return_value=self.rig), \
                patch("builtins.input", return_value="RESUME"), \
                patch("grab_and_move.test.live_compare.start_localization",
                      side_effect=TimeoutError("GetMapList")) as start, \
                patch("sys.stderr", new_callable=StringIO) as errors:
            self.assertEqual(main(self.resume_args() + ["--execute"]), 1)
            start.assert_called_once()
        self.assertIn("续跑现场复核失败，TimeoutError GetMapList", errors.getvalue())
        self.assertEqual(self.path.read_bytes(), before)

    def test_relocalized_pose_outside_checkpoint_preserves_log(self):
        from controller.run import main

        resume = self.settled_in_new_session()
        before = self.path.read_bytes()
        r = self.rig
        r.drop_map = lambda: True
        r.on_restart = lambda: setattr(r, "p", load_standard_route(resume.route).start)
        with patch("grab_and_move.test.live_trip.TripConsole", return_value=r), \
                patch("builtins.input", return_value="RESUME"), \
                patch("controller.live_runner._execute") as execute:
            self.assertEqual(main(self.resume_args() + ["--execute"]), 1)
            execute.assert_not_called()
        self.assertEqual(len(r.restarts), 1)
        self.assertIsNone(r._token)
        self.assertEqual(self.path.read_bytes(), before)

    def test_return_cli_appends_original_volume_after_success_and_rejects_replay(self):
        from controller.live_runner import LiveBindings
        from controller.run import main
        from controller.tests.test_live import fake_fk, fake_ik, upright_round
        from controller.tests.test_live_runner import fake_build

        resume = self.interrupted_drive(True)
        fake = FakeX1(upright_round())
        fake.set_gripper("left", .533, 1.)
        fake.set_gripper("right", 0., 1.)
        forbidden = Mock(side_effect=AssertionError("unexpected stage"))
        finish = Mock()
        hooks = LiveBindings(fake_fk, fake_ik, forbidden, forbidden, forbidden, resume_return=finish)
        args = self.resume_args() + ["--execute"]
        with patch("controller.live_runner.X1SdkConnection", return_value=fake) as sdk, \
                patch("controller.live_runner.build_live_controller", side_effect=fake_build), \
                patch("controller.live_runner._bindings", return_value=(hooks, self.config.adapter)), \
                patch("grab_and_move.test.live_trip.TripConsole", return_value=self.rig), \
                patch("builtins.input", side_effect=["RESUME"]):
            self.assertEqual(main(args), 0, self.output.getvalue())
            self.assertEqual(main(args), 1)
            sdk.assert_called_once()
        finish.assert_called_once()
        forbidden.assert_not_called()
        rows = [json.loads(line) for line in self.path.read_text().splitlines()][len(self.rows):]
        self.assertEqual(rows[0]["resume_run_id"], resume.run_id)
        self.assertNotEqual(rows[-1]["session_id"], resume.held.session_id)
        self.assertTrue(rows[-1]["completed"] and rows[-1]["goal_reached"])
        self.assertEqual(rows[-1]["pour"], asdict(resume.pour))

    def test_readonly_resume_rejects_wrong_grip_and_arm_pose_before_motion(self):
        resume = self.interrupted_drive()
        count = len(self.rig.commands)
        with patch("grab_and_move.test.live_trip.TripConsole", return_value=self.rig):
            self.pick.grips["left"] += .05
            with self.assertRaisesRegex(RobotError, "偏离断点"):
                resume.preview(self.config)
            self.pick.grips["left"] = .533
            self.rig.angles["right"][1] = .1
            with self.assertRaisesRegex(RobotError, "未回零"):
                resume.preview(self.config)
        self.assertEqual(count, len(self.rig.commands))

    def mode_preview(self, *, sdk_mode=1, fault="missing", error=None):
        from unittest.mock import Mock
        from grab_and_move.test import live_compare

        resume = self.settled_in_new_session()
        rig = self.rig
        request = rig._request_once
        calls = []

        def read_mode(*, timeout):
            calls.append(timeout)
            if fault == "timeout":
                raise TimeoutError()
            if fault == "slow":
                rig.sleep(2.1)
            return NS(mode=sdk_mode)

        def reply(path, body, *, timeout_s):
            self.assertIn(path, ("status?page=lift-head", "status?page=arms", "status", "rpc"))
            status = request(path, body, timeout_s=timeout_s)
            if "readings" in status:
                if fault == "wrong" or (fault == "conflict" and calls):
                    status["readings"]["mode"]["mode"] = 2
                elif fault == "stale":
                    status["reading_times"]["mode"] -= 3.
                else:
                    status["readings"].pop("mode")
                if fault == "other":
                    status["readings"].pop("right_joints")
                if fault == "drift" and calls:
                    status["readings"]["lift"]["position"] = .42
            return status

        _, sdk = live_compare.require_sdk()
        stub = Mock(return_value=NS(get_manipulator_control_mode=read_mode))
        commands = list(rig.commands)
        before = self.path.read_bytes()
        failure = self.assertRaisesRegex(RobotError, error) if error else nullcontext()
        with patch("grab_and_move.test.live_trip.TripConsole", return_value=rig), \
                patch.object(rig, "_request_once", reply), \
                patch.object(sdk, "RobotControlStub", stub, create=True), failure:
            resume.preview(self.config)
        self.assertEqual(calls, [] if fault in ("other", "wrong") else [1.])
        self.assertEqual(rig.commands, commands)
        self.assertEqual(self.path.read_bytes(), before)

    def test_missing_mode_on_arrival_uses_read_only_sdk(self):
        self.mode_preview()

    def test_stale_mode_on_arrival_uses_read_only_sdk(self):
        self.mode_preview(fault="stale")

    def test_sdk_wrong_mode_blocks_arrival(self):
        self.mode_preview(sdk_mode=0, error="SDK 实测机械臂模式 0")

    def test_sdk_timeout_blocks_arrival(self):
        self.mode_preview(fault="timeout", error="只读复核机械臂模式失败")

    def test_sdk_stale_mode_blocks_arrival(self):
        self.mode_preview(fault="slow", error="模式反馈过期")

    def test_fresh_wrong_mode_does_not_use_sdk(self):
        self.mode_preview(fault="wrong", error="请先切换至关节位置模式")

    def test_missing_mode_and_joints_do_not_use_sdk(self):
        self.mode_preview(fault="other", error="缺失或过期项 mode, right_joints")

    def test_sdk_conflict_with_new_console_sample_blocks_arrival(self):
        self.mode_preview(fault="conflict", error="模式不一致")

    def test_pose_is_rechecked_after_sdk_mode_read(self):
        self.mode_preview(fault="drift", error="升降高度不符")

    def test_changed_grip_during_confirmation_never_acquires(self):
        from controller.run import main

        self.interrupted_drive()
        def confirm(_):
            self.pick.grips["left"] = 0.
            return "RESUME"

        with patch("controller.live_runner.X1SdkConnection") as sdk, \
                patch("grab_and_move.test.live_trip.TripConsole", return_value=self.rig), \
                patch("builtins.input", side_effect=confirm):
            self.assertEqual(main(self.resume_args() + ["--execute"]), 1)
            sdk.assert_not_called()
        self.assertEqual(len(self.path.read_text().splitlines()), len(self.rows))

    def test_reject_missing_ack_release_wrong_slot_and_stale_run(self):
        self.interrupted_drive()
        for mapping, key, value in [(self.rows[-2]["drive"]["samples"][-1], "write_ms", None),
                                    (self.rows[-2]["drive"], "released", False),
                                    (self.rows[-2]["held"]["initial_detection"], "position", "left_far"),
                                    (self.rows[-1], "failed_step", "pour"),
                                    (self.rows[-1], "error", "unknown velocity delivery")]:
            original = mapping[key]
            mapping[key] = value
            with self.assertRaises((RobotError, ValueError)):
                self.load_interruption()
            mapping[key] = original
        self.rows.append(dict(self.rows[0], run_id="new"))
        with self.assertRaises(ValueError):
            self.load_interruption()

    def test_resume_requires_positive_stop_response_before_velocity(self):
        resume = self.interrupted_drive()
        self.runtime = build(self.connection)
        self.travel = replace(self.travel, resume=resume)
        self.held = resume.bind(self.runtime.session_id)
        commands = list(self.rig.commands)
        with self.assertRaisesRegex(RobotError, "独立停车请求未明确成功"), self.runtime:
            self.outbound()
        self.assertEqual(self.rig.commands, commands)

    def resume_drive(self, returning, *, interrupt_again=False, stage_timeout=False, reacquire=False,
                     legacy_gap=False):
        resume = self.interrupted_drive(returning, stage_timeout=stage_timeout, reacquire=reacquire,
                                        legacy_gap=legacy_gap)
        self.assertEqual(resume.reacquire_failed, reacquire)
        self.assertEqual(resume.checkpoint.stage, 4 if stage_timeout else 2)
        self.assertEqual(bool(resume.pour), returning)
        self.rig.jobs.clear()
        self.events.clear()
        self.route_stream.seek(0)
        self.route_stream.truncate()
        self.travel = replace(self.travel, resume=resume, route_log=LiveOutput(self.route_stream).route_feedback)
        request = self.rig._request_once

        def reply(path, body):
            if path == "stop":
                return {"ok": True}
            return request(path, body)

        self.runtime = build(self.connection)
        self.held = resume.bind(self.runtime.session_id)
        failure = self.assertRaisesRegex(RobotError, "连续 3 次恢复失败") if interrupt_again else nullcontext()
        if interrupt_again:
            start = len(self.rig.commands)
            self.rig.drop_map = lambda: self.rig.mode == 2 and len(self.rig.commands) > start + 10
        with patch.object(self.rig, "_request_once", reply), failure as exc, self.runtime:
            if returning:
                self.returning()
            else:
                self.outbound()
                self.pivot.assert_called_once()
                self.pour_view()
                self.runtime.reset()
            self.runtime.finish()
        self.assertNotIn("prepare_move", self.events)
        if interrupt_again:
            row = json.loads(self.route_stream.getvalue())
            self.rows.extend([dict(self.rows[0], run_id=row["run_id"], resume_run_id=resume.run_id),
                              row, dict(self.rows[-1], run_id=row["run_id"], error=str(exc.exception),
                                        session_id=self.runtime.session_id)])
            latest = self.load_interruption()
            self.assertEqual(latest.run_id, row["run_id"])
            self.assertGreater(latest.checkpoint.progress_m, resume.checkpoint.progress_m)
            self.assertEqual(latest.pour, resume.pour)
            self.rows[-2]["drive"]["stop_probe_ok"] = False
            with self.assertRaisesRegex(ValueError, "停车验证"):
                self.load_interruption()
            return
        self.assertIn("finish_move", self.events)
        self.assertEqual(len(self.rig.jobs), 1 if returning else 3)
        self.assertLess(self.rig.p.distance(load_standard_route(resume.route).goal), .02)
        self.assertTrue(any("断点复核通过" in e for e in self.events))

    def test_failed_reacquire_resumes_without_repeating_prepare(self):
        self.resume_drive(False, reacquire=True)

    def test_failed_reacquire_return_preserves_pour(self):
        self.resume_drive(True, reacquire=True)

    def test_failed_reacquire_requires_consistent_evidence(self):
        self.interrupted_drive(reacquire=True)
        row, end = self.rows[-2:]
        drive = row["drive"]
        last = drive["samples"][-1]
        self.assertIs(end["route_stopped"], False)
        self.assertIs(end["route_released"], False)
        for record, key, value in [
                (end, "error", "console_control_acquire_rejected"),
                (end["stop"], "request_status", "sent"), (end["stop"], "session_id", "other"),
                (end["stop"]["devices"]["base"], "requested", True),
                (row, "stopped", True), (drive, "released", True),
                (drive, "trial_error", "ambiguous"), (row, "stop_error", "failed"),
                (drive, "release_error", "timeout"), (drive, "recheck_error", "timeout"),
                (last, "write_ms", None), (last, "write_ms", 250), (last, "stage", 3),
                (drive, "resume_pose", [1, 2, 3]), (drive, "map_interruptions", [])]:
            with self.subTest(key=key), patch.dict(record, {key: value}), self.assertRaises((ValueError, RobotError)):
                self.load_interruption()
        for key, value in [("t", last["t"]), ("stamp_ns", last["stamp_ns"]), ("pose", [1, 2, 3])]:
            with self.subTest(key=key), patch.dict(drive["precheck"]["samples"][0], {key: value}), \
                    patch.dict(row, precheck=drive["precheck"]), self.assertRaises((ValueError, RobotError)):
                self.load_interruption()

    def test_failed_reacquire_checks_before_confirmation_without_claim(self):
        from controller.run import main

        self.interrupted_drive(reacquire=True)
        args = self.resume_args()
        r = self.rig
        before = self.path.read_bytes()
        r.calls.clear()
        with patch("grab_and_move.test.live_trip.TripConsole", return_value=r), \
                patch("controller.live_runner._execute") as execute, patch("builtins.input") as confirm:
            self.assertEqual(main(args + ["--check"]), 0)
            for changes in (dict(_token="busy"), dict(drop_map=lambda: True),
                            dict(height=.40), dict(p=replace(r.p, yaw_rad=r.p.yaw_rad + radians(5)))):
                with self.subTest(fields=list(changes)), patch.multiple(r, **changes):
                    self.assertEqual(main(args + ["--execute"]), 1)
            with patch.dict(self.pick.grips, left=0.):
                self.assertEqual(main(args + ["--execute"]), 1)
            confirm.assert_not_called()
            execute.assert_not_called()
        self.assertNotIn("control/acquire", r.calls)
        self.assertFalse(r.restarts)
        self.assertEqual(self.path.read_bytes(), before)

    def test_failed_reacquire_pose_change_during_confirmation_does_not_consume_log(self):
        from controller.run import main

        self.interrupted_drive(reacquire=True)
        args = self.resume_args()
        before = self.path.read_bytes()
        r = self.rig
        r.calls.clear()

        def moved(_):
            r.p = replace(r.p, yaw_rad=r.p.yaw_rad + radians(4))
            return "RESUME"

        with patch("grab_and_move.test.live_trip.TripConsole", return_value=r), \
                patch("builtins.input", side_effect=moved) as confirm, \
                patch("controller.live_runner._execute") as execute:
            self.assertEqual(main(args + ["--execute"]), 1)
            confirm.assert_called_once()
            execute.assert_not_called()
        self.assertNotIn("control/acquire", r.calls)
        self.assertEqual(self.path.read_bytes(), before)

    def test_new_session_finishes_remaining_outbound_and_prepares_pour(self):
        self.resume_drive(False)

    def test_new_session_finishes_remaining_return_and_lowers_lift(self):
        self.resume_drive(True)

    def test_legacy_timeout_resumes_stage_four_and_prepares_pour(self):
        self.resume_drive(False, stage_timeout=True)

    def test_legacy_timeout_on_return_preserves_pour_and_finishes_route(self):
        self.resume_drive(True, stage_timeout=True)

    def test_legacy_map_gap_return_resumes_from_last_ack_and_finishes_route(self):
        self.resume_drive(True, legacy_gap=True)

    def test_legacy_moving_requires_matching_stop_and_uncommanded_frame(self):
        from grab_and_move.routes import BaseGoal
        from grab_and_move.route_execution import stage_command
        from grab_and_move.test.route_recovery import resume_position

        self.interrupted_drive(True, legacy_gap=True)
        row, end = self.rows[-2:]
        drive = row["drive"]
        sent, rejected = drive["samples"][-2:]
        route = load_standard_route("return_home")
        stopped = BaseGoal(*rejected["pose"])
        _, progress = stage_command(route.stages[1], stopped, None)
        event = dict(verified=True, stage=2, t=sent["t"]+.15, pause_s=1.,
                     pose=sent["pose"], progress_m=sent["progress_m"],
                     stopped_pose=rejected["pose"], projected_progress_m=progress)
        drive["recoveries"] = [event]
        rejected.update(moving=True, t=sent["t"]+1.3, stamp_ns=sent["stamp_ns"]+1_300_000_000)
        end["error"] = "恢复前底盘未停稳"
        row["trial_error"] = drive["trial_error"] = "RobotError " + end["error"]
        resume = self.load_interruption()
        self.assertEqual(resume.checkpoint.stop_anchor, stopped)
        self.assertEqual(resume.checkpoint.progress_m, progress)
        resume_position(route, resume.checkpoint, [rejected]*3)
        shifted = [stopped.x_m-.04, stopped.y_m, stopped.yaw_rad]
        with self.assertRaisesRegex(RobotError, "跳变"):
            resume_position(route, resume.checkpoint, [rejected, dict(pose=shifted), rejected])
        for target, change in [
            (rejected, dict(moving=False)), (rejected, dict(write_ms=5.)), (rejected, dict(pose=shifted)),
            (event, dict(verified=False)), (event, dict(stage=1)), (event, dict(pause_s=2.)),
            (sent, dict(write_ms=None)), (drive, dict(released=False)), (row, dict(stopped=False)),
        ]:
            with self.subTest(change=change), patch.dict(target, change), self.assertRaises((ValueError, RobotError)):
                self.load_interruption()

    def test_legacy_map_gap_needs_uncommanded_final_frame_and_safe_delta(self):
        resume = self.interrupted_drive(True, legacy_gap=True)
        row, end = self.rows[-2:]
        drive = row["drive"]
        sent, rejected = drive["samples"][-2:]
        self.assertEqual(resume.checkpoint.progress_m, sent["progress_m"])
        self.assertEqual(resume.pour, PourResult(True, 40., 38., 3))
        x, y, yaw = sent["pose"]
        for mapping, changes in [
            (rejected, dict(stamp_ns=sent["stamp_ns"]+250_000_000)),
            (rejected, dict(stamp_ns=sent["stamp_ns"]-1)),
            (rejected, dict(pose=[x+.06, y, yaw])), (rejected, dict(pose=[x, y, yaw+.12])),
            (rejected, dict(write_ms=None)), (rejected, dict(v=.05)), (rejected, dict(stage=3)),
            (sent, dict(write_ms=None)), (sent, dict(write_ms=250)), (sent, dict(v=0., w=0.)),
            (drive, dict(stopped=False)), (drive, dict(released=False)), (drive, dict(trial_error=None)),
            (row, dict(trial_error="RobotError 其他故障")), (end, dict(route_stopped=False)),
        ]:
            with self.subTest(changes=changes), patch.dict(mapping, changes), self.assertRaises((ValueError, RobotError)):
                self.load_interruption()

    def test_legacy_timeout_requires_acknowledged_motion_and_verified_stop(self):
        resume = self.interrupted_drive(stage_timeout=True)
        row, end = self.rows[-2:]
        drive = row["drive"]
        last = drive["samples"][-1]
        drive["recoveries"] = [dict(verified=True, stage=2)]
        self.assertEqual(self.load_interruption(), resume)
        self.assertEqual(resume.checkpoint.progress_m, last["progress_m"])
        for mapping, changes in [
            (last, dict(write_ms=None)), (last, dict(write_ms=250)), (last, dict(v=0., w=0.)),
            (drive, dict(trial_error=None)), (row, dict(trial_error="RobotError 其他故障")),
            (drive, dict(recoveries=[dict(verified=False)])), (drive, dict(stop_error="timeout")),
            (drive, dict(stopped=False)), (drive, dict(released=False)),
            (end, dict(error="连续 2 秒无进展")), (end, dict(route_released=False)),
        ]:
            with self.subTest(changes=changes), patch.dict(mapping, changes), self.assertRaises((ValueError, RobotError)):
                self.load_interruption()

    def test_second_interruption_requires_verified_previous_checkpoint_and_stop_probe(self):
        self.resume_drive(True, interrupt_again=True)

    def test_feedback_failure_during_released_route_retry_needs_matching_read(self):
        prior = self.interrupted_drive()
        self.feedback_failure(self.rows[-1])
        self.assertEqual(self.load_interruption(), prior)
        self.rows[-2]["drive"]["map_interruptions"] = []
        with self.assertRaises(ValueError):
            self.load_interruption()

    def test_arrival_rejects_incomplete_or_inconsistent_evidence(self):
        self.assertTrue(self.settled_in_new_session().arrived)
        row, end = self.rows[-2:]
        drive = row["drive"]
        for mapping, key, value in [
            (self.rows[1]["drive"]["samples"][-1], "write_ms", None),
            (drive, "stop_probe_ok", False), (drive, "released", False),
            (drive, "stages", []), (drive["stages"][0], "actual", [0., 0., 0.]),
            (drive["precheck"], "samples", []), (end["stop"], "request_status", "unknown"),
            (end, "error", "unverified_motion"), (end["stop"], "reason", "lease_expired"),
        ]:
            original = mapping[key]
            mapping[key] = value
            with self.subTest(key=key), self.assertRaises((RobotError, ValueError)):
                self.load_interruption()
            mapping[key] = original

    def resume_at_goal(self, returning=False, *, moved=False, stop_ok=True, lose_map=False):
        resume = self.interrupted_drive(True, at_goal=True) if returning else self.settled_in_new_session()
        self.assertTrue(resume.arrived)
        self.runtime = build(self.connection)
        self.held = resume.bind(self.runtime.session_id)
        self.travel = replace(self.travel, resume=resume)
        r = self.rig
        r.jobs.clear()
        r.calls.clear()
        commands = list(r.commands)
        request = r._request_once

        def reply(path, body):
            if path == "stop":
                if lose_map:
                    r.drop_map = lambda: True
                if moved:
                    r.p = load_standard_route(resume.route).start
                return {"ok": stop_ok}
            return request(path, body)

        error = "独立停车请求未明确成功" if not stop_ok else "停稳后位置或航向超差" if moved else None
        failure = self.assertRaisesRegex(RobotError, error) if error else nullcontext()
        with patch.object(r, "_request_once", reply), failure, self.runtime:
            if returning:
                self.returning()
            else:
                self.outbound()
                self.pivot.assert_called_once()
                self.pour_view()
                self.runtime.reset()
            self.runtime.finish()
        self.assertEqual(r.commands, commands)
        self.assertNotIn("sdk_mode", r.calls)
        if error:
            self.assertFalse(r.jobs)
        else:
            self.assertEqual(r.jobs[0]["target"], .4)
            self.assertEqual(len(r.jobs), 1 if returning else 3)
            self.assertTrue(json.loads(self.route_stream.getvalue().splitlines()[-1])["ok"])

    def test_outbound_arrival_across_two_sessions_skips_velocity_and_prepares_pour(self):
        self.resume_at_goal()

    def test_return_arrival_skips_velocity_and_lowers_lift(self):
        self.resume_at_goal(returning=True)

    def test_arrival_loses_map_after_stop_recovers_before_lowering_lift(self):
        self.resume_at_goal(lose_map=True)
        self.assertEqual(len(self.rig.restarts), 1)

    def test_arrival_pose_changed_after_stop_blocks_lift(self):
        self.resume_at_goal(moved=True)

    def test_arrival_requires_stop_probe_before_lift(self):
        self.resume_at_goal(stop_ok=False)

    def test_interrupted_arrival_recheck_keeps_verified_terminal_checkpoint(self):
        resume = self.settled_in_new_session()
        self.runtime = build(self.connection)
        self.held = resume.bind(self.runtime.session_id)
        self.travel = replace(self.travel, resume=resume, route_log=LiveOutput(self.route_stream).route_feedback)
        request = self.rig._request_once

        def reply(path, body):
            return {"ok": True} if path == "stop" else request(path, body)

        with patch.object(self.rig, "_request_once", reply), \
                patch.object(type(resume), "probe_position", side_effect=RobotError("action_interrupted")), \
                self.assertRaisesRegex(RobotError, "action_interrupted"), self.runtime:
            self.outbound()
        row = json.loads(self.route_stream.getvalue().splitlines()[-1])
        end = dict(self.rows[-1], session_id=self.held.session_id, run_id=row["run_id"])
        self.feedback_failure(end)
        self.rows.extend([dict(self.rows[0], run_id=row["run_id"], resume_run_id=resume.run_id), row, end])
        self.assertEqual(self.load_interruption(), replace(resume, run_id=row["run_id"], held=self.held))
        row["drive"]["arrival_recheck"] = False
        with self.assertRaisesRegex(ValueError, "终点复核"):
            self.load_interruption()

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

    def test_map_loss_after_extended_read_retries_needs_matching_count(self):
        resume = self.interrupted_drive(True)
        row, end = self.rows[-2:]
        drive = row["drive"]
        last = drive["samples"][-1]
        drive["recoveries"] = [dict(stage=last["stage"], pose=last["pose"], verified=False,
                                    attempts=[dict(attempt=i) for i in range(1, 6)])]
        end["error"] = "定位连续 5 次恢复失败，保持停车。GetPoseStream 超时"
        self.assertEqual(self.load_interruption(), resume)
        end["error"] = end["error"].replace("5 次", "6 次")
        with self.assertRaises(ValueError):
            self.load_interruption()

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

    def test_fourth_stage_continues_after_repeated_verified_502_pauses(self):
        r = self.rig
        request = r._request_once
        failures = []

        def intermittent(path, body):
            if (path == "status?page=arms"
                    and r.mode == 2 and r.commands and r.commands[-1][0] > 0
                    and len(failures) < 10 and r.p.x_m > .2 + .1 * len(failures)):
                failures.append(len(r.commands))
                raise ConsoleReadError("status?page=arms", 502, "read_pending")
            return request(path, body)

        # Simulate lengthy stop checks within each individual recovery deadline.
        with patch.object(r, "_request_once", intermittent), \
                patch("grab_and_move.test.route_recovery.READ_RETRY_DELAYS", (1.6,)), self.runtime:
            self.outbound()
            self.returning()
            self.runtime.finish()
        outbound, returning = map(json.loads, self.route_stream.getvalue().splitlines())
        self.assertTrue(outbound["ok"] and returning["ok"])
        self.assertEqual(len(failures), 10)
        self.assertTrue(all(r.commands[i] == (0., 0.) for i in failures))
        self.assertEqual([(e["stage"], e["verified"]) for e in outbound["recoveries"]], [(4, True)] * 10)

    def test_twentieth_read_after_zero_can_finish_return(self):
        r = self.rig
        r.p = load_standard_route("return_home").start
        self.pick.grips.update(left=.533, right=0.)
        original = r._request_once
        failures = []

        def lost(path, body):
            if (path == "status?page=arms"
                    and r.mode == 2 and r.commands and (failures or r.commands[-1][0] > 0)
                    and len(failures) < 20):
                # First failure while driving, followed by 19 failed reads at zero.
                failures.append(len(r.commands))
                raise ConsoleReadError("status?page=arms", 502, "read_pending")
            return original(path, body)

        with patch.object(r, "_request_once", lost), self.runtime:
            self.returning()
            self.runtime.finish()
        row = json.loads(self.route_stream.getvalue())
        event, = row["recoveries"]
        self.assertTrue(row["ok"] and event["verified"])
        self.assertEqual(event["attempts"][-1]["attempt"], 20)
        self.assertLess(event["pause_s"], 6.)
        self.assertEqual(r.commands[failures[0]], (0., 0.))
        self.assertEqual(failures[1:], [failures[0]+1]*19)
        self.assertFalse(r.restarts)

    def test_four_rapid_interruptions_log_each_stop_and_resume(self):
        r = self.rig
        original = r._request_once
        indexes = []

        def lost(path, body):
            if (r.mode == 2 and r.commands and any(r.commands[-1]) and len(indexes) < 4
                    and path == "status?page=arms"):
                indexes.append(len(r.commands))
                r.sleep(.025)
                if len(indexes) == 1:
                    self.connection.last_status_read = (r.now - .01, None)
                    raise ConsoleReadError("status?page=arms", 502, "read_pending")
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
            self.assertEqual(error["endpoint"], "status?page=arms")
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

    def test_shared_routes_skip_status_rpc_but_keep_independent_checks(self):
        with patch.object(self.connection, "_console_client", wraps=self.http) as http, self.runtime:
            self.outbound()
            self.returning()
            self.runtime.finish()
        endpoints = [body["key"] if path == "rpc" else path
                     for (path, method, token, body), _ in http.call_args_list]
        self.assertNotIn("RobotStatus/GetRobotStatus", endpoints)
        for key in ("status", "status?page=arms", "ChassisController/GetOdometry", "control/heartbeat"):
            self.assertIn(key, endpoints)
        self.assertEqual(self.events.count("finish_move"), 2)

    def test_old_robot_status_is_not_refreshed_by_new_odometry(self):
        self.fake.round_data["start"]["received"] = 100.49  # runtime clock = 101
        self.fake.round_data["start"]["start"] = 100.48
        with self.assertRaisesRegex(RobotError, "stale_route_status"), self.runtime:
            self.outbound()
        self.assertFalse(self.rig.commands)

    def _expire_route_status(self):
        # Leave odometry fresh while only the accepted RobotStatus ages out.
        start = self.fake.round_data["start"]
        with patch.dict(start, start=100.48, received=100.49):
            self.runtime._session.sample(.2)

    def test_pre_pick_refreshes_stale_status_once_during_lease_gap(self):
        session = self.runtime._session
        with patch.object(session, "_sample"), self.assertRaises(StopUnconfirmed), self.runtime:
            with self.travel.checks(self.runtime.grasp()) as console:
                self.assertFalse(self.runtime.status.lease_active)
                self._expire_route_status()
                with patch.object(session, "sample", wraps=session.sample) as sample:
                    console.stationary(for_drive=False)
                    sample.assert_called_once_with(.5)
                    self.assertFalse(self.runtime.status.lease_active)
                    self.assertGreater(session.accepted_feedback.base.route_status_at_s, 100.5)
            self.assertTrue(self.runtime.status.lease_active)
        self.assertFalse(self.rig.commands or self.rig.jobs)

    def test_stationary_refresh_rejects_new_obstacle(self):
        session = self.runtime._session
        with patch.object(session, "_sample"), self.assertRaisesRegex(
                RobotError, "unverified_velocity_feedback"), self.runtime:
            with self.travel.checks(self.runtime.grasp()) as console:
                self._expire_route_status()
                self.fake.round_data["start"]["msg"]["motion"]["blocked_reason"] = "obstacle"
                console.stationary(for_drive=False)
        self.assertFalse(self.rig.commands or self.rig.jobs)
        self.assertEqual(self.leases, ["acquire", "release"])

    def test_guarded_stop_check_never_blocks_on_stale_status(self):
        session = self.runtime._session
        with patch.object(session, "_sample"), self.assertRaisesRegex(
                RobotError, "stale_route_status"), self.runtime:
            with self.travel.checks(self.runtime.grasp()) as console:
                self._expire_route_status()
                with console.drive_feedback(NS(deadline=float("inf"))), patch.object(
                        session, "sample", side_effect=AssertionError("must not poll SDK during drive")):
                    console.stationary(for_drive=True)
        self.assertFalse(self.rig.commands or self.rig.jobs)

    def test_sdk_contact_loss_blocks_travel_despite_healthy_console_grip(self):
        self.fake.round_data["start"]["msg"]["execution"]["is_holding_object"] = False
        with self.assertRaisesRegex(RobotError, "持物反馈丢失"), self.runtime:
            self.outbound()
        self.assertFalse(self.rig.commands)

    def test_sdk_obstacle_while_driving_blocks_next_velocity_and_stops(self):
        r = self.rig
        request = r._request_once
        blocked = []

        def obstacle(path, body):
            if path == "status?page=arms" and not blocked and r.commands and any(r.commands[-1]):
                blocked.append(len(r.commands))
                self.fake.round_data["start"]["msg"]["motion"]["blocked_reason"] = "obstacle"
                self.runtime._session.sample(.2)
            return request(path, body)

        with patch.object(r, "_request_once", obstacle), self.assertRaises(RobotError), self.runtime:
            self.outbound()
        self.assertEqual(len(blocked), 1)
        self.assertTrue(r.commands[blocked[0]:])
        self.assertFalse(any(v or w for v, w in r.commands[blocked[0]:]))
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
