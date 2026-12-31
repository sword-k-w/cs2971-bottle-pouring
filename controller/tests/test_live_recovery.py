"""Exercise the interactive live CLI through console preparation, SDK pours and reset."""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from controller.adapters.console import RuntimeConsoleAdapter
from controller.adapters.grasp import GraspAdapter
from controller.live_runner import LiveBindings
from controller.run import main
from controller.tests.test_console import ConsoleCase
from controller.tests.test_live import (
    LiveGrasp,
    LiveHoldMonitor,
    LiveReset,
    fake_fk,
    fake_ik,
)
from controller.tests.test_live_runner import EXAMPLE, fake_build
from controller.types import VolumeReading
from grab_and_move import prepare_pour_pose
from robot.errors import RobotError

LOST = VolumeReading("error", reason="camera_disconnected")
TARGET = VolumeReading("ok", 40)


class LiveRecoveryTests(ConsoleCase):
    def setUp(self):
        super().setUp()
        self.use_fake_devices()
        self.trace = []
        self.executors = []
        self.config = json.loads(EXAMPLE.read_text())
        self.config["site_module"] = "offline_site"
        self.fake.command_hook.side_effect = self.command
        self.ik = fake_ik
        self.prompt = Mock()
        self.on_prompt = lambda: None
        self.fail_command = None

    def command(self, side, target, timeout_s):
        if isinstance(target, tuple):
            # The fake FK/IK pair uses J5 as the tilt angle.
            self.trace.append("tilt" if target[4] else "upright")
        else:
            self.trace.append("close" if target == 0 else "open")
        if self.trace[-1] == self.fail_command:
            raise RobotError("command_failed")

    def prepare(self, devices):
        self.trace.append("prepare")
        prepare_pour_pose(RuntimeConsoleAdapter(devices), "left")

    def build(self, *args, **kwargs):
        self.runtime, controller = fake_build(*args, **kwargs)
        factory = controller.executor_factory

        def bind(devices, ready):
            executor = factory(devices, ready)
            self.executors.append(executor)
            return executor

        controller.executor_factory = bind
        return self.runtime, controller

    def run_task(self, readings, choices, *, scenario="experiment", arms=("left", "right")):
        readings = iter(readings)
        self.prompt.side_effect = choices

        def read():
            self.trace.append("read")
            return next(readings)

        def choose(prompt):
            self.trace.append("prompt")
            self.on_prompt()
            return self.prompt(prompt)

        bindings = LiveBindings(
            fake_fk, self.ik, lambda d: GraspAdapter(LiveGrasp(d, self.prepare)),
            LiveHoldMonitor, LiveReset,
        )
        site = SimpleNamespace(build_bindings=lambda task, progress: bindings)
        output = StringIO()
        with TemporaryDirectory() as directory, redirect_stdout(output), \
                patch("controller.live_runner.X1SdkConnection", return_value=self.connection), \
                patch("controller.live_runner.import_module", return_value=site), \
                patch("controller.live_runner.build_live_controller", side_effect=self.build), \
                patch("controller.adapters.volume.HttpVolumeReader.read", side_effect=read), \
                patch("builtins.input", side_effect=choose):
            config = Path(directory) / "site.json"
            config.write_text(json.dumps(self.config))
            log = Path(directory) / "live.jsonl"
            self.code = main(["--mode", "live", "--config", str(config), "--log", str(log),
                              "--color", "blue", "--target-ml", "40", "--interactive",
                              "--scenario", scenario])
            rows = [json.loads(line) for line in log.read_text().splitlines()]

        self.output = output.getvalue()
        self.assertEqual(rows[-1]["kind"], "result", self.output)
        self.assertEqual(len({r["run_id"] for r in rows}), 1)
        self.assertEqual({r["session_id"] for r in rows if "session_id" in r}, {self.runtime.session_id})
        self.assertEqual(self.requests.count("/api/control/acquire"), 1)
        self.assertEqual(self.requests.count("/api/control/release"), 1)
        self.assertEqual(self.requests[-1], "/api/control/release")
        self.assertEqual(tuple(post["side"] for post in self.posts), arms)
        self.states = [r["state"] for r in rows if r["kind"] == "event" and r["progress"] is None]
        self.samples = [r["volume_ml"] for r in rows if r["kind"] == "reading"]
        return rows[-1]

    def assert_stopped(self, result, *, returning=False):
        self.assertEqual(self.code, 1)
        self.assertEqual(self.runtime.phase, "stopped")
        self.assertEqual(self.requests.count("/api/stop"), 1)
        self.assertFalse(result["completed"])
        self.assertFalse(result["stop"]["confirmed"])
        self.assertIn("StopUnconfirmed", result["runtime_error"])
        if not returning:
            self.assertIsNone(result["reset"])
            self.assertNotIn("open", self.trace)

    def test_close_failure_never_starts_console_or_pour(self):
        self.fail_command = "close"
        result = self.run_task([TARGET], [], arms=())
        self.assert_stopped(result)
        self.assertEqual(self.trace, ["close"])
        self.assertEqual(result["failed_at"], "GRASPING")

    def test_ambiguous_console_reply_never_replays_or_pours(self):
        self.lost_reply = True
        result = self.run_task([TARGET], [], arms=("left",))
        self.assert_stopped(result)
        self.assertEqual(self.trace, ["close", "prepare"])
        self.assertEqual(result["failed_at"], "GRASPING")
        self.assertEqual(result["error"], "reply lost")

    def test_failed_upright_motion_never_prompts_or_resets(self):
        self.fail_command = "upright"
        result = self.run_task([TARGET], ["2"])
        self.assert_stopped(result)
        self.assertEqual(self.trace, ["close", "prepare", "tilt", "upright"])
        self.assertEqual(result["failed_at"], "POURING")
        self.assertEqual(result["pour"]["error"], "command_failed")

    def test_failed_reset_keeps_reached_goal_and_never_reopens(self):
        self.fail_command = "open"
        result = self.run_task([LOST, TARGET], ["2"])
        self.assert_stopped(result, returning=True)
        self.assertEqual(result["failed_at"], "RETURNING")
        self.assertTrue(result["goal_reached"])
        self.assertFalse(result["reset"]["success"])
        self.assertEqual(self.trace.count("open"), 1)
        self.assertEqual(self.trace.count("tilt"), 1)

    def test_check_then_resume_rereads_before_new_pour(self):
        result = self.run_task([LOST, VolumeReading("ok", 25), TARGET], ["1", "2"])
        self.assertEqual(self.code, 0, self.output)
        self.assertEqual(self.trace, ["close", "prepare", "tilt", "upright", "read",
                                      "prompt", "prompt", "read", "tilt", "upright", "read", "open"])
        self.assertEqual(self.samples, [None, 25, 40])
        self.assertIn("hold_verified", self.output)
        self.assertEqual(self.states[-5:], ["PAUSED", "VALIDATING", "POURING", "RETURNING", "COMPLETED"])
        self.assertEqual(result["pour"]["attempts"], 2)
        self.assertEqual(len(self.executors), 2)
        first, resumed = self.executors
        self.assertIsNot(first.devices, resumed.devices)
        self.assertIs(first.ready, resumed.ready)
        self.assertIsNone(result["stop"])

    def test_repeated_disconnect_does_not_add_a_third_pour(self):
        result = self.run_task([VolumeReading("ok", 25), LOST, LOST, TARGET], ["2", "2"])
        self.assertEqual(self.code, 0, self.output)
        self.assertEqual(self.samples, [25, None, None, 40])
        self.assertEqual(self.trace[-6:], ["read", "prompt", "read", "prompt", "read", "open"])
        self.assertEqual(self.trace.count("tilt"), 2)
        self.assertEqual(self.output.count("已倾倒 2 次，上次有效读数 25 mL"), 2)
        self.assertEqual(result["pour"]["attempts"], 2)

    def test_resume_obeys_original_attempt_limit(self):
        self.config["max_attempts"] = 1
        result = self.run_task([LOST, VolumeReading("ok", 25), TARGET], ["2"])
        self.assertEqual(self.code, 1)
        self.assertTrue(result["completed"], self.output)
        self.assertFalse(result["goal_reached"])
        self.assertEqual(result["pour"]["error"], "attempt_limit")
        self.assertEqual(self.samples, [None, 25])
        self.assertEqual(self.trace.count("tilt"), 1)
        self.assertEqual(self.trace[-1], "open")

    def test_early_finish_never_resumes_and_preserves_unknown_volume(self):
        result = self.run_task([LOST, TARGET], ["3"])
        self.assertEqual(self.code, 1)
        self.assertEqual(self.states[-3:], ["PAUSED", "RETURNING", "COMPLETED"])
        self.assertEqual(len(self.executors), 1)
        self.assertEqual(self.trace[-3:], ["read", "prompt", "open"])
        self.assertTrue(result["completed"])
        self.assertFalse(result["goal_reached"])
        self.assertIsNone(result["pour"]["measured_ml"])
        self.assertEqual(result["pour"]["error"], "camera_disconnected")
        self.assertIsNone(result["stop"])

    def test_formal_run_never_prompts_or_retries(self):
        result = self.run_task([LOST, TARGET], ["2"], scenario="test")
        self.assert_stopped(result)
        self.prompt.assert_not_called()
        self.assertEqual(self.samples, [None])
        self.assertEqual(self.states[-2:], ["POURING", "ABORTED"])
        self.assertEqual(result["error"], "camera_disconnected")

    def test_operator_abort_never_opens_gripper(self):
        result = self.run_task([LOST, TARGET], ["4"])
        self.assert_stopped(result)
        self.assertEqual(self.states[-2:], ["PAUSED", "ABORTED"])
        self.assertEqual(self.trace[-1], "prompt")
        self.assertEqual(result["stop"]["reason"], "camera_disconnected")

    def test_stopped_session_cannot_resume(self):
        self.on_prompt = lambda: self.runtime.stop(reason="external_stop")
        result = self.run_task([LOST, TARGET], ["2"])
        self.assert_stopped(result)
        self.assertEqual(result["stop"]["reason"], "external_stop")
        self.assertEqual(len(self.executors), 1)
        self.assertEqual(self.trace[-1], "prompt")

    def test_background_lease_loss_while_waiting_for_operator_blocks_resume(self):
        paused = Event()
        self.config["supervision"]["heartbeat_s"] = .01
        heartbeat = self.connection.heartbeat

        def pulse(timeout_s):
            if paused.is_set():
                raise RobotError("lease_revoked")
            heartbeat(timeout_s)

        def wait_for_stop():
            paused.set()
            self.runtime.wait_for_stop(2)

        self.connection.heartbeat = pulse
        self.on_prompt = wait_for_stop
        result = self.run_task([LOST, TARGET], ["2"])
        self.assert_stopped(result)
        self.assertEqual(result["stop"]["reason"], "lease_revoked")
        self.assertEqual(self.trace[-1], "prompt")
        self.assertEqual(len(self.executors), 1)

    def test_stop_during_resumed_ik_discards_late_joint_target(self):
        def stop_at_target(side, pose, seed):
            target = fake_ik(side, pose, seed)
            if len(self.executors) == 2 and target[4] != 0:
                self.runtime.stop(reason="stop_during_ik")
            return target

        self.ik = stop_at_target
        result = self.run_task([LOST, VolumeReading("ok", 25), TARGET], ["2"])
        self.assert_stopped(result)
        self.assertEqual(result["stop"]["reason"], "stop_during_ik")
        self.assertEqual(self.trace, ["close", "prepare", "tilt", "upright", "read", "prompt", "read"])

    def lose_hold(self):
        self.fake.round_data["start"]["msg"]["execution"] = {"is_holding_object": False}

    def test_hold_loss_blocks_resume(self):
        self.on_prompt = self.lose_hold
        result = self.run_task([LOST, TARGET], ["2"])
        self.assert_stopped(result)
        self.assertEqual(len(self.executors), 1)
        self.assertEqual(self.trace[-1], "prompt")
        self.assertEqual(result["stop"]["reason"], "hold_lost")
        self.assertIn("stage=supervision", result["rejected_hold"])
        self.assertIn("contact=NONE", result["rejected_hold"])

    def test_hold_loss_blocks_early_return(self):
        self.on_prompt = self.lose_hold
        result = self.run_task([LOST, TARGET], ["3"])
        self.assert_stopped(result)
        self.assertEqual(self.trace[-1], "prompt")
        self.assertEqual(result["stop"]["reason"], "hold_lost")
