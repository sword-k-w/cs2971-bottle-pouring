"""Equipment CLI checks. Even the live option runs only against injected fakes."""

import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from controller.device import EXAMPLE, main
from controller.examples.x1_demo import PreviewX1
from robot.errors import RobotError, StopUnconfirmed
from robot.tests.test_x1_runtime import build


class DeviceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.log = self.root / "checks.jsonl"
        self.config = self.root / "device.json"
        data = json.loads(EXAMPLE.read_text())
        data["server"] = "fake.local:50051"
        data["supervision"]["heartbeat_s"] = .01
        data["status_interval_s"] = .02
        self.config.write_text(json.dumps(data))
        self.fake = PreviewX1()

    def live(self, *args):
        with patch("controller.device.X1SdkConnection", return_value=self.fake), redirect_stdout(StringIO()):
            return main(["--log", str(self.log), "--live", "--config", str(self.config), *args])

    def records(self, kind):
        return [r for r in map(json.loads, self.log.read_text().splitlines()) if r["kind"] == kind]

    def test_executable_demo_from_outside_repository(self):
        script = EXAMPLE.parents[1] / "scripts" / "x1"
        run = subprocess.run([str(script), "--log", str(self.log), "demo", "--fast"],
                             cwd=self.root, capture_output=True, text=True, timeout=10,
                             env={**os.environ, "PYTHON": sys.executable}, check=True)
        self.assertIn("[模拟]", run.stdout)
        self.assertEqual([r["volume_ml"] for r in self.records("reading")], [28.5, None, 40])
        result, = self.records("result")
        self.assertEqual(result["mode"], "mock")
        self.assertTrue(result["success"])
        self.assertEqual(result["pour"]["attempts"], 2)

    def test_default_is_offline_and_each_run_is_distinct(self):
        with patch("controller.device.X1SdkConnection") as sdk, redirect_stdout(StringIO()):
            for _ in range(2):
                self.assertEqual(main(["--log", str(self.log), "head",
                                       "--yaw-rad", ".1", "--pitch-rad", "0"]), 0)
            sdk.assert_not_called()
        first, second = self.records("result")
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(first["mode"], "mock")

    def test_invalid_inputs_never_connect(self):
        for args in (["--live", "watch"], ["--live", "--config", str(self.config), "demo"],
                     ["--live", "--config", str(EXAMPLE), "lease"],
                     ["base", "--distance-m", "nan"], ["lift", "--height-m", "inf"],
                     ["gripper", "right", "--opening", "99"], ["lease", "--seconds", "0"],
                     ["base", "--distance-m", ".1", "--angle-rad", ".1"]):
            with self.subTest(args=args), patch("controller.device.X1SdkConnection") as sdk, \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                main(["--log", str(self.log), *args])
            sdk.assert_not_called()
            self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.log.exists())

    def test_watch_never_takes_control_or_stops_even_when_moving(self):
        self.fake.round_data["start"]["msg"]["motion"]["is_moving"] = True
        self.assertEqual(self.live("watch", "--seconds", ".01"), 0)
        self.assertEqual(self.fake.calls, ["connect", "read_state", "close"])
        sample = self.records("sample")[0]
        # Vendor motion flags are ignored for gating and stay unknown; the
        # reported True is preserved as a warning (see docs/x1-device.md).
        self.assertIsNone(sample["feedback"]["base"]["is_moving"])
        self.assertIn("base reports is_moving (ignored)", sample["warnings"])

    def test_watch_reports_rejection_without_inventing_state(self):
        del self.fake.round_data["head"]
        self.assertEqual(self.live("watch", "--seconds", ".01"), 0)
        sample, = self.records("sample")
        self.assertIsNone(sample["feedback"])
        self.assertIn("missing_head_sample", sample["rejections"])
        self.assertEqual(self.fake.calls, ["connect", "read_state", "close"])

    def test_lease_releases_without_motion_or_stop(self):
        self.assertEqual(self.live("lease", "--seconds", ".12"), 0)
        self.assertGreater(self.fake.calls.count("heartbeat"), 1)
        self.assertEqual(self.fake.calls[-2:], ["release", "close"])
        self.assertFalse(any(c.startswith("stop:") for c in self.fake.calls))
        self.fake.command_hook.assert_not_called()
        self.assertFalse(self.records("sample")[-1]["status"]["lease_active"])

    def test_actions_record_the_actual_measurement_and_error(self):
        for args, expected in (
            (["base", "--distance-m", "-.05"], "move_base"),
            (["base", "--angle-rad", ".2"], "move_base"),
            (["arm", "right", "--joint", "6", "--delta-rad", ".02"], "move_joint:right"),
            (["gripper", "left", "--opening", ".3"], "set_gripper:left"),
            (["head", "--yaw-rad", ".05", "--pitch-rad", "-.1"], "set_head"),
            (["lift", "--height-m", ".79"], "set_lift"),
        ):
            with self.subTest(args=args):
                self.fake = PreviewX1()
                self.assertEqual(self.live(*args), 0)
                self.assertEqual(self.fake.calls.count(expected), 1)
                self.assertEqual(self.fake.calls[-2:], ["release", "close"])
                self.assertFalse(any(c.startswith("stop:") for c in self.fake.calls))
                action = self.records("action")[-1]
                self.assertEqual(action["request_id"], self.records("command")[-1]["request_id"])
                self.assertTrue(action["after"])
                self.assertLess(max(map(abs, action["errors"].values())), 1e-9)

    def test_missing_odometry_cannot_report_zero_error(self):
        del self.fake.round_data["odom"]
        self.assertEqual(self.live("base", "--angle-rad", ".3"), 0)
        self.assertIsNone(self.records("action")[-1]["errors"])

    def test_failed_command_keeps_stop_evidence(self):
        self.fake.moves = False
        self.assertEqual(self.live("lift", "--height-m", ".8"), 1)
        self.assertEqual(self.fake.calls.count("set_lift"), 1)
        self.assertIn("stop:lift", self.fake.calls)
        self.assertEqual(self.fake.calls[-2:], ["release", "close"])
        self.assertFalse(self.records("stop")[-1]["stop"]["confirmed"])
        self.assertIn("unverified_lift", self.records("result")[-1]["error"])

    def test_regular_task_cannot_skip_handoff_by_finishing_a_diagnostic(self):
        with self.assertRaises(StopUnconfirmed), build() as runtime:
            with self.assertRaisesRegex(RobotError, "not_a_diagnostic_session"):
                runtime.finish_diagnostic()
            self.assertEqual(runtime.phase, "grasp")
