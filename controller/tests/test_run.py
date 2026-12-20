"""Command line and JSONL output tests without hardware or network access."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from controller.examples.volume_example import DemoReader
from controller.run import main
from controller.types import MotionResult, PourState, VolumeReading
from pouring.arm_executor import ArmRobotPourExecutor
from robot.mock import MockRobot


class OfflineCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / "logs" / "tasks.jsonl"
        self.args = ["--color", "blue", "--target-ml", "40", "--log", str(self.log)]
        self.stdout = StringIO()
        self.stderr = StringIO()

    def invoke(self, *args: str) -> int:
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return main([*self.args, *args])

    def test_log_appends_independent_success_and_failure_records(self) -> None:
        self.assertEqual(self.invoke("--mode", "mock"), 0)
        self.assertIn("COMPLETED", self.stdout.getvalue())
        self.assertEqual(self.invoke("--readings", "unreadable", "unreadable"), 1)
        self.assertIn("Failed at POURING", self.stderr.getvalue())
        ok, failed = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertNotEqual(ok["session_id"], failed["session_id"])
        self.assertTrue(ok["success"])
        self.assertIsNone(ok["stop"])
        self.assertEqual(failed["stop"]["session_id"], failed["session_id"])
        self.assertTrue(failed["stop"]["confirmed"])
        self.assertEqual(failed["stop"]["scope"], "robot")
        self.assertEqual(ok["pour"]["attempts"], 2)
        self.assertEqual(ok["pour"]["measured_ml"], 40)
        self.assertTrue(ok["reset"]["success"])
        self.assertEqual(failed["events"][-1]["state"], "ABORTED")
        self.assertEqual(failed["error"], "unreadable")
        self.assertEqual(failed["failed_at"], "POURING")
        self.assertIsNone(failed["reset"])
        self.assertEqual(failed["pour"]["attempts"], 1)

    def test_default_uses_adaptive_pours_beyond_the_two_step_demo(self) -> None:
        self.assertEqual(self.invoke("--readings", "34", "39", "40"), 0)
        record = json.loads(self.log.read_text())
        self.assertEqual(record["pour"]["attempts"], 3)
        self.assertTrue(record["goal_reached"])
        self.assertTrue(record["reset"]["success"])

    def test_formal_disconnect_does_not_consume_later_samples(self) -> None:
        with patch.object(DemoReader, "read", autospec=True, side_effect=DemoReader.read) as read:
            self.assertEqual(self.invoke("--scenario", "test",
                                         "--readings", "disconnected", "25", "40"), 1)
        read.assert_called_once()
        record = json.loads(self.log.read_text())
        self.assertEqual(record["events"][-1]["state"], "ABORTED")
        self.assertEqual(record["error"], "camera_disconnected")
        self.assertEqual(record["pour"]["attempts"], 1)
        self.assertTrue(record["stop"]["confirmed"])
        self.assertIsNone(record["reset"])

    def test_live_and_invalid_args_do_not_start_a_task(self) -> None:
        for args in (["--mode", "live"], ["--target-ml", "nan"], ["--readings", "invalid"]):
            with self.subTest(args=args), self.assertRaises(SystemExit) as exc:
                self.invoke(*args)
            self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.log.exists())

    def test_cannot_save_log(self) -> None:
        self.log.parent.mkdir()
        self.log.mkdir()
        self.assertEqual(self.invoke("--readings", "40"), 1)
        self.assertIn("Could not save task log", self.stderr.getvalue())

    def test_formal_test_restart_is_explicit_and_uses_a_new_session(self) -> None:
        with patch("builtins.input", return_value="RESTART") as confirm:
            self.assertEqual(self.invoke("--scenario", "test", "--interactive",
                                         "--readings", "disconnected", "43"), 0)
        confirm.assert_called_once()
        first, second = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(first["scenario"], "test")
        self.assertEqual(first["error"], "camera_disconnected")
        self.assertEqual(first["events"][-1]["state"], "ABORTED")
        self.assertIsNone(first["reset"])
        self.assertNotEqual(first["session_id"], second["session_id"])
        self.assertNotEqual(first["ready"]["robot"]["observation_id"],
                            second["ready"]["robot"]["observation_id"])
        self.assertTrue(second["success"])

    def test_no_restart_on_eof(self) -> None:
        with patch("builtins.input", side_effect=EOFError):
            self.assertEqual(self.invoke("--scenario", "test", "--interactive",
                                         "--readings", "disconnected"), 1)
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_failed_stop_blocks_restart(self) -> None:
        with patch.object(MockRobot, "stop", side_effect=OSError("offline")), \
                patch("builtins.input") as confirm:
            self.assertEqual(self.invoke("--scenario", "test", "--interactive",
                                         "--readings", "disconnected"), 1)
        confirm.assert_not_called()
        record = json.loads(self.log.read_text())
        self.assertEqual(record["error"], "camera_disconnected")
        self.assertEqual(record["stop_error"], "OSError: offline")

    def test_unconfirmed_device_is_logged_and_blocks_restart(self) -> None:
        runtime = MockRobot(unconfirmed=["base"])
        with patch("controller.adapters.mock.MockRobot", return_value=runtime), \
                patch("builtins.input") as confirm:
            self.assertEqual(self.invoke("--scenario", "test", "--interactive",
                                         "--readings", "disconnected"), 1)
        confirm.assert_not_called()
        record = json.loads(self.log.read_text())
        self.assertEqual(record["error"], "camera_disconnected")
        self.assertIn("StopUnconfirmed", record["stop_error"])
        self.assertFalse(record["stop"]["confirmed"])
        base = record["stop"]["devices"]["base"]
        self.assertTrue(base["requested"])
        self.assertIsNone(base["confirmed"])
        self.assertEqual(base["error"]["code"], "no_feedback")

    def test_motion_error_and_missing_stop_feedback_survive_serialization(self) -> None:
        runtime = MockRobot(unconfirmed=["base"])
        failure = MotionResult(False, error="invalid_path")
        with patch("controller.adapters.mock.MockRobot", return_value=runtime), \
                patch.object(ArmRobotPourExecutor, "tilt_to", return_value=failure), \
                patch("builtins.input") as confirm:
            self.assertEqual(self.invoke("--scenario", "test", "--interactive"), 1)
        confirm.assert_not_called()
        record = json.loads(self.log.read_text())
        self.assertEqual(record["error"], "invalid_path")
        self.assertEqual(record["pour"]["error"], "invalid_path")
        self.assertEqual(record["pour"]["attempts"], 1)
        self.assertIn("StopUnconfirmed", record["stop_error"])
        self.assertFalse(record["stop"]["confirmed"])
        self.assertEqual(record["stop"]["devices"]["base"]["error"]["code"], "no_feedback")

    def test_unverified_hold_on_disconnect_blocks_restart(self) -> None:
        get_state = ArmRobotPourExecutor.get_state
        disconnected = False

        def disconnect() -> VolumeReading:
            nonlocal disconnected
            disconnected = True
            return VolumeReading("error", reason="camera_disconnected")

        def feedback(executor: ArmRobotPourExecutor) -> PourState:
            return PourState(0, True, False, True) if disconnected else get_state(executor)

        with patch.object(DemoReader, "read", side_effect=disconnect), \
                patch.object(ArmRobotPourExecutor, "get_state", autospec=True, side_effect=feedback), \
                patch("builtins.input", return_value="") as confirm:
            self.assertEqual(self.invoke("--scenario", "test", "--interactive",
                                         "--readings", "disconnected"), 1)
        confirm.assert_not_called()
        record = json.loads(self.log.read_text())
        self.assertEqual(record["error"], "hold_changed")
        self.assertEqual(record["events"][-1]["state"], "ERROR")
        self.assertIsNone(record["reset"])

    def test_experiment_menu_and_log(self) -> None:
        with patch("builtins.input", side_effect=["1", "2"]):
            self.assertEqual(self.invoke("--interactive", "--readings", "25", "error", "40"), 0)
        record = json.loads(self.log.read_text())
        self.assertIn("hold_verified", [e["progress"] for e in record["events"]])
        self.assertEqual(record["pour"]["attempts"], 2)

    def test_early_return_records_both_outcomes(self) -> None:
        self.assertEqual(self.invoke("--scenario", "test", "--readings", "43"), 1)
        record = json.loads(self.log.read_text())
        self.assertTrue(record["completed"])
        self.assertFalse(record["goal_reached"])
        self.assertFalse(record["success"])
        self.assertEqual(record["pour"]["measured_ml"], 43)
