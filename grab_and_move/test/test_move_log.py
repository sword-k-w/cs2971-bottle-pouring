"""Exercise logging with an in-memory robot and temporary files only."""

from contextlib import contextmanager, redirect_stdout, redirect_stderr
from io import StringIO
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from grab_and_move.test import live_move
from grab_and_move.tools import record_demo
from grab_and_move.tools.move_log import report
from robot.errors import StopUnconfirmed
from robot.mock import MockRobot


class LogTests(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.logs = self.directory / "logs"
        self.args = ["--round", "1", "--dir", str(self.directory), "--log-dir", str(self.logs),
                     "--server", "offline", "--execute-empty"]
        for name, sign in (("to_tray_2", 1), ("return_home", -1)):
            data = dict(version=1, route=name, samples=[[0, 0, 0, 0], [.1, .1*sign, 0, 0]])
            (self.directory / (name + ".json")).write_text(json.dumps(data))
        self.enterContext(patch.object(live_move, "PoseConnection"))
        self.enterContext(redirect_stderr(StringIO()))
        self.output = self.enterContext(redirect_stdout(StringIO()))

    def test_round_trip(self):
        robot = MockRobot()

        @contextmanager
        def runtime(connection):
            yield robot
            raise StopUnconfirmed("stop_unconfirmed")

        with patch.object(live_move, "joint_runtime", runtime), patch("builtins.input", side_effect=["3 -4 1", ""]):
            for route in ("to_tray_2", "return_home"):
                with self.assertRaises(StopUnconfirmed):
                    live_move.main([route, *self.args, "--measure"])
        logs = [json.loads(p.read_text()) for p in sorted(self.logs.glob("*.json"))]
        self.assertEqual(len(logs), 2)
        self.assertTrue(all(r["reached"] and r["error"] and len(r["samples"]) >= 2 for r in logs))
        self.assertEqual(logs[0]["ground_error"], [3., -4., 1.])
        self.assertIsNone(logs[1]["ground_error"])
        report(self.logs)
        self.assertIn("往返首尾里程计偏差 0.00 cm", self.output.getvalue())
        self.assertIn("地面实测 1 次，位置平均 5.00 cm", self.output.getvalue())

    def test_failed_run_not_counted_as_arrival(self):
        with patch.object(live_move, "joint_runtime", side_effect=ConnectionError("offline")):
            with self.assertRaises(ConnectionError):
                live_move.main(["to_tray_2", *self.args])
        report(self.logs)
        self.assertIn("到位 0/1", self.output.getvalue())
        self.assertIn("ConnectionError", self.output.getvalue())

    def test_manual_records_misses_without_control(self):
        runs = [
            [[0, 1, 2, pi/2], [.1, 1, 2.07, pi/2], [.2, 1, 2.15, pi/2]],
            [[0, 1, 2.15, pi/2], [.1, 1, 2.05, pi/2]],
        ]
        with (patch.object(record_demo, "capture_from_server", side_effect=runs) as capture,
              patch.object(live_move, "joint_runtime") as runtime,
              patch.object(live_move, "move_base") as move,
              patch("builtins.input", side_effect=["3 -4 1", ""])):
            for route in ("to_tray_2", "return_home"):
                live_move.main([route, *self.args[:-1], "--manual", "--measure"])
        live_move.PoseConnection.assert_not_called()
        runtime.assert_not_called()
        move.assert_not_called()
        self.assertEqual(capture.call_count, 2)
        capture.assert_called_with("offline")
        outbound, inbound = [json.loads(p.read_text()) for p in sorted(self.logs.glob("*.json"))]
        self.assertFalse(outbound["reached"])
        self.assertTrue(inbound["reached"])
        self.assertAlmostEqual(outbound["odom_error"][0], 5)
        self.assertEqual(outbound["samples"][1][4:], [None, None])
        self.assertEqual(outbound["ground_error"], [3, -4, 1])
        self.assertIsNone(inbound["ground_error"])
        report(self.logs)
        self.assertIn("尚无真机记录", self.output.getvalue())
        report(self.logs, manual=True)
        self.assertIn("往返首尾里程计偏差 5.00 cm", self.output.getvalue())
        self.assertIn("地面实测 1 次，位置平均 5.00 cm", self.output.getvalue())

    def test_manual_without_reference_still_measures_round_trip(self):
        routes = self.directory / "empty"
        routes.mkdir()
        runs = [[[0, 1, 0, 0], [1, 2, 0, 0]], [[0, 2, 0, 0], [1, 1.02, 0, 0]]]
        with (patch.object(record_demo, "capture_from_server", side_effect=runs),
              patch.object(live_move, "move_base") as move,
              patch("builtins.input", side_effect=["", "3 4 -1"])):
            for route in ("to_tray_2", "return_home"):
                record_demo.main([route, "--dir", str(routes), "--log-dir", str(self.logs),
                                "--server", "offline", "--round", "1", "--measure"])
        live_move.PoseConnection.assert_not_called()
        move.assert_not_called()
        self.assertEqual(list(routes.iterdir()), [])
        logs = [json.loads(p.read_text()) for p in sorted(self.logs.glob("*.json"))]
        self.assertEqual(len(logs), 2)
        for log, samples in zip(logs, runs):
            self.assertEqual([s[:4] for s in log["samples"]], samples)
            for field in ("target", "reached", "odom_error"):
                self.assertIsNone(log[field])
        report(self.logs, manual=True)
        output = self.output.getvalue()
        self.assertIn("往返首尾里程计偏差 2.00 cm", output)
        self.assertIn("地面实测 1 次，位置平均 5.00 cm", output)
        self.assertNotIn("到位 0/1", output)
        self.assertNotIn("超差", output)

    def test_replay_still_requires_reference(self):
        with patch.object(record_demo, "capture_from_server") as capture:
            for flags in ([], ["--execute-empty", "--server", "offline"]):
                with self.assertRaises(SystemExit) as exc:
                    live_move.main(["to_tray_2", "--dir", str(self.directory / "missing"), *flags])
                self.assertEqual(exc.exception.code, 2)
        live_move.PoseConnection.assert_not_called()
        capture.assert_not_called()

    def test_manual_rejects_execution_and_missing_server(self):
        for args in [self.args, []]:
            with self.assertRaises(SystemExit) as exc:
                live_move.main(["to_tray_2", "--manual", *args])
            self.assertEqual(exc.exception.code, 2)
        live_move.PoseConnection.assert_not_called()
