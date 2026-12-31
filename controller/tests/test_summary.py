"""Offline reporting over task timelines, interrupted runs and mock results."""

import csv
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from controller import device, run, summary

START = {
    "kind": "start", "mode": "live", "scenario": "experiment", "run_id": "first",
    "task": {"color": "blue", "target_ml": 40}, "timestamp": "2026-12-22T01:59:59Z",
}
RESULT = {
    **START, "kind": "result", "timestamp": "2026-12-22T10:00:01.500+08:00",
    "completed": True, "goal_reached": False, "success": False,
    "pour": {"attempts": 2, "measured_ml": 42, "error": "overshoot"},
    "events": [{"state": "PAUSED"}, {"state": "PAUSED", "progress": "operator=resume"}],
}


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.log = self.root / "live.jsonl"
        self.csv = self.root / "runs.csv"

    def write(self, *records):
        self.log.write_text("".join(json.dumps(r) + "\n" for r in records))

    def invoke(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = summary.main([str(self.log), *map(str, args)])
        self.output, self.error = out.getvalue(), err.getvalue()
        return code

    def test_interleaved_runs_are_paired_by_id_and_counted_once(self):
        self.write(START, {**START, "run_id": "second"}, {**RESULT, "run_id": "second"})
        other = self.root / "part2.jsonl"
        other.write_text(json.dumps(RESULT))
        first, second = summary.summarize([other, self.log, self.log])
        self.assertEqual((first.run_id, second.run_id), ("first", "second"))
        self.assertEqual(first.elapsed_s, 2.5)
        self.assertEqual(first.relative_error_pct, 5.0)
        self.assertEqual(first.pauses, 1)
        self.assertEqual(first.attempts, 2)
        self.assertEqual(first.reason, "overshoot")
        self.assertIsNone(first.judge_ml)

    def test_unknown_final_volume_is_never_filled_from_earlier_reading(self):
        self.write(START, {"kind": "reading", "run_id": "first", "volume_ml": 25},
                   {**RESULT, "pour": {"attempts": 2, "last_known_ml": 25,
                                       "error": "camera_disconnected", "measured_ml": None}})
        row, = summary.summarize([self.log])
        self.assertTrue(row.completed)
        self.assertFalse(row.goal_reached)
        self.assertIsNone(row.measured_ml)
        self.assertIsNone(row.relative_error_pct)
        self.assertEqual(row.reason, "camera_disconnected")

    def test_missing_result_and_damaged_tail_do_not_count_as_success_or_failure(self):
        self.write(START, RESULT, {**START, "run_id": "cut"})
        with self.log.open("ab") as stream:
            stream.write(b'{"kind":"result","run_id":"cut","text":"\xe4')
        self.assertEqual(self.invoke(), 0)
        self.assertIn("live.jsonl:4", self.error)
        self.assertIn("缺结果 1 轮", self.output)
        self.assertIn("程序成功 0/1", self.output)
        self.assertIn("平均相对误差 5.00%", self.output)

    def test_failure_before_connection_and_stop_evidence(self):
        self.write(START, {**START, "kind": "result", "completed": False, "success": False,
                           "goal_reached": False, "runtime_error": "connect failed"},
                   {**RESULT, "run_id": "stopped", "completed": False, "failed_at": "POURING",
                    "error": "camera_disconnected", "runtime_error": "StopUnconfirmed",
                    "stop": {"reason": "hold_lost", "confirmed": False}, "pour": None})
        a, b = summary.summarize([self.log])
        rows = {r.run_id: r for r in (a, b)}
        self.assertEqual(rows["first"].runtime_error, "connect failed")
        stopped = rows["stopped"]
        self.assertEqual(stopped.failed_at, "POURING")
        self.assertFalse(stopped.stop_confirmed)
        self.assertEqual(stopped.stop_reason, "hold_lost")
        self.assertEqual(stopped.reason, "camera_disconnected")
        self.assertEqual(stopped.runtime_error, "StopUnconfirmed")
        self.assertIsNone(stopped.elapsed_s)

    def test_program_and_judge_errors_are_separate(self):
        self.write(START, RESULT)
        judges = self.root / "judges.csv"
        judges.write_text("run_id,judge_ml\nfirst,36\n", encoding="utf-8-sig")
        self.assertEqual(self.invoke("--judge-csv", judges, "--csv", self.csv), 0)
        with self.csv.open(encoding="utf-8-sig", newline="") as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(float(row["relative_error_pct"]), 5.0)
        self.assertEqual(float(row["judge_error_pct"]), 10.0)
        self.assertEqual(row["success"], "False")
        self.assertEqual(row["judge_ml"], "36.0")
        self.assertEqual(row["measured_ml"], "42")
        self.assertIn("裁判 36.00 mL", self.output)

    def test_legacy_failed_route_matches_run_direction_and_exports_evidence(self):
        route = {"kind": "route_feedback", "route": "to_tray_2", "run_id": "first",
                 "stopped": True, "released": True}
        unavailable = {"code": "stop_unavailable", "reason": "No confirmed console lease during handoff"}
        stop = {"confirmed": False, "devices": {"base": {"requested": False, "error": unavailable}}}
        result = {**RESULT, "failed_at": "GRASPING", "completed": False, "stop": stop,
                  "events": [{"state": "GRASPING", "progress": msg} for msg in (
                      None, "pick color=red", "prepare_move", "to_tray_2", "恢复 2/3", "断点复核通过")]}
        self.write(START, route, {**route, "run_id": "other", "released": False},
                   {**route, "route": "return_home", "stopped": False}, result)
        self.assertEqual(self.invoke("--csv", self.csv), 0)
        with self.csv.open(encoding="utf-8-sig", newline="") as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row["failed_step"], "to_tray_2")
        self.assertEqual(row["route_stopped"], "True")
        self.assertEqual(row["route_released"], "True")
        self.assertEqual(row["stop_request"], "no_lease")
        self.assertEqual(row["stop_confirmed"], "False")
        self.assertIn("整机停止请求=未发送", self.output)
        self.assertIn("整机停稳未确认", self.output)

    def test_previous_route_or_stage_never_supplies_missing_evidence(self):
        self.write(START, {"kind": "route_feedback", "route": "to_tray_2", "run_id": "first",
                           "stopped": True, "released": True},
                   {**RESULT, "failed_at": "RETURNING", "completed": False,
                    "events": [{"state": "GRASPING", "progress": "to_tray_2"},
                               {"state": "RETURNING", "progress": "return_home"},
                               {"state": "RETURNING", "progress": "反馈中断"}],
                    "stop": {"confirmed": False, "devices": {"base": {
                        "requested": False, "error": {"code": "stop_timeout"}}}}})
        row, = summary.summarize([self.log])
        self.assertEqual((row.failed_step, row.stop_request), ("return_home", "unknown"))
        self.assertIsNone(row.route_stopped)
        self.assertIsNone(row.route_released)
        self.assertEqual(self.invoke(), 0)
        self.assertIn("路线底盘停稳=无记录", self.output)
        self.assertIn("整机停止请求=发送情况未知", self.output)

    def test_step_is_scoped_to_latest_stage_and_ignores_free_form_reports(self):
        for messages, expected in (
            (["抓瓶前检查四路相机、空爪、停稳和地图起点"], "pre_pick"),
            (["pick color=blue", "警告"], "pick"),
            (["picked position=left_near", "prepare_move"], "prepare_move"),
            (["prepare_move", "to_tray_2", "finish_move"], "finish_move"),
            (["prepare_pour_pose", "observe_hold", "approach"], "approach"),
            (["prepare_move", None, "未知"], None),
        ):
            with self.subTest(messages=messages):
                self.write(START, {**RESULT, "failed_at": "GRASPING", "completed": False,
                                   "events": [{"state": "GRASPING", "progress": m} for m in messages]})
                row, = summary.summarize([self.log])
                self.assertEqual(row.failed_step, expected)

    def test_bad_judge_ids_duplicates_and_nonfinite_values_are_rejected(self):
        self.write(START, RESULT)
        judges = self.root / "judges.csv"
        for records in ("unknown,20", "first,42\nfirst,40", "first,NaN", "first,-1"):
            with self.subTest(records=records):
                judges.write_text("run_id,judge_ml\n" + records)
                self.assertEqual(self.invoke("--judge-csv", judges, "--csv", self.csv), 1)
                self.assertFalse(self.csv.exists())

    def test_explicit_scenario_separation(self):
        self.write(START, RESULT, {**RESULT, "run_id": "test1", "scenario": "test"},
                   {**RESULT, "run_id": "demo", "mode": "mock"})
        self.assertEqual(self.invoke(), 0)
        for group in ("真机 · 实验", "真机 · 正式测试", "模拟 · 实验"):
            self.assertIn(f"[{group}] 共 1 轮", self.output)

    def test_device_diagnostics_excluded(self):
        self.write({"kind": "start", "command": "lease", "mode": "live", "run_id": "lease"},
                   {"kind": "result", "success": True, "mode": "live", "run_id": "lease"})
        self.assertEqual(self.invoke("--csv", self.csv), 1)
        self.assertIn("未找到任务", self.error)
        self.assertFalse(self.csv.exists())

    def test_mock_task_and_device_demo_logs(self):
        with redirect_stdout(StringIO()):
            self.assertEqual(run.main(["--mode", "mock", "--color", "red", "--target-ml", "20",
                                       "--log", str(self.log)]), 0)
            self.assertEqual(device.main(["--log", str(self.log), "demo", "--fast"]), 0)
        rows = summary.summarize([self.log])
        self.assertEqual({r.color: r.measured_ml for r in rows}, {"red": 20, "blue": 40})
        self.assertTrue(all(r.mode == "mock" and r.elapsed_s is not None for r in rows))
        judges = self.root / "judges.csv"
        judges.write_text(f"run_id,judge_ml\n{rows[0].run_id},40\n")
        self.assertEqual(self.invoke("--judge-csv", judges), 1)
        self.assertIn("模拟任务", self.error)

    def test_conflicting_records_and_invalid_measurements_fail(self):
        for records in ((START, RESULT, {**RESULT, "success": True}),
                        (START, {**RESULT, "mode": "mock"}),
                        (START, {**RESULT, "pour": {"measured_ml": float("inf")}})):
            with self.subTest(records=records):
                self.write(*records)
                self.assertEqual(self.invoke("--csv", self.csv), 1)
                self.assertFalse(self.csv.exists())

    def test_export_protects_original_and_escapes_spreadsheet_formulas(self):
        self.write(START, {**RESULT, "error": "=1+1"})
        original = self.log.read_bytes()
        self.assertEqual(self.invoke("--csv", self.log), 1)
        self.assertEqual(self.log.read_bytes(), original)
        self.assertEqual(self.invoke("--csv", self.csv), 0)
        self.assertIn("'=1+1", self.csv.read_text())
        self.assertEqual(self.invoke("--csv", self.csv), 1)
