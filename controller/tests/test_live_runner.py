"""Run the live CLI through FakeX1 without a vendor SDK, hardware or network."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from controller.adapters.grasp import GraspAdapter
from controller.adapters.live import build_live_controller
from controller.live_runner import LiveBindings
from controller.live_status import LiveOutput
from controller.run import main
from controller.summary import summarize
from controller.tests.test_live import (
    LiveGrasp,
    LiveHoldMonitor,
    LiveReset,
    fake_fk,
    fake_ik,
    upright_round,
)
from controller.types import VolumeReading
from robot.tests.test_x1_runtime import FakeX1

EXAMPLE = Path(__file__).resolve().parents[1] / "live.example.json"


def fake_build(*args, **kwargs):
    return build_live_controller(*args, **kwargs, clock=lambda: 101.0, sleep_fn=lambda _: None)


class LiveRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / "logs" / "live.jsonl"
        self.site = Path(temp.name) / "site.json"
        self.config = json.loads(EXAMPLE.read_text())
        self.config["site_module"] = "local_x1"
        self.args = ["--color", "blue", "--target-ml", "40", "--mode", "live",
                     "--config", str(self.site), "--log", str(self.log)]
        self.connection = FakeX1(upright_round())
        self.stdout = StringIO()
        self.stderr = StringIO()
        self.bindings = LiveBindings(fake_fk, fake_ik, lambda d: GraspAdapter(LiveGrasp(d)),
                                     LiveHoldMonitor, LiveReset)
        self.module = SimpleNamespace(build_bindings=Mock(return_value=self.bindings))
        self.sdk = Mock(return_value=self.connection)
        self.load = Mock(return_value=self.module)
        self.read = Mock(return_value=VolumeReading("ok", 40))

    def invoke(self, *args):
        self.site.write_text(json.dumps(self.config))
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr), \
                patch("controller.live_runner.X1SdkConnection", self.sdk), \
                patch("controller.live_runner.import_module", self.load), \
                patch("controller.live_runner.build_live_controller", side_effect=fake_build), \
                patch("controller.adapters.volume.HttpVolumeReader.read", self.read):
            return main([*self.args, *args])

    def rows(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_offline_check_never_loads_site_or_connects(self):
        self.assertEqual(self.invoke("--check-config"), 0)
        self.config["site_module"] = None
        self.assertEqual(self.invoke("--check-config"), 0)
        self.assertIn("尚未配置", self.stdout.getvalue())
        with self.assertRaises(SystemExit):
            self.invoke()
        self.load.assert_not_called()
        self.sdk.assert_not_called()
        self.read.assert_not_called()
        self.assertFalse(self.log.exists())

    def test_flow_url_config_validation(self):
        from controller.live_runner import LiveConfig

        self.assertIsNone(LiveConfig.load(EXAMPLE).flow_url)
        del self.config["flow_url"]
        self.site.write_text(json.dumps(self.config))
        self.assertIsNone(LiveConfig.load(self.site).flow_url)
        self.config["flow_url"] = "http://127.0.0.1:8446/read"
        self.site.write_text(json.dumps(self.config))
        self.assertEqual(LiveConfig.load(self.site).flow_url, self.config["flow_url"])
        for bad in ("127.0.0.1:8446/read", "ftp://127.0.0.1:8446/read",
                    "http://127.0.0.1:0/read", "http://127.0.0.1:8446/volume",
                    "http://127.0.0.1:8446/read?x=1", "", 42):
            self.config["flow_url"] = bad
            self.site.write_text(json.dumps(self.config))
            with self.subTest(flow_url=bad), self.assertRaisesRegex(ValueError, "Invalid flow_url"):
                LiveConfig.load(self.site)

    @patch("controller.x1_site.sleep")
    def test_optional_flow_check_distinguishes_service_and_observation_failures(self, wait):
        from controller.x1_site import _confirm_no_flow
        from pouring.flow_alignment import FlowReading

        flow = Mock()
        flow.reset.side_effect = ConnectionRefusedError("offline")
        with self.assertRaisesRegex(ValueError, "flow_service_unavailable"):
            _confirm_no_flow(flow)
        flow.read.assert_not_called()
        wait.assert_not_called()

        flow.reset.side_effect = None
        flow.read.side_effect = TimeoutError("camera")
        with self.assertRaisesRegex(ValueError, "flow_service_unavailable"):
            _confirm_no_flow(flow)
        flow.read.side_effect = None
        flow.read.return_value = FlowReading("unreadable", reason="occlusion")
        with self.assertRaisesRegex(ValueError, "flow_reading_unreliable.*occlusion"):
            _confirm_no_flow(flow)

    @patch("controller.x1_site.sleep")
    def test_optional_flow_rereads_use_one_window(self, wait):
        from controller.x1_site import _confirm_no_flow
        from pouring.flow_alignment import FlowReading

        flow = Mock()
        flow.read.side_effect = [FlowReading("ok", confidence=.1), FlowReading("ok", confidence=.9)]
        self.assertTrue(_confirm_no_flow(flow))
        flow.reset.assert_called_once_with()
        wait.assert_called_once()
        self.assertEqual(flow.read.call_count, 2)

    def test_verified_warnings_require_explicit_adapter_entries(self):
        from controller.live_runner import LiveConfig

        self.assertEqual(LiveConfig.load(EXAMPLE).verified_warnings, ())
        for value in ("body", None, ["chassis"], [True]):
            self.config["verified_warnings"] = value
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.invoke("--check-config")
        self.config["verified_warnings"] = ["body"]
        self.assertEqual(self.invoke("--check-config"), 0)
        self.assertEqual(LiveConfig.load(self.site).verified_warnings, ("body",))
        self.sdk.assert_not_called()

    def test_check_bindings_loads_factories_only(self):
        factory = Mock(return_value=Mock())
        self.module.build_bindings.return_value = replace(self.bindings, pour_factory=factory)
        self.assertEqual(self.invoke("--check-bindings"), 0)
        factory.assert_called_once()
        self.sdk.assert_not_called()
        self.read.assert_not_called()
        self.assertFalse(self.log.exists())

    def test_site_can_report_preparation_before_task_and_progress_during_grasp(self):
        def build(task, progress):
            progress("prepared_pose")

            def grasp(devices):
                progress("pick bottle")
                return self.bindings.grasp_factory(devices)

            return replace(self.bindings, grasp_factory=grasp)

        self.module.build_bindings.side_effect = build
        self.assertEqual(self.invoke(), 0, self.stdout.getvalue())
        rows = self.rows()
        events = [(row["state"], row["progress"]) for row in rows if row["kind"] == "event"]
        self.assertEqual(events[:3], [("IDLE", None), ("IDLE", "prepared_pose"), ("INITIALIZING", None)])
        self.assertIn(("GRASPING", "pick bottle"), events)
        self.assertTrue(rows[-1]["success"])

    def test_pulse_only_module_is_assembled_before_connecting(self):
        self.load.return_value = SimpleNamespace(build_pulses=Mock())
        with patch("controller.x1_site.build_visual_bindings", side_effect=ValueError("incompatible_pose")) as assemble:
            self.assertEqual(self.invoke(), 1)
        assemble.assert_called_once()
        self.assertIs(assemble.call_args.args[-1], self.load.return_value.build_pulses)
        self.assertIn("incompatible_pose", self.rows()[-1]["runtime_error"])
        self.sdk.assert_not_called()
        self.read.assert_not_called()

    def test_visual_site_gets_test_scenario_for_preflight_and_live_run(self):
        self.load.return_value = SimpleNamespace(build_pulses=Mock())
        with patch("controller.x1_site.build_visual_bindings", return_value=self.bindings) as assemble:
            self.assertEqual(self.invoke("--scenario", "test", "--position", "right_far", "--check-bindings"), 0)
            self.sdk.assert_not_called()
            self.assertEqual(self.invoke("--scenario", "test", "--position", "right_far"), 0, self.stdout.getvalue())
        self.assertEqual([call.kwargs["scenario"] for call in assemble.call_args_list], ["test", "test"])
        self.assertTrue(all(call.kwargs["capture"] is None for call in assemble.call_args_list))
        self.read.assert_called()
        self.assertEqual([call.kwargs["expected_position"] for call in assemble.call_args_list],
                         ["right_far", "right_far"])
        self.assertEqual(self.rows()[0]["expected_position"], "right_far")

    def test_phone_capture_requires_explicit_spill_detection(self):
        self.load.return_value = SimpleNamespace(build_pulses=Mock())
        with patch("controller.x1_site.build_visual_bindings", return_value=self.bindings) as assemble, \
                patch("controller.adapters.volume.HttpVolumeReader.capture") as capture:
            self.assertEqual(self.invoke("--detect-spill"), 0, self.stdout.getvalue())
            self.assertIs(assemble.call_args.kwargs["capture"], capture)
            for manual in ("--manual-volume", "--manual-pour"):
                with self.assertRaises(SystemExit):
                    self.invoke("--detect-spill", manual)

    def test_manual_visual_preflight_does_not_construct_phone_client(self):
        self.load.return_value = SimpleNamespace(build_pulses=Mock())
        with patch("controller.x1_site.build_visual_bindings", return_value=self.bindings) as assemble, \
                patch("controller.run.HttpVolumeReader", side_effect=AssertionError("phone client")):
            self.assertEqual(self.invoke("--manual-pour", "--check-bindings"), 0)
        self.assertTrue(assemble.call_args.kwargs["manual_pour"])
        self.assertIn("采样跨度超限仅告警", self.stdout.getvalue())
        self.sdk.assert_not_called()

    def test_visual_assembly_enables_split_base_reads(self):
        from controller.live_runner import LiveConfig, _bindings
        from controller.types import Task

        config = replace(LiveConfig.load(EXAMPLE), site_module="local_x1")
        with patch("controller.live_runner.import_module",
                   return_value=SimpleNamespace(build_pulses=Mock())), \
                patch("controller.x1_site.build_visual_bindings", return_value=self.bindings):
            _, adapter = _bindings(config, Task(color="blue", target_ml=40), lambda msg: None,
                                   scenario="test", expected_position="right_far")
        self.assertTrue(adapter.split_base_reads)
        self.assertTrue(adapter.sync_warning_only)

    def test_operator_volume_uses_current_total_and_logs_source_without_phone(self):
        with patch("controller.run.HttpVolumeReader", side_effect=AssertionError("phone client")), \
                patch("builtins.input", side_effect=["", "oops", "NaN", "-1", "inf", "28.5", "40"]) as prompt:
            self.assertEqual(self.invoke("--manual-volume", "--check-bindings"), 0)
            prompt.assert_not_called()
            self.sdk.assert_not_called()
            self.assertEqual(self.invoke("--manual-volume", "--scenario", "test"), 0, self.stdout.getvalue())
        self.assertEqual(prompt.call_count, 7)
        self.assertIn("当前总量", prompt.call_args.args[0])
        rows = self.rows()
        self.assertEqual(rows[0]["volume_source"], "operator")
        readings = [r for r in rows if r["kind"] == "reading"]
        self.assertEqual([r["volume_ml"] for r in readings], [28.5, 40])
        self.assertTrue(all(r["volume_source"] == "operator" for r in readings))
        self.assertEqual(rows[-1]["volume_source"], "operator")
        self.assertTrue(rows[-1]["goal_reached"])
        self.assertFalse(rows[-1]["manual_pour"])
        self.assertEqual(rows[-1]["pour"]["attempts"], 2)

    def test_operator_read_abort_skips_rereads_and_return(self):
        with patch("builtins.input", return_value="ABORT") as prompt:
            self.assertEqual(self.invoke("--manual-volume"), 1)
        prompt.assert_called_once()
        result = self.rows()[-1]
        self.assertEqual(result["failed_at"], "POURING")
        self.assertEqual(result["events"][-1]["state"], "ABORTED")
        self.assertIsNone(result["reset"])
        self.assertFalse(result["success"])
        self.read.assert_not_called()

    def test_manual_volume_conflicts_rejected_before_connecting(self):
        for extra in (["--manual-pour"], ["--readings", "40"], ["--volume-url", "http://phone/read"],
                      ["--read-timeout-s", "2"], ["--mode", "mock"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.invoke("--manual-volume", *extra)
        self.sdk.assert_not_called()

    def test_visual_fresh_sequential_reads_do_not_interrupt_grasp(self):
        self.load.return_value = SimpleNamespace(build_pulses=Mock())
        self.connection.round_data["odom"]["received"] = 100.614  # start at 99.980
        with patch("controller.x1_site.build_visual_bindings", return_value=self.bindings):
            self.assertEqual(self.invoke("--scenario", "test"), 0, self.stdout.getvalue())
        samples = [r for r in self.rows() if r["kind"] == "sample"]
        self.assertIn("sample span 0.634s exceeds 0.5s tolerance", samples[0]["warnings"])
        self.assertFalse(samples[0]["rejections"])
        self.assertTrue(self.rows()[-1]["success"])

    def test_visual_rejects_stale_status_even_with_fresh_joints(self):
        self.load.return_value = SimpleNamespace(build_pulses=Mock())
        self.connection.round_data["start"].update(start=98.98, received=98.99)
        with patch("controller.x1_site.build_visual_bindings", return_value=self.bindings):
            self.assertEqual(self.invoke("--scenario", "test"), 1)
        self.assertNotIn("acquire", self.connection.calls)
        self.assertIn("stale_sample", self.rows()[-1]["runtime_error"])

    def test_visual_skew_cannot_hide_emergency_stop(self):
        self.load.return_value = SimpleNamespace(build_pulses=Mock())
        self.connection.round_data["odom"]["received"] = 100.614
        self.connection.round_data["start"]["msg"]["safety"]["emergency_stop_active"] = True
        with patch("controller.x1_site.build_visual_bindings", return_value=self.bindings):
            self.assertEqual(self.invoke("--scenario", "test"), 1)
        self.assertNotIn("acquire", self.connection.calls)
        self.assertEqual(self.rows()[-2]["feedback"]["health"], "FAULT")

    def test_custom_site_cannot_silently_run_automatic_pour(self):
        self.assertEqual(self.invoke("--manual-pour"), 1)
        self.assertIn("--manual-pour", self.rows()[-1]["runtime_error"])
        self.sdk.assert_not_called()
        self.read.assert_not_called()

    def test_custom_site_cannot_silently_ignore_a_requested_slot(self):
        with self.assertRaises(SystemExit):
            self.invoke("--position", "right_far", "--check-bindings")
        self.assertIn("--position", self.stderr.getvalue())
        self.sdk.assert_not_called()

    def test_invalid_settings_fail_before_site_import(self):
        for changes, extra in (
            ({"console_port": -1}, []), ({"server": "http://device:1234"}, []),
            ({"status_interval_s": 0}, []), ({"max_attempts": True}, []),
            ({"volume_url": "not-http"}, []), ({"supervision": {}}, []),
            ({"unexpected": True}, []), ({}, ["--gpt"]), ({}, ["--readings", "40"]),
            ({}, ["--target-ml", "51"]), ({}, ["--mode", "mock"]),
        ):
            with self.subTest(changes=changes, extra=extra), patch.dict(self.config, changes), \
                    self.assertRaises(SystemExit) as exc:
                self.invoke(*extra)
            self.assertEqual(exc.exception.code, 2)
        self.sdk.assert_not_called()
        self.load.assert_not_called()
        self.assertFalse(self.log.exists())

    def test_missing_bindings_never_acquire_or_fall_back_to_mock(self):
        self.module.build_bindings.return_value = None
        self.assertEqual(self.invoke(), 1)
        self.sdk.assert_not_called()
        self.assertIn("LiveBindings", self.rows()[-1]["runtime_error"])

    def test_invalid_pour_factory_stops_before_connection(self):
        factory = Mock(return_value=None)
        self.module.build_bindings.return_value = replace(self.bindings, pour_factory=factory)
        self.assertEqual(self.invoke(), 1)
        factory.assert_called_once()
        config, _ = factory.call_args.args
        self.assertEqual(config.max_attempts, self.config["max_attempts"])
        self.assertEqual(config.settle_s, self.config["settle_s"])
        self.assertFalse(config.retry_read_errors)
        self.assertIn("Invalid pour controller", self.rows()[-1]["runtime_error"])
        self.assertFalse(self.connection.calls)
        self.read.assert_not_called()

    def test_full_task_logs_device_feedback_and_distinguishes_rereads(self):
        self.read.side_effect = [VolumeReading("ok", 28), VolumeReading("unreadable"),
                                 VolumeReading("ok", 40)]
        self.assertEqual(self.invoke(), 0, self.stdout.getvalue())
        self.load.assert_called_once_with("local_x1")
        self.sdk.assert_called_once_with(self.config["server"], console_port=8088)
        self.assertEqual(self.connection.calls[-2:], ["release", "close"])
        rows = self.rows()
        self.assertEqual(len({r["run_id"] for r in rows}), 1)
        self.assertTrue(all(r["mode"] == "live" for r in rows))
        samples = [r for r in rows if r["kind"] == "sample"]
        self.assertTrue(samples[0]["status"]["lease_active"])
        self.assertIsNotNone(samples[0]["status"]["heartbeat_age_s"])
        self.assertEqual(samples[0]["feedback"]["grippers"]["left"]["contact"], "UNKNOWN")
        self.assertFalse(samples[-1]["status"]["connected"])
        self.assertEqual([r["volume_ml"] for r in rows if r["kind"] == "reading"], [28, None, 40])
        self.assertEqual(rows[-1]["kind"], "result")
        self.assertTrue(rows[-1]["success"])
        self.assertEqual(rows[-1]["pour"]["attempts"], 2)
        self.assertIn("pour attempt=2", self.stdout.getvalue())
        self.assertIn("40 / 40 mL", self.stdout.getvalue())

    def test_idle_alert_uses_cached_status_and_matches_log(self):
        notified = Event()
        original = LiveOutput.idle

        def inspect(output, runtime, message):
            before = self.connection.calls.copy()
            original(output, runtime, message)
            if runtime.status.device == "left_gripper":
                self.assertEqual(self.connection.calls, before)
                notified.set()

        self.connection.command_hook.side_effect = lambda *args: self.assertTrue(notified.wait(2))
        with patch.object(LiveOutput, "idle", inspect):
            self.assertEqual(self.invoke("--warn-s", "0.05"), 0, self.stdout.getvalue())
        message = next(r["message_text"] for r in self.rows()
                       if r["kind"] == "idle" and "设备=left_gripper" in r["message_text"])
        self.assertIn("未收到新的步骤报告", message)
        self.assertIn("执行状态=EXECUTING 最近反馈=#", message)
        self.assertIn(message, self.stdout.getvalue())

    def test_periodic_snapshot_during_action_uses_cached_feedback(self):
        self.config["status_interval_s"] = .01
        sampled = Event()
        original = LiveOutput.sample

        def inspect(output, runtime, log):
            before = self.connection.calls.count("read_state")
            original(output, runtime, log)
            if runtime.status.device == "left_gripper" and not sampled.is_set():
                self.assertEqual(self.connection.calls.count("read_state"), before)
                sampled.set()

        def wait_for_sample(*args):
            self.assertTrue(sampled.wait(1))

        self.connection.command_hook.side_effect = wait_for_sample
        with patch.object(LiveOutput, "sample", inspect):
            self.assertEqual(self.invoke(), 0, self.stdout.getvalue())
        self.assertTrue(sampled.is_set())
        self.assertTrue(any(r["status"]["device"] == "left_gripper" and r["status"]["request_id"]
                            for r in self.rows() if r["kind"] == "sample"))

    def test_explicit_device_fault_never_acquires(self):
        self.connection.round_data["start"]["msg"]["safety"]["emergency_stop_active"] = True
        self.assertEqual(self.invoke(), 1)
        self.assertNotIn("acquire", self.connection.calls)
        self.assertIn("emergency_stop_active", self.rows()[-2]["warnings"])
        self.assertEqual(self.rows()[-2]["feedback"]["health"], "FAULT")
        self.assertIn("unverified_feedback", self.rows()[-1]["runtime_error"])

    def test_disconnect_keeps_original_error_and_unconfirmed_stop(self):
        self.read.return_value = VolumeReading("error", reason="camera_disconnected")
        self.assertEqual(self.invoke("--scenario", "test"), 1)
        self.read.assert_called_once()
        result = self.rows()[-1]
        self.assertFalse(result["success"])
        self.assertFalse(result["stop"]["confirmed"])
        self.assertIn("StopUnconfirmed", result["runtime_error"])
        self.assertEqual(result["failed_at"], "POURING")
        self.assertEqual(result["error"], "camera_disconnected")
        self.assertEqual(self.connection.calls.count("acquire"), 1)
        self.assertEqual(self.connection.calls[-2:], ["release", "close"])

    def test_route_failure_keeps_step_and_distinct_stop_evidence(self):
        def bind(config, task, progress, **options):
            def fail(devices):
                progress("pick color=red")
                progress("prepare_move")
                progress("to_tray_2")
                progress("阶段 1 反馈中断，已发零速。")
                options["route_log"]({"route": "to_tray_2", "stopped": True, "released": True})
                raise RuntimeError("控制台 rpc HTTP 502")

            return replace(self.bindings, grasp_factory=fail), config.adapter

        with patch("controller.live_runner._bindings", side_effect=bind):
            self.assertEqual(self.invoke(), 1)
        row = self.rows()[-1]
        self.assertEqual((row["failed_at"], row["failed_step"]), ("GRASPING", "to_tray_2"))
        self.assertTrue(row["route_stopped"] and row["route_released"])
        self.assertFalse(row["stop"]["confirmed"])
        self.assertEqual(row["stop"]["request_status"], "sent")
        for text in ("持瓶去程", "路线底盘停稳=已确认", "路线控制权释放=已确认",
                     "整机停止请求=已发送", "整机停稳未确认", "控制台 rpc HTTP 502"):
            self.assertIn(text, self.stdout.getvalue())
        summary, = summarize([self.log])
        self.assertEqual(summary.failed_step, "to_tray_2")
        self.assertTrue(summary.route_stopped and summary.route_released)
        self.assertFalse(summary.stop_confirmed)

    def test_release_error_does_not_erase_completed_task(self):
        self.connection.release_hook.side_effect = OSError("release failed")
        self.assertEqual(self.invoke(), 1)
        result = self.rows()[-1]
        self.assertEqual(self.connection.calls[-1], "close")
        self.assertFalse(result["success"])
        self.assertTrue(result["completed"])
        self.assertTrue(result["goal_reached"])
        self.assertIn("release failed", result["runtime_error"])

    def test_summary_tracks_success_and_disconnect_in_one_live_log(self):
        self.assertEqual(self.invoke(), 0)
        self.read.return_value = VolumeReading("error", reason="camera_disconnected")
        self.assertEqual(self.invoke("--scenario", "test"), 1)
        runs = {row.scenario: row for row in summarize([self.log])}
        self.assertEqual(set(runs), {"experiment", "test"})
        success, failure = runs["experiment"], runs["test"]
        self.assertTrue(success.completed)
        self.assertEqual(success.measured_ml, 40)
        self.assertIsNone(success.judge_ml)
        self.assertFalse(failure.completed)
        self.assertIsNone(failure.relative_error_pct)
        self.assertEqual(failure.failed_at, "POURING")
        self.assertEqual(failure.stop_reason, "camera_disconnected")
        self.assertFalse(failure.stop_confirmed)
        self.assertIn("StopUnconfirmed", failure.runtime_error)

    def test_connect_failure_and_keyboard_interrupt_log_distinct_runs(self):
        self.connection.connect_hook.side_effect = [OSError("offline"), KeyboardInterrupt()]
        for _ in range(2):
            self.assertEqual(self.invoke(), 1)
        results = [r for r in self.rows() if r["kind"] == "result"]
        self.assertNotEqual(results[0]["run_id"], results[1]["run_id"])
        self.assertIn("offline", results[0]["runtime_error"])
        self.assertIn("KeyboardInterrupt", results[1]["runtime_error"])
        self.assertEqual(self.connection.calls, ["connect", "close"] * 2)

    def test_no_control_when_log_cannot_be_opened(self):
        self.log.mkdir(parents=True)
        self.assertEqual(self.invoke(), 1)
        self.sdk.assert_not_called()
        self.assertIn("无法写入", self.stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
