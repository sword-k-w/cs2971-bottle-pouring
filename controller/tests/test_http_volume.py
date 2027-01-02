"""Local HTTP integration. The real bridge runs without a phone, hdc or CV packages."""

import json
import socket
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

from controller.adapters.mock import build_mock_controller
from controller.adapters.volume import HttpVolumeReader, _decode_response
from controller.adapters.volume import main as read_once
from controller.run import main as run_task
from controller.types import VolumeReading
from perception.volume.hdc_camera import HdcCameraServer
from perception.volume.result import Reading


class HttpVolumeTests(unittest.TestCase):
    def test_spill_capture_uses_same_bridge_options_and_rejects_bad_frames(self):
        camera = Mock()
        jpeg = b"\xff\xd8phone\xff\xd9"
        camera.capture.side_effect = [jpeg, jpeg + b"camera metadata", b"\xff\xd8truncated", RuntimeError("lost")]
        with HdcCameraServer(camera, control_port=0) as bridge:
            reader = HttpVolumeReader(bridge.control_url + "/read?focus_x=0.3")
            self.assertEqual(reader.capture(), jpeg)
            self.assertEqual(camera.capture.call_args.kwargs["focus_x"], .3)
            self.assertEqual(reader.capture(), jpeg + b"camera metadata")
            with self.assertRaisesRegex(ValueError, "invalid_phone_capture"):
                reader.capture()
            with self.assertRaisesRegex(ValueError, "phone_capture_failed"):
                reader.capture()

    def test_bridge_produces_one_fresh_sample_per_read(self) -> None:
        camera = Mock()
        camera.capture.return_value = b"photo"
        samples = [
            Reading("cv", "ok", 18.31), Reading("cv", "below_range"),
            Reading("cv", "above_range"), Reading("cv", "unreadable", reason="meniscus_not_visible"),
        ]
        with HdcCameraServer(camera, control_port=0) as bridge, \
                patch("perception.volume.read_volume", side_effect=samples):
            reader = HttpVolumeReader(bridge.control_url + "/read")
            self.assertEqual(reader.read(), VolumeReading("ok", 18.3))
            self.assertEqual(reader.read(), VolumeReading("below_range"))
            self.assertEqual(reader.read(), VolumeReading("above_range"))
            self.assertEqual(reader.read(), VolumeReading("unreadable", reason="meniscus_not_visible"))
        self.assertEqual(camera.capture.call_count, 4)
        camera.capture_focus_stack.assert_not_called()

    def test_single_read_uses_bridge_focus_fallback_and_preserves_http_error(self) -> None:
        camera = Mock()
        camera.capture.side_effect = [b"photo", RuntimeError("capture failed")]
        camera.capture_focus_stack.return_value = b"stack"
        samples = [Reading("cv", "unreadable", reason="blur"), Reading("cv", "ok", 41)]
        with HdcCameraServer(camera, control_port=0) as bridge, \
                patch("perception.volume.read_volume", side_effect=samples):
            args = ["--volume-url", bridge.control_url + "/read"]
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(read_once(args), 0)
                self.assertEqual(json.loads(output.getvalue())["volume_ml"], 41)
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(read_once(args), 1)
                error = json.loads(output.getvalue())
                self.assertEqual(error["reason"], "http_502: capture failed")
                self.assertIsNone(error["volume_ml"])
        self.assertEqual(camera.capture.call_count, 2)
        camera.capture_focus_stack.assert_called_once()

    def test_formal_restart_keeps_http_source(self) -> None:
        camera = Mock()
        camera.capture.side_effect = [ConnectionError("USB disconnected"), b"photo"]
        with TemporaryDirectory() as tmp, HdcCameraServer(camera, control_port=0) as bridge, \
                patch("perception.volume.read_volume", return_value=Reading("cv", "ok", 40)), \
                patch("controller.run.sleep") as wait, \
                patch("builtins.input", side_effect=["RESTART"]), \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            log = Path(tmp) / "tasks.jsonl"
            code = run_task(["--color", "blue", "--target-ml", "40", "--interactive",
                             "--scenario", "test", "--volume-url", bridge.control_url + "/read",
                             "--log", str(log)])
            first, second = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(code, 0)
        self.assertEqual(first["events"][-1]["state"], "ABORTED")
        self.assertEqual(first["error"], "http_503: USB disconnected")
        self.assertIsNone(first["reset"])
        self.assertNotEqual(first["session_id"], second["session_id"])
        self.assertTrue(second["success"])
        self.assertEqual(second["pour"]["attempts"], 1)
        self.assertEqual(first["volume_source"], "http")
        self.assertEqual(second["volume_source"], "http")
        self.assertEqual(camera.capture.call_count, 2)
        self.assertEqual(wait.call_args_list.count(call(2.0)), 2)

    def test_timeout_and_refused_connection_have_no_volume(self) -> None:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{listener.getsockname()[1]}/read"
            reader = HttpVolumeReader(url, timeout_s=0.1)
            # A bound but non-listening port may time out instead of refusing on macOS.
            with patch("http.client.HTTPConnection.connect", side_effect=ConnectionRefusedError):
                refused = reader.read()
            self.assertEqual(refused.status, "error")
            self.assertIsNone(refused.volume_ml)
            self.assertIn("bridge_unavailable", refused.reason or "")
            listener.listen()  # Accept the TCP handshake but send no HTTP response.
            self.assertEqual(reader.read(), VolumeReading("error", reason="read_timeout"))

    def test_malformed_body_or_non_success_status_never_produces_a_volume(self) -> None:
        for body in (b"", b"[]", b"not json", b"\xff", b'{"status":"ok","volume_ml":"40"}',
                     b'{"status":"error","reason":{}}', b'{"status":"ok","volume_ml":1e999}'):
            with self.subTest(body=body):
                self.assertEqual(_decode_response(200, body),
                                 VolumeReading("error", reason="invalid_read_response"))
        for status in (302, 404, 503):
            self.assertEqual(_decode_response(status, b'{"status":"ok","volume_ml":40}'),
                             VolumeReading("error", reason=f"http_{status}"))

    def test_invalid_configuration_rejected_before_start(self) -> None:
        for url in ("", "file:///read", "http://localhost:99999/read", "http://host/capture",
                    "http://" + "x" * 64 + "/read"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                HttpVolumeReader(url)
        for timeout in (0, -1, float("inf"), float("nan"), 1e200):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                HttpVolumeReader(timeout_s=timeout)
        with self.assertRaises(ValueError):
            build_mock_controller([], reader=HttpVolumeReader())
        for extra in (["--readings", "40", "--volume-url", "http://localhost/read"],
                      ["--read-timeout-s", "1"]):
            with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                run_task(["--color", "blue", "--target-ml", "40", *extra])
