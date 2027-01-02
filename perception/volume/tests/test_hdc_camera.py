"""End-to-end and unit tests for the HarmonyOS USB (hdc) camera bridge."""

import json
import struct
import tempfile
import threading
import unittest
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from perception.volume.hdc_camera import (
    HdcCameraClient,
    HdcCameraServer,
    _extract_exif_orientation,
    fetch_hdc_photo,
    strip_jpeg_exif,
)
from perception.volume.phone_camera import fetch_phone_photo
from perception.volume.result import Reading


def _make_fake_jpeg(*, orientation: int | None = None, model: bytes = b"HUAWEI nova 14\x00") -> bytes:
    """Build a syntactically valid minimal JPEG container with optional EXIF APP1."""
    out = bytearray(b"\xff\xd8")
    # Standard JFIF APP0
    app0 = b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    out.extend(b"\xff\xe0" + struct.pack(">H", len(app0) + 2) + app0)
    if orientation is not None:
        # Little-endian TIFF with 2 IFD0 entries: Model (0x0110) and Orientation (0x0112).
        num_entries = 2
        ifd_size = 2 + num_entries * 12 + 4
        model_offset = 8 + ifd_size
        tiff = bytearray(b"II" + struct.pack("<HI", 42, 8) + struct.pack("<H", num_entries))
        tiff.extend(struct.pack("<HHII", 0x0110, 2, len(model), model_offset))
        tiff.extend(struct.pack("<HHIHH", 0x0112, 3, 1, orientation, 0))
        tiff.extend(struct.pack("<I", 0))
        tiff.extend(model)
        payload = b"Exif\x00\x00" + bytes(tiff)
        out.extend(b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload)
    # Add a dummy COM comment marker too.
    comment = b"secret-camera-note"
    out.extend(b"\xff\xfe" + struct.pack(">H", len(comment) + 2) + comment)
    # Minimal DQT + SOS + scan data + EOI
    dqt = b"\x00" + bytes([16] * 64)
    out.extend(b"\xff\xdb" + struct.pack(">H", len(dqt) + 2) + dqt)
    out.extend(b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00FAKE_SCAN_DATA\xff\xd9")
    return bytes(out)


class StripExifTests(unittest.TestCase):
    def test_strips_camera_model_and_comment_for_upright_photo(self):
        raw = _make_fake_jpeg(orientation=1)
        self.assertIn(b"HUAWEI nova 14", raw)
        self.assertIn(b"secret-camera-note", raw)

        cleaned = strip_jpeg_exif(raw)
        self.assertTrue(cleaned.startswith(b"\xff\xd8\xff"))
        self.assertTrue(cleaned.endswith(b"FAKE_SCAN_DATA\xff\xd9"))
        self.assertNotIn(b"HUAWEI nova 14", cleaned)
        self.assertNotIn(b"secret-camera-note", cleaned)
        # Orientation=1 needs no APP1 at all.
        self.assertNotIn(b"Exif\x00\x00", cleaned)

    def test_preserves_non_upright_orientation_without_leaking_model(self):
        raw = _make_fake_jpeg(orientation=6)
        cleaned = strip_jpeg_exif(raw)
        self.assertNotIn(b"HUAWEI nova 14", cleaned)
        self.assertNotIn(b"secret-camera-note", cleaned)
        idx = cleaned.find(b"\xff\xe1")
        self.assertGreater(idx, 0)
        seg_len = struct.unpack(">H", cleaned[idx + 2 : idx + 4])[0]
        payload = cleaned[idx + 4 : idx + 2 + seg_len]
        self.assertEqual(_extract_exif_orientation(payload), 6)


class HdcCameraBridgeTests(unittest.TestCase):
    def _start_mock_phone_server(self, *, required_token: str | None = None):
        state = {
            "ready": True,
            "cameraIndex": 0,
            "cameraLabel": "0: Rear Main (Wide)",
            "profileIndex": 2,
            "width": 4000,
            "height": 3000,
            "macroSupported": True,
            "macroEnabled": False,
            "zoom": 1.0,
            "zoomMin": 0.6,
            "zoomMax": 10.0,
            "ev": 0.0,
            "focusMode": "locked",
            "focusState": "focused",
            "focusX": 0.48,
            "focusY": 0.52,
            "pitchTiltDeg": 0.8,
            "rollDeg": -0.2,
            "requests": [],
        }
        sample_jpeg = _make_fake_jpeg(orientation=1)

        class MockPhoneHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def _reply(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                state["requests"].append((parsed.path, {k: v[0] for k, v in qs.items()}))
                if required_token is not None and (qs.get("token") or [None])[0] != required_token:
                    self._reply(403, "application/json", b'{"error":"Forbidden: invalid or missing token"}')
                    return
                if parsed.path == "/status":
                    self._reply(200, "application/json", json.dumps(state).encode("utf-8"))
                    return
                if parsed.path == "/config":
                    if "macro" in qs:
                        state["macroEnabled"] = qs["macro"][0] == "1"
                    if "ev" in qs:
                        state["ev"] = float(qs["ev"][0])
                    if "camera" in qs:
                        state["cameraIndex"] = int(qs["camera"][0])
                    if "profile" in qs:
                        state["profileIndex"] = int(qs["profile"][0])
                    if "zoom" in qs:
                        z = float(qs["zoom"][0])
                        state["zoom"] = max(state["zoomMin"], min(state["zoomMax"], z))
                    if "focus_x" in qs:
                        state["focusX"] = float(qs["focus_x"][0])
                    if "focus_y" in qs:
                        state["focusY"] = float(qs["focus_y"][0])
                    if "focus_mode" in qs:
                        state["focusMode"] = qs["focus_mode"][0]
                    self._reply(200, "application/json", json.dumps(state).encode("utf-8"))
                    return
                if parsed.path == "/capture":
                    self._reply(200, "image/jpeg", sample_jpeg)
                    return
                self._reply(404, "text/plain", b"not found")

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockPhoneHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close(), t.join(timeout=2.0)))
        return port, state

    def test_end_to_end_usb_client_and_control_server(self):
        phone_port, phone_state = self._start_mock_phone_server()
        client = HdcCameraClient(local_port=phone_port, remote_port=phone_port, auto_forward=False)

        with HdcCameraServer(client, control_host="127.0.0.1", control_port=0) as srv:
            # 1. /status proxies phone Camera Kit status.
            with urllib.request.urlopen(f"{srv.control_url}/status", timeout=5) as r:
                status = json.loads(r.read().decode("utf-8"))
            self.assertTrue(status["connected"])
            self.assertEqual(status["transport"], "usb_hdc")
            self.assertEqual(status["width"], 4000)

            # 2. /config forwards lens, macro, and EV to phone.
            with urllib.request.urlopen(f"{srv.control_url}/config?camera=1&macro=1&ev=-0.5", timeout=5) as r:
                cfg = json.loads(r.read().decode("utf-8"))
            self.assertEqual(cfg["cameraIndex"], 1)
            self.assertTrue(cfg["macroEnabled"])
            self.assertAlmostEqual(cfg["ev"], -0.5)

            # 3. /capture is drop-in compatible with fetch_phone_photo() and strips EXIF losslessly.
            jpg = fetch_phone_photo(f"{srv.control_url}/capture", timeout=5)
            self.assertTrue(jpg.startswith(b"\xff\xd8\xff"))
            self.assertNotIn(b"HUAWEI nova 14", jpg)
            jpg2 = fetch_hdc_photo(control_url=f"{srv.control_url}/capture", timeout=5)
            self.assertEqual(jpg, jpg2)

            # 4. /read triggers automatic focus-stack fallback when initial single shot is unreadable.
            stacked_jpeg = _make_fake_jpeg(orientation=1)
            readings = iter([
                Reading("cv", "unreadable", reason="incomplete_scale"),
                Reading("cv", "ok", 18.3),
            ])
            with patch("perception.volume.read_volume", side_effect=lambda *a, **kw: next(readings)), \
                 patch("perception.volume.hdc_camera.fuse_focus_stack_jpeg", return_value=stacked_jpeg) as mock_fuse:
                with urllib.request.urlopen(f"{srv.control_url}/read", timeout=5) as r:
                    rec = json.loads(r.read().decode("utf-8"))
            self.assertEqual(rec["status"], "ok")
            self.assertEqual(rec["volume_ml"], 18.3)
            self.assertTrue(rec["used_focus_stack"])
            self.assertEqual(mock_fuse.call_count, 1)

            # Verify focus-stack issued top (y=0.34) and bottom (y=0.68) refocus captures.
            refocus_ys = [q.get("focus_y") for p, q in phone_state["requests"] if p == "/capture" and q.get("refocus") == "1"]
            self.assertEqual(refocus_ys, ["0.340", "0.680"])

            # 5. Empty cylinder (meniscus_not_visible) must NOT waste time focus-stacking.
            with patch("perception.volume.read_volume", return_value=Reading("cv", "unreadable", reason="meniscus_not_visible")), \
                 patch("perception.volume.hdc_camera.fuse_focus_stack_jpeg") as mock_fuse_empty:
                with urllib.request.urlopen(f"{srv.control_url}/read", timeout=5) as r:
                    rec_empty = json.loads(r.read().decode("utf-8"))
            self.assertEqual(rec_empty["status"], "unreadable")
            self.assertFalse(rec_empty["used_focus_stack"])
            self.assertEqual(mock_fuse_empty.call_count, 0)

    def test_capture_dir_saves_raw_and_stacked_images(self):
        phone_port, _ = self._start_mock_phone_server()
        client = HdcCameraClient(local_port=phone_port, remote_port=phone_port, auto_forward=False)

        with tempfile.TemporaryDirectory() as tmp:
            capture_dir = Path(tmp) / "captures"
            debug_dir = Path(tmp) / "debug"
            with HdcCameraServer(
                client,
                control_host="127.0.0.1",
                control_port=0,
                debug_dir=debug_dir,
                capture_dir=capture_dir,
            ) as srv:
                # 1. /capture saves raw EXIF-stripped JPEG.
                jpg = fetch_hdc_photo(control_url=f"{srv.control_url}/capture", timeout=5)
                saved = sorted(capture_dir.glob("capture_*.jpg"))
                self.assertEqual(len(saved), 1)
                self.assertEqual(saved[0].read_bytes(), jpg)

                # 2. Normal /read saves raw JPEG paired by timestamp with debug_image,
                #    without altering the /read JSON schema.
                with patch("perception.volume.read_volume", return_value=Reading("cv", "ok", 25.0)):
                    with urllib.request.urlopen(f"{srv.control_url}/read", timeout=5) as r:
                        rec = json.loads(r.read().decode("utf-8"))
                self.assertNotIn("capture_image", rec)
                dbg_path = Path(rec["debug_image"])
                ts = dbg_path.stem.removeprefix("cv_")
                cap_path = capture_dir / f"capture_{ts}.jpg"
                self.assertTrue(cap_path.is_file())
                self.assertEqual(cap_path.read_bytes(), jpg)

                # 3. Focus-stack fallback saves both initial raw shot and fused _stack shot,
                #    while keeping the /read JSON schema untouched.
                stacked_jpeg = _make_fake_jpeg(orientation=1) + b"STACKED"
                readings = iter([
                    Reading("cv", "unreadable", reason="incomplete_scale"),
                    Reading("cv", "ok", 19.4),
                ])
                with patch("perception.volume.read_volume", side_effect=lambda *a, **kw: next(readings)), \
                     patch("perception.volume.hdc_camera.fuse_focus_stack_jpeg", return_value=stacked_jpeg):
                    with urllib.request.urlopen(f"{srv.control_url}/read", timeout=5) as r:
                        rec_stack = json.loads(r.read().decode("utf-8"))
                self.assertTrue(rec_stack["used_focus_stack"])
                self.assertNotIn("capture_image", rec_stack)
                ts_stack = Path(rec_stack["debug_image"]).stem.removeprefix("cv_")
                initial_path = capture_dir / f"capture_{ts_stack}.jpg"
                stack_path = capture_dir / f"capture_{ts_stack}_stack.jpg"
                self.assertTrue(initial_path.is_file())
                self.assertTrue(stack_path.is_file())
                self.assertEqual(initial_path.read_bytes(), jpg)
                self.assertEqual(stack_path.read_bytes(), stacked_jpeg)

    def test_phone_token_authentication_for_wifi_and_usb(self):
        phone_port, phone_state = self._start_mock_phone_server(required_token="k7m3x9")

        bad_client = HdcCameraClient(
            host="127.0.0.1",
            local_port=phone_port,
            remote_port=phone_port,
            auto_forward=False,
            phone_token="wrong1",
        )
        with self.assertRaises(PermissionError):
            bad_client.status()

        good_client = HdcCameraClient(
            host="127.0.0.1",
            local_port=phone_port,
            remote_port=phone_port,
            auto_forward=False,
            phone_token="k7m3x9",
        )
        with HdcCameraServer(good_client, control_host="127.0.0.1", control_port=0) as srv:
            with urllib.request.urlopen(f"{srv.control_url}/status", timeout=5) as r:
                status = json.loads(r.read().decode("utf-8"))
            self.assertTrue(status["connected"])

            with urllib.request.urlopen(f"{srv.control_url}/config?zoom=1.5", timeout=5) as r:
                cfg = json.loads(r.read().decode("utf-8"))
            self.assertEqual(cfg["cameraIndex"], 0)

            jpg = fetch_hdc_photo(control_url=f"{srv.control_url}/capture", timeout=5)
            self.assertTrue(jpg.startswith(b"\xff\xd8\xff"))

            with patch("perception.volume.read_volume", return_value=Reading("cv", "ok", 31.2)):
                with urllib.request.urlopen(f"{srv.control_url}/read", timeout=5) as r:
                    rec = json.loads(r.read().decode("utf-8"))
            self.assertEqual((rec["status"], rec["volume_ml"]), ("ok", 31.2))
            self.assertNotIn("token", rec)

        authed_requests = [q.get("token") for _, q in phone_state["requests"][1:]]
        self.assertEqual(authed_requests, ["k7m3x9", "k7m3x9", "k7m3x9", "k7m3x9"])

    def test_wide_and_restore_preserves_focus_and_refocuses_on_restore(self):
        phone_port, phone_state = self._start_mock_phone_server()
        client = HdcCameraClient(local_port=phone_port, remote_port=phone_port, auto_forward=False)

        with tempfile.TemporaryDirectory() as tmp:
            capture_dir = Path(tmp) / "captures"
            with HdcCameraServer(client, control_host="127.0.0.1", control_port=0, capture_dir=capture_dir) as srv:
                # 1. Default /wide switches to zoom=0.6 + continuous AF and snapshots locked cam0 state.
                with urllib.request.urlopen(f"{srv.control_url}/wide", timeout=5) as r:
                    wide = json.loads(r.read().decode("utf-8"))
                self.assertEqual(wide["mode"], "wide")
                self.assertAlmostEqual(wide["zoom"], 0.6)
                self.assertEqual(wide["focusMode"], "continuous")

                # 2. Calling /wide again with a custom zoom updates zoom without overwriting saved cam0 state.
                with urllib.request.urlopen(f"{srv.control_url}/wide?zoom=0.85", timeout=5) as r:
                    wide2 = json.loads(r.read().decode("utf-8"))
                self.assertEqual(wide2["mode"], "wide")
                self.assertAlmostEqual(wide2["zoom"], 0.85)
                self.assertEqual(wide2["focusMode"], "continuous")

                # 3. /restore restores saved cam0 settings and triggers an internal refocus shot
                #    without saving that dummy frame into capture_dir.
                with urllib.request.urlopen(f"{srv.control_url}/restore", timeout=5) as r:
                    restored = json.loads(r.read().decode("utf-8"))
                self.assertEqual(restored["mode"], "read")
                self.assertTrue(restored["restored"])
                self.assertTrue(restored["refocused"])
                self.assertEqual(restored["cameraIndex"], 0)
                self.assertEqual(restored["profileIndex"], 2)
                self.assertAlmostEqual(restored["zoom"], 1.0)
                self.assertEqual(restored["focusMode"], "locked")
                self.assertAlmostEqual(restored["focusX"], 0.48)
                self.assertAlmostEqual(restored["focusY"], 0.52)
                self.assertEqual(list(capture_dir.glob("*.jpg")), [])

                refocus_calls = [
                    q for p, q in phone_state["requests"]
                    if p == "/capture" and q.get("refocus") == "1"
                ]
                self.assertEqual(len(refocus_calls), 1)
                self.assertEqual(refocus_calls[0]["focus_x"], "0.480")
                self.assertEqual(refocus_calls[0]["focus_y"], "0.520")
                self.assertEqual(refocus_calls[0]["quality"], "medium")

                # 4. Calling /restore when already in read mode is a safe no-op.
                with urllib.request.urlopen(f"{srv.control_url}/restore", timeout=5) as r:
                    noop = json.loads(r.read().decode("utf-8"))
                self.assertEqual(noop["mode"], "read")
                self.assertFalse(noop["restored"])
                self.assertFalse(noop["refocused"])

                # 5. If caller forgets /restore and directly hits /read, server auto-restores first.
                with urllib.request.urlopen(f"{srv.control_url}/wide", timeout=5) as r:
                    json.loads(r.read().decode("utf-8"))
                with patch("perception.volume.read_volume", return_value=Reading("cv", "ok", 22.5)):
                    with urllib.request.urlopen(f"{srv.control_url}/read", timeout=5) as r:
                        rec = json.loads(r.read().decode("utf-8"))
                self.assertEqual((rec["status"], rec["volume_ml"]), ("ok", 22.5))
                self.assertAlmostEqual(phone_state["zoom"], 1.0)
                self.assertEqual(phone_state["focusMode"], "locked")

    def test_hdc_forward_command_invocation(self):
        calls = []

        def fake_run(cmd, capture_output=True, text=True, timeout=8.0):
            calls.append(cmd)
            if cmd[1:3] == ["list", "targets"]:
                return SimpleNamespace(returncode=0, stdout="SN12345678\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="Forwardport result:OK\n", stderr="")

        client = HdcCameraClient(hdc_path="/fake/hdc.exe", local_port=8445, remote_port=8445, auto_forward=True)
        with patch("perception.volume.hdc_camera.subprocess.run", side_effect=fake_run):
            client.ensure_forward(force=True)
        self.assertEqual(calls[0], ["/fake/hdc.exe", "list", "targets"])
        self.assertEqual(calls[-1], ["/fake/hdc.exe", "fport", "tcp:8445", "tcp:8445"])


if __name__ == "__main__":
    unittest.main()
