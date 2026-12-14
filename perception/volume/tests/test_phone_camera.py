"""End-to-end tests for the HTTPS Chrome phone-camera bridge."""

import json
import ssl
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from perception.volume.phone_camera import PhoneCameraServer, fetch_phone_photo
from perception.volume.result import Reading


_FAKE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIFfake-phone-photo-bytes"


def _unverified_ssl_ctx():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


class PhoneCameraTests(unittest.TestCase):
    def test_https_end_to_end_capture_and_read(self):
        ctx = _unverified_ssl_ctx()
        with PhoneCameraServer(
            lan_ip="127.0.0.1",
            https_host="127.0.0.1",
            https_port=0,
            control_host="127.0.0.1",
            control_port=0,
            use_tls=True,
        ) as cam:
            # 1. Invalid / missing token is rejected with 403.
            base = f"https://127.0.0.1:{cam.https_port}"
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(f"{base}/?token=wrong", context=ctx, timeout=5)
            self.assertEqual(cm.exception.code, 403)

            # 2. Valid token serves the HTML page with rear camera & ImageCapture code.
            with urllib.request.urlopen(cam.phone_url, context=ctx, timeout=5) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("environment", html)
            self.assertIn("ImageCapture", html)
            self.assertIn("stripMetadata", html)

            # 3. Simulated Android Chrome client long-polling /next and POSTing JPEG to /upload.
            def fake_phone():
                with urllib.request.urlopen(f"{base}/next?token={cam.token}", context=ctx, timeout=5) as r:
                    data = json.loads(r.read().decode("utf-8"))
                req_id = data["request_id"]
                req = urllib.request.Request(
                    f"{base}/upload?token={cam.token}&request_id={req_id}",
                    data=_FAKE_JPEG,
                    headers={"Content-Type": "image/jpeg"},
                    method="POST",
                )
                with urllib.request.urlopen(req, context=ctx, timeout=5) as r:
                    self.assertEqual(r.status, 200)

            phone_thread = threading.Thread(target=fake_phone, daemon=True)
            phone_thread.start()

            # Trigger capture via localhost HTTP helper.
            photo = fetch_phone_photo(f"{cam.control_url}/capture", timeout=5)
            phone_thread.join(timeout=5)
            self.assertEqual(photo, _FAKE_JPEG)

            # 4. /status reports connected.
            with urllib.request.urlopen(f"{cam.control_url}/status", timeout=5) as r:
                status = json.loads(r.read().decode("utf-8"))
            self.assertTrue(status["connected"])

            # 5. /read captures and returns cv Reading JSON.
            phone_thread2 = threading.Thread(target=fake_phone, daemon=True)
            phone_thread2.start()
            with patch("perception.volume.read_volume", return_value=Reading("cv", "ok", 23.5)) as mock_rv:
                with urllib.request.urlopen(f"{cam.control_url}/read", timeout=5) as r:
                    record = json.loads(r.read().decode("utf-8"))
            phone_thread2.join(timeout=5)
            self.assertEqual(record["method"], "cv")
            self.assertEqual(record["status"], "ok")
            self.assertEqual(record["volume_ml"], 23.5)
            self.assertEqual(mock_rv.call_args.args[0], _FAKE_JPEG)

    def test_phone_error_and_non_jpeg_rejected(self):
        ctx = _unverified_ssl_ctx()
        with PhoneCameraServer(
            lan_ip="127.0.0.1",
            https_host="127.0.0.1",
            https_port=0,
            control_host="127.0.0.1",
            control_port=0,
            use_tls=True,
        ) as cam:
            base = f"https://127.0.0.1:{cam.https_port}"

            # Non-JPEG upload must be rejected with 415.
            bad_req = urllib.request.Request(
                f"{base}/upload?token={cam.token}&request_id=abc",
                data=b"not-a-jpeg",
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(bad_req, context=ctx, timeout=5)
            self.assertEqual(cm.exception.code, 415)

            # Phone reporting an error unblocks capture() immediately with RuntimeError.
            def fake_error_phone():
                with urllib.request.urlopen(f"{base}/next?token={cam.token}", context=ctx, timeout=5) as r:
                    req_id = json.loads(r.read().decode("utf-8"))["request_id"]
                req = urllib.request.Request(
                    f"{base}/error?token={cam.token}&request_id={req_id}",
                    data=b"Camera permission denied",
                    headers={"Content-Type": "text/plain"},
                    method="POST",
                )
                urllib.request.urlopen(req, context=ctx, timeout=5).read()

            t = threading.Thread(target=fake_error_phone, daemon=True)
            t.start()
            with self.assertRaises(RuntimeError) as cm:
                cam.capture(timeout=5)
            t.join(timeout=5)
            self.assertIn("Camera permission denied", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
