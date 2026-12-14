"""Self-hosted HTTPS camera bridge for capturing cylinder photos from Android Chrome.

No phone APK or third-party Python packages required (standard library + openssl).
Run from the repository root:
    python -m perception.volume.phone_camera

Then open the printed https://<laptop-ip>:8443/?token=... URL in Android Chrome.
Trigger captures from another terminal or robot script:
    curl -o shot.jpg http://127.0.0.1:8444/capture
    curl http://127.0.0.1:8444/read
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


_MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety limit
_LONG_POLL_SECONDS = 20.0


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>Cylinder Camera Bridge</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 12px; background: #111; color: #eee;
    font-family: system-ui, -apple-system, sans-serif;
  }
  .bar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    margin-bottom: 10px;
  }
  select, button {
    font-size: 14px; padding: 8px 10px; border-radius: 6px;
    border: 1px solid #444; background: #222; color: #eee;
  }
  button { background: #1f6feb; border-color: #388bfd; font-weight: 600; }
  button:active { opacity: 0.8; }
  #status {
    padding: 8px 10px; border-radius: 6px; background: #1c2128;
    font-size: 13px; margin-bottom: 10px; border-left: 4px solid #888;
  }
  #status.ready { border-left-color: #3fb950; }
  #status.busy { border-left-color: #d29922; }
  #status.err { border-left-color: #f85149; }
  video {
    width: 100%; max-height: 70vh; background: #000;
    border-radius: 8px; object-fit: contain; display: block;
  }
  #info { margin-top: 8px; font-size: 12px; color: #aaa; }
</style>
</head>
<body>
  <div id="status">Starting rear camera...</div>
  <div class="bar">
    <select id="cameraSelect" aria-label="Camera lens"></select>
    <select id="resSelect" aria-label="Photo resolution">
      <option value="balanced" selected>Balanced (~4 MP, fast)</option>
      <option value="max">Max sensor resolution</option>
      <option value="fast">Fast (~1080p)</option>
    </select>
    <button id="testBtn" type="button">Test Shot</button>
  </div>
  <video id="preview" autoplay playsinline muted></video>
  <div id="info">Keep this tab open in the foreground. Close tab to turn camera off.</div>

<script>
(() => {
  const params = new URLSearchParams(window.location.search);
  const token = params.get("token") || "";
  const video = document.getElementById("preview");
  const cameraSelect = document.getElementById("cameraSelect");
  const resSelect = document.getElementById("resSelect");
  const statusEl = document.getElementById("status");
  const infoEl = document.getElementById("info");
  const testBtn = document.getElementById("testBtn");

  let currentStream = null;
  let imageCapture = null;
  let photoCaps = null;
  let wakeLock = null;
  let running = true;
  let capturing = false;

  function setStatus(text, cls) {
    statusEl.textContent = text;
    statusEl.className = cls || "";
  }

  async function requestWakeLock() {
    if (!("wakeLock" in navigator)) return;
    try {
      wakeLock = await navigator.wakeLock.request("screen");
    } catch (_) {}
  }

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") requestWakeLock();
  });

  function stopStream() {
    if (currentStream) {
      currentStream.getTracks().forEach(t => t.stop());
      currentStream = null;
    }
    imageCapture = null;
    photoCaps = null;
  }

  async function populateCameras(activeDeviceId) {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter(d => d.kind === "videoinput");
    cameraSelect.innerHTML = "";
    cams.forEach((cam, idx) => {
      const opt = document.createElement("option");
      opt.value = cam.deviceId;
      opt.textContent = cam.label || `Camera ${idx + 1}`;
      if (cam.deviceId === activeDeviceId) opt.selected = true;
      cameraSelect.appendChild(opt);
    });
  }

  async function startCamera(deviceId) {
    stopStream();
    setStatus("Opening rear camera...", "busy");
    const attempts = deviceId
      ? [{ video: { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false }]
      : [
          { video: { facingMode: { exact: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false },
          { video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false },
          { video: true, audio: false },
        ];
    let lastErr = null;
    for (const constraints of attempts) {
      try {
        currentStream = await navigator.mediaDevices.getUserMedia(constraints);
        break;
      } catch (err) {
        lastErr = err;
      }
    }
    if (!currentStream) {
      setStatus("Camera error: " + (lastErr ? lastErr.message : "unavailable"), "err");
      throw lastErr || new Error("No camera available");
    }
    video.srcObject = currentStream;
    await video.play();
    const track = currentStream.getVideoTracks()[0];
    const settings = track.getSettings ? track.getSettings() : {};
    await populateCameras(settings.deviceId);

    if (typeof ImageCapture !== "undefined") {
      try {
        imageCapture = new ImageCapture(track);
        photoCaps = await imageCapture.getPhotoCapabilities();
      } catch (_) {
        photoCaps = null;
      }
    }
    await requestWakeLock();
    const resText = photoCaps && photoCaps.imageWidth
      ? `still up to ${photoCaps.imageWidth.max}x${photoCaps.imageHeight.max}`
      : `video ${video.videoWidth}x${video.videoHeight}`;
    infoEl.textContent = `Active: ${track.label || "rear camera"} (${resText}). Close tab to stop.`;
    setStatus("Connected & ready — waiting for capture trigger", "ready");
  }

  function buildPhotoSettings() {
    if (!photoCaps || !photoCaps.imageWidth || !photoCaps.imageHeight) return undefined;
    const mode = resSelect.value;
    const wMin = photoCaps.imageWidth.min, wMax = photoCaps.imageWidth.max;
    const hMin = photoCaps.imageHeight.min, hMax = photoCaps.imageHeight.max;
    if (mode === "max") return { imageWidth: wMax, imageHeight: hMax };
    const targetLong = mode === "fast" ? 1920 : 2560;
    const maxLong = Math.max(wMax, hMax);
    const scale = Math.min(1.0, targetLong / Math.max(1, maxLong));
    const w = Math.max(wMin, Math.min(wMax, Math.round(wMax * scale)));
    const h = Math.max(hMin, Math.min(hMax, Math.round(hMax * scale)));
    return { imageWidth: w, imageHeight: h };
  }

  async function stripMetadata(blob) {
    // Re-encode via canvas so EXIF (phone model, camera params, timestamps) never leaves the phone,
    // while applying EXIF orientation so the JPEG pixels are stored upright.
    const canvas = document.createElement("canvas");
    if (typeof createImageBitmap === "function") {
      let bitmap;
      try {
        bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
      } catch (_) {
        bitmap = await createImageBitmap(blob);
      }
      try {
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
        canvas.getContext("2d").drawImage(bitmap, 0, 0);
      } finally {
        if (bitmap && typeof bitmap.close === "function") bitmap.close();
      }
    } else {
      const url = URL.createObjectURL(blob);
      try {
        const img = await new Promise((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error("Image decode failed"));
          el.src = url;
        });
        canvas.width = img.naturalWidth || img.width;
        canvas.height = img.naturalHeight || img.height;
        canvas.getContext("2d").drawImage(img, 0, 0);
      } finally {
        URL.revokeObjectURL(url);
      }
    }
    return await new Promise((resolve, reject) => {
      canvas.toBlob(b => (b ? resolve(b) : reject(new Error("Metadata strip encode failed"))), "image/jpeg", 0.95);
    });
  }

  async function captureJpegBlob() {
    if (imageCapture) {
      const settings = buildPhotoSettings();
      let rawBlob = null;
      try {
        rawBlob = settings ? await imageCapture.takePhoto(settings) : await imageCapture.takePhoto();
      } catch (_) {
        try {
          rawBlob = await imageCapture.takePhoto();
        } catch (_) {}
      }
      if (rawBlob) return await stripMetadata(rawBlob);
    }
    // Fallback: grab full video frame via canvas at high JPEG quality (already metadata-free).
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 1280;
    canvas.height = video.videoHeight || 720;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    return await new Promise((resolve, reject) => {
      canvas.toBlob(b => (b ? resolve(b) : reject(new Error("Canvas JPEG encode failed"))), "image/jpeg", 0.95);
    });
  }

  async function handleCaptureRequest(requestId) {
    capturing = true;
    const t0 = performance.now();
    setStatus("Capturing high-res photo...", "busy");
    try {
      const blob = await captureJpegBlob();
      const resp = await fetch(`/upload?token=${encodeURIComponent(token)}&request_id=${encodeURIComponent(requestId)}`, {
        method: "POST",
        headers: { "Content-Type": "image/jpeg" },
        body: blob,
      });
      if (!resp.ok) throw new Error(`Upload HTTP ${resp.status}`);
      const ms = Math.round(performance.now() - t0);
      const kb = Math.round(blob.size / 1024);
      setStatus(`Ready — last shot ${kb} KB (${ms} ms)`, "ready");
    } catch (err) {
      setStatus("Capture failed: " + err.message, "err");
      try {
        await fetch(`/error?token=${encodeURIComponent(token)}&request_id=${encodeURIComponent(requestId)}`, {
          method: "POST",
          headers: { "Content-Type": "text/plain" },
          body: String(err.message || err),
        });
      } catch (_) {}
    } finally {
      capturing = false;
    }
  }

  async function pollLoop() {
    let backoff = 400;
    while (running) {
      try {
        const resp = await fetch(`/next?token=${encodeURIComponent(token)}`, { cache: "no-store" });
        backoff = 400;
        if (resp.status === 204) continue;
        if (resp.status === 403) {
          setStatus("Invalid session token. Reload URL from terminal.", "err");
          break;
        }
        if (!resp.ok) throw new Error(`Poll HTTP ${resp.status}`);
        const data = await resp.json();
        if (data && data.request_id) {
          await handleCaptureRequest(data.request_id);
        }
      } catch (err) {
        if (!capturing) setStatus("Reconnecting to laptop...", "err");
        await new Promise(r => setTimeout(r, backoff));
        backoff = Math.min(2000, Math.round(backoff * 1.5));
      }
    }
  }

  cameraSelect.addEventListener("change", () => {
    startCamera(cameraSelect.value).catch(() => {});
  });

  testBtn.addEventListener("click", async () => {
    if (capturing) return;
    const t0 = performance.now();
    setStatus("Taking local test shot...", "busy");
    try {
      const blob = await captureJpegBlob();
      const ms = Math.round(performance.now() - t0);
      setStatus(`Test shot OK: ${Math.round(blob.size / 1024)} KB in ${ms} ms`, "ready");
    } catch (err) {
      setStatus("Test shot error: " + err.message, "err");
    }
  });

  window.addEventListener("beforeunload", () => {
    running = false;
    stopStream();
  });

  startCamera(null).then(() => pollLoop()).catch(() => {});
})();
</script>
</body>
</html>
"""


def detect_lan_ip() -> str:
    """Best-effort detection of the laptop's active IPv4 LAN address (Wi-Fi or hotspot)."""
    for target in (("8.8.8.8", 80), ("192.168.1.1", 80), ("10.255.255.255", 1)):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(target)
                ip = sock.getsockname()[0]
                if ip and not ip.startswith("127."):
                    return ip
        except OSError:
            continue
    return "127.0.0.1"


def _generate_self_signed_cert(cert_dir: Path, lan_ip: str) -> tuple[Path, Path]:
    """Generate a temporary self-signed TLS certificate with SAN for lan_ip and localhost."""
    if shutil.which("openssl") is None:
        raise RuntimeError("openssl is required to generate the local HTTPS certificate.")
    cert_path = cert_dir / "cert.pem"
    key_path = cert_dir / "key.pem"
    san = f"IP:{lan_ip},IP:127.0.0.1,DNS:localhost" if lan_ip != "127.0.0.1" else "IP:127.0.0.1,DNS:localhost"
    cmd = [
        "openssl", "req", "-x509", "-newkey", "rsa:2048",
        "-keyout", str(key_path),
        "-out", str(cert_path),
        "-sha256", "-days", "7", "-nodes",
        "-subj", "/CN=CylinderCameraBridge",
        "-addext", f"subjectAltName={san}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"openssl failed to generate self-signed certificate: {proc.stderr.strip()}")
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass
    return cert_path, key_path


class PhoneCameraServer:
    """In-process + localhost-HTTP camera bridge for Android Chrome.

    Example:
        with PhoneCameraServer() as cam:
            print("Open in Android Chrome:", cam.phone_url)
            input("Press Enter once phone shows Connected...")
            photo_bytes = cam.capture()
            reading = read_volume(photo_bytes, "cv")
    """

    def __init__(
        self,
        *,
        lan_ip: str | None = None,
        https_host: str = "0.0.0.0",
        https_port: int = 8443,
        control_host: str = "127.0.0.1",
        control_port: int = 8444,
        token: str | None = None,
        use_tls: bool = True,
        debug_dir: Path | None = None,
    ) -> None:
        self.lan_ip = lan_ip or detect_lan_ip()
        self.https_host = https_host
        self.https_port = https_port
        self.control_host = control_host
        self.control_port = control_port
        self.token = token or secrets.token_urlsafe(18)
        self.use_tls = use_tls
        self.debug_dir = Path(debug_dir) if debug_dir is not None else None

        self._temp_dir: tempfile.TemporaryDirectory | None = None
        self._https_server: ThreadingHTTPServer | None = None
        self._control_server: ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []

        self._capture_lock = threading.Lock()
        self._cond = threading.Condition()
        self._closed = False
        self._active_polls = 0
        self._last_seen: float | None = None
        self._pending_request_id: str | None = None
        self._dispatched_request_id: str | None = None
        self._result_event: threading.Event | None = None
        self._result_bytes: bytes | None = None
        self._result_error: str | None = None

    @property
    def phone_url(self) -> str:
        scheme = "https" if self.use_tls else "http"
        return f"{scheme}://{self.lan_ip}:{self.https_port}/?token={self.token}"

    @property
    def control_url(self) -> str:
        return f"http://{self.control_host}:{self.control_port}"

    def status(self) -> dict:
        with self._cond:
            now = time.monotonic()
            last_ago = None if self._last_seen is None else round(now - self._last_seen, 2)
            connected = self._active_polls > 0 or (last_ago is not None and last_ago < _LONG_POLL_SECONDS + 5.0)
        return {
            "connected": connected,
            "active_polls": self._active_polls,
            "last_seen_s_ago": last_ago,
            "phone_url": self.phone_url,
        }

    def _valid_token(self, provided: str) -> bool:
        return bool(provided) and hmac.compare_digest(provided, self.token)

    def _wait_for_request(self, timeout: float = _LONG_POLL_SECONDS) -> str | None:
        deadline = time.monotonic() + timeout
        with self._cond:
            self._active_polls += 1
            self._last_seen = time.monotonic()
            try:
                while not self._closed:
                    if (
                        self._pending_request_id is not None
                        and self._pending_request_id != self._dispatched_request_id
                    ):
                        req_id = self._pending_request_id
                        self._dispatched_request_id = req_id
                        self._last_seen = time.monotonic()
                        return req_id
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._last_seen = time.monotonic()
                        return None
                    self._cond.wait(timeout=remaining)
                return None
            finally:
                self._active_polls -= 1

    def _complete_upload(self, request_id: str, data: bytes) -> bool:
        with self._cond:
            self._last_seen = time.monotonic()
            if request_id != self._pending_request_id or self._result_event is None:
                return False
            self._result_bytes = data
            self._result_error = None
            self._pending_request_id = None
            self._dispatched_request_id = None
            self._result_event.set()
            return True

    def _complete_error(self, request_id: str, message: str) -> bool:
        with self._cond:
            self._last_seen = time.monotonic()
            if request_id != self._pending_request_id or self._result_event is None:
                return False
            self._result_bytes = None
            self._result_error = message or "Phone camera reported an error."
            self._pending_request_id = None
            self._dispatched_request_id = None
            self._result_event.set()
            return True

    def capture(self, timeout: float = 15.0) -> bytes:
        """Request one fresh JPEG photo from the connected phone and return its bytes."""
        with self._capture_lock:
            event = threading.Event()
            req_id = secrets.token_hex(8)
            with self._cond:
                if self._closed:
                    raise RuntimeError("PhoneCameraServer is stopped.")
                self._pending_request_id = req_id
                self._dispatched_request_id = None
                self._result_event = event
                self._result_bytes = None
                self._result_error = None
                self._cond.notify_all()

            finished = event.wait(timeout=timeout)
            with self._cond:
                data = self._result_bytes
                err = self._result_error
                if self._pending_request_id == req_id:
                    self._pending_request_id = None
                    self._dispatched_request_id = None
                self._result_event = None
                self._result_bytes = None
                self._result_error = None

            if not finished:
                if not self.status()["connected"]:
                    raise TimeoutError("No phone connected. Open the printed URL in Android Chrome first.")
                raise TimeoutError(f"Timed out after {timeout:.1f}s waiting for phone photo.")
            if err is not None:
                raise RuntimeError(f"Phone capture error: {err}")
            if not data:
                raise RuntimeError("Phone returned an empty photo.")
            return data

    def start(self) -> "PhoneCameraServer":
        bridge = self

        class PhoneHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return  # Keep terminal output clean.

            def _send(self, code: int, content_type: str, body: bytes):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_GET(self):
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                tok = (qs.get("token") or [""])[0]
                if not bridge._valid_token(tok):
                    self._send(403, "text/plain; charset=utf-8", b"Forbidden: invalid token.")
                    return

                if parsed.path in ("/", "/index.html"):
                    self._send(200, "text/html; charset=utf-8", _HTML_PAGE.encode("utf-8"))
                    return

                if parsed.path == "/next":
                    req_id = bridge._wait_for_request(_LONG_POLL_SECONDS)
                    if req_id is None:
                        self._send(204, "text/plain", b"")
                    else:
                        payload = json.dumps({"request_id": req_id}).encode("utf-8")
                        self._send(200, "application/json", payload)
                    return

                self._send(404, "text/plain", b"Not found")

            def do_POST(self):
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                tok = (qs.get("token") or [""])[0]
                if not bridge._valid_token(tok):
                    self._send(403, "text/plain; charset=utf-8", b"Forbidden: invalid token.")
                    return

                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send(400, "text/plain", b"Invalid Content-Length")
                    return
                if length <= 0 or length > _MAX_UPLOAD_BYTES:
                    self._send(413, "text/plain", b"Invalid or oversized payload")
                    return
                body = self.rfile.read(length)
                req_id = (qs.get("request_id") or [""])[0]

                if parsed.path == "/upload":
                    if not body.startswith(b"\xff\xd8\xff"):
                        self._send(415, "text/plain", b"Expected JPEG payload")
                        return
                    accepted = bridge._complete_upload(req_id, body)
                    self._send(200 if accepted else 409, "text/plain", b"ok" if accepted else b"stale")
                    return

                if parsed.path == "/error":
                    msg = body.decode("utf-8", errors="replace")[:300]
                    bridge._complete_error(req_id, msg)
                    self._send(200, "text/plain", b"ok")
                    return

                self._send(404, "text/plain", b"Not found")

        class ControlHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def _send(self, code: int, content_type: str, body: bytes):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path == "/status":
                    payload = json.dumps(bridge.status(), indent=2).encode("utf-8")
                    self._send(200, "application/json", payload)
                    return

                if parsed.path in ("/capture", "/read"):
                    qs = parse_qs(parsed.query)
                    try:
                        timeout = float((qs.get("timeout") or ["15"])[0])
                        timeout = max(1.0, min(60.0, timeout))
                    except ValueError:
                        timeout = 15.0
                    try:
                        photo = bridge.capture(timeout=timeout)
                    except TimeoutError as exc:
                        err = json.dumps({"status": "error", "reason": str(exc)}).encode("utf-8")
                        self._send(504, "application/json", err)
                        return
                    except RuntimeError as exc:
                        err = json.dumps({"status": "error", "reason": str(exc)}).encode("utf-8")
                        self._send(503, "application/json", err)
                        return

                    if parsed.path == "/capture":
                        self._send(200, "image/jpeg", photo)
                        return

                    from . import read_volume

                    debug_path = None
                    if bridge.debug_dir is not None:
                        bridge.debug_dir.mkdir(parents=True, exist_ok=True)
                        debug_path = bridge.debug_dir / f"cv_{int(time.time() * 1000)}.png"
                    reading = read_volume(photo, "cv", debug_image=debug_path)
                    record = reading.as_record()
                    if debug_path is not None:
                        record["debug_image"] = str(debug_path)
                    payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
                    self._send(200, "application/json", payload)
                    return

                self._send(404, "text/plain", b"Not found")

        https_srv = ThreadingHTTPServer((self.https_host, self.https_port), PhoneHandler)
        https_srv.daemon_threads = True
        self.https_port = https_srv.server_address[1]

        if self.use_tls:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="phone_cam_cert_")
            cert_path, key_path = _generate_self_signed_cert(Path(self._temp_dir.name), self.lan_ip)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
            https_srv.socket = ctx.wrap_socket(https_srv.socket, server_side=True)

        control_srv = ThreadingHTTPServer((self.control_host, self.control_port), ControlHandler)
        control_srv.daemon_threads = True
        self.control_port = control_srv.server_address[1]

        self._https_server = https_srv
        self._control_server = control_srv

        t_https = threading.Thread(target=https_srv.serve_forever, name="phone-camera-https", daemon=True)
        t_ctrl = threading.Thread(target=control_srv.serve_forever, name="phone-camera-control", daemon=True)
        t_https.start()
        t_ctrl.start()
        self._threads = [t_https, t_ctrl]
        return self

    def stop(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        for srv in (self._https_server, self._control_server):
            if srv is not None:
                srv.shutdown()
                srv.server_close()
        self._https_server = None
        self._control_server = None
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> "PhoneCameraServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def fetch_phone_photo(control_url: str = "http://127.0.0.1:8444/capture", timeout: float = 20.0) -> bytes:
    """Fetch one JPEG snapshot from a running phone_camera server."""
    with urllib.request.urlopen(control_url, timeout=timeout) as response:
        data = response.read()
    if not data.startswith(b"\xff\xd8\xff"):
        raise ValueError("Phone camera server did not return a valid JPEG image.")
    return data


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Start a local HTTPS bridge to capture high-res cylinder photos from Android Chrome."
    )
    parser.add_argument("--ip", default=None, help="Override auto-detected LAN IP shown in the phone URL.")
    parser.add_argument("--port", type=int, default=8443, help="HTTPS port for the phone browser (default: 8443).")
    parser.add_argument("--control-host", default="127.0.0.1", help="Local control server host (default: 127.0.0.1).")
    parser.add_argument("--control-port", type=int, default=8444, help="Local control server port (default: 8444).")
    parser.add_argument("--debug-dir", type=Path, default=None, help="Optional folder to save /read debug overlays.")
    args = parser.parse_args(argv)

    try:
        with PhoneCameraServer(
            lan_ip=args.ip,
            https_port=args.port,
            control_host=args.control_host,
            control_port=args.control_port,
            debug_dir=args.debug_dir,
        ) as server:
            print("Phone Camera Bridge started.")
            print()
            print("1. Open this URL in Android Chrome (same hotspot or lab Wi-Fi):")
            print(f"   {server.phone_url}")
            print("   (Tap 'Advanced' -> 'Proceed' once to accept the local self-signed cert.)")
            print()
            print("2. Trigger from another terminal or script:")
            print(f"   curl {server.control_url}/status")
            print(f"   curl -o shot.jpg {server.control_url}/capture")
            print(f"   curl {server.control_url}/read")
            print()
            print("Press Ctrl+C to stop.", flush=True)
            while True:
                time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except (OSError, RuntimeError) as exc:
        print(f"phone_camera: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
