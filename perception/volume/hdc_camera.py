"""USB (hdc fport) camera bridge for HarmonyOS CylinderCam (Camera Kit).

Runs on Linux, Windows, or Win11 + WSL2 (automatically discovers Windows hdc.exe
when running inside WSL2 with networkingMode=mirrored).

Quick start:
    python -m perception.volume.hdc_camera

Trigger captures or readings from another terminal / robot script:
    curl http://127.0.0.1:8444/status
    curl -o shot.jpg http://127.0.0.1:8444/capture
    curl http://127.0.0.1:8444/read

For teammate master-control PC over LAN (only ~100-byte JSON travels over LAN):
    python -m perception.volume.hdc_camera --control-host 0.0.0.0
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


_DEFAULT_PHONE_PORT = 8445
_DEFAULT_CONTROL_PORT = 8444
_DEFAULT_WIDE_ZOOM = 0.6


def _extract_exif_orientation(app1_payload: bytes) -> int | None:
    """Return EXIF Orientation (1..8) from an APP1 segment payload, or None."""
    if len(app1_payload) < 14 or not app1_payload.startswith(b"Exif\x00\x00"):
        return None
    tiff = app1_payload[6:]
    byte_order = tiff[:2]
    if byte_order == b"II":
        endian = "<"
    elif byte_order == b"MM":
        endian = ">"
    else:
        return None
    if len(tiff) < 8:
        return None
    magic, ifd0_offset = struct.unpack(endian + "HI", tiff[2:8])
    if magic != 42 or ifd0_offset + 2 > len(tiff):
        return None
    num_entries = struct.unpack(endian + "H", tiff[ifd0_offset : ifd0_offset + 2])[0]
    pos = ifd0_offset + 2
    for _ in range(num_entries):
        if pos + 12 > len(tiff):
            break
        tag, dtype, count, value_bytes = struct.unpack(endian + "HHI4s", tiff[pos : pos + 12])
        if tag == 0x0112 and dtype == 3 and count == 1:
            orient = struct.unpack(endian + "H", value_bytes[:2])[0]
            return orient if 1 <= orient <= 8 else None
        pos += 12
    return None


def _build_orientation_only_app1(orientation: int) -> bytes:
    """Build a minimal EXIF APP1 segment containing ONLY the Orientation tag."""
    # Little-endian TIFF header (8B) + 1 IFD0 entry (2 + 12 + 4 = 18B) = 26B.
    tiff = (
        b"II"
        + struct.pack("<HI", 42, 8)
        + struct.pack("<H", 1)
        + struct.pack("<HHIHH", 0x0112, 3, 1, orientation, 0)
        + struct.pack("<I", 0)
    )
    payload = b"Exif\x00\x00" + tiff
    return b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload


def strip_jpeg_exif(data: bytes, *, preserve_orientation: bool = True) -> bytes:
    """Losslessly strip EXIF/APP/COM metadata from a JPEG without re-encoding pixels.

    Zero quality loss, zero 4:2:0 re-subsampling, <1 ms overhead. If the original
    EXIF carried a non-upright Orientation (2..8) and preserve_orientation is True,
    keeps only a minimal 26-byte Orientation-only APP1 so decoders display upright.
    """
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return data

    out = bytearray(b"\xff\xd8")
    orientation: int | None = None
    i = 2
    n = len(data)
    while i + 1 < n:
        if data[i] != 0xFF:
            # Unexpected non-marker byte before SOS; return untouched to stay safe.
            return data
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1

        # Start of Scan (0xDA) or EOI (0xD9): copy remainder verbatim.
        if marker == 0xDA:
            if preserve_orientation and orientation is not None and orientation != 1:
                out.extend(_build_orientation_only_app1(orientation))
            out.extend(b"\xff\xda")
            out.extend(data[i:])
            return bytes(out)
        if marker == 0xD9:
            out.extend(b"\xff\xd9")
            return bytes(out)
        # Standalone markers without length field (RST0..7, TEM).
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            out.extend((0xFF, marker))
            continue

        if i + 2 > n:
            return data
        seg_len = int.from_bytes(data[i : i + 2], "big")
        if seg_len < 2 or i + seg_len > n:
            return data
        payload = data[i + 2 : i + seg_len]

        if marker == 0xE1:
            if orientation is None:
                orientation = _extract_exif_orientation(payload)
            # Drop original APP1 (camera model, timestamps, GPS, maker notes).
        elif 0xE2 <= marker <= 0xEF or marker == 0xFE:
            # Drop auxiliary APP2..APP15 (except keep standard JFIF APP0 = 0xE0) and COM.
            pass
        else:
            out.extend((0xFF, marker))
            out.extend(data[i : i + seg_len])
        i += seg_len

    return data


def find_hdc_executable(explicit_path: str | Path | None = None) -> str:
    """Locate hdc / hdc.exe on Linux, Windows, or Win11+WSL2."""
    candidates: list[str] = []
    if explicit_path:
        candidates.append(str(explicit_path))
    env_path = os.environ.get("HDC_PATH", "").strip()
    if env_path:
        candidates.append(env_path)

    for name in ("hdc", "hdc.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(found)

    # Common DevEco Studio & HarmonyOS Command Line Tools locations (WSL2 & native).
    static_globs = [
        "/mnt/c/Program Files/Huawei/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe",
        "/mnt/c/Program Files/Huawei/DevEco Studio*/sdk/default/openharmony/toolchains/hdc.exe",
        "/mnt/c/Users/*/AppData/Local/Huawei/Sdk/openharmony/*/toolchains/hdc.exe",
        "/mnt/c/Users/*/AppData/Local/Huawei/Sdk/default/openharmony/toolchains/hdc.exe",
        "/mnt/c/Users/*/command-line-tools/sdk/default/openharmony/toolchains/hdc.exe",
        "/mnt/c/hdc*/hdc.exe",
        "/mnt/d/Huawei/DevEco Studio*/sdk/default/openharmony/toolchains/hdc.exe",
        "/mnt/d/DevEco Studio*/sdk/default/openharmony/toolchains/hdc.exe",
        "/mnt/d/hdc*/hdc.exe",
        str(Path.home() / "command-line-tools/sdk/default/openharmony/toolchains/hdc"),
        "C:/Program Files/Huawei/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe",
    ]
    for pattern in static_globs:
        if any(ch in pattern for ch in "*?[]"):
            candidates.extend(sorted(glob.glob(pattern)))
        else:
            candidates.append(pattern)

    for cand in candidates:
        p = Path(cand)
        if p.is_file():
            return str(p)

    raise FileNotFoundError(
        "Could not locate hdc / hdc.exe. Install DevEco Studio or HarmonyOS Command Line Tools, "
        "or pass --hdc / set HDC_PATH=/mnt/c/.../toolchains/hdc.exe."
    )


def fuse_focus_stack_frames(img_a, img_b):
    """Fuse two aligned BGR frames focused at different depths via smooth local sharpness."""
    import cv2
    import numpy as np

    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Work at a coarse grid for fast, seam-free focus energy maps (~15-30 ms even for 12 MP).
    h, w = img_a.shape[:2]
    scale = min(1.0, 960.0 / max(h, w))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))

    gray_a = cv2.cvtColor(cv2.resize(img_a, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(cv2.resize(img_b, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    # Squared Laplacian energy emphasizes crisp graduation ridges over smooth shading.
    lap_a = cv2.Laplacian(gray_a, cv2.CV_32F, ksize=3)
    lap_b = cv2.Laplacian(gray_b, cv2.CV_32F, ksize=3)
    sigma = max(9.0, min(sw, sh) * 0.035)
    energy_a = cv2.GaussianBlur(lap_a * lap_a, (0, 0), sigma)
    energy_b = cv2.GaussianBlur(lap_b * lap_b, (0, 0), sigma)

    # Slightly sharpen preference so the sharper frame dominates cleanly without ghosting.
    ea = np.power(np.maximum(energy_a, 1e-6), 1.5)
    eb = np.power(np.maximum(energy_b, 1e-6), 1.5)
    weight_a_small = (ea / (ea + eb)).astype(np.float32)
    weight_a = cv2.resize(weight_a_small, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]

    fused = img_a.astype(np.float32) * weight_a + img_b.astype(np.float32) * (1.0 - weight_a)
    return np.clip(np.rint(fused), 0, 255).astype(np.uint8)


def fuse_focus_stack_jpeg(jpeg_a: bytes, jpeg_b: bytes, *, quality: int = 95) -> bytes:
    """Decode two JPEGs, fuse sharp regions, and return a high-quality JPEG."""
    import cv2
    from .image_input import decode_photo

    img_a = decode_photo(jpeg_a)
    img_b = decode_photo(jpeg_b)
    if img_a is None or img_b is None:
        raise ValueError("Cannot decode focus-stack JPEG frames.")
    fused = fuse_focus_stack_frames(img_a, img_b)
    ok, encoded = cv2.imencode(".jpg", fused, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode focus-stacked JPEG.")
    return encoded.tobytes()


class HdcCameraClient:
    """Direct USB (hdc fport) or Wi-Fi LAN client for the HarmonyOS CylinderCam app."""

    def __init__(
        self,
        *,
        hdc_path: str | Path | None = None,
        target: str | None = None,
        local_port: int = _DEFAULT_PHONE_PORT,
        remote_port: int = _DEFAULT_PHONE_PORT,
        host: str = "127.0.0.1",
        auto_forward: bool = True,
        strip_exif: bool = True,
        phone_token: str | None = None,
    ) -> None:
        self.hdc_path = str(hdc_path) if hdc_path is not None else None
        self.target = target
        self.local_port = local_port
        self.remote_port = remote_port
        self.host = host
        self.auto_forward = auto_forward
        self.strip_exif = strip_exif
        tok = (phone_token or "").strip()
        self.phone_token: str | None = tok if tok else None
        self._lock = threading.Lock()
        self._forwarded = False

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.local_port}"

    def _with_token(self, path_and_query: str) -> str:
        if not self.phone_token:
            return path_and_query
        sep = "&" if "?" in path_and_query else "?"
        return f"{path_and_query}{sep}{urllib.parse.urlencode({'token': self.phone_token})}"

    def _resolve_hdc(self) -> str:
        if self.hdc_path is None:
            self.hdc_path = find_hdc_executable()
        return self.hdc_path

    def _run_hdc(self, args: list[str], *, timeout: float = 8.0) -> str:
        hdc = self._resolve_hdc()
        cmd = [hdc]
        if self.target:
            cmd.extend(["-t", self.target])
        cmd.extend(args)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        if proc.returncode != 0:
            raise RuntimeError(f"hdc {' '.join(args)} failed (exit {proc.returncode}): {output.strip()}")
        return output.strip()

    def list_targets(self) -> list[str]:
        """Return connected HarmonyOS USB target serial numbers."""
        hdc = self._resolve_hdc()
        proc = subprocess.run([hdc, "list", "targets"], capture_output=True, text=True, timeout=8.0)
        if proc.returncode != 0:
            raise RuntimeError(f"hdc list targets failed: {(proc.stderr or proc.stdout).strip()}")
        targets = []
        for line in proc.stdout.splitlines():
            item = line.strip()
            if item and not item.startswith("[Empty]"):
                targets.append(item)
        return targets

    def ensure_forward(self, *, force: bool = False) -> None:
        """Establish USB port forwarding tcp:local_port -> tcp:remote_port."""
        if not self.auto_forward:
            return
        if self._forwarded and not force:
            return
        targets = self.list_targets()
        if not targets:
            raise ConnectionError(
                "No HarmonyOS device detected by hdc. Connect USB cable, enable USB debugging, "
                "and tap 'Always allow' on the phone."
            )
        if self.target is None and len(targets) > 1:
            raise RuntimeError(f"Multiple hdc targets found ({targets}); specify --target.")
        local_node = f"tcp:{self.local_port}"
        remote_node = f"tcp:{self.remote_port}"
        # Remove stale rule if present, then establish a clean forward.
        try:
            self._run_hdc(["fport", "rm", local_node, remote_node], timeout=5.0)
        except RuntimeError:
            pass
        out = self._run_hdc(["fport", local_node, remote_node], timeout=8.0)
        if "[Fail]" in out:
            raise RuntimeError(f"hdc fport failed: {out}")
        self._forwarded = True

    def _http_get(self, path_and_query: str, *, timeout: float = 12.0) -> tuple[bytes, dict[str, str]]:
        self.ensure_forward(force=False)
        url = f"{self.base_url}{self._with_token(path_and_query)}"
        display_url = f"{self.base_url}{path_and_query}"
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers={"Connection": "close"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = resp.read()
                    headers = {k.lower(): v for k, v in resp.headers.items()}
                    return body, headers
            except urllib.error.HTTPError as exc:
                if exc.code == 403:
                    raise PermissionError(
                        f"CylinderCam at {display_url} rejected token (HTTP 403). "
                        "Pass the 6-character token shown on the phone screen via --phone-token."
                    ) from None
                last_exc = exc
                break
            except (urllib.error.URLError, ConnectionError, OSError) as exc:
                last_exc = exc
                if attempt == 0 and self.auto_forward:
                    # USB hiccup or freshly re-plugged phone: re-establish hdc fport once.
                    try:
                        self.ensure_forward(force=True)
                        continue
                    except Exception:
                        pass
                break
        raise ConnectionError(
            f"Cannot reach CylinderCam at {display_url} ({last_exc}). "
            "Make sure the CylinderCam app is open in the foreground on the phone."
        )

    def status(self, *, timeout: float = 5.0) -> dict[str, Any]:
        with self._lock:
            body, _ = self._http_get("/status", timeout=timeout)
        return json.loads(body.decode("utf-8"))

    def configure(
        self,
        *,
        camera: int | None = None,
        profile: int | None = None,
        preset: str | None = None,
        macro: bool | None = None,
        ev: float | None = None,
        zoom: float | None = None,
        focus_x: float | None = None,
        focus_y: float | None = None,
        focus_mode: str | None = None,
        timeout: float = 8.0,
    ) -> dict[str, Any]:
        params: dict[str, str] = {}
        if camera is not None:
            params["camera"] = str(int(camera))
        if profile is not None:
            params["profile"] = str(int(profile))
        if preset is not None:
            params["preset"] = str(preset)
        if macro is not None:
            params["macro"] = "1" if macro else "0"
        if ev is not None:
            params["ev"] = f"{float(ev):.2f}"
        if zoom is not None:
            params["zoom"] = f"{float(zoom):.2f}"
        if focus_x is not None:
            params["focus_x"] = f"{float(focus_x):.3f}"
        if focus_y is not None:
            params["focus_y"] = f"{float(focus_y):.3f}"
        if focus_mode is not None:
            params["focus_mode"] = str(focus_mode)
        qs = urllib.parse.urlencode(params)
        path = f"/config?{qs}" if qs else "/config"
        with self._lock:
            body, _ = self._http_get(path, timeout=timeout)
        return json.loads(body.decode("utf-8"))

    def capture(
        self,
        *,
        focus_x: float | None = None,
        focus_y: float | None = None,
        refocus: bool = False,
        ev: float | None = None,
        quality: str = "high",
        macro: bool | None = None,
        zoom: float | None = None,
        timeout: float = 12.0,
    ) -> bytes:
        params: dict[str, str] = {"quality": quality}
        if focus_x is not None:
            params["focus_x"] = f"{float(focus_x):.3f}"
        if focus_y is not None:
            params["focus_y"] = f"{float(focus_y):.3f}"
        if refocus:
            params["refocus"] = "1"
        if ev is not None:
            params["ev"] = f"{float(ev):.2f}"
        if macro is not None:
            params["macro"] = "1" if macro else "0"
        if zoom is not None:
            params["zoom"] = f"{float(zoom):.2f}"
        path = f"/capture?{urllib.parse.urlencode(params)}"
        with self._lock:
            data, _ = self._http_get(path, timeout=timeout)
        if not data.startswith(b"\xff\xd8\xff"):
            raise ValueError("CylinderCam did not return a valid JPEG image.")
        return strip_jpeg_exif(data) if self.strip_exif else data

    def capture_focus_stack(
        self,
        *,
        focus_x: float = 0.5,
        top_y: float = 0.34,
        bot_y: float = 0.68,
        ev: float | None = None,
        quality: str = "high",
        macro: bool | None = None,
        timeout: float = 12.0,
    ) -> bytes:
        """Capture upper-scale and lower-scale focused shots and fuse sharp regions."""
        top_jpg = self.capture(
            focus_x=focus_x,
            focus_y=top_y,
            refocus=True,
            ev=ev,
            quality=quality,
            macro=macro,
            timeout=timeout,
        )
        bot_jpg = self.capture(
            focus_x=focus_x,
            focus_y=bot_y,
            refocus=True,
            ev=ev,
            quality=quality,
            macro=macro,
            timeout=timeout,
        )
        return fuse_focus_stack_jpeg(top_jpg, bot_jpg)


class HdcCameraServer:
    """Drop-in local/LAN control server exposing /status, /config, /capture, /read.

    Compatible with fetch_phone_photo("http://127.0.0.1:8444/capture") and lab_test.py.
    """

    def __init__(
        self,
        client: HdcCameraClient | None = None,
        *,
        control_host: str = "127.0.0.1",
        control_port: int = _DEFAULT_CONTROL_PORT,
        debug_dir: Path | None = None,
        capture_dir: Path | None = None,
        auto_focus_stack: bool = True,
    ) -> None:
        self.client = client if client is not None else HdcCameraClient()
        self.control_host = control_host
        self.control_port = control_port
        self.debug_dir = Path(debug_dir) if debug_dir is not None else None
        self.capture_dir = Path(capture_dir) if capture_dir is not None else None
        self.auto_focus_stack = auto_focus_stack
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._ts_lock = threading.Lock()
        self._last_ts_ms = 0
        self._mode_lock = threading.Lock()
        self._saved_read_state: dict[str, Any] | None = None

    def switch_to_wide(self, *, zoom: float | None = None) -> dict[str, Any]:
        """Save current reading-mode settings once and switch to wide-angle continuous AF."""
        target_zoom = _DEFAULT_WIDE_ZOOM if zoom is None else float(zoom)
        with self._mode_lock:
            if self._saved_read_state is None:
                cur = self.client.status()
                self._saved_read_state = {
                    "camera": cur.get("cameraIndex"),
                    "profile": cur.get("profileIndex"),
                    "macro": cur.get("macroEnabled"),
                    "ev": cur.get("ev"),
                    "zoom": cur.get("zoom"),
                    "focus_mode": cur.get("focusMode"),
                    "focus_x": cur.get("focusX"),
                    "focus_y": cur.get("focusY"),
                }
            snap = self.client.configure(zoom=target_zoom, focus_mode="continuous")
            return {"mode": "wide", **snap}

    def restore_read_mode(self) -> dict[str, Any]:
        """Restore saved reading-mode settings and immediately refocus + re-lock."""
        with self._mode_lock:
            if self._saved_read_state is None:
                snap = self.client.status()
                return {"mode": "read", "restored": False, "refocused": False, **snap}
            saved = self._saved_read_state
            self.client.configure(
                camera=saved.get("camera"),
                profile=saved.get("profile"),
                macro=saved.get("macro"),
                ev=saved.get("ev"),
                zoom=saved.get("zoom"),
                focus_x=saved.get("focus_x"),
                focus_y=saved.get("focus_y"),
                focus_mode=saved.get("focus_mode"),
            )
            # Trigger one discarded refocus shot so AF settles on the saved point
            # and re-locks (if focus_mode == "locked") before returning.
            self.client.capture(
                focus_x=saved.get("focus_x"),
                focus_y=saved.get("focus_y"),
                refocus=True,
                quality="medium",
            )
            snap = self.client.status()
            self._saved_read_state = None
            return {"mode": "read", "restored": True, "refocused": True, **snap}

    def _next_ts_ms(self) -> int:
        with self._ts_lock:
            ts = int(time.time() * 1000)
            if ts <= self._last_ts_ms:
                ts = self._last_ts_ms + 1
            self._last_ts_ms = ts
            return ts

    @property
    def control_url(self) -> str:
        return f"http://{self.control_host}:{self.control_port}"

    def capture(self, timeout: float = 12.0, *, stack: bool = False) -> bytes:
        if stack:
            return self.client.capture_focus_stack(timeout=timeout)
        return self.client.capture(timeout=timeout)

    def start(self) -> "HdcCameraServer":
        bridge = self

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

            def _send_json(self, code: int, obj: dict[str, Any]):
                payload = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
                self._send(code, "application/json; charset=utf-8", payload)

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)

                def _get_str(key: str) -> str | None:
                    vals = qs.get(key)
                    return vals[0] if vals and vals[0] != "" else None

                def _get_float(key: str) -> float | None:
                    raw = _get_str(key)
                    if raw is None:
                        return None
                    try:
                        return float(raw)
                    except ValueError:
                        return None

                def _get_int(key: str) -> int | None:
                    v = _get_float(key)
                    return int(round(v)) if v is not None else None

                def _get_bool(key: str) -> bool | None:
                    raw = _get_str(key)
                    if raw is None:
                        return None
                    low = raw.lower()
                    if low in ("1", "true", "on", "yes"):
                        return True
                    if low in ("0", "false", "off", "no"):
                        return False
                    return None

                try:
                    if parsed.path == "/status":
                        phone_status = bridge.client.status()
                        transport = "usb_hdc" if bridge.client.host in ("127.0.0.1", "localhost", "::1") else "wifi"
                        self._send_json(200, {"connected": True, "transport": transport, **phone_status})
                        return

                    if parsed.path == "/config":
                        snap = bridge.client.configure(
                            camera=_get_int("camera"),
                            profile=_get_int("profile"),
                            preset=_get_str("preset"),
                            macro=_get_bool("macro"),
                            ev=_get_float("ev"),
                            zoom=_get_float("zoom"),
                            focus_x=_get_float("focus_x"),
                            focus_y=_get_float("focus_y"),
                            focus_mode=_get_str("focus_mode"),
                        )
                        self._send_json(200, snap)
                        return

                    if parsed.path == "/wide":
                        snap = bridge.switch_to_wide(zoom=_get_float("zoom"))
                        self._send_json(200, snap)
                        return

                    if parsed.path == "/restore":
                        snap = bridge.restore_read_mode()
                        self._send_json(200, snap)
                        return

                    if parsed.path in ("/capture", "/read"):
                        if parsed.path == "/read" and bridge._saved_read_state is not None:
                            bridge.restore_read_mode()
                        timeout = _get_float("timeout") or 12.0
                        timeout = max(1.0, min(60.0, timeout))
                        use_stack = _get_bool("stack") is True
                        focus_x = _get_float("focus_x")
                        focus_y = _get_float("focus_y")
                        refocus = _get_bool("refocus") is True
                        ev = _get_float("ev")
                        quality = _get_str("quality") or "high"
                        macro = _get_bool("macro")

                        t0 = time.perf_counter()
                        if use_stack:
                            photo = bridge.client.capture_focus_stack(
                                focus_x=focus_x if focus_x is not None else 0.5,
                                ev=ev,
                                quality=quality,
                                macro=macro,
                                timeout=timeout,
                            )
                        else:
                            photo = bridge.client.capture(
                                focus_x=focus_x,
                                focus_y=focus_y,
                                refocus=refocus,
                                ev=ev,
                                quality=quality,
                                macro=macro,
                                timeout=timeout,
                            )
                        capture_ms = (time.perf_counter() - t0) * 1000.0
                        ts_ms = bridge._next_ts_ms()

                        if bridge.capture_dir is not None:
                            bridge.capture_dir.mkdir(parents=True, exist_ok=True)
                            suffix = "_stack" if use_stack else ""
                            (bridge.capture_dir / f"capture_{ts_ms}{suffix}.jpg").write_bytes(photo)

                        if parsed.path == "/capture":
                            self._send(200, "image/jpeg", photo)
                            return

                        from . import read_volume

                        debug_path = None
                        if bridge.debug_dir is not None:
                            bridge.debug_dir.mkdir(parents=True, exist_ok=True)
                            debug_path = bridge.debug_dir / f"cv_{ts_ms}.png"

                        t1 = time.perf_counter()
                        reading = read_volume(photo, "cv", debug_image=debug_path)
                        cv_ms = (time.perf_counter() - t1) * 1000.0
                        used_stack = use_stack

                        allow_fallback = _get_bool("auto_fallback")
                        if allow_fallback is None:
                            allow_fallback = bridge.auto_focus_stack

                        if (
                            reading.status == "unreadable"
                            and allow_fallback
                            and not use_stack
                            and reading.reason != "meniscus_not_visible"
                        ):
                            t_stack = time.perf_counter()
                            stacked = bridge.client.capture_focus_stack(
                                focus_x=focus_x if focus_x is not None else 0.5,
                                ev=ev,
                                quality=quality,
                                macro=macro,
                                timeout=timeout,
                            )
                            capture_ms += (time.perf_counter() - t_stack) * 1000.0
                            if bridge.capture_dir is not None:
                                (bridge.capture_dir / f"capture_{ts_ms}_stack.jpg").write_bytes(stacked)
                            t2 = time.perf_counter()
                            reading_stack = read_volume(stacked, "cv", debug_image=debug_path)
                            cv_ms += (time.perf_counter() - t2) * 1000.0
                            if reading_stack.status != "unreadable":
                                reading = reading_stack
                                used_stack = True

                        record: dict[str, Any] = {
                            **reading.as_record(),
                            "capture_ms": round(capture_ms, 1),
                            "cv_ms": round(cv_ms, 1),
                            "used_focus_stack": used_stack,
                        }
                        if debug_path is not None:
                            record["debug_image"] = str(debug_path)
                        self._send_json(200, record)
                        return

                    self._send(404, "text/plain", b"Not found")
                except (ConnectionError, TimeoutError, FileNotFoundError) as exc:
                    self._send_json(503, {"status": "error", "reason": str(exc)})
                except (RuntimeError, ValueError, OSError) as exc:
                    self._send_json(502, {"status": "error", "reason": str(exc)})

        srv = ThreadingHTTPServer((self.control_host, self.control_port), ControlHandler)
        srv.daemon_threads = True
        self.control_port = srv.server_address[1]
        self._server = srv
        t = threading.Thread(target=srv.serve_forever, name="hdc-camera-control", daemon=True)
        t.start()
        self._thread = t
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "HdcCameraServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def fetch_hdc_photo(
    *,
    control_url: str | None = None,
    client: HdcCameraClient | None = None,
    timeout: float = 12.0,
) -> bytes:
    """Fetch one JPEG over USB (either via running control_url or direct HdcCameraClient)."""
    if control_url is not None:
        with urllib.request.urlopen(control_url, timeout=timeout) as resp:
            data = resp.read()
        if not data.startswith(b"\xff\xd8\xff"):
            raise ValueError("USB camera bridge did not return a valid JPEG image.")
        return data
    cam = client if client is not None else HdcCameraClient()
    return cam.capture(timeout=timeout)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Start USB (hdc fport) or Wi-Fi LAN bridge for HarmonyOS CylinderCam."
    )
    parser.add_argument("--hdc", type=Path, default=None, help="Explicit path to hdc / hdc.exe.")
    parser.add_argument("--target", default=None, help="Optional hdc device serial when multiple phones are attached.")
    parser.add_argument("--phone-host", default=None,
                        help="Phone Wi-Fi IP address for direct LAN mode (skips USB hdc forwarding).")
    parser.add_argument("--phone-port", type=int, default=_DEFAULT_PHONE_PORT,
                        help=f"Port CylinderCam listens on inside the phone (default: {_DEFAULT_PHONE_PORT}).")
    parser.add_argument("--phone-token", default=os.environ.get("CYLINDER_CAM_TOKEN") or None,
                        help="6-character auth token shown on CylinderCam (or set CYLINDER_CAM_TOKEN).")
    parser.add_argument("--control-host", default="127.0.0.1",
                        help="Control HTTP server bind host (use 0.0.0.0 for LAN /read microservice).")
    parser.add_argument("--control-port", type=int, default=_DEFAULT_CONTROL_PORT,
                        help=f"Control HTTP server port (default: {_DEFAULT_CONTROL_PORT}).")
    parser.add_argument("--debug-dir", type=Path, default=None, help="Optional folder to save /read debug overlays.")
    parser.add_argument("--capture-dir", type=Path, default=None,
                        help="Optional folder to save raw captured JPEGs on /capture and /read.")
    parser.add_argument("--no-auto-stack", action="store_true",
                        help="Disable automatic focus-stack fallback when /read returns unreadable.")
    parser.add_argument("--camera", type=int, default=None, help="Optional initial rear camera index (e.g. 0 or 1).")
    parser.add_argument("--preset", choices=("auto_12mp", "fast_4mp", "max"), default=None,
                        help="Optional initial photo resolution preset.")
    parser.add_argument("--macro", choices=("on", "off"), default=None, help="Optional initial macro switch.")
    parser.add_argument("--zoom", type=float, default=None, help="Optional initial zoom ratio (e.g. 0.6 for ultra-wide, 1.0 for main).")
    parser.add_argument("--ev", type=float, default=None, help="Optional initial exposure compensation.")
    args = parser.parse_args(argv)

    wifi_mode = args.phone_host is not None
    client = HdcCameraClient(
        hdc_path=args.hdc,
        target=args.target,
        local_port=args.phone_port,
        remote_port=args.phone_port,
        host=args.phone_host or "127.0.0.1",
        auto_forward=not wifi_mode,
        phone_token=args.phone_token,
    )
    try:
        client.ensure_forward(force=True)
        snap = client.status()
        if any(v is not None for v in (args.camera, args.preset, args.macro, args.zoom, args.ev)):
            snap = client.configure(
                camera=args.camera,
                preset=args.preset,
                macro=(args.macro == "on") if args.macro is not None else None,
                zoom=args.zoom,
                ev=args.ev,
            )
    except (FileNotFoundError, ConnectionError, PermissionError, RuntimeError, OSError) as exc:
        print(f"hdc_camera: {exc}", file=sys.stderr)
        return 1

    try:
        with HdcCameraServer(
            client,
            control_host=args.control_host,
            control_port=args.control_port,
            debug_dir=args.debug_dir,
            capture_dir=args.capture_dir,
            auto_focus_stack=not args.no_auto_stack,
        ) as server:
            mode_label = f"Wi-Fi LAN ({client.base_url})" if wifi_mode else "USB (hdc)"
            print(f"HarmonyOS Camera Bridge [{mode_label}] started.")
            print(f"  Phone camera : {snap.get('cameraLabel')} ({snap.get('width')}x{snap.get('height')})")
            print(f"  Macro        : supported={snap.get('macroSupported')} enabled={snap.get('macroEnabled')}")
            print(f"  Tilt / Roll  : {snap.get('pitchTiltDeg')} deg / {snap.get('rollDeg')} deg")
            if server.capture_dir is not None:
                print(f"  Capture dir  : {server.capture_dir}")
            if server.debug_dir is not None:
                print(f"  Debug dir    : {server.debug_dir}")
            print()
            print("Endpoints:")
            print(f"  curl {server.control_url}/status")
            print(f"  curl -o shot.jpg {server.control_url}/capture")
            print(f"  curl {server.control_url}/read")
            print(f"  curl {server.control_url}/wide          # wide-angle continuous AF (default zoom=0.6, optional ?zoom=...)")
            print(f"  curl {server.control_url}/restore       # restore reading mode + auto refocus")
            print("  (Switch lens/EV remotely: /config?camera=1&macro=1&ev=-0.5)")
            print()
            print("Press Ctrl+C to stop.", flush=True)
            while True:
                time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except (OSError, RuntimeError) as exc:
        print(f"hdc_camera: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
