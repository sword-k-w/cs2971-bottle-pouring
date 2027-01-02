"""Read the current cylinder volume from an operator or the phone bridge."""

import argparse
import json
from collections.abc import Mapping
from dataclasses import asdict
from http.client import HTTPConnection, HTTPException
from threading import TIMEOUT_MAX
from typing import Any
from urllib.parse import urlsplit

from ..state_machine import TaskAbort
from ..types import VolumeReading

DEFAULT_URL = "http://127.0.0.1:8444/read"
DEFAULT_TIMEOUT_S = 15.0
_MAX_BYTES = 16 * 1024
_MAX_PHOTO_BYTES = 16 * 1024 * 1024


class ManualVolumeReader:
    """Prompt once per requested measurement, including the baseline and rereads."""

    def __init__(self, target_ml: float) -> None:
        self.target_ml = target_ml

    def read(self) -> VolumeReading:
        prompt = (f"目标 {self.target_ml:g} mL，请输入量筒当前总量（mL，空筒填 0），"
                  "输入 ABORT 中止 > ")
        while True:
            try:
                answer = input(prompt).strip()
            except (EOFError, KeyboardInterrupt, OSError) as exc:
                raise TaskAbort("人工读数中断，已取消倾倒") from exc
            if answer.upper() == "ABORT":
                raise TaskAbort("操作者取消人工读数")
            try:
                return VolumeReading("ok", float(answer))
            except ValueError:
                print("请输入非负的有限数值，例如 0 或 12.5。")


def decode_read(record: Mapping[str, Any]) -> VolumeReading:
    """Decode the common decision fields of a synthetic or HTTP /read sample."""
    try:
        reason = record.get("reason")
        if reason is not None:
            if not isinstance(reason, str):
                raise ValueError("Invalid reason")
            reason = reason.strip() or None
        reading = VolumeReading(
            status=record["status"], volume_ml=record.get("volume_ml"), reason=reason
        )
        if reading.volume_ml is not None and not 4.0 <= reading.volume_ml <= 51.0:
            raise ValueError("Outside the current reader's valid range")
        return reading
    except (KeyError, ValueError, OverflowError):
        return VolumeReading("error", reason="invalid_read_response")


def _decode_response(status: int, body: bytes) -> VolumeReading:
    try:
        record = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError):
        record = None
    if status != 200:
        reason = f"http_{status}"
        if isinstance(record, dict) and record.get("status") == "error":
            detail = record.get("reason")
            if isinstance(detail, str) and detail.strip():
                reason += ": " + detail.strip()
        return VolumeReading("error", reason=reason)
    if not isinstance(record, dict):
        return VolumeReading("error", reason="invalid_read_response")
    return decode_read(record)


class HttpVolumeReader:
    """Issue a fresh GET per read. Only the pour controller decides when to retry."""

    def __init__(self, url: str = DEFAULT_URL, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        endpoint = urlsplit(url)
        if (endpoint.scheme != "http" or not endpoint.hostname or endpoint.path != "/read"
                or endpoint.username is not None or endpoint.fragment or endpoint.port == 0
                or not url.isascii() or not url.isprintable() or " " in url):
            raise ValueError("Expected an HTTP bridge URL such as " + DEFAULT_URL)
        if not 0 < timeout_s <= TIMEOUT_MAX:
            raise ValueError("Read timeout must be positive and within the platform limit")
        endpoint.hostname.encode("idna")  # Reject invalid host labels before starting a task.
        self.host = endpoint.hostname
        self.port = endpoint.port
        self.path = "/read" + ("?" + endpoint.query if endpoint.query else "")
        self.timeout_s = timeout_s

    def capture(self) -> bytes:
        """Ask the same bridge for a fresh uncropped photo, preserving camera options."""
        connection = HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        try:
            path = "/capture" + self.path.removeprefix("/read")
            connection.request("GET", path, headers={"Accept": "image/jpeg", "Cache-Control": "no-cache"})
            with connection.getresponse() as response:
                length = response.length
                if response.status != 200 or response.headers.get_content_type() != "image/jpeg":
                    raise ValueError(f"phone_capture_failed http_{response.status}")
                if length is not None and length > _MAX_PHOTO_BYTES:
                    raise ValueError("phone_capture_too_large")
                photo = response.read(_MAX_PHOTO_BYTES + 1)
                # HarmonyOS can append camera metadata after JPEG EOI. The spill
                # reader decodes the image and re-encodes only pixels for GPT.
                if (len(photo) > _MAX_PHOTO_BYTES or (length is not None and len(photo) != length)
                        or not photo.startswith(b"\xff\xd8") or b"\xff\xd9" not in photo):
                    raise ValueError("invalid_phone_capture")
                return photo
        finally:
            connection.close()

    def read(self) -> VolumeReading:
        # Connect directly to the bridge, without system proxies or automatic redirects.
        connection = HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        try:
            connection.request("GET", self.path, headers={"Accept": "application/json"})
            with connection.getresponse() as response:
                length = response.length
                if length is not None and length > _MAX_BYTES:
                    return VolumeReading("error", reason="invalid_read_response")
                body = response.read(_MAX_BYTES + 1)
                if len(body) > _MAX_BYTES or (length is not None and length != len(body)):
                    return VolumeReading("error", reason="invalid_read_response")
                return _decode_response(response.status, body)
        except TimeoutError:
            return VolumeReading("error", reason="read_timeout")
        except (OSError, HTTPException) as exc:
            return VolumeReading("error", reason=f"bridge_unavailable: {type(exc).__name__}")
        finally:
            connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume-url", default=DEFAULT_URL, help=f"Bridge URL (default: {DEFAULT_URL})")
    parser.add_argument("--read-timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    args = parser.parse_args(argv)
    try:
        reader = HttpVolumeReader(args.volume_url, timeout_s=args.read_timeout_s)
    except ValueError as exc:
        parser.error(str(exc))
    reading = reader.read()
    print(json.dumps(asdict(reading), ensure_ascii=False))
    return 0 if reading.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
