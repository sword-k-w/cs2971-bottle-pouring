"""Long-lived Quanta head-camera JPEG stream."""

from __future__ import annotations

import threading
import time

import cv2
import grpc
import numpy as np


class QuantaHeadCamera:
    def __init__(self, server: str | None = None) -> None:
        self._robot = None
        if server is not None:
            from x2robot import connect

            endpoint = server[5:] if server.startswith("x2://") else server
            self._robot = connect(f"x2://{endpoint}")
            self.sdk = None
            self._stream_factory = self._robot.head_camera.get_rgb_video_stream
        else:
            try:
                from quanta_sdk import SDK
            except ImportError as exc:
                raise ImportError(
                    "quanta_sdk is unavailable; pass --server HOST:PORT to use "
                    "the installed x2robot SDK remotely"
                ) from exc
            self.sdk = SDK()
            self._stream_factory = self._open_local_stream
        self._stop = threading.Event()
        self._condition = threading.Condition()
        self._latest = None
        self.last_received_s: float | None = None
        self._call = None
        self._fatal = None
        self._thread = threading.Thread(target=self._receive, daemon=True)
        self._thread.start()

    def _receive(self) -> None:
        failures = 0
        try:
            while not self._stop.is_set():
                call = None
                try:
                    call = self._stream_factory()
                    with self._condition:
                        self._call = call
                    for message in call:
                        if self._stop.is_set():
                            return
                        received = time.monotonic()
                        image = cv2.imdecode(
                            np.frombuffer(message.data, np.uint8), cv2.IMREAD_COLOR
                        )
                        if image is not None:
                            with self._condition:
                                self._latest = (image, received)
                                self._condition.notify_all()
                        failures = 0
                except grpc.RpcError as exc:
                    if self._stop.is_set():
                        return
                    if exc.code() in {
                        grpc.StatusCode.UNIMPLEMENTED,
                        grpc.StatusCode.INVALID_ARGUMENT,
                        grpc.StatusCode.PERMISSION_DENIED,
                        grpc.StatusCode.UNAUTHENTICATED,
                    }:
                        raise
                finally:
                    if call is not None:
                        call.cancel()
                    with self._condition:
                        self._call = None
                failures += 1
                self._stop.wait(min(1.0, 0.1 * 2 ** min(failures - 1, 4)))
        except Exception as exc:
            with self._condition:
                self._fatal = exc
                self._condition.notify_all()

    def _open_local_stream(self):
        empty = self.sdk.message("google.protobuf.Empty")
        reply_type = type(self.sdk.message("sensor_msgs.CompressedImage"))
        return self.sdk.channel.unary_stream(
            "/xr.sdk.HeadCamera/GetRGBVideoStream",
            request_serializer=type(empty).SerializeToString,
            response_deserializer=reply_type.FromString,
        )(empty)

    def read(self, timeout_s: float = 2.0):
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while not self._stop.is_set():
                if self._fatal is not None:
                    raise RuntimeError(f"Quanta head camera failed: {self._fatal}")
                if self._latest is not None:
                    image, received = self._latest
                    self._latest = None
                    if time.monotonic() - received < 0.5:
                        self.last_received_s = received
                        return True, image.copy()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, None
                self._condition.wait(remaining)
        return False, None

    def release(self) -> None:
        self._stop.set()
        with self._condition:
            if self._call is not None:
                self._call.cancel()
            self._condition.notify_all()
        if self.sdk is not None:
            self.sdk.close()
        if self._robot is not None:
            close = getattr(self._robot, "close", None)
            if close is not None:
                close()
        self._thread.join(timeout=2.0)
