"""HTTP service exposing buffered head-camera stream landing detections."""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from .detector import FlowDetection, FlowDetector, FlowDetectorConfig
from .cylinder_locator import AutomaticCylinderLocator
from .quanta_head_camera import QuantaHeadCamera


class DetectionBuffer:
    def __init__(self, retain_s: float) -> None:
        self.retain_s = retain_s
        self._lock = threading.Lock()
        self._latest_observation: tuple[float, FlowDetection] | None = None
        self._latest_flow: tuple[float, FlowDetection] | None = None

    def update(self, detection: FlowDetection) -> None:
        with self._lock:
            item = (time.monotonic(), detection)
            self._latest_observation = item
            if detection.flow_detected:
                self._latest_flow = item

    def payload(self) -> dict:
        with self._lock:
            flow = self._latest_flow
            observation = self._latest_observation
        now = time.monotonic()
        item = flow if flow is not None and now - flow[0] <= self.retain_s else observation
        if item is None or now - item[0] > self.retain_s:
            return {
                "status": "unreadable",
                "flow_detected": False,
                "inside_cylinder": False,
                "confidence": 0.0,
                "reason": "no_recent_observation",
            }
        captured, detection = item
        payload = detection.as_payload()
        payload["age_ms"] = round((now - captured) * 1000, 1)
        return payload

    def clear(self) -> None:
        with self._lock:
            self._latest_observation = None
            self._latest_flow = None


class FlowWorker:
    def __init__(
        self,
        camera,
        detector,
        buffer,
        debug_path: Path | None,
        *,
        locator=None,
        cylinder_diameter_mm: float | None = None,
        detector_options: dict | None = None,
    ) -> None:
        self.camera = camera
        self.detector = detector
        self.buffer = buffer
        self.debug_path = debug_path
        self.locator = locator
        self.cylinder_diameter_mm = cylinder_diameter_mm
        self.detector_options = detector_options or {}
        self.calibration = None
        self.stop = threading.Event()
        self.fatal: Exception | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        try:
            while not self.stop.is_set():
                ok, frame = self.camera.read(timeout_s=1.0)
                if not ok:
                    continue
                if self.detector is None:
                    rim, debug = self.locator.process(frame)
                    if rim is None:
                        self._write_debug(debug)
                        continue
                    self.calibration = rim
                    self.detector = FlowDetector(
                        FlowDetectorConfig(
                            cylinder_cx=rim.cx,
                            cylinder_cy=rim.cy,
                            cylinder_rx=rim.rx,
                            cylinder_ry=rim.ry,
                            cylinder_inner_diameter_mm=self.cylinder_diameter_mm,
                            cylinder_angle_deg=rim.angle_deg,
                            **self.detector_options,
                        )
                    )
                    print(
                        "automatically locked cylinder rim: "
                        f"center=({rim.cx:.1f}, {rim.cy:.1f}), "
                        f"radii=({rim.rx:.1f}, {rim.ry:.1f}), score={rim.score:.2f}"
                    )
                detection, debug = self.detector.process(frame)
                self.buffer.update(detection)
                self._write_debug(debug)
        except Exception as exc:
            self.fatal = exc

    def _write_debug(self, image) -> None:
        if self.debug_path is not None:
            self.debug_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.debug_path), image)

    def close(self) -> None:
        self.stop.set()
        self.camera.release()
        self.thread.join(timeout=2.0)


def make_handler(buffer: DetectionBuffer, worker: FlowWorker):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/read":
                if worker.fatal is not None:
                    self._json(503, {"status": "unreadable", "reason": str(worker.fatal)})
                elif worker.detector is None:
                    self._json(503, {"status": "unreadable", "reason": "cylinder_not_locked"})
                else:
                    self._json(200, buffer.payload())
                return
            if self.path == "/healthz":
                ready = worker.fatal is None and worker.detector is not None
                self._json(
                    200 if ready else 503,
                    {
                        "ok": ready,
                        "camera_ok": worker.fatal is None,
                        "cylinder_locked": worker.detector is not None,
                    },
                )
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/reset":
                if worker.fatal is not None or worker.detector is None:
                    self._json(503, {"ok": False, "reason": "flow_observation_not_ready"})
                    return
                buffer.clear()
                self._json(200, {"ok": True})
                return
            self._json(404, {"error": "not found"})

        def log_message(self, format, *args):
            return

        def _json(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8446)
    parser.add_argument(
        "--server",
        default="192.168.31.124:50051",
        help="remote X2Robot SDK endpoint; use 'local' for robot-local quanta_sdk",
    )
    parser.add_argument("--cylinder-cx", type=float)
    parser.add_argument("--cylinder-cy", type=float)
    parser.add_argument("--cylinder-rx", type=float)
    parser.add_argument("--cylinder-ry", type=float)
    parser.add_argument("--cylinder-diameter-mm", type=float, required=True)
    parser.add_argument("--hsv-lower", type=int, nargs=3, default=(85, 50, 40))
    parser.add_argument("--hsv-upper", type=int, nargs=3, default=(140, 255, 255))
    parser.add_argument("--motion-threshold", type=int, default=18)
    parser.add_argument("--min-stream-pixels", type=int, default=30)
    parser.add_argument("--safe-radius-scale", type=float, default=0.72)
    parser.add_argument("--retain-seconds", type=float, default=3.0)
    parser.add_argument("--debug-image", type=Path, default=Path("/tmp/flow-debug.jpg"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ellipse_values = (
        args.cylinder_cx,
        args.cylinder_cy,
        args.cylinder_rx,
        args.cylinder_ry,
    )
    if any(value is not None for value in ellipse_values) and not all(
        value is not None for value in ellipse_values
    ):
        raise ValueError("provide all cylinder ellipse values or none for automatic mode")
    detector_options = dict(
        hsv_lower=tuple(args.hsv_lower),
        hsv_upper=tuple(args.hsv_upper),
        motion_threshold=args.motion_threshold,
        min_stream_pixels=args.min_stream_pixels,
        safe_radius_scale=args.safe_radius_scale,
    )
    if all(value is not None for value in ellipse_values):
        config = FlowDetectorConfig(
            cylinder_cx=args.cylinder_cx,
            cylinder_cy=args.cylinder_cy,
            cylinder_rx=args.cylinder_rx,
            cylinder_ry=args.cylinder_ry,
            cylinder_inner_diameter_mm=args.cylinder_diameter_mm,
            **detector_options,
        )
        detector = FlowDetector(config)
        locator = None
    else:
        detector = None
        locator = AutomaticCylinderLocator()
    camera = QuantaHeadCamera(None if args.server == "local" else args.server)
    buffer = DetectionBuffer(args.retain_seconds)
    worker = FlowWorker(
        camera,
        detector,
        buffer,
        args.debug_image,
        locator=locator,
        cylinder_diameter_mm=args.cylinder_diameter_mm,
        detector_options=detector_options,
    )
    worker.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(buffer, worker))
    print(f"flow service listening on http://{args.host}:{args.port}")
    print(f"debug image: {args.debug_image}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
