"""Classical-vision detector for a colored moving liquid stream.

The cylinder rim is represented by a calibrated ellipse in image coordinates.
The detector combines an HSV color mask with frame differencing, then estimates
the stream landing point from foreground pixels nearest the cylinder center.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FlowDetectorConfig:
    cylinder_cx: float
    cylinder_cy: float
    cylinder_rx: float
    cylinder_ry: float
    cylinder_inner_diameter_mm: float
    cylinder_angle_deg: float = 0.0
    hsv_lower: tuple[int, int, int] = (85, 50, 40)
    hsv_upper: tuple[int, int, int] = (140, 255, 255)
    motion_threshold: int = 18
    min_stream_pixels: int = 30
    landing_band_scale: float = 1.8
    safe_radius_scale: float = 0.72
    color_or_motion: bool = False

    def __post_init__(self) -> None:
        values = (
            self.cylinder_cx,
            self.cylinder_cy,
            self.cylinder_rx,
            self.cylinder_ry,
            self.cylinder_inner_diameter_mm,
            self.cylinder_angle_deg,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("cylinder calibration values must be finite")
        if self.cylinder_rx <= 0 or self.cylinder_ry <= 0:
            raise ValueError("cylinder ellipse radii must be positive")
        if self.cylinder_inner_diameter_mm <= 0:
            raise ValueError("cylinder inner diameter must be positive")
        if not 0 < self.safe_radius_scale < 1:
            raise ValueError("safe_radius_scale must be in 0..1")
        if self.landing_band_scale < 1:
            raise ValueError("landing_band_scale must be at least 1")
        if self.min_stream_pixels <= 0 or not 0 <= self.motion_threshold <= 255:
            raise ValueError("invalid stream detector thresholds")
        for bound in (*self.hsv_lower, *self.hsv_upper):
            if not 0 <= bound <= 255:
                raise ValueError("HSV bounds must be in 0..255")


@dataclass(frozen=True)
class FlowDetection:
    status: str
    flow_detected: bool
    inside_cylinder: bool
    error_x_mm: float | None
    error_y_mm: float | None
    confidence: float
    reason: str | None = None
    impact_x_px: float | None = None
    impact_y_px: float | None = None

    def as_payload(self) -> dict:
        return {
            "status": self.status,
            "flow_detected": self.flow_detected,
            "inside_cylinder": self.inside_cylinder,
            "error_x_mm": self.error_x_mm,
            "error_y_mm": self.error_y_mm,
            "confidence": self.confidence,
            "reason": self.reason,
            "impact_x_px": self.impact_x_px,
            "impact_y_px": self.impact_y_px,
        }


class FlowDetector:
    def __init__(self, config: FlowDetectorConfig) -> None:
        self.config = config
        self._previous_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._previous_gray = None

    def process(self, frame: np.ndarray) -> tuple[FlowDetection, np.ndarray]:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("expected a BGR image with shape HxWx3")
        height, width = frame.shape[:2]
        cfg = self.config
        if not (0 <= cfg.cylinder_cx < width and 0 <= cfg.cylinder_cy < height):
            raise ValueError("cylinder center is outside the image")

        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        color_mask = cv2.inRange(
            hsv,
            np.array(cfg.hsv_lower, dtype=np.uint8),
            np.array(cfg.hsv_upper, dtype=np.uint8),
        )
        if self._previous_gray is None:
            motion_mask = np.zeros_like(gray)
        else:
            difference = cv2.absdiff(gray, self._previous_gray)
            _, motion_mask = cv2.threshold(
                difference, cfg.motion_threshold, 255, cv2.THRESH_BINARY
            )
        self._previous_gray = gray

        if cfg.color_or_motion:
            stream_mask = cv2.bitwise_or(color_mask, motion_mask)
        else:
            stream_mask = cv2.bitwise_and(color_mask, motion_mask)
        kernel = np.ones((3, 3), np.uint8)
        stream_mask = cv2.morphologyEx(stream_mask, cv2.MORPH_OPEN, kernel)
        stream_mask = cv2.morphologyEx(stream_mask, cv2.MORPH_CLOSE, kernel)

        yy, xx = np.indices(stream_mask.shape)
        local_x, local_y = _rotate_to_ellipse(
            xx - cfg.cylinder_cx,
            yy - cfg.cylinder_cy,
            cfg.cylinder_angle_deg,
        )
        normalized = (
            (local_x / (cfg.cylinder_rx * cfg.landing_band_scale)) ** 2
            + (local_y / (cfg.cylinder_ry * cfg.landing_band_scale)) ** 2
        )
        nearby = (stream_mask > 0) & (normalized <= 1.0)
        nearby_count = int(np.count_nonzero(nearby))

        debug = frame.copy()
        center = (round(cfg.cylinder_cx), round(cfg.cylinder_cy))
        axes = (round(cfg.cylinder_rx), round(cfg.cylinder_ry))
        safe_axes = (
            round(cfg.cylinder_rx * cfg.safe_radius_scale),
            round(cfg.cylinder_ry * cfg.safe_radius_scale),
        )
        cv2.ellipse(debug, center, axes, cfg.cylinder_angle_deg, 0, 360, (0, 255, 255), 2)
        cv2.ellipse(debug, center, safe_axes, cfg.cylinder_angle_deg, 0, 360, (0, 255, 0), 2)
        debug[stream_mask > 0] = (
            0.35 * debug[stream_mask > 0] + 0.65 * np.array([255, 0, 255])
        ).astype(np.uint8)

        if nearby_count < cfg.min_stream_pixels:
            confidence = min(0.49, nearby_count / cfg.min_stream_pixels * 0.49)
            return (
                FlowDetection(
                    status="ok",
                    flow_detected=False,
                    inside_cylinder=False,
                    error_x_mm=None,
                    error_y_mm=None,
                    confidence=confidence,
                    reason="not_enough_stream_pixels",
                ),
                debug,
            )

        points_y, points_x = np.nonzero(nearby)
        points_local_x, points_local_y = _rotate_to_ellipse(
            points_x - cfg.cylinder_cx,
            points_y - cfg.cylinder_cy,
            cfg.cylinder_angle_deg,
        )
        distance = (points_local_x / cfg.cylinder_rx) ** 2 + (
            points_local_y / cfg.cylinder_ry
        ) ** 2
        sample_count = max(10, min(len(distance), cfg.min_stream_pixels * 2))
        nearest_indices = np.argpartition(distance, sample_count - 1)[:sample_count]
        impact_x = float(np.median(points_x[nearest_indices]))
        impact_y = float(np.median(points_y[nearest_indices]))

        impact_local_x, impact_local_y = _rotate_to_ellipse(
            impact_x - cfg.cylinder_cx,
            impact_y - cfg.cylinder_cy,
            cfg.cylinder_angle_deg,
        )
        normalized_x = float(impact_local_x / cfg.cylinder_rx)
        normalized_y = float(impact_local_y / cfg.cylinder_ry)
        radius = math.hypot(normalized_x, normalized_y)
        inside = radius <= cfg.safe_radius_scale
        cylinder_radius_mm = cfg.cylinder_inner_diameter_mm / 2.0
        error_x_mm = normalized_x * cylinder_radius_mm
        error_y_mm = normalized_y * cylinder_radius_mm
        pixel_confidence = min(1.0, nearby_count / (cfg.min_stream_pixels * 4))
        margin_confidence = max(0.0, 1.0 - abs(radius - cfg.safe_radius_scale))
        confidence = max(0.5, min(1.0, 0.7 * pixel_confidence + 0.3 * margin_confidence))

        cv2.circle(debug, (round(impact_x), round(impact_y)), 6, (0, 0, 255), -1)
        cv2.line(debug, center, (round(impact_x), round(impact_y)), (255, 255, 0), 2)
        return (
            FlowDetection(
                status="ok",
                flow_detected=True,
                inside_cylinder=inside,
                error_x_mm=error_x_mm,
                error_y_mm=error_y_mm,
                confidence=confidence,
                impact_x_px=impact_x,
                impact_y_px=impact_y,
            ),
            debug,
        )


def _rotate_to_ellipse(x, y, angle_deg):
    angle = math.radians(angle_deg)
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return cosine * x + sine * y, -sine * x + cosine * y
