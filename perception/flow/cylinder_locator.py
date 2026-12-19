"""Locate a graduated-cylinder body first, then its projected opening."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CylinderRim:
    cx: float
    cy: float
    rx: float
    ry: float
    angle_deg: float
    score: float


@dataclass(frozen=True)
class CylinderLocatorConfig:
    min_body_length_px: float = 85.0
    min_body_width_px: float = 10.0
    max_body_width_px: float = 70.0
    min_body_length_to_width: float = 3.8
    max_side_angle_difference_deg: float = 12.0
    min_side_vertical_component: float = 0.55
    required_stable_frames: int = 6
    center_tolerance_px: float = 10.0
    radius_tolerance_fraction: float = 0.25
    max_side_candidates: int = 60
    max_rim_candidates: int = 120


@dataclass(frozen=True)
class _Side:
    top: np.ndarray
    bottom: np.ndarray
    unit: np.ndarray
    length: float


class AutomaticCylinderLocator:
    """Reject isolated rings by requiring a long, parallel-sided vessel body."""

    def __init__(self, config: CylinderLocatorConfig | None = None) -> None:
        self.config = config or CylinderLocatorConfig()
        self._history: deque[CylinderRim] = deque(
            maxlen=self.config.required_stable_frames
        )

    def reset(self) -> None:
        self._history.clear()

    def process(self, frame: np.ndarray) -> tuple[CylinderRim | None, np.ndarray]:
        if frame is None or frame.ndim != 3:
            raise ValueError("expected a BGR frame")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        edges = cv2.Canny(blurred, 25, 90)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=24,
            minLineLength=round(self.config.min_body_length_px),
            maxLineGap=18,
        )
        sides = self._sides(lines)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        rims = self._ellipse_candidates(contours)
        candidates = self._body_supported_rims(sides, rims)

        debug = frame.copy()
        for side in sides:
            cv2.line(
                debug,
                tuple(np.rint(side.top).astype(int)),
                tuple(np.rint(side.bottom).astype(int)),
                (255, 120, 0),
                1,
            )
        for candidate in sorted(candidates, key=lambda item: item.score)[-5:]:
            cv2.ellipse(
                debug,
                (round(candidate.cx), round(candidate.cy)),
                (round(candidate.rx), round(candidate.ry)),
                candidate.angle_deg,
                0,
                360,
                (0, 165, 255),
                1,
            )
        if not candidates:
            self._history.clear()
            return None, debug

        best = max(candidates, key=lambda item: item.score)
        if self._history and not self._compatible(self._history[-1], best):
            self._history.clear()
        self._history.append(best)
        if len(self._history) < self.config.required_stable_frames:
            return None, debug
        if not all(self._compatible(self._history[0], item) for item in self._history):
            self._history.clear()
            return None, debug

        rim = CylinderRim(
            cx=float(np.median([item.cx for item in self._history])),
            cy=float(np.median([item.cy for item in self._history])),
            rx=float(np.median([item.rx for item in self._history])),
            ry=float(np.median([item.ry for item in self._history])),
            angle_deg=float(np.median([item.angle_deg for item in self._history])),
            score=float(np.mean([item.score for item in self._history])),
        )
        cv2.ellipse(
            debug,
            (round(rim.cx), round(rim.cy)),
            (round(rim.rx), round(rim.ry)),
            rim.angle_deg,
            0,
            360,
            (0, 255, 0),
            3,
        )
        return rim, debug

    def _sides(self, lines) -> list[_Side]:
        if lines is None:
            return []
        result = []
        values = np.asarray(lines).reshape(-1, 4)
        for raw in values:
            first = np.array(raw[:2], dtype=float)
            second = np.array(raw[2:], dtype=float)
            vector = second - first
            length = float(np.linalg.norm(vector))
            if length < self.config.min_body_length_px:
                continue
            unit = vector / length
            if unit[1] < 0:
                first, second, unit = second, first, -unit
            if unit[1] < self.config.min_side_vertical_component:
                continue
            result.append(_Side(first, second, unit, length))
        return sorted(result, key=lambda item: item.length, reverse=True)[
            : self.config.max_side_candidates
        ]

    def _ellipse_candidates(self, contours) -> list[CylinderRim]:
        result = []
        for contour in contours:
            if len(contour) < 12:
                continue
            (cx, cy), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
            major = max(axis_a, axis_b) / 2.0
            minor = min(axis_a, axis_b) / 2.0
            if not 4.0 <= major <= self.config.max_body_width_px * 1.3:
                continue
            if not 1.5 <= minor <= self.config.max_body_width_px * 0.7:
                continue
            if axis_a >= axis_b:
                rx, ry, rim_angle = axis_a / 2.0, axis_b / 2.0, angle
            else:
                rx, ry, rim_angle = axis_b / 2.0, axis_a / 2.0, angle + 90.0
            perimeter = cv2.arcLength(contour, True)
            score = min(1.0, perimeter / max(2 * math.pi * major, 1.0))
            result.append(CylinderRim(cx, cy, rx, ry, rim_angle, score))
        return sorted(result, key=lambda item: item.score, reverse=True)[
            : self.config.max_rim_candidates
        ]

    def _body_supported_rims(self, sides, rims) -> list[CylinderRim]:
        candidates = []
        max_angle = math.radians(self.config.max_side_angle_difference_deg)
        for index, left in enumerate(sides):
            for right in sides[index + 1 :]:
                angle = math.acos(float(np.clip(np.dot(left.unit, right.unit), -1, 1)))
                if angle > max_angle:
                    continue
                axis = left.unit + right.unit
                axis /= np.linalg.norm(axis)
                normal = np.array([axis[1], -axis[0]])
                midpoint_delta = (right.top + right.bottom - left.top - left.bottom) / 2
                width = abs(float(np.dot(midpoint_delta, normal)))
                if not self.config.min_body_width_px <= width <= self.config.max_body_width_px:
                    continue
                top_center = (left.top + right.top) / 2
                bottom_center = (left.bottom + right.bottom) / 2
                body_length = float(np.dot(bottom_center - top_center, axis))
                if body_length < self.config.min_body_length_px:
                    continue
                if body_length / width < self.config.min_body_length_to_width:
                    continue
                rim = self._rim_near_body_top(rims, top_center, axis, width)
                if rim is None:
                    continue
                parallel_score = 1.0 - angle / max_angle
                length_score = min(1.0, body_length / 140.0)
                score = 0.55 * rim.score + 0.25 * parallel_score + 0.20 * length_score
                candidates.append(
                    CylinderRim(rim.cx, rim.cy, rim.rx, rim.ry, rim.angle_deg, score)
                )
        return candidates

    def _rim_near_body_top(self, rims, top_center, body_axis, body_width):
        best = None
        body_angle = math.degrees(math.atan2(body_axis[1], body_axis[0]))
        for rim in rims:
            cx, cy = rim.cx, rim.cy
            if not 0.25 * body_width <= rim.rx <= 1.3 * body_width:
                continue
            if not 1.5 <= rim.ry <= 0.7 * body_width:
                continue
            offset = np.array([cx, cy]) - top_center
            along = float(np.dot(offset, body_axis))
            across = abs(float(body_axis[0] * offset[1] - body_axis[1] * offset[0]))
            if not -0.5 * body_width <= along <= 0.8 * body_width:
                continue
            if across > 0.65 * body_width:
                continue
            width_match = 1.0 - min(1.0, abs(2 * rim.rx - body_width) / body_width)
            center_match = 1.0 - min(1.0, math.hypot(along, across) / body_width)
            # The opening major axis should be roughly perpendicular to the body axis.
            expected = (body_angle + 90.0) % 180.0
            angle_error = abs(((rim.angle_deg - expected + 90.0) % 180.0) - 90.0)
            orientation_match = 1.0 - min(1.0, angle_error / 45.0)
            score = (
                0.40 * width_match
                + 0.30 * center_match
                + 0.15 * orientation_match
                + 0.15 * rim.score
            )
            candidate = CylinderRim(
                cx, cy, rim.rx, rim.ry, rim.angle_deg, score
            )
            if best is None or candidate.score > best.score:
                best = candidate
        return best

    def _compatible(self, left: CylinderRim, right: CylinderRim) -> bool:
        center_distance = math.hypot(left.cx - right.cx, left.cy - right.cy)
        radius_change = max(
            abs(left.rx - right.rx) / max(left.rx, 1.0),
            abs(left.ry - right.ry) / max(left.ry, 1.0),
        )
        return (
            center_distance <= self.config.center_tolerance_px
            and radius_change <= self.config.radius_tolerance_fraction
        )
