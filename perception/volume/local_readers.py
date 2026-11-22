"""Fixed-view and template-registered readers for the 5–50 mL cylinder."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .calibration import Calibration
from .meniscus import detect_meniscus
from .result import Reading


@dataclass(frozen=True)
class _Match:
    ml: int
    y: float          # Current row of the tick, not the row of the printed digit.
    x: float          # Current horizontal centre of the template.
    scale: float
    score: float


def _ink_image(image):
    """Emphasize printed strokes over gradual changes in illumination/dye."""
    # A transparent dye usually transmits at least one bright colour channel.
    gray = image.max(axis=2).astype(np.float32)
    return cv2.GaussianBlur(gray, (0, 0), 2.5) - gray


def _find_mark(frame, reference, cal, ml):
    x, y, w, h = cal.templates[ml]
    patch = reference[y:y+h, x:x+w]
    # Wrist returns are expected near the calibrated pose. A local search also
    # limits confusion between identical short ticks and similar printed digits.
    height, width = frame.shape
    mx, my = max(12, width // 8), max(12, height // 8)
    left, top = max(0, x - mx), max(0, y - my)
    search = frame[top:min(height, y+h+my), left:min(width, x+w+mx)]
    energy = cv2.integral(search * search)
    best = None
    for scale in (1.0, 0.95, 1.05, 0.90, 1.10):
        tw, th = round(w * scale), round(h * scale)
        if min(tw, th) < 3 or tw > search.shape[1] or th > search.shape[0]:
            continue
        template = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_LINEAR)
        if np.std(template) < 1.0:
            continue
        scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        # Normalized correlations on blank, nearly zero-energy windows can
        # have extreme numerical peaks. Exclude them before ranking locations.
        window_energy = (energy[th:, tw:] - energy[:-th, tw:]
                         - energy[th:, :-tw] + energy[:-th, :-tw])
        scores[window_energy < 4 * tw * th] = -1
        _, score, _, (px, py) = cv2.minMaxLoc(scores)
        if score < 0.62 or (best and score <= best.score):
            continue
        # Require a unique location; suppress the neighbourhood of this peak
        # before comparing it with an alternative occurrence in the same image.
        dx, dy = max(2, tw // 3), max(2, th // 3)
        scores[max(0, py-dy):py+dy+1, max(0, px-dx):px+dx+1] = -1
        if score - scores.max() < 0.035:
            continue
        tick_y = top + py + (cal.anchors[ml] - y) * th / h
        best = _Match(ml, tick_y, left + px + tw / 2, th / h, score)
    return best


def _reference_x(cal, ml):
    x, _, w, _ = cal.templates[ml]
    return x + w / 2


def _register(cal, matches):
    """Choose labels consistent with the same approximate scale and translation."""
    if len(matches) == 1:
        anchor = matches[0]
        return matches, anchor.scale

    best, best_scale = [], 1.0
    pitch = (cal.anchors[5] - cal.anchors[50]) / 45
    for a, b in combinations(matches, 2):
        scale = (a.y - b.y) / (cal.anchors[a.ml] - cal.anchors[b.ml])
        if not 0.82 <= scale <= 1.20:
            continue
        inliers = []
        for mark in matches:
            pred_y = a.y + scale * (cal.anchors[mark.ml] - cal.anchors[a.ml])
            pred_x = a.x + scale * (_reference_x(cal, mark.ml) - _reference_x(cal, a.ml))
            if (abs(pred_y - mark.y) <= max(2.0, pitch * 0.65)
                    and abs(pred_x - mark.x) <= max(4.0, pitch * 1.5)
                    and abs(mark.scale - scale) <= 0.15):
                inliers.append(mark)
        if len(inliers) >= 2 and (len(inliers), sum(m.score for m in inliers)) > (
                len(best), sum(m.score for m in best)):
            best, best_scale = inliers, scale
    return best, best_scale


def _move_roi(roi, cal, anchor, scale):
    x, y, w, h = roi
    return (round(anchor.x + (x - _reference_x(cal, anchor.ml)) * scale),
            round(anchor.y + (y - cal.anchors[anchor.ml]) * scale),
            round(w * scale), round(h * scale))


def _five_ml_tick(image, cal, ten, scale):
    """Find each of the five real 1 mL intervals below the labelled 10 mL tick."""
    x, y, w, h = _move_roi(cal.low_ticks_roi, cal, ten, scale)
    pitch = (cal.anchors[5] - cal.anchors[10]) * scale / 5
    # Sample just beyond the first/last stroke to measure its local contrast.
    pad = max(2, round(pitch / 2))
    top, bottom = max(0, y - pad), min(image.shape[0], y + h + pad)
    left, right = max(0, x), min(image.shape[1], x + w)
    if pitch < 2 or right <= left or bottom <= top:
        return None
    gray = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    profile = gray.mean(axis=1).astype(np.float32)
    kernel = np.ones((max(3, round(pitch) | 1), 1), np.uint8)
    # Vertical black-hat highlights narrow dark strokes against their own
    # surrounding rows. Monotone shading at the liquid boundary is suppressed.
    contrast = cv2.morphologyEx(profile[:, None], cv2.MORPH_BLACKHAT, kernel).ravel()
    prev = ten.y
    for index in range(1, 6):
        expected = ten.y + index * pitch
        lo = max(1, int(np.ceil(expected - top - pitch * 0.42)))
        hi = min(len(profile) - 2, int(np.floor(expected - top + pitch * 0.42)))
        if hi < lo:
            return None
        weights = contrast[lo:hi+1]
        peak = weights.max()
        if peak < 5:
            return None
        strong = weights >= peak * 0.7
        row = top + lo + np.average(np.flatnonzero(strong), weights=weights[strong])
        if not 0.55 * pitch <= row - prev <= 1.45 * pitch:
            return None
        prev = float(row)
    return prev


def _interpolate(method, y, anchors):
    ticks = sorted(anchors.items(), reverse=True)  # high volumes are at smaller image rows
    if not ticks:
        return Reading(method, "unreadable", reason="no_scale_marks")
    if any(a[1] >= b[1] for a, b in zip(ticks, ticks[1:])):
        return Reading(method, "unreadable", reason="inconsistent_scale_marks")
    if ticks[0][0] == 50 and y < ticks[0][1] - 0.5:
        return Reading(method, "above_range")
    if ticks[-1][0] == 5 and y > ticks[-1][1] + 0.5:
        return Reading(method, "below_range")
    if len(ticks) < 2:
        return Reading(method, "unreadable", reason="missing_bracketing_marks")
    # Round-off at a true endpoint is at most half a pixel.
    for ml, row in (ticks[0], ticks[-1]):
        if abs(y - row) <= 0.5:
            return Reading(method, "ok", float(ml))
    for (upper, top), (lower, bottom) in zip(ticks, ticks[1:]):
        if top <= y <= bottom:
            fraction = (y - top) / (bottom - top)
            return Reading(method, "ok", float(upper + fraction * (lower - upper)))
    return Reading(method, "unreadable", reason="missing_bracketing_marks")


def read_local(image: np.ndarray, method: str, calibration: Calibration):
    if method not in ("fixed", "template"):
        raise ValueError(f"Unknown local reader: {method}")
    if image.shape[1::-1] != tuple(calibration.size):
        return Reading(method, "unreadable", reason="calibration_size_mismatch"), {}

    roi = calibration.liquid_roi
    anchors = calibration.anchors
    if method == "template":
        frame, reference = _ink_image(image), _ink_image(calibration.reference)
        matches = []
        for ml in calibration.templates:
            mark = _find_mark(frame, reference, calibration, ml)
            if mark:
                matches.append(mark)
        matches, scale = _register(calibration, matches)
        if not matches:
            return Reading(method, "unreadable", reason="no_consistent_scale_marks"), {}
        anchor = max(matches, key=lambda m: m.score)
        roi = _move_roi(roi, calibration, anchor, scale)
        anchors = {mark.ml: mark.y for mark in matches}
        ten = next((m for m in matches if m.ml == 10), None)
        if ten:
            five = _five_ml_tick(image, calibration, ten, scale)
            if five is not None:
                anchors[5] = five

    y, points = detect_meniscus(image, roi)
    diagnostics = {"liquid_roi": roi, "anchors": anchors, "meniscus_y": y, "contour": points}
    if y is None:
        return Reading(method, "unreadable", reason="meniscus_not_visible"), diagnostics
    return _interpolate(method, y, anchors), diagnostics


def draw_debug(image, reading, diagnostics):
    """Overlay the actual coordinates used by the reader on a copy of the frame."""
    canvas = image.copy()
    if "liquid_roi" in diagnostics:
        x, y, w, h = diagnostics["liquid_roi"]
        cv2.rectangle(canvas, (x, y), (x+w-1, y+h-1), (205, 160, 35), 1)
        for ml, row in diagnostics["anchors"].items():
            py = round(row)
            cv2.line(canvas, (x-5, py), (x+4, py), (80, 210, 80), 1)
            cv2.putText(canvas, str(ml), (max(0, x-28), py+3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 210, 80), 1)
        for px, py in diagnostics["contour"]:
            cv2.circle(canvas, (px, round(py)), 2, (200, 50, 220), -1)
        if diagnostics["meniscus_y"] is not None:
            py = round(diagnostics["meniscus_y"])
            cv2.line(canvas, (x, py), (x+w-1, py), (0, 210, 255), 1)
    label = reading.reason or reading.status
    if reading.volume_ml is not None:
        label = f"{reading.volume_ml:.2f} mL"
    cv2.putText(canvas, f"{reading.method}: {label}", (5, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 230), 1, cv2.LINE_AA)
    return canvas
