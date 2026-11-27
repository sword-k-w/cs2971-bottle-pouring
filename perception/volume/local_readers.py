"""Fixed-view and template-registered readers for the 5–50 mL cylinder."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .calibration import Calibration
from .cylinder_scale import find_scale_run
from .meniscus import detect_meniscus
from .result import Reading
from .tick_scale import measure_ticks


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


def _find_mark(frame, reference, cal, ml, *, bounds=None, scales=(1.0, 0.95, 1.05, 0.90, 1.10)):
    x, y, w, h = cal.templates[ml]
    patch = reference[y:y+h, x:x+w]
    # Wrist returns are expected near the calibrated pose. A local search also
    # limits confusion between identical short ticks and similar printed digits.
    height, width = frame.shape
    mx, my = max(12, width // 8), max(12, height // 8)
    left, top = max(0, x - mx), max(0, y - my)
    right, bottom = min(width, x+w+mx), min(height, y+h+my)
    if bounds is not None:
        left, top, right, bottom = bounds
    if bottom <= top or right <= left:
        return None
    search = frame[top:bottom, left:right]
    if not search.size:
        return None
    energy = cv2.integral(search * search)
    best = None
    for scale in scales:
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


def _locate_print(image, cal, *, target_mask=None, blue=False):
    """Locate the printed scale throughout the photo using local stroke features."""
    mask = np.zeros(cal.reference.shape[:2], np.uint8)
    for x, y, w, h in cal.templates.values():
        mask[y:y+h, x:x+w] = 255
    sift = cv2.SIFT_create(contrastThreshold=0.012) if blue else cv2.SIFT_create()
    def features(photo, region=None):
        gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
        if blue:
            gray = cv2.createCLAHE(3.0, (24, 24)).apply(gray)
        return sift.detectAndCompute(gray, region)

    source, descriptors = features(cal.reference, mask)
    target, observed = features(image, target_mask)
    if descriptors is None or observed is None or len(target) < 2:
        return []
    pairs = cv2.BFMatcher().knnMatch(descriptors, observed, k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    if len(good) < 8:
        return []
    src = np.float32([source[m.queryIdx].pt for m in good])
    dst = np.float32([target[m.trainIdx].pt for m in good])
    transform, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4)
    if transform is None or inliers is None or inliers.sum() < 8:
        return []
    supported = src[inliers.ravel().astype(bool)]
    matches = []
    for ml, (x, y, w, h) in cal.templates.items():
        inside = ((supported[:, 0] >= x) & (supported[:, 0] < x+w)
                  & (supported[:, 1] >= y) & (supported[:, 1] < y+h))
        if inside.sum() < 2:
            continue
        cx, cy = x+w/2, cal.anchors[ml]
        pts = np.float32([[[cx, cy], [cx, cy+h]]])
        center, below = cv2.perspectiveTransform(pts, transform)[0]
        scale = float((below[1]-center[1])/h)
        if 0.5 <= scale <= 2:
            matches.append(_Match(ml, float(center[1]), float(center[0]), scale, int(inside.sum())))
    matches.sort(key=lambda mark: mark.ml)
    if len(matches) < 2 or any(a.y <= b.y for a, b in zip(matches, matches[1:])):
        return []
    return matches


def _reference_x(cal, ml):
    x, _, w, _ = cal.templates[ml]
    return x + w / 2


def _register(cal, matches, scale_limits=(0.82, 1.20)):
    """Choose labels consistent with the same approximate scale and translation."""
    if len(matches) == 1:
        anchor = matches[0]
        return matches, anchor.scale

    best, best_scale = [], 1.0
    pitch = (cal.anchors[5] - cal.anchors[50]) / 45
    for a, b in combinations(matches, 2):
        scale = (a.y - b.y) / (cal.anchors[a.ml] - cal.anchors[b.ml])
        if not scale_limits[0] <= scale <= scale_limits[1]:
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


def _blue_column(image, cal, diagnostics):
    """Locate a connected, saturated blue fluid body at cylinder scale."""
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, w//4), max(1, h//4)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (93, 70, 25), (135, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    width = np.median([box[2] for box in cal.templates.values()])
    candidates = []
    for x, y, bw, bh, area in stats[1:]:
        if not (0.55*width <= 4*bw <= 3*width and bh >= 0.10*bw and area >= 0.30*bw*bh):
            continue
        if diagnostics.get("reading_point"):
            px, py = diagnostics["reading_point"]
            if not (4*x <= px < 4*(x+bw) and 4*y-bw <= py < 4*(y+bh)+bw):
                continue
        candidates.append((area, 4*x, 4*y, 4*bw))
    return max(candidates)[1:] if candidates else None


def _blue_marks(image, cal, existing, scale, diagnostics):
    column = _blue_column(image, cal, diagnostics)
    if column is None:
        return [], scale
    x, surface, width = column
    ref = cal.blue
    h, w = image.shape[:2]
    left, right = max(0, x-width//3), min(w, x+width+width//3)
    mask = np.zeros((h, w), np.uint8)
    mask[:, left:right] = 255
    # SIFT can recover the cylinder pose even when all original labels failed.
    features = _locate_print(image, ref, target_mask=mask, blue=True)
    found = {m.ml: m for m in features if x <= m.x <= x+width}
    known = {m.ml for m in existing}
    point = diagnostics.get("reading_point")
    surface = point[1] if point is not None else surface
    pitch = (cal.anchors[5]-cal.anchors[50])/45
    frame, reference = _ink_image(image), _ink_image(ref.reference)
    for ml in ref.templates.keys() - known - found.keys():
        # With a known pose, search where this label belongs. Otherwise use
        # the blue body's upper edge to search both sides of the liquid level.
        if existing:
            near = min(existing, key=lambda m: abs(m.ml-ml))
            expected = near.y + scale*(cal.anchors[ml]-cal.anchors[near.ml])
            radius = 2.5*pitch*scale + ref.templates[ml][3]*scale/ref.scale
            scales = (scale/ref.scale)*np.array([0.90, 0.95, 1.0, 1.05, 1.10])
        else:
            expected, radius = surface, 15*pitch*ref.scale
            scales = (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)
        bounds = left, max(0, int(expected-radius)), right, min(h, int(expected+radius))
        m = _find_mark(frame, reference, ref, ml, bounds=bounds, scales=scales)
        if m and x <= m.x <= x+width:
            found[ml] = m

    added = []
    for ml, m in found.items():
        if ml in known:
            continue
        m = _Match(ml, m.y, m.x, m.scale*ref.scale, m.score)
        if existing:
            near = min(existing, key=lambda a: abs(a.ml-ml))
            expected_y = near.y + scale*(cal.anchors[ml]-cal.anchors[near.ml])
            expected_x = near.x + scale*(_reference_x(cal, ml)-_reference_x(cal, near.ml))
            if (abs(m.y-expected_y) > pitch*scale*0.85
                    or abs(m.x-expected_x) > width*0.22
                    or abs(m.scale-scale) > 0.24*scale):
                continue
        added.append(m)
    if existing:
        return (existing+added if added else []), scale
    # A single digit with no previous pose cannot establish a reliable scale.
    marks, registered_scale = _register(cal, added, (0.5, 2.0))
    return (marks if len(marks) >= 2 else []), registered_scale


def read_local(image: np.ndarray, method: str, calibration: Calibration):
    if method not in ("fixed", "template"):
        raise ValueError(f"Unknown local reader: {method}")
    if image.shape[1::-1] != tuple(calibration.size):
        return Reading(method, "unreadable", reason="calibration_size_mismatch"), {}

    matches, scale = [], 1.0
    if method == "template":
        frame, reference = _ink_image(image), _ink_image(calibration.reference)
        for ml in calibration.templates:
            mark = _find_mark(frame, reference, calibration, ml)
            if mark:
                matches.append(mark)
        matches, scale = _register(calibration, matches)
        if not matches:
            matches = _locate_print(image, calibration)
            if matches:
                scale = max(matches, key=lambda m: m.score).scale
    result, diagnostics = _read_scale(image, method, calibration, matches, scale)
    scale_failures = ("no_consistent_scale_marks", "missing_bracketing_marks")
    if method == "template" and calibration.blue is not None and result.reason in scale_failures:
        recovered, new_scale = _blue_marks(image, calibration, matches, scale, diagnostics)
        if recovered:
            # With an existing pose, only change scale evidence. Keep the
            # original meniscus and strip coordinates when adding new labels.
            result, diagnostics = _read_scale(image, method, calibration, recovered, new_scale, diagnostics)
    if method == "template" and result.reason == "no_consistent_scale_marks":
        fallback = _read_cylinder_scale(image, calibration)
        if fallback is not None:
            return fallback
    return result, diagnostics


def _liquid_diagnostics(image, roi, anchors, pitch):
    sides = []
    point, contour, candidates, boxes = detect_meniscus(image, roi, tick_pitch=pitch, side_debug=sides)
    return {"liquid_roi": roi, "anchors": anchors, "meniscus_y": point[1] if point else None,
            "contour": contour, "side_pairs": sides, "candidates": candidates,
            "reading_point": point, "extension_rois": boxes}


def _read_cylinder_scale(image, calibration):
    run = find_scale_run(image, calibration)
    if run is None:
        return None
    diagnostics = _liquid_diagnostics(image, run.liquid_roi, {}, run.pitch)
    diagnostics["cylinder_scale"] = run.template_name
    diagnostics["tick_columns"] = run.columns
    diagnostics["counted_ticks"] = (run.column, {}, run.rows)
    y = diagnostics["meniscus_y"]
    if y is None:
        return Reading("template", "unreadable", reason="meniscus_not_visible"), diagnostics
    # All 46 entries are consecutive observed strokes; interpolation uses adjacent rows.
    reading = _interpolate("template", y, run.rows)
    if reading.status == "unreadable":
        return reading, diagnostics
    if reading.volume_ml is None:
        lower = 5 if reading.status == "below_range" else 49
    else:
        lower = min(49, max(5, int(reading.volume_ml)))
    pair = {ml: run.rows[ml] for ml in (lower, lower+1)}
    diagnostics["counted_ticks"] = (run.column, pair, run.rows)
    return reading, diagnostics


def _read_scale(image, method, calibration, matches, scale, previous=None):
    roi = calibration.liquid_roi
    anchors = calibration.anchors
    if method == "template":
        if not matches:
            return Reading(method, "unreadable", reason="no_consistent_scale_marks"), {}
        anchor = (previous or {}).get("pose_anchor") or max(matches, key=lambda m: m.score)
        roi = _move_roi(roi, calibration, anchor, scale)
        anchors = {mark.ml: mark.y for mark in matches}
        ten = next((m for m in matches if m.ml == 10), None)
        if ten:
            five = _five_ml_tick(image, calibration, ten, scale)
            if five is not None:
                anchors[5] = five

    if previous and previous.get("reading_point") is not None:
        point = previous["reading_point"]
        y = point[1]
        diagnostics = dict(previous, anchors=anchors)
    else:
        pitch = (calibration.anchors[5] - calibration.anchors[50]) / 45
        diagnostics = _liquid_diagnostics(image, roi, anchors, pitch * scale if method == "template" else None)
        point, y = diagnostics["reading_point"], diagnostics["meniscus_y"]
    if method == "template":
        diagnostics["pose_anchor"] = anchor
    if previous is not None:
        diagnostics["blue_labels"] = sorted(set(anchors) - set(previous.get("anchors", {})) - {5})
    if y is None:
        return Reading(method, "unreadable", reason="meniscus_not_visible"), diagnostics
    if method == "template":
        strip = _move_roi(calibration.low_ticks_roi, calibration, anchor, scale)
        measured = measure_ticks(image, point, {m.ml: m.y for m in matches}, calibration, scale, strip)
        if measured is not None:
            column, pair, path = measured
            diagnostics["counted_ticks"] = (column, pair, path)
            return _interpolate(method, y, pair), diagnostics
    return _interpolate(method, y, anchors), diagnostics


def draw_debug(image, reading, diagnostics):
    """Overlay the actual coordinates used by the reader on a copy of the frame."""
    canvas = image.copy()
    for x, y, w, h in diagnostics.get("extension_rois", ()):
        color = (0, 150, 255)
        cv2.rectangle(canvas, (x, y), (x+w-1, y+h-1), color, 4)
        cv2.putText(canvas, "EXT", (x+4, max(25, y-8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color, 2, cv2.LINE_AA)
    if "liquid_roi" in diagnostics:
        x, y, w, h = diagnostics["liquid_roi"]
        cv2.rectangle(canvas, (x, y), (x+w-1, y+h-1), (205, 160, 35), 1)
        for ml, row in diagnostics["anchors"].items():
            py = round(row)
            cv2.line(canvas, (x-5, py), (x+4, py), (80, 210, 80), 1)
            cv2.putText(canvas, str(ml), (max(0, x-28), py+3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 210, 80), 1)
        if "counted_ticks" in diagnostics:
            column, pair, path = diagnostics["counted_ticks"]
            for ml, row in path.items():
                py = round(row)
                tick_x = round(diagnostics.get("tick_columns", {}).get(ml, column))
                color = (255, 255, 0) if ml in pair else (200, 200, 130)
                cv2.line(canvas, (tick_x-12, py), (tick_x+12, py), color, 2)
                cv2.putText(canvas, str(ml), (tick_x+16, py-3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
        for curve in diagnostics["candidates"]:
            cv2.polylines(canvas, [np.rint(curve).astype(np.int32)], False, (255, 160, 0), 2)
        if diagnostics["contour"]:
            curve = np.rint(diagnostics["contour"]).astype(np.int32)
            cv2.polylines(canvas, [curve], False, (200, 50, 220), 3)
        junctions = []
        for pair in diagnostics["side_pairs"]:
            for branch in (pair.upper, pair.lower):
                cv2.polylines(canvas, [np.rint(branch).astype(np.int32)], False, (0, 240, 140), 3)
            junction = tuple(np.rint(pair.junction).astype(int))
            cv2.circle(canvas, junction, 6, (255, 255, 255), -1)
            junctions.append(junction)
        if len(junctions) == 2:
            cv2.line(canvas, *junctions, (255, 255, 255), 2)
        if diagnostics["meniscus_y"] is not None:
            py = round(diagnostics["meniscus_y"])
            cv2.line(canvas, (x, py), (x+w-1, py), (0, 210, 255), 1)
            px, _ = diagnostics["reading_point"]
            cv2.circle(canvas, (px, py), 5, (0, 0, 255), -1)
    if diagnostics.get("blue_labels"):
        labels = ", ".join(map(str, diagnostics["blue_labels"]))
        cv2.putText(canvas, f"Blue templates: {labels} mL", (5, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 190, 0), 2, cv2.LINE_AA)
    if diagnostics.get("cylinder_scale"):
        name = diagnostics["cylinder_scale"]
        cv2.putText(canvas, f"Cylinder strip: {name}", (5, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    label = reading.reason or reading.status
    if reading.volume_ml is not None:
        label = f"{reading.reported_volume_ml:.1f} mL"
    cv2.putText(canvas, f"{reading.method}: {label}", (5, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 230), 1, cv2.LINE_AA)
    return canvas
