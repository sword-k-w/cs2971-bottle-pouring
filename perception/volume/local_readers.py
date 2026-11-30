"""Fixed-view and tick-first readers for the 5–50 mL cylinder."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .calibration import Calibration
from .cylinder_scale import find_scale_run
from .detect_ticks import detect_ticks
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


@dataclass
class _Scale:
    """Located scale evidence, before selecting a liquid surface or reading pair."""
    strategy: str
    liquid_roi: tuple[int, int, int, int]
    anchors: dict[int, float]
    pitch: float | None
    curves: dict[int, np.ndarray] | None = None
    column: int | None = None
    columns: dict[int, float] | None = None
    matches: tuple[_Match, ...] = ()
    factor: float = 1.0
    pose_anchor: _Match | None = None
    template_name: str | None = None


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
    if len(ticks) < 2:
        return Reading(method, "unreadable", reason="missing_bracketing_marks")
    # Permit at most one mL beyond a measured range endpoint, using its
    # nearest observed neighbour. Label differences also support coarse marks.
    for (ml, row), (inner_ml, inner_row), outside, status in (
        (ticks[0], ticks[1], ticks[0][0] == 50 and y < ticks[0][1], "above_range"),
        (ticks[-1], ticks[-2], ticks[-1][0] == 5 and y > ticks[-1][1], "below_range"),
    ):
        if outside:
            excess = abs((y-row) * (inner_ml-ml) / (inner_row-row))
            if excess > 1.0 + 1e-9:
                return Reading(method, status)
            volume = ml + min(excess, 1.0) * (1 if ml == 50 else -1)
            return Reading(method, "ok", float(volume))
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
    tick_failure = None
    if method == "template":
        detection = detect_ticks(image)
        if detection.status == "ok":
            located = _direct_scale(image, detection.curves)
            if located is not None:
                # A verified full scale ends localization, even if the liquid
                # later proves invisible. Do not retry templates for liquid failures.
                return _read_scale(image, method, located, calibration)
        tick_failure = detection.reason or "insufficient_common_tick_span"

    # Direct ticks use only the current photo. The older calibrated readers
    # retain their original image-size requirement.
    if image.shape[1::-1] != tuple(calibration.size):
        diagnostics = {"tick_detection_failure": tick_failure} if tick_failure else {}
        return Reading(method, "unreadable", reason="calibration_size_mismatch"), diagnostics

    if method == "fixed":
        located = _Scale("fixed", calibration.liquid_roi, calibration.anchors, None)
        return _read_scale(image, method, located, calibration)

    matches, scale = [], 1.0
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
    located = _template_scale(image, calibration, matches, scale)
    result, diagnostics = _read_scale(image, method, located, calibration)
    scale_failures = ("no_consistent_scale_marks", "missing_bracketing_marks")
    if calibration.blue is not None and result.reason in scale_failures:
        recovered, new_scale = _blue_marks(image, calibration, matches, scale, diagnostics)
        if recovered:
            # With an existing pose, only change scale evidence. Keep the
            # original meniscus and strip coordinates when adding new labels.
            located = _template_scale(image, calibration, recovered, new_scale, diagnostics)
            result, diagnostics = _read_scale(image, method, located, calibration, diagnostics)
    if result.reason == "no_consistent_scale_marks":
        # Keep the independent center/left/right locator as the last strategy.
        run = find_scale_run(image, calibration)
        if run is not None:
            located = _Scale("cylinder_strips", run.liquid_roi, run.rows, run.pitch,
                             column=run.column, columns=run.columns, template_name=run.template_name)
            result, diagnostics = _read_scale(image, method, located, calibration)
    diagnostics["tick_detection_failure"] = tick_failure
    return result, diagnostics


def _direct_scale(image, curves):
    """Derive a central liquid ROI from observed ink, with no calibration mapping."""
    # A shared observed horizontal interval guarantees that every numbered
    # curve can be sampled at the eventual central liquid reading point.
    left = int(np.ceil(max(curve[0, 0] for curve in curves)))
    right = int(np.floor(min(curve[-1, 0] for curve in curves)))
    if right-left+1 < 9:
        return None
    column = (left+right)//2
    rows = {50-i: float(np.interp(column, curve[:, 0], curve[:, 1]))
            for i, curve in enumerate(curves)}
    gaps = np.diff(list(rows.values()))
    # In image coordinates lower-volume ticks are BELOW higher-volume ticks.
    pitch = float(np.median(gaps))
    if pitch <= 0 or np.any(gaps <= 0):
        return None
    pad = max(2*pitch, (rows[5]-rows[50])*0.10)
    top = max(0, int(np.floor(min(curves[0][:, 1])-pad)))
    bottom = min(image.shape[0], int(np.ceil(max(curves[-1][:, 1])+pad))+1)
    return _Scale("ticks", (left, top, right-left+1, bottom-top), rows, pitch,
                  curves=dict(zip(range(50, 4, -1), curves)), column=column)


def _template_scale(image, calibration, matches, scale, previous=None):
    if not matches:
        return None
    anchor = (previous or {}).get("pose_anchor") or max(matches, key=lambda m: m.score)
    roi = _move_roi(calibration.liquid_roi, calibration, anchor, scale)
    anchors = {mark.ml: mark.y for mark in matches}
    ten = next((m for m in matches if m.ml == 10), None)
    if ten:
        five = _five_ml_tick(image, calibration, ten, scale)
        if five is not None:
            anchors[5] = five
    pitch = (calibration.anchors[5]-calibration.anchors[50])*scale/45
    return _Scale("major_templates", roi, anchors, pitch, matches=tuple(matches),
                  factor=scale, pose_anchor=anchor)


def _liquid_diagnostics(image, roi, anchors, pitch):
    sides = []
    point, contour, candidates, boxes = detect_meniscus(image, roi, tick_pitch=pitch, side_debug=sides)
    return {"liquid_roi": roi, "anchors": anchors, "meniscus_y": point[1] if point else None,
            "contour": contour, "side_pairs": sides, "candidates": candidates,
            "reading_point": point, "extension_rois": boxes}


def _read_scale(image, method, located, calibration, previous=None):
    """Shared liquid selection, adjacent-tick resolution and interpolation."""
    if located is None:
        return Reading(method, "unreadable", reason="no_consistent_scale_marks"), {"strategy": "major_templates"}
    anchors = located.anchors
    if previous and previous.get("reading_point") is not None:
        point = previous["reading_point"]
        y = point[1]
        diagnostics = dict(previous, anchors=anchors)
    else:
        diagnostics = _liquid_diagnostics(image, located.liquid_roi, anchors, located.pitch)
        point, y = diagnostics["reading_point"], diagnostics["meniscus_y"]
    diagnostics["strategy"] = located.strategy
    if located.pose_anchor is not None:
        diagnostics["pose_anchor"] = located.pose_anchor
    if previous is not None:
        diagnostics["blue_labels"] = sorted(set(anchors) - set(previous.get("anchors", {})) - {5})
    if located.strategy in ("ticks", "cylinder_strips"):
        diagnostics["anchors"] = {}
        diagnostics["counted_ticks"] = (located.column, {}, anchors)
        diagnostics["tick_columns"] = located.columns or {}
        if located.curves is not None:
            diagnostics["tick_curves"] = located.curves
        if located.template_name is not None:
            diagnostics["cylinder_scale"] = located.template_name
    if y is None:
        return Reading(method, "unreadable", reason="meniscus_not_visible"), diagnostics

    if located.curves is not None:
        # Interpolate each ink curve ONLY inside its observed span, at the
        # same x as the liquid point. Never clamp or extrapolate a missing tick.
        px = point[0]
        if any(not curve[0, 0] <= px <= curve[-1, 0] for curve in located.curves.values()):
            return Reading(method, "unreadable", reason="reading_point_outside_ticks"), diagnostics
        anchors = {ml: float(np.interp(px, curve[:, 0], curve[:, 1]))
                   for ml, curve in located.curves.items()}
        diagnostics["counted_ticks"] = (px, {}, anchors)
    elif located.matches:
        strip = _move_roi(calibration.low_ticks_roi, calibration, located.pose_anchor, located.factor)
        measured = measure_ticks(image, point, {m.ml: m.y for m in located.matches},
                                 calibration, located.factor, strip)
        if measured is not None:
            column, pair, path = measured
            diagnostics["counted_ticks"] = (column, pair, path)
            anchors = pair
        # Without a measured 1 mL pair, retain the original labelled anchors.
        # Their actual volume difference is used by the same interpolator.
    return _read_from_marks(method, y, anchors, diagnostics)


def _read_from_marks(method, y, anchors, diagnostics):
    reading = _interpolate(method, y, anchors)
    pair = {}
    if reading.status != "unreadable":
        ticks = sorted(anchors.items(), reverse=True)
        if y <= ticks[0][1]:
            pair = dict(ticks[:2])
        elif y >= ticks[-1][1]:
            pair = dict(ticks[-2:])
        else:
            for upper, lower in zip(ticks, ticks[1:]):
                if upper[1] <= y <= lower[1]:
                    pair = dict((upper, lower))
                    break
    diagnostics["interpolation_marks"] = pair
    if len(pair) == 2:
        diagnostics["interpolation_interval_ml"] = max(pair)-min(pair)
    if "counted_ticks" in diagnostics:
        column, _, path = diagnostics["counted_ticks"]
        diagnostics["counted_ticks"] = (column, pair, path)
    return reading, diagnostics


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
        used_marks = diagnostics.get("interpolation_marks", {})
        for ml, row in diagnostics["anchors"].items():
            py = round(row)
            color = (255, 255, 0) if ml in used_marks else (80, 210, 80)
            cv2.line(canvas, (x-5, py), (x+4, py), color, 2 if ml in used_marks else 1)
            cv2.putText(canvas, str(ml), (max(0, x-28), py+3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
        for ml, curve in diagnostics.get("tick_curves", {}).items():
            color = (255, 255, 0) if ml in used_marks else (200, 200, 130)
            cv2.polylines(canvas, [np.rint(curve).astype(np.int32)], False, color, 2)
        if "counted_ticks" in diagnostics:
            column, pair, path = diagnostics["counted_ticks"]
            for ml, row in path.items():
                py = round(row)
                tick_x = round(diagnostics.get("tick_columns", {}).get(ml, column))
                color = (255, 255, 0) if ml in pair else (200, 200, 130)
                curve = diagnostics.get("tick_curves", {}).get(ml)
                if curve is None:
                    cv2.line(canvas, (tick_x-12, py), (tick_x+12, py), color, 2)
                    label_x, label_y = tick_x+16, py-3
                else:
                    cv2.circle(canvas, (tick_x, py), 3 if ml in pair else 1, color, -1)
                    label_x, label_y = round(curve[-1, 0])+6, round(curve[-1, 1])-3
                cv2.putText(canvas, str(ml), (label_x, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
            if len(pair) == 2:
                top, bottom = sorted(round(row) for row in pair.values())
                cv2.line(canvas, (round(column), top), (round(column), bottom), (255, 255, 0), 2)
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
    if diagnostics.get("strategy"):
        cv2.putText(canvas, f"Scale: {diagnostics['strategy']}", (5, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    if diagnostics.get("blue_labels"):
        labels = ", ".join(map(str, diagnostics["blue_labels"]))
        cv2.putText(canvas, f"Blue templates: {labels} mL", (5, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 190, 0), 2, cv2.LINE_AA)
    if diagnostics.get("cylinder_scale"):
        name = diagnostics["cylinder_scale"]
        cv2.putText(canvas, f"Cylinder strip: {name}", (5, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    if "interpolation_interval_ml" in diagnostics:
        interval = diagnostics["interpolation_interval_ml"]
        cv2.putText(canvas, f"Interpolation: {interval} mL interval", (5, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    label = reading.reason or reading.status
    if reading.volume_ml is not None:
        label = f"{reading.reported_volume_ml:.1f} mL"
    cv2.putText(canvas, f"{reading.method}: {label}", (5, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 230), 1, cv2.LINE_AA)
    return canvas
