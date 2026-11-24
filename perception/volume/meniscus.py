"""Track the visible front edge of dyed liquid inside a graduated cylinder."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .side_arcs import find_side_arcs, lower_edge_scores


def _band_mean(values, window):
    sums = np.pad(np.cumsum(values, axis=0), ((1, 0), (0, 0)))
    return (sums[window:] - sums[:-window]) / window


def _edge_scores(strip, window, group_count=25):
    # Pool neighbouring columns before tracking. Medians reject small highlights
    # and a vertical stroke through only part of a group.
    groups = np.array_split(np.arange(strip.shape[1]), min(group_count, strip.shape[1]))
    xs = np.array([np.median(group) for group in groups])
    colors = np.stack([np.median(strip[:, g], axis=1) for g in groups], axis=1)
    colors = colors.astype(np.uint8)
    chroma = colors.max(axis=2) - colors.min(axis=2)
    gray = cv2.cvtColor(colors, cv2.COLOR_BGR2GRAY)

    # A vertical median suppresses thin horizontal graduation strokes.
    def bands(channel):
        padded = np.pad(channel, ((window, window), (0, 0)), mode="edge")
        rows = np.lib.stride_tricks.sliding_window_view(padded, 2*window+1, axis=0)
        return _band_mean(np.median(rows, axis=-1), window)

    dye, light = bands(chroma), bands(gray)
    deeper = np.minimum(np.arange(len(dye)-window) + 3*window, len(dye)-1)
    dye_below = np.minimum(dye[window:], dye[deeper])
    color_gain = dye_below - dye[:-window]
    darkening = light[:-window] - np.maximum(light[window:], light[deeper])
    scores = np.maximum(color_gain, darkening)
    scores[dye_below < 8] = 0
    # Use the transition into sustained dye to locate the surface neighbourhood.
    # This excludes bright/dark stripes deep inside an already coloured column.
    profile = np.median(dye, axis=1, keepdims=True)
    span = min(len(profile)//2, max(3*window, len(strip)//20))
    extended = np.pad(profile, ((span, span), (0, 0)), mode="edge")
    broad = _band_mean(extended, span)[:, 0]
    transition = broad[span:span+len(scores)] - broad[:len(scores)]
    return xs, scores, transition


def _trace(scores, peaks, seed, column, step):
    """Follow local maxima from the centre in both directions, allowing small gaps."""
    rows = np.full(scores.shape[1], np.nan)
    rows[column] = seed
    for direction in (-1, 1):
        previous = column
        for col in range(column+direction, -1 if direction < 0 else len(rows), direction):
            gap = abs(previous-col)
            if gap > 3:
                break
            position = round(rows[previous])
            radius = step*gap
            lo, hi = max(0, position-radius), min(len(scores), position+radius+1)
            options = np.flatnonzero(peaks[lo:hi, col]) + lo
            if len(options):
                # Prefer continuity when a nearby graduation also has an edge.
                quality = scores[options, col] / (1 + abs(options-position)/step)
                rows[col] = options[np.argmax(quality)]
                previous = col
    return rows


@dataclass
class _Candidate:
    point: tuple[int, float]
    curve: list[tuple[int, float]]
    strength: float
    sag: float  # positive when the middle lies below the chord


def _fit_candidate(scores, rows, xs, left, offset_y, width, step):
    mid = len(xs)//2
    valid = np.flatnonzero(np.isfinite(rows))
    if len(valid) < 0.65*len(xs) or valid[0] > mid//2 or valid[-1] < mid+mid//2:
        return None
    # Fit the central section of the visible arc; remove isolated stroke peaks.
    u = (xs - xs[mid]) / max(1, width/2)
    fit = np.polyfit(u[valid], rows[valid], 2)
    residual = abs(np.polyval(fit, u[valid])-rows[valid])
    valid = valid[residual <= max(2, step*0.75)]
    if (len(valid) < max(3, 0.6*len(xs)) or valid[0] > mid//2
            or valid[-1] < mid+mid//2):
        return None
    fit = np.polyfit(u[valid], rows[valid], 2)
    curved_down = -fit[0]   # centre below the chord in image coordinates
    smooth = np.polyval(fit, u[valid])
    central = valid[abs(u[valid]) <= 0.5]
    if not len(central):
        return None
    central_y = np.polyval(fit, u[central])
    if curved_down > max(1, step*0.35):
        index = int(np.argmax(central_y))
        read_x, read_y = xs[central[index]], central_y[index]
    else:
        read_x, read_y = np.median(xs[central]), np.median(rows[central])
    strength = np.median(scores[rows[valid].astype(int), valid])
    curve = list(zip((left+xs[valid]).round().astype(int), offset_y+smooth))
    return _Candidate((round(left+read_x), offset_y+read_y), curve, strength, curved_down)


def _extend_candidate(arc, sides, offset_y, width, step, window):
    """Follow each end of the central fit into the neighbouring columns."""
    core = np.asarray(arc.curve)
    center = (core[0, 0] + core[-1, 0]) / 2
    u = (core[:, 0] - center) / (width / 2)
    fit = np.polyfit(u, core[:, 1], 2)
    extensions = []
    for direction, (xs, scores, peaks) in sides:
        edge_x, edge_y = core[0 if direction < 0 else -1]
        previous_x, previous_y = edge_x, edge_y
        slope = np.polyval(np.polyder(fit), (edge_x-center)/(width/2)) / (width/2)
        points = []
        for col in range(len(xs)):
            distance = xs[col] - previous_x
            if abs(distance) > 4 * step:
                break
            expected = previous_y + slope * distance - offset_y
            radius = max(2, window / 2, abs(distance) * 0.65)
            lo = max(0, int(np.ceil(expected-radius)))
            hi = min(len(scores), int(np.floor(expected+radius))+1)
            if lo >= hi:
                continue
            choices = np.flatnonzero(peaks[lo:hi, col]) + lo
            if not len(choices):
                continue
            quality = scores[choices, col] / (1 + abs(choices-expected) / max(2, window/3))
            y = float(choices[np.argmax(quality)] + offset_y)
            observed_slope = (y - previous_y) / distance
            slope = 0.7*slope + 0.3*observed_slope
            previous_x, previous_y = xs[col], y
            points.append((round(previous_x), previous_y))
        extensions.append(points)

    # Require observed support on both sides. Compare the center with the chord
    # of the extended fit at symmetric offsets, so camera tilt cancels out.
    left, right = extensions
    if min(len(left), len(right)) < 3:
        return arc.sag, arc.curve
    reach = min(center-left[-1][0], right[-1][0]-center)/(width/2)
    if reach < 1.2:
        return arc.sag, arc.curve
    wide = np.asarray(left[::-1] + arc.curve + right)
    u = (wide[:, 0]-center)/(width/2)
    balanced = abs(u) <= reach + step/width
    fit = np.polyfit(u[balanced], wide[balanced, 1], 2)
    residual = np.median(abs(np.polyval(fit, u[balanced])-wide[balanced, 1]))
    if residual > max(2, window/2, step*0.75):
        return arc.sag, arc.curve
    return float(-fit[0]*reach**2), left[::-1] + arc.curve + right


def _guided_candidate(scores, predictions, pitch, xs, left, offset_y, width, step, window):
    """Locate a continuous edge near the front height inferred from the sides."""
    cols = np.arange(len(xs))
    offsets = np.arange(-round(pitch), round(pitch)+1)
    probes = np.rint(predictions + offsets[:, None]).astype(int)
    valid = (probes >= 0) & (probes < len(scores))
    pooled = np.median(np.where(valid, scores[np.clip(probes, 0, len(scores)-1), cols], 0), axis=1)
    pooled /= 1+(offsets/pitch)**2
    predictions = predictions + offsets[np.argmax(pooled)]
    rows = np.full(len(xs), np.nan)
    guide_radius = max(3, window)
    for col, expected in enumerate(predictions):
        lo = max(0, round(expected)-guide_radius)
        hi = min(len(scores), round(expected)+guide_radius+1)
        if lo >= hi:
            continue
        nearby = np.arange(lo, hi)
        quality = scores[nearby, col] / (1 + abs(nearby-expected)/window)
        peak = nearby[np.argmax(quality)]
        if scores[peak, col] >= 3:
            rows[col] = peak
    return _fit_candidate(scores, rows, xs, left, offset_y, width, step)


def detect_meniscus(image, roi, *, tick_pitch=None, side_debug=None):
    """Return the reading point, selected curve, candidates and extension rectangles."""
    x, y, w, h = roi
    roi_left, roi_right = max(0, x), min(image.shape[1], x+w)
    top, bottom = max(0, y), min(image.shape[0], y+h)
    if roi_right-roi_left < 5 or bottom-top < 9:
        return None, [], [], []
    margin = (roi_right-roi_left)//6
    left, right = roi_left+margin, roi_right-margin
    strip = cv2.medianBlur(image[top:bottom, left:right], 3)
    window = max(2, min(20, len(strip)//200))
    xs, scores, dye_gain = _edge_scores(strip, window)
    surface = int(np.argmax(dye_gain))
    if dye_gain[surface] < 5:
        return None, [], [], []

    width = right-left
    radius = max(8, round(width*0.65), round(len(strip)*0.06))
    peaks = (scores >= 4) & (scores == cv2.dilate(scores, np.ones((3, 1), np.uint8)))
    mid = len(xs)//2
    step = max(2, round(width/len(xs)*0.9))
    candidates = []
    near_surface = abs(np.arange(len(scores)) - surface) <= radius
    # Start from either side of the middle as well: ink may hide the central pixel.
    for column in sorted({mid, mid - mid//3, mid + mid//3}):
        seeds = np.flatnonzero(peaks[:, column] & near_surface)
        for group in np.split(seeds, np.where(np.diff(seeds)>1)[0]+1):
            if not len(group):
                continue
            seed = int(np.median(group))
            rows = _trace(scores, peaks, seed, column, step)
            arc = _fit_candidate(scores, rows, xs, left, top+window, width, step)
            if arc is not None:
                candidates.append(arc)

    # Multiple seeds can trace the same arc. Keep its strongest fit.
    distinct = []
    for arc in sorted(candidates, key=lambda c: c.strength, reverse=True):
        if all(abs(arc.point[1]-other.point[1]) > max(1, window/2) for other in distinct):
            distinct.append(arc)
    curves = [arc.curve for arc in distinct]
    extension_rois = []
    side_pairs = []
    if len(distinct) > 1 and tick_pitch is not None:
        side_pairs, extension_rois = find_side_arcs(
            image, roi, [arc.point[1] for arc in distinct], tick_pitch, window)
        if side_debug is not None:
            side_debug.extend(side_pairs)
    if len(distinct) > 1 and not side_pairs:
        sides = []
        half_roi = w // 2
        wide_left = max(0, x-half_roi)
        wide_right = min(image.shape[1], x+w+half_roi)
        # Trace continuously from the narrower core through the original ROI
        # margins and into the new area outside the ROI.
        for direction, start, end in (
            (-1, wide_left, left),
            (1, right, wide_right),
        ):
            if end-start < 3:
                break
            outer = cv2.medianBlur(image[top:bottom, start:end], 3)
            count = max(1, round((end-start)*len(xs)/width))
            outer_xs, outer_scores, _ = _edge_scores(outer, window, count)
            order = slice(None, None, direction)
            outer_peaks = (outer_scores >= 4) & (
                outer_scores == cv2.dilate(outer_scores, np.ones((3, 1), np.uint8))
            )
            sides.append((direction, (start+outer_xs[order], outer_scores[:, order],
                                      outer_peaks[:, order])))
        if len(sides) == 2:
            extension_rois = [
                (start, top, end-start, bottom-top)
                for start, end in ((wide_left, roi_left), (roi_right, wide_right))
                if end > start
            ]
            curves = []
            for arc in distinct:
                arc.sag, curve = _extend_candidate(arc, sides, top+window, width, step, window)
                curves.append(curve)
    tolerance = max(2, step*0.6)
    fronts = [(arc, curve) for arc, curve in zip(distinct, curves) if arc.sag >= -tolerance]
    if side_pairs:
        # Compare central observations to the lower branch projected from the
        # blank sides. Two sides define a tilted chord; one side only votes.
        junctions = np.asarray([pair.junction for pair in side_pairs])
        both = len(side_pairs) == 2
        error_scale = max(window, tick_pitch * 0.4)
        def front_rows(x_coord):
            chord = np.interp(x_coord, junctions[:, 0], junctions[:, 1])
            middle_chord = np.mean(junctions[:, 1])
            return [chord + (pair.junction[1]+pair.front_depth-middle_chord) * np.sqrt(
                np.maximum(0, 1-((x_coord-pair.surface_center)/pair.radius)**2))
                    for pair in side_pairs]

        # The strongest central transition may be the rear arc. Revisit the
        # measured central peaks near the independently predicted front before
        # rejecting the frame. The final read point still uses central pixels.
        predictions = np.mean(front_rows(left+xs), axis=0) - top - window
        # Pool evidence along the predicted curve to locate a common vertical
        # shift first. Independent column-wise maxima can jump to adjacent ticks.
        guided_scores = lower_edge_scores(image, side_pairs, np.rint(left+xs).astype(int),
                                        top, bottom, window)
        if guided_scores is None:
            guided_scores = scores
        guided = _guided_candidate(guided_scores, predictions, tick_pitch, xs, left,
                                   top+window, width, step, window)
        if guided is None and guided_scores is not scores:
            guided = _guided_candidate(scores, predictions, tick_pitch, xs, left,
                                       top+window, width, step, window)
        if guided is not None:
            distinct.append(guided)
            curves.append(guided.curve)

        best, best_score = None, 0.0
        for arc in distinct:
            x_read, y_read = arc.point
            chord = np.interp(x_read, junctions[:, 0], junctions[:, 1])
            if both and y_read < chord - window:
                continue
            # Check the continuation across the entire observed central trace.
            observed = np.asarray(arc.curve)
            mismatch = max(np.median(abs(observed[:, 1]-ys))
                           for ys in front_rows(observed[:, 0]))
            if both and mismatch > 2 * error_scale:
                continue
            if not both and arc.sag < -tolerance:
                continue
            agreement = 1 / (1 + (mismatch/error_scale)**2)
            weight = agreement if both else (1 + 3 * agreement)
            quality = weight * np.sqrt(arc.strength)
            if quality > best_score:
                best_score, best = quality, arc
        if best is not None:
            return best.point, best.curve, curves, extension_rois
        if both:
            return None, [], curves, extension_rois
    if not fronts:
        return None, [], curves, extension_rois

    def rank(arc):
        paired = arc.sag > 1 and any(
            other.sag < -tolerance and 2*window < arc.point[1]-other.point[1] <= 2*radius
            for other in distinct
        )
        return arc.strength * (1.4 if paired else 1.0)

    selected, curve = max(fronts, key=lambda entry: rank(entry[0]))
    return selected.point, curve, curves, extension_rois
