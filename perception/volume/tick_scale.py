"""Measure consecutive 1 mL ink strokes on the current photograph."""

import cv2
import numpy as np


def _ridge_response(image, pitch):
    # A printed stroke is darker than its neighbourhood on BOTH sides. A
    # brightness step at the liquid surface alone should not look like ink.
    # Use the best channel locally since the fluid changes the ink contrast.
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), max(0.6, pitch * 0.04))
    offset = max(2, round(pitch * 0.28))
    response = np.zeros(image.shape[:2], np.float32)
    if 2 * offset < len(image):
        middle = smooth[offset:-offset]
        contrast = np.minimum(smooth[:-2*offset] - middle, smooth[2*offset:] - middle)
        response[offset:-offset] = np.maximum(0, contrast.max(axis=2))
    return response


def _stroke_rows(response, x, half_width, pitch):
    """Locate stroke centres at x, corroborated by strips on both sides."""
    width = max(1, min(half_width, round(pitch * 0.22)))
    profiles = [response[:, c-width//2:c+(width+1)//2].mean(axis=1)
                for c in (x-width, x, x+width)]
    center = profiles[1]
    # Allow a small slope between the strips while retaining the row at x.
    kernel = np.ones((2 * max(1, round(width * 0.35)) + 1, 1), np.uint8)
    score = center.copy()
    for side in (profiles[0], profiles[2]):
        score = np.minimum(score, cv2.dilate(side[:, None], kernel).ravel())
    # Group the pixels of each individual stroke around its local maximum.
    window = np.ones((2 * max(1, round(pitch * 0.20)) + 1, 1), np.uint8)
    maxima = (score >= 5) & (score == cv2.dilate(score[:, None], window).ravel())
    peaks = np.flatnonzero(maxima)
    rows = []
    for group in np.split(peaks, np.where(np.diff(peaks) > 1)[0] + 1):
        if not len(group):
            continue
        peak = group[len(group)//2]
        lo = hi = peak
        radius = max(1, round(pitch * 0.15))
        cutoff = score[peak] * 0.55
        while lo > max(0, peak-radius) and score[lo-1] >= cutoff:
            lo -= 1
        while hi < min(len(score)-1, peak+radius) and score[hi+1] >= cutoff:
            hi += 1
        rows.append(np.average(np.arange(lo, hi+1), weights=score[lo:hi+1]))
    return np.array(rows)


def _stroke_span(response, x, row, pitch):
    """Follow the ink to distinguish a long labelled mark from a short neighbour."""
    step = max(1, round(pitch * 0.16))
    radius = max(1, round(step * 0.65))
    span = 0
    for direction in (-1, 1):
        y = round(row)
        for col in range(x + direction*step, response.shape[1] if direction > 0 else -1,
                         direction*step):
            top = max(0, y-radius)
            band = response[top:y+radius+1, col]
            if not band.size or band.max() < 5:
                break
            y = top + int(band.argmax())
            span += step
    return span


def _seed_row(response, rows, x, expected, pitch):
    nearby = rows[np.abs(rows - expected) <= pitch * 0.82]
    if len(nearby) == 1:
        return nearby[0]
    if not len(nearby):
        return None
    # Perspective can place the projected anchor halfway between two strokes.
    # Only the long printed stroke supplies independent evidence for the label.
    ranked = sorted(((_stroke_span(response, x, y, pitch), y) for y in nearby), reverse=True)
    if ranked[0][0] > ranked[1][0] + max(2, pitch * 0.5):
        return ranked[0][1]
    return None


def _walk(rows, ml, row, direction, initial_pitch):
    measured = {ml: row}
    pitch = initial_pitch
    while 5 <= ml + direction <= 50:
        predicted = row - direction*pitch
        choices = rows[np.abs(rows - predicted) <= 0.30*pitch]
        if len(choices) != 1:
            break  # Missing or ambiguous ink. Never bridge this gap by counting.
        next_row = choices[0]
        pitch = 0.6*pitch + 0.4*abs(next_row - row)
        ml += direction
        measured[ml] = row = next_row
    return measured


def measure_ticks(image, point, marks, cal, scale, strip):
    """Return an observed adjacent pair (or a certified limit) and its counted path."""
    px, liquid_y = point
    strip_x, _, strip_w, _ = strip
    pitch = (cal.anchors[5] - cal.anchors[50]) * scale / 45
    if pitch < 4 or strip_w < 3:
        return None
    # Prefer the liquid reading column. If print and liquid occupy separate
    # columns, measure inside the calibrated strip that crosses every stroke.
    x = px if abs(px - (strip_x + strip_w/2)) <= strip_w else round(strip_x + strip_w/2)
    template_width = max(box[2] for box in cal.templates.values()) * scale
    left = max(0, int(x - template_width))
    right = min(image.shape[1], int(x + template_width) + 1)
    half_width = max(1, round(min(pitch * 0.22, strip_w * 0.22)))
    if min(x-left, right-1-x) < 2*half_width:
        return None
    response = _ridge_response(image[:, left:right], pitch)
    col = x-left
    rows = _stroke_rows(response, col, half_width, pitch)

    seeds = {}
    for ml, expected in marks.items():
        # Local pitch accounts for perspective towards the ends of the cylinder.
        lower, upper = max(5, ml-5), min(50, ml+5)
        local_pitch = scale * (cal.anchors[lower]-cal.anchors[upper]) / (upper-lower)
        row = _seed_row(response, rows, col, expected, local_pitch)
        if row is not None:
            seeds[ml] = (row, local_pitch)

    solutions = []
    for ml, (row, local_pitch) in seeds.items():
        direction = -1 if liquid_y >= row else 1
        if not 5 <= ml + direction <= 50:
            direction = -direction  # Verify the measured limit against its inner neighbour.
        path = _walk(rows, ml, row, direction, local_pitch)
        if len(path) < 2 or any(path[k] != y for k, (y, _) in seeds.items() if k in path):
            continue
        # Check the full count against all reached labels, then retain only
        # the segment from the seed to the pair used at the liquid surface.
        for first in path:
            second = first + direction
            if second not in path:
                continue
            a, b = sorted((path[first], path[second]))
            at_limit = (min(first, second) == 5 and liquid_y > b
                        or max(first, second) == 50 and liquid_y < a)
            if a - 0.5 <= liquid_y <= b + 0.5 or at_limit:
                pair = {first: path[first], second: path[second]}
                segment = {k: path[k] for k in range(ml, second+direction, direction)}
                solutions.append((pair, segment))
                break
    if not solutions:
        return None
    # Opposite anchors may meet at exactly the same stroke. Otherwise require
    # agreement on the assigned volume, including near an integer boundary.
    def estimate(pair):
        a, b = sorted(pair)
        return a + (liquid_y-pair[a]) / (pair[b]-pair[a])
    values = [estimate(pair) for pair, _ in solutions]
    if max(values)-min(values) > 0.15:
        return None
    pair, segment = min(solutions, key=lambda item: len(item[1]))
    return x, pair, segment
