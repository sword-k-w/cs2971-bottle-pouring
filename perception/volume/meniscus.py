"""Detect the lower edge of a concave meniscus in a single dyed-water image."""

from __future__ import annotations

import cv2
import numpy as np


def detect_meniscus(image: np.ndarray, roi: tuple[int, int, int, int]):
    """Return (full-frame row, supported contour points), or (None, [])."""
    x, y, width, height = roi
    x0, x1 = max(0, x), min(image.shape[1], x + width)
    y0, y1 = max(0, y), min(image.shape[0], y + height)
    if x1 - x0 < 5 or y1 - y0 < 9:
        return None, []

    # The inner columns avoid wall wetting and the printed scale at the edges.
    margin = (x1 - x0) // 6
    x0, x1 = x0 + margin, x1 - margin
    strip = cv2.medianBlur(image[y0:y1, x0:x1], 3).astype(np.float32)
    chroma = strip.max(axis=2) - strip.min(axis=2)
    window = max(2, min(6, (y1 - y0) // 45))

    # At row r compare the dye contrast on opposite sides of the boundary.
    # Ink and neutral reflections have little chroma even when they look dark.
    integral = np.pad(np.cumsum(chroma, axis=0), ((1, 0), (0, 0)))
    bands = (integral[window:] - integral[:-window]) / window
    nearby = bands[window:]
    # A thin coloured inscription has transitions on both sides. Demand that
    # the dye remains visible farther down in the same column.
    deeper_rows = np.minimum(np.arange(len(nearby)) + 3 * window, len(bands) - 1)
    gain = np.minimum(nearby, bands[deeper_rows]) - bands[:-window]
    row_scores = np.median(gain, axis=1)
    coarse = int(np.argmax(row_scores))
    if row_scores[coarse] < 5:
        return None, []

    # Track the local boundary in each column around the common transition.
    radius = max(4, min(chroma.shape[1] // 4, 3 * window + 2))
    start = max(0, coarse - radius)
    stop = min(len(gain), coarse + radius + 1)
    cols = np.arange(chroma.shape[1])
    peaks = start + np.argmax(gain[start:stop], axis=0)
    rows = peaks + window
    valid = gain[peaks, cols] >= max(4.0, row_scores[coarse] * 0.25)
    valid &= bands[rows, cols] >= 8
    if np.count_nonzero(valid) < max(3, len(cols) // 2):
        return None, []

    # Estimate the bottom of the central arc using medians of small groups.
    # A single low outlier (e.g. a droplet) must not set the volume.
    points = []
    for group in np.array_split(cols, min(11, max(3, len(cols) // 4))):
        supported = group[valid[group]]
        if len(supported) and len(supported) * 2 >= len(group):
            points.append((x0 + int(np.median(supported)),
                           y0 + float(np.median(rows[supported]))))
    central = [row for col, row in points if abs(col - (x0 + x1 - 1) / 2) <= (x1 - x0) / 4]
    if not central:
        return None, []
    return float(np.percentile(central, 80)), points
