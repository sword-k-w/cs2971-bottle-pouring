"""Estimate where the upper and lower visible surface arcs meet at the cylinder sides."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SideArcs:
    junction: tuple[float, float]
    surface_center: float
    radius: float
    rear_depth: float
    front_depth: float
    quality: float
    upper: np.ndarray
    lower: np.ndarray


def _dyed_span(image, center, width, row, window):
    """Connected dye-colour run through the central column just below the surface."""
    h, w = image.shape[:2]
    left, right = max(0, center-2*width), min(w, center+2*width+1)
    band = image[max(0, row):min(h, row+3*window), left:right]
    if len(band) < window:
        return None
    colors = np.median(band, axis=0).astype(np.float32)
    colors -= colors.mean(axis=1, keepdims=True)
    mid = center-left
    dye = np.median(colors[max(0, mid-width//6):mid+width//6+1], axis=0)
    strength = np.linalg.norm(dye)
    if strength < 8:
        return None
    mask = (colors @ (dye/strength) > max(5, strength*0.26)).astype(np.uint8)
    mask = cv2.morphologyEx(mask[None], cv2.MORPH_CLOSE, np.ones((1, window), np.uint8))[0]
    if not mask[mid]:
        return None
    outside = np.flatnonzero(mask == 0)
    before, after = outside[outside < mid], outside[outside > mid]
    if not len(before) or not len(after):
        return None
    return left+before[-1]+1, left+after[0]-1


def _side_proposals(image, xs, center, radius, wall, top, bottom, window):
    """Fit two independently scored branches sharing a junction at the dye boundary."""
    if len(xs) < 8:
        return []
    # Sample uniformly across the clear strip. Each column votes independently;
    # a digit or isolated highlight should not determine the side geometry.
    xs = xs[np.linspace(0, len(xs)-1, min(24, len(xs))).astype(int)]
    strip = image[top:bottom, xs[0]:xs[-1]+1]
    smooth = cv2.blur(strip, (max(1, window//2), max(2, window//2)))
    samples = smooth[:, xs-xs[0]].astype(np.float32)
    chroma = samples.max(2) - samples.min(2)
    light = cv2.cvtColor(samples, cv2.COLOR_BGR2GRAY)
    k = max(2, window//2)
    n = len(light)-3*k
    if n <= 2*k:
        return []
    # A step must persist below the boundary: thin returning dark strokes have
    # a smaller response than a transition into a sustained liquid colour.
    def step(channel):
        above = channel[:n]
        return np.minimum(channel[2*k:2*k+n], channel[3*k:3*k+n])-above

    scores = np.maximum(step(chroma), step(-light))
    scores = np.maximum(scores, 0)
    scale = np.maximum(8, scores.max(axis=0))
    scores /= scale
    # The colour boundary and dye silhouette can be several pixels wide.
    scores = cv2.dilate(scores, np.ones((2*max(1, k//2)+1, 1), np.uint8))
    shape = np.sqrt(np.maximum(0, 1-((xs-center)/radius)**2))
    if np.ptp(shape) < 0.28:
        return []
    # Profile of a projected ellipse. Search the junction height independently
    # on each side so a small tilt of the camera is permitted.
    junctions = np.arange(0, n, max(1, k//2))
    depths = np.arange(max(4, 2*k), min(radius*0.85, n), max(2, k))
    cols = np.arange(len(xs))
    near = shape <= np.median(shape)
    if not len(depths):
        return []
    def best_branch(sign):
        best = np.zeros(len(junctions))
        amplitudes = np.zeros(len(junctions))
        for depth in depths:
            if depth * np.ptp(shape) < max(3, k):
                continue
            rows = np.rint(junctions[:, None]+sign*depth*shape).astype(int)
            valid = (rows >= 0) & (rows < n)
            evidence = scores[np.clip(rows, 0, n-1), cols]*valid
            # Require support near the wall as well as toward the central ROI.
            quality = np.minimum(evidence[:, near].mean(1), evidence[:, ~near].mean(1))
            better = quality > best
            best[better], amplitudes[better] = quality[better], depth
        return best, amplitudes

    upper_score, upper_depth = best_branch(-1)
    lower_score, lower_depth = best_branch(1)
    joint = np.minimum(upper_score, lower_score)
    # Keep alternatives for the opposite side to disambiguate. The weaker
    # branch must have support even when the stronger branch is very clear.
    quality = np.sqrt(upper_score*lower_score)
    proposals = []
    for i in np.argsort(quality)[::-1]:
        if joint[i] < 0.20:
            continue
        y = float(top+k+junctions[i])
        if any(abs(p.junction[1]-y) < k for p in proposals):
            continue
        proposals.append(SideArcs((float(wall), y), center, radius, upper_depth[i], lower_depth[i],
                                  float(quality[i]), np.column_stack((xs, y-upper_depth[i]*shape)),
                                  np.column_stack((xs, y+lower_depth[i]*shape))))
        if len(proposals) == 24:
            break
    return proposals


def find_side_arcs(image, roi, candidate_rows, pitch, window):
    x, _, width, _ = roi
    center = x + width//2
    if not 0 <= center < image.shape[1] or width < 10:
        return [], []
    pad = max(4*window, round(1.5*pitch), round(width*0.75))
    top = max(0, int(min(candidate_rows))-pad)
    bottom = min(image.shape[0], int(max(candidate_rows))+pad+1)
    # Sample in the body of the liquid. Near the curved surface a horizontal
    # slice can cut one branch and make the apparent side wall too narrow.
    sample_row = min(image.shape[0]-3*window, roi[1]+roi[3]-3*window,
                     round(max(candidate_rows)+max(3*window, 0.35*width)))
    span = _dyed_span(image, center, width, sample_row, window)
    if span is None:
        return [], []
    left, right = span
    center, radius = (left+right)/2, (right-left)/2
    if radius < width/2 or bottom-top < 5*window:
        return [], []
    results, boxes = [], []
    for wall, start, end in ((left, left+2, x), (right, x+width, right-1)):
        if end-start < max(8, window):
            continue
        boxes.append((start, top, end-start, bottom-top))
        proposals = _side_proposals(image, np.arange(start, end), center, radius, wall, top, bottom, window)
        if proposals:
            results.append(proposals)
    if not results:
        return [], boxes
    if len(results) == 2:
        # A printed digit or bottle wall can mimic a junction on one side.
        # Both branches must give compatible heights at the cylinder centre.
        best, best_score = None, 0.0
        tolerance = max(2*window, pitch*0.7)
        for a in results[0]:
            for b in results[1]:
                delta = a.junction[1]-b.junction[1]
                if abs(delta) > 0.18*(right-left):
                    continue
                front_error = abs(delta+a.front_depth-b.front_depth)
                error = max(front_error, abs(delta-a.rear_depth+b.rear_depth))
                if error > tolerance:
                    continue
                slope = delta/(right-left)
                score = np.sqrt(a.quality*b.quality)/(1+(error/tolerance)**2+(slope/0.12)**2)
                if score > best_score:
                    best, best_score = [a, b], score
        if best:
            return best, boxes
    strongest = max((side[0] for side in results), key=lambda p: p.quality)
    return [strongest] if strongest.quality >= 0.3 else [], boxes


def lower_edge_scores(image, pairs, xs, top, bottom, window):
    """Measure central colour steps in the direction observed across the side front."""
    gap = max(2, window)
    color_steps = []
    for pair in pairs:
        px, py = np.rint(pair.lower).astype(int).T
        inside = (py >= gap) & (py+gap < len(image))
        px, py = px[inside], py[inside]
        if len(px):
            color_steps.extend(image[py+gap, px].astype(float) - image[py-gap, px])
    if not color_steps:
        return None
    direction = np.median(color_steps, axis=0)
    norm = np.linalg.norm(direction)
    if norm < 4:
        return None
    # Subtract the same above-band from near and far below-bands. A narrow
    # printed stroke returns to its original colour at the farther band.
    left, right = int(xs.min()), int(xs.max())+1
    patch = cv2.blur(image[top:bottom, left:right], (gap, gap))
    profile = patch[:, xs-left].astype(np.float32) @ (direction/norm)
    i = np.arange(len(profile))
    above = profile[np.maximum(0, i-gap)]
    below = np.minimum(profile[np.minimum(i+gap, len(i)-1)],
                       profile[np.minimum(i+2*gap, len(i)-1)])
    return (below-above)[window:len(profile)-window+1]
