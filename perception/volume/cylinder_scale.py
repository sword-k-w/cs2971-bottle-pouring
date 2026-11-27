"""Locate a complete graduated scale using human-selected full-height strips."""

from dataclasses import dataclass

import cv2
import numpy as np

from .tick_scale import _ridge_response, _stroke_rows, _stroke_span, _walk


STRIP_ORDER = ("center", "left", "right")


@dataclass
class ScaleRun:
    template_name: str
    column: int
    columns: dict[int, float]
    rows: dict[int, float]
    liquid_roi: tuple[int, int, int, int]
    pitch: float


def complete_sequences(rows, pitch):
    """Enumerate complete 50-to-5 mL paths, rejecting skipped and continuing strokes."""
    for seed in rows[:-45]:
        path = _walk(rows, 50, seed, -1, pitch)
        if len(path) != 46:
            continue
        ordered = np.array(list(path.values()))
        gaps = np.diff(ordered)
        middles = (ordered[:-1]+ordered[1:])/2
        extra = (np.searchsorted(rows, middles+0.18*gaps)
                 > np.searchsorted(rows, middles-0.18*gaps))
        if extra.mean() > 0.25:
            continue
        before = np.any(abs(rows-(ordered[0]-gaps[0])) < 0.3*gaps[0])
        after = np.any(abs(rows-(ordered[-1]+gaps[-1])) < 0.3*gaps[-1])
        if before or after:
            continue
        yield ordered


def prepare_strips(image, boxes):
    """Prepare only the regions selected by the operator, for review before saving."""
    x, y, w, h = boxes["center"]
    pitch = h/47  # The operator includes roughly one division of margin at each end.
    if pitch < 4 or w < 7:
        raise ValueError("Choose a central strip at least 7 pixels wide and 4 pixels per division.")
    ink = _ridge_response(image, pitch)
    column = x+w//2
    rows = _stroke_rows(ink[y:y+h], column, min(w//4, max(1, round(pitch*0.18))), pitch)
    sequences = [seq+y for seq in complete_sequences(rows, pitch)
                 if seq[-1]-seq[0] >= 0.75*h]
    if len(sequences) != 1:
        raise ValueError("Cannot identify a unique complete 46-tick column. Reselect the central strip.")
    rows = sequences[0]
    pitch = (rows[-1]-rows[0])/45
    for box in boxes.values():
        if box[1] > rows[0]-0.4*pitch or box[1]+box[3]-1 < rows[-1]+0.4*pitch:
            raise ValueError("Each strip must cover all tick heights, with clear space above and below.")

    # Trace only inside the union of the manually selected strips.
    left = min(box[0] for box in boxes.values())
    right = max(box[0]+box[2] for box in boxes.values())
    masked = np.zeros((len(image), right-left), np.float32)
    templates = {}
    for name in STRIP_ORDER:
        bx, by, bw, bh = boxes[name]
        crop = ink[by:by+bh, bx:bx+bw]
        if np.std(crop) < 1:
            raise ValueError(f"The {name} strip has insufficient printed detail.")
        templates[name] = np.rint(np.clip(crop, 0, 255)).astype(np.uint8)
        masked[by:by+bh, bx-left:bx-left+bw] = crop
    spans = [_stroke_span(masked, column-left, row, pitch) for row in rows]
    long_marks = []
    for index, span in enumerate(spans):
        ml = 50-index
        if ml % 5:
            continue
        neighbours = [spans[j] for j in range(max(0, index-2), min(46, index+3))
                      if (50-j) % 5]
        if span > 1.25*np.median(neighbours):
            long_marks.append(ml)
    return templates, rows, column, long_marks


def _proposals(target, template, box, factor, pitch):
    """Match one entire strip at different sizes and small horizontal shears."""
    height, width = template.shape
    corners = np.float32([[0, 0], [width-1, 0], [0, height-1], [width-1, height-1]])
    hits = []
    for scale_y in np.geomspace(0.55, 1.85, 49):
        for aspect in (0.85, 1.0, 1.15):
            for lean in (0.0, -0.025, 0.025):
                linear = np.float32([[scale_y*aspect, lean*scale_y], [0, scale_y]])
                transformed = corners @ linear.T
                offset = np.floor(transformed.min(axis=0))
                size = np.ceil(transformed.max(axis=0)-offset).astype(int)+1
                tw, th = map(int, size)
                if min(tw, th) < 3 or th > target.shape[0] or tw > target.shape[1]:
                    continue
                matrix = np.column_stack((linear, -offset))
                patch = cv2.warpAffine(template, matrix, (tw, th))
                # Allow the strip's horizontal margin to touch the picture edge.
                padded = cv2.copyMakeBorder(target, 0, 0, tw//2, tw//2, cv2.BORDER_CONSTANT)
                scores = cv2.matchTemplate(padded, patch, cv2.TM_CCOEFF_NORMED)
                for _ in range(2):
                    _, score, _, (px, py) = cv2.minMaxLoc(scores)
                    if score < 0.40:
                        break
                    origin = (np.array([px-tw//2, py])-offset)/factor
                    transform = np.column_stack((linear, origin-linear @ np.array(box[:2])))
                    hits.append((score, transform))
                    radius_y = max(2, round(pitch*factor*scale_y))
                    radius_x = max(2, tw//2)
                    scores[max(0, py-radius_y):py+radius_y+1,
                           max(0, px-radius_x):px+radius_x+1] = -1
    return sorted(hits, key=lambda item: item[0], reverse=True)


def _verify(image, ref, transform, name):
    """Measure all 46 strokes in the mapped central strip before accepting a match."""
    top, bottom = ref.rows[0], ref.rows[-1]
    pitch = (bottom-top)/45
    scale_x, scale_y = transform[0, 0], transform[1, 1]
    if pitch*scale_y < 4:
        return None
    # Rectify only the strip neighbourhood. Keep target vertical pixel density.
    radius = max(box[2] for box in ref.strips.values()) + 4*pitch
    left, upper = ref.column-radius, top-pitch
    width = max(7, round(2*radius*scale_x)+1)
    height = round((bottom-top+2*pitch)*scale_y)+1
    origin = transform[:, :2] @ np.array([left, upper])+transform[:, 2]
    rectification = np.float64([[1, transform[0, 1]/scale_y, origin[0]],
                               [0, 1, origin[1]]])
    patch = cv2.warpAffine(image, rectification, (width, height),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    local_pitch = pitch*scale_y
    ink = _ridge_response(patch, local_pitch)
    center = round(radius*scale_x)
    central_width = ref.strips["center"][2]*scale_x
    half_width = max(1, round(min(central_width/6, local_pitch*0.18)))
    if min(center, width-1-center) < 2*half_width:
        return None
    observed = _stroke_rows(ink, center, half_width, local_pitch)
    expected = (ref.rows-upper)*scale_y
    sequences = [seq for seq in complete_sequences(observed, (ref.rows[1]-top)*scale_y)
                 if max(abs(seq[0]-expected[0]), abs(seq[-1]-expected[-1])) <= 0.8*local_pitch]
    if len(sequences) != 1:
        return None
    measured = sequences[0]
    if np.median(abs(measured-expected)) > 0.45*local_pitch:
        return None
    # All actual strokes and their neighbouring support must be inside the photo.
    tick_x = origin[0]+center+rectification[0, 1]*measured
    tick_y = origin[1]+measured
    if (np.any(tick_x < 2*half_width) or np.any(tick_x >= image.shape[1]-2*half_width)
            or tick_y[0] < local_pitch*0.3 or tick_y[-1] >= image.shape[0]-local_pitch*0.3):
        return None
    if ref.long_marks:
        spans = {50-i: _stroke_span(ink, center, row, local_pitch) for i, row in enumerate(measured)}
        votes = []
        for ml in ref.long_marks:
            neighbours = [span for k, span in spans.items() if 0 < abs(k-ml) <= 2 and k % 5]
            votes.append(spans[ml] > 1.15*np.median(neighbours))
        if sum(votes) <= len(votes)/2:
            return None

    x, y, w, h = ref.liquid_roi
    corners = np.float64([[x, y], [x+w-1, y], [x, y+h-1], [x+w-1, y+h-1]])
    projected = corners @ transform[:, :2].T + transform[:, 2]
    lower = np.floor(projected.min(axis=0)).astype(int)
    upper_corner = np.ceil(projected.max(axis=0)).astype(int)
    roi = (*map(int, lower), *map(int, upper_corner-lower+1))
    return ScaleRun(name, round(np.median(tick_x)),
                    dict(zip(range(50, 4, -1), tick_x)),
                    dict(zip(range(50, 4, -1), tick_y)), roi, local_pitch)


def find_scale_run(image, cal):
    """Try center, left, right; stop at the first geometrically verified full scale."""
    ref = cal.cylinder
    if ref is None:
        return None
    pitch = (ref.rows[-1]-ref.rows[0])/45
    factor = min(1.0, 6/pitch)
    size = (max(1, round(image.shape[1]*factor)), max(1, round(image.shape[0]*factor)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    target = np.minimum(_ridge_response(small, pitch*factor), 40)
    target = cv2.GaussianBlur(target, (0, 0), 0.6)
    for name in STRIP_ORDER:
        saved = ref.templates[name]
        size = (round(saved.shape[1]*factor), round(saved.shape[0]*factor))
        if min(size) < 3:
            continue
        template = cv2.resize(saved.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        template = cv2.GaussianBlur(np.minimum(template, 40), (0, 0), 0.6)
        checked = []
        for _, transform in _proposals(target, template, ref.strips[name], factor, pitch):
            endpoints = np.float64([[ref.column, ref.rows[0]], [ref.column, ref.rows[-1]]])
            positions = endpoints @ transform[:, :2].T+transform[:, 2]
            if any(np.max(abs(positions-previous)) < 0.3*pitch*transform[1, 1] for previous in checked):
                continue
            checked.append(positions)
            run = _verify(image, ref, transform, name)
            if run is not None:
                return run
    return None
