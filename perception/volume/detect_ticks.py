"""Detect and draw the complete 46-tick scale without a calibration or template.

Run from the repository root:
    python -m perception.volume.detect_ticks photo.HEIC --debug-image ticks.png

Also supports direct execution:
    python perception/volume/detect_ticks.py photo.HEIC --debug-image ticks.png

detect_ticks(image) accepts a decoded BGR image and returns TickDetection.
The photograph must show the upright cylinder's complete 5--50 mL scale.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .image_input import decode_photo
else:
    from image_input import decode_photo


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


TICK_COUNT = 46


@dataclass
class TickDetection:
    status: str
    reason: str | None
    curves: list[np.ndarray]  # Original-image (x, y) coordinates, top to bottom.

    def as_record(self):
        lines = []
        for index, curve in enumerate(self.curves):
            lines.append({
                "volume_ml": 50-index if self.status == "ok" else None,
                "left": curve[0].round(2).tolist(),
                "right": curve[-1].round(2).tolist(),
                "points": len(curve),
            })
        return {"status": self.status, "reason": self.reason,
                "detected_ticks": len(self.curves), "expected_ticks": TICK_COUNT,
                "lines": lines}


@dataclass
class _Run:
    column: int
    rows: np.ndarray
    pitch: float
    missing: int

    @property
    def rank(self):
        # Penalize missing observations and grids extending beyond the cylinder scale.
        return (abs(len(self.rows)-TICK_COUNT)+self.missing, -len(self.rows))


def _runs(rows, column, pitch):
    """Group actual observations, keeping missing divisions explicit for diagnostics."""
    for index, seed in enumerate(rows[:-1]):
        # Use a measured interval to initialize a smoothly changing local pitch.
        next_rows = rows[index+1:]
        choices = next_rows[abs(next_rows-seed-pitch) <= 0.28*pitch]
        if len(choices) != 1:
            continue
        spacing = float(choices[0]-seed)
        if np.any(abs(rows[:index]-(seed-spacing)) <= 0.28*spacing):
            continue
        chain = [float(seed)]
        missing = 0
        while True:
            row = chain[-1]
            following = None
            for divisions in (1, 2, 3):
                choices = rows[abs(rows-row-divisions*spacing) <= 0.28*spacing]
                if len(choices) > 1:
                    break
                if len(choices) == 1:
                    following = float(choices[0])
                    break
            if following is None:
                break
            # Gaps are recorded; no line or volume is invented inside them.
            missing += divisions-1
            spacing = 0.6*spacing + 0.4*(following-row)/divisions
            chain.append(following)
        if len(chain) >= 8:
            yield _Run(column, np.asarray(chain), float(np.median(np.diff(chain))), missing)


def _horizontal_ink(image, pitch):
    response = _ridge_response(image, pitch)
    # Require short horizontal support to suppress isolated digit strokes.
    # A small vertical tolerance retains slightly sloping/curved graduations.
    tolerance = max(1, round(pitch*0.10))
    supported = cv2.dilate(response, np.ones((2*tolerance+1, 1), np.uint8))
    length = max(3, round(pitch*1.4))
    supported = cv2.morphologyEx(supported, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    return response * (supported >= 5)


def _same_run(a, b):
    pitch = max(a.pitch, b.pitch)
    return (abs(a.column-b.column) < 0.75*pitch
            and abs(a.rows[0]-b.rows[0]) < 0.5*pitch
            and abs(a.rows[-1]-b.rows[-1]) < 0.5*pitch)


def _find_candidates(image):
    """Scan all columns and several possible spacings; no predefined cylinder ROI."""
    factor = min(1.0, 1600/max(image.shape[:2]))
    small = cv2.resize(image, (max(1, round(image.shape[1]*factor)),
                               max(1, round(image.shape[0]*factor))), interpolation=cv2.INTER_AREA)
    height, width = small.shape[:2]
    largest_pitch = (height-1)/(TICK_COUNT-1)
    if largest_pitch < 3 or width < 7:
        return [], factor
    candidates = []
    for pitch in np.geomspace(3, largest_pitch, 9):
        response = _horizontal_ink(small, pitch)
        half_width = max(1, round(pitch*0.18))
        margin = 2*half_width+1
        step = max(2, round(pitch*0.4))
        for column in range(margin, width-margin, step):
            rows = _stroke_rows(response, column, half_width, pitch)
            candidates.extend(_runs(rows, column, pitch))
        # Keep spatial alternatives across columns and scales for full-resolution refinement.
        retained = []
        for run in sorted(candidates, key=lambda run: run.rank):
            if not any(_same_run(run, previous) for previous in retained):
                retained.append(run)
            if len(retained) == 24:
                break
        candidates = retained
    return candidates, factor


def _refine(image, candidate, factor):
    """Re-detect every stroke at original resolution, including nearby missing candidates."""
    column = round(candidate.column/factor)
    pitch = candidate.pitch/factor
    half_width = max(1, round(pitch*0.18))
    pad = max(8, round(3*pitch))
    left, right = max(0, column-pad), min(image.shape[1], column+pad+1)
    top = max(0, int(candidate.rows[0]/factor-4*pitch))
    bottom = min(image.shape[0], int(candidate.rows[-1]/factor+4*pitch)+1)
    response = _horizontal_ink(image[top:bottom, left:right], pitch)
    refined = []
    for shift in (0, -half_width, half_width):
        col = column-left+shift
        if min(col, right-left-1-col) < 2*half_width:
            continue
        rows = _stroke_rows(response, col, half_width, pitch)+top
        for run in _runs(rows, left+col, pitch):
            if (abs(run.rows[0]-candidate.rows[0]/factor) <= 3*pitch
                    and abs(run.rows[-1]-candidate.rows[-1]/factor) <= 3*pitch):
                refined.append(run)
    return min(refined, key=lambda run: run.rank) if refined else None


def _trace_stroke(response, column, row, pitch):
    """Follow a connected ink ridge to both visible ends, allowing gradual curvature."""
    step = max(1, round(pitch*0.06))
    radius = max(1, round(pitch*0.10))
    sides = []
    for direction in (-1, 1):
        points = []
        last_y = float(row)
        slope = 0.0
        for col in range(column+direction*step,
                         -1 if direction < 0 else response.shape[1], direction*step):
            expected = last_y+slope*direction*step
            lo = max(0, int(np.floor(expected-radius)))
            hi = min(len(response), int(np.ceil(expected+radius))+1)
            if hi <= lo:
                break
            profile = response[lo:hi, col]
            locations = np.arange(lo, hi)
            quality = profile / (1+abs(locations-expected)/max(1, radius))
            peak = int(np.argmax(quality))
            if profile[peak] < 5:
                break
            # Subpixel centres keep pixel rounding from breaking a gently curved line.
            begin = end = peak
            cutoff = profile[peak]*0.55
            while begin > 0 and profile[begin-1] >= cutoff:
                begin -= 1
            while end+1 < len(profile) and profile[end+1] >= cutoff:
                end += 1
            y = float(np.average(locations[begin:end+1], weights=profile[begin:end+1]))
            observed_slope = (y-last_y)/(direction*step)
            if abs(y-last_y) > 0.8*step+1:
                break
            slope = 0.7*slope+0.3*observed_slope
            last_y = y
            points.append((float(col), y))
        sides.append(points)
    return np.asarray(sides[0][::-1]+[(float(column), float(row))]+sides[1])


def _trace_run(image, run):
    # Trace over the whole image width so the output follows the detected full stroke.
    top = max(0, int(run.rows[0]-3*run.pitch))
    bottom = min(image.shape[0], int(run.rows[-1]+3*run.pitch)+1)
    response = _ridge_response(image[top:bottom], run.pitch)
    curves = []
    for row in run.rows:
        curve = _trace_stroke(response, run.column, row-top, run.pitch)
        curve[:, 1] += top
        if np.ptp(curve[:, 0]) >= max(4, 1.4*run.pitch):
            curves.append(curve)
    return curves


def _pattern_consistent(curves, pitch):
    """Check the known long/short graduation layout before assigning absolute volumes."""
    lengths = np.array([np.ptp(curve[:, 0]) for curve in curves])
    long = np.arange(TICK_COUNT) % 5 == 0
    short_length = np.median(lengths[~long])
    if short_length < 1.4*pitch or np.median(lengths[long]) < 1.15*short_length:
        return False
    # Curves must stay ordered where adjacent strokes overlap horizontally.
    for upper, lower in zip(curves, curves[1:]):
        left = max(upper[0, 0], lower[0, 0])
        right = min(upper[-1, 0], lower[-1, 0])
        if right-left < pitch:
            return False
        xs = np.linspace(left, right, 12)
        distances = np.interp(xs, lower[:, 0], lower[:, 1])-np.interp(xs, upper[:, 0], upper[:, 1])
        if np.any(distances < 0.4*pitch):
            return False
    return True


def detect_ticks(image: np.ndarray) -> TickDetection:
    """Return all observed curves; attach 50-to-5 numbering only to a verified full scale."""
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or min(image.shape[:2]) < 7):
        raise ValueError("Expected a nonempty uint8 BGR photograph.")
    candidates, factor = _find_candidates(image)
    refined = []
    for candidate in candidates:
        run = _refine(image, candidate, factor)
        if run is not None and not any(_same_run(run, previous) for previous in refined):
            refined.append(run)
    if not refined:
        return TickDetection("error", "no_scale_found", [])

    best_curves = []
    best_rank = (float("inf"), 0)
    best_reason = "incomplete_scale"
    accepted = []
    for run in sorted(refined, key=lambda run: run.rank)[:8]:
        curves = _trace_run(image, run)
        count = len(curves)
        reason = "incomplete_scale" if count < TICK_COUNT else "unexpected_tick_count"
        if count == TICK_COUNT and run.missing:
            reason = "missing_intermediate_ticks"
        valid = count == TICK_COUNT and len(run.rows) == TICK_COUNT and run.missing == 0
        if valid:
            valid = _pattern_consistent(curves, run.pitch)
            reason = "inconsistent_tick_pattern"
        rank = (abs(count-TICK_COUNT)+run.missing, -count)
        if rank < best_rank:
            best_curves, best_rank, best_reason = curves, rank, reason
        if valid:
            accepted.append((run, curves))
    if not accepted:
        return TickDetection("error", best_reason, best_curves)
    chosen, curves = accepted[0]
    for other, _ in accepted[1:]:
        # Duplicate detections through different columns of the same scale agree on heights.
        at_column = [np.interp(other.column, curve[:, 0], curve[:, 1]) for curve in curves]
        within = all(curve[0, 0] <= other.column <= curve[-1, 0] for curve in curves)
        if not within or np.max(abs(np.asarray(at_column)-other.rows)) > 0.4*chosen.pitch:
            return TickDetection("error", "multiple_scale_candidates", curves)
    return TickDetection("ok", None, curves)


def draw_ticks(image: np.ndarray, detection: TickDetection) -> np.ndarray:
    """Draw observed full curves and, on success, their absolute mL labels."""
    canvas = image.copy()
    scale = max(0.5, min(2.0, image.shape[0]/1800))
    thickness = max(1, round(scale*2))
    color = (0, 220, 0) if detection.status == "ok" else (0, 165, 255)
    for index, curve in enumerate(detection.curves):
        points = np.rint(curve).astype(np.int32)
        cv2.polylines(canvas, [points], False, color, thickness, cv2.LINE_AA)
        if detection.status == "ok":
            label = str(50-index)
            (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            x = min(image.shape[1]-width-2, int(points[-1, 0])+round(8*scale))
            y = int(np.clip(points[-1, 1]+height//2, height+2, image.shape[0]-3))
            cv2.putText(canvas, label, (max(0, x), y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (0, 0, 0), thickness+2, cv2.LINE_AA)
            cv2.putText(canvas, label, (max(0, x), y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, thickness, cv2.LINE_AA)
    message = f"{len(detection.curves)}/{TICK_COUNT} ticks"
    message += " | 5-50 mL" if detection.status == "ok" else f" | {detection.reason}"
    cv2.putText(canvas, message, (10, max(24, round(30*scale))), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thickness+2, cv2.LINE_AA)
    cv2.putText(canvas, message, (10, max(24, round(30*scale))), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)
    return canvas


def main(argv=None):
    parser = argparse.ArgumentParser(description="Detect the full 5-50 mL scale without calibration.")
    parser.add_argument("image", type=Path, help="HEIC, JPEG, PNG or WebP photograph.")
    parser.add_argument("--debug-image", type=Path, required=True, help="Output PNG, including on detection failure.")
    args = parser.parse_args(argv)
    try:
        if args.debug_image.suffix.lower() != ".png" or args.debug_image.resolve() == args.image.resolve():
            raise ValueError("Choose a PNG debug output different from the input photograph.")
        photo = decode_photo(args.image.read_bytes())
        if photo is None:
            raise ValueError("Cannot decode the input photograph.")
        result = detect_ticks(photo)
        args.debug_image.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.debug_image), draw_ticks(photo, result)):
            raise OSError(f"Cannot write {args.debug_image}")
        print(json.dumps({**result.as_record(), "debug_image": str(args.debug_image)},
                         indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if result.status == "ok" else 2
    except (ValueError, OSError, ImportError, cv2.error) as exc:
        print(json.dumps({"status": "error", "reason": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
