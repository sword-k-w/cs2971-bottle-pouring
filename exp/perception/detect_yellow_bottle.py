"""Locate the visible outline of an upright clear bottle containing yellow liquid in head RGB.

Run on a saved frame with --image, or take one read-only head frame with --server.
All results are in image pixels. The wall points are not robot contact coordinates.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def edge_maps(image):
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0.85), cv2.COLOR_BGR2LAB).astype(np.float32)
    gx = np.linalg.norm(cv2.Sobel(lab, -1, 1, 0) / 8, axis=2)
    gy = np.linalg.norm(cv2.Sobel(lab, -1, 0, 1) / 8, axis=2)
    return gx * np.minimum(1, gx / np.maximum(gy, 0.1)), np.maximum(gx, gy)


def fit_wall(edges, rows, reference_x, reference_y, seed_x, seed_y, width, sign):
    # Fit an oblique side along actual vertical edges, excluding lines that cut through the liquid.
    best = None
    for slope in np.arange(-0.36, 0.37, 0.04):
        offsets = np.arange(-0.28 * width, 0.29 * width, max(0.5, 0.02 * width))
        inside_limit = np.percentile(sign * (seed_x - reference_x - slope * (seed_y - reference_y)), 97.5)
        offsets = offsets[sign * offsets >= inside_limit - max(2, 0.05 * width)]
        if not len(offsets):
            continue
        xs = reference_x + offsets[:, None] + slope * (rows - reference_y)
        strengths = edges[rows, np.rint(xs).astype(int).clip(0, edges.shape[1] - 1)]
        scores = np.minimum(strengths, 7).mean(axis=1) - 0.055 * abs(offsets) - 0.24 * abs(slope)
        i = int(np.argmax(scores))
        if best is None or scores[i] > best[0]:
            best = (scores[i], reference_x + offsets[i], slope, np.mean(strengths[i] > 1.6))
    return best


def outline_candidate(image, hsv, labels, label, box, side_edges, all_edges):
    x, y, width, height = box
    bottom = y + height
    x0, x1 = max(0, x - width), min(image.shape[1], x + 2 * width)
    y0, y1 = max(0, int(bottom - 3.2 * width)), min(image.shape[0], int(bottom + 0.65 * width))
    patch = image[y0:y1, x0:x1]
    seed = labels[y0:y1, x0:x1] == label
    seed_y, seed_x = np.nonzero(seed)
    yy, xx = np.indices(seed.shape)
    above = (bottom - y0 - yy) / width
    reference_y = bottom - 0.8 * width - y0
    rows = np.arange(max(0, round(bottom - 1.31 * width) - y0),
                     min(len(patch), round(bottom - 0.29 * width) - y0))
    if len(rows) < 12:
        return None
    edges = side_edges[y0:y1, x0:x1]
    walls = [fit_wall(edges, rows, ref - x0, reference_y, seed_x, seed_y, width, side)
             for ref, side in [(x, -1), (x + width - 1, 1)]]
    if any(wall is None or wall[3] < 0.46 for wall in walls):
        return None
    if abs(walls[0][2] - walls[1][2]) > 0.26:
        return None
    left, right = [wall[1] + wall[2] * (yy - reference_y) for wall in walls]

    # The dimension prior proposes a search region. Evidence for the rim and both walls
    # is checked separately before accepting the segmentation.
    gc = np.full(seed.shape, cv2.GC_BGD, np.uint8)
    # Include tray and background samples on both sides for GrabCut's color models.
    top_seed = seed_y < np.percentile(seed_y, 30)
    bottom_seed = seed_y > np.percentile(seed_y, 70)
    dy = np.median(seed_y[bottom_seed]) - np.median(seed_y[top_seed])
    tilt = (np.median(seed_x[top_seed]) - np.median(seed_x[bottom_seed])) / max(1., dy)
    dx = (xx + x0 - x - width / 2) / width - (above - 0.5) * np.clip(tilt, -0.21, 0.21) * 0.55
    gc[(abs(dx) < 0.82) & (above > -0.18) & (above < 2.62)] = cv2.GC_PR_BGD
    gc[(abs(dx) < np.where(above > 1.55, 0.42, 0.52)) &
       (above > 0) & (above < 2.10)] = cv2.GC_PR_FGD
    gc[(abs(dx) < 0.18) & (above > 0.4) & (above < 1.63)] = cv2.GC_FGD
    gc[seed] = cv2.GC_FGD
    cv2.grabCut(patch, gc, None, None, None, 6, cv2.GC_INIT_WITH_MASK)
    # The tray rim often shows through both transparent sidewalls at the same height.
    # Trim any resulting horizontal segmentation spur to the two fitted walls.
    margin = np.where(above > 1.3, 0.07, 0.035) * width
    h, s, _ = cv2.split(hsv[y0:y1, x0:x1])
    other_color = (s > 80) & ((h < 12) | (h > 42))
    gc[(xx < left - margin) | (xx > right + margin) | other_color] = cv2.GC_BGD
    _, parts = cv2.connectedComponents((gc % 2).astype(np.uint8))
    part = int(np.bincount(parts[seed]).argmax())
    if part == 0:
        return None
    mask = (parts == part).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(contour)
    if (not 1.40 < bh / width < 2.82 or by + y0 < 2 or by + bh + y0 >= image.shape[0] - 1
            or bx + x0 < 2 or bx + bw + x0 >= image.shape[1] - 1):
        return None
    upper = contour[:, 0][contour[:, 0, 1] < by + 0.20 * bh]
    u, v = upper.T
    if (len(u) < 10 or np.ptp(u) < 0.43 * width
            or np.mean(all_edges[v + y0, u + x0] > 1.2) < 0.58):
        return None
    # A transparent upper section must be visible above the liquid. This also
    # rejects many solid yellow objects with dark outlines.
    if np.percentile(seed_y, 10) - by < 0.22 * bh:
        return None
    grip_y = int(round(by + 0.61 * (bh - 1)))
    # Require continuous contour and edge support on both sides across a short band.
    contacts = []
    for row in range(grip_y - 2, grip_y + 3):
        inside = np.flatnonzero(mask[row])
        if len(inside) < width * 0.73:
            return None
        a, b = inside[0], inside[-1]
        if abs(a - left[row, 0]) > 0.12 * width or abs(b - right[row, 0]) > 0.12 * width:
            return None
        support = [edges[row, max(0, u - 2):u + 3].max() for u in (a, b)]
        contacts.append((a, b, *support))
    contacts = np.asarray(contacts)
    if np.any(np.median(contacts[:, 2:], axis=0) < 1.6):
        return None
    a, b = (np.median(contacts[:, :2], axis=0).astype(int) + x0).tolist()
    return contour + np.int32([x0, y0]), [(a, grip_y + y0), (b, grip_y + y0)]


def detect_bottle(image):
    """Return one supported bottle instance. Reject incomplete or ambiguous views."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (21, 55, 103), (38, 255, 255))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(yellow)
    side_edges, all_edges = edge_maps(image)
    candidates = []
    for label in range(1, count):
        x, y, w, h, area = map(int, stats[label])
        if w < 22 or not 0.30 < h / w < 2.0 or area < 0.35 * w * h:
            continue
        candidate = outline_candidate(image, hsv, labels, label, (x, y, w, h), side_edges, all_edges)
        if candidate is not None:
            candidates.append(candidate)
    return candidates[0] if len(candidates) == 1 else None


def draw_detection(image, detection):
    annotated = image.copy()
    if detection:
        contour, contacts = detection
        cv2.drawContours(annotated, [contour], -1, (60, 220, 60), 2, cv2.LINE_AA)
        cv2.line(annotated, *contacts, (255, 180, 0), 1, cv2.LINE_AA)
        for point in contacts:
            cv2.circle(annotated, point, 3, (255, 180, 0), -1, cv2.LINE_AA)
    return annotated


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--image', type=Path)
    src.add_argument('--server', help='read one head RGB frame from this SDK host:port')
    ap.add_argument('--output', type=Path, help='write annotated RGB image')
    args = ap.parse_args()
    if args.server:
        from common import connect_robot, decode_image
        robot = connect_robot(args.server)
        image = decode_image(robot.head_camera.get_rgb_image(timeout=2))
    else:
        image = cv2.imread(str(args.image))
    if image is None:
        ap.exit(1, 'No head RGB image available\n')
    detection = detect_bottle(image)
    if args.output and not cv2.imwrite(str(args.output), draw_detection(image, detection)):
        ap.exit(1, 'Could not save annotated image\n')
    if detection is None:
        ap.exit(2, 'No unique bottle with a supported outline and two visible walls\n')
    contour, contacts = detection
    print(json.dumps(dict(bbox_xywh=cv2.boundingRect(contour), wall_pixels=contacts)))


if __name__ == '__main__':
    main()
