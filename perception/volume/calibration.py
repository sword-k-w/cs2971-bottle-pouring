"""Reference image and pixel coordinates for one cylinder and camera setup."""

import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


FIXED_MARKS = tuple(range(5, 51, 5))
PRINTED_MARKS = (10, 20, 30, 40, 50)
IMAGE_FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
Rect = tuple[int, int, int, int]


@dataclass
class Calibration:
    size: tuple[int, int]
    liquid_roi: Rect
    low_ticks_roi: Rect
    anchors: dict[int, float]
    templates: dict[int, Rect]
    reference: np.ndarray


def _rect(value, size: tuple[int, int]) -> Rect:
    if not isinstance(value, (tuple, list)) or len(value) != 4 or not all(
        type(i) is int for i in value
    ):
        raise ValueError("Each calibration region must be [x, y, width, height] in pixels.")
    x, y, w, h = value
    if min(x, y) < 0 or min(w, h) < 2 or x + w > size[0] or y + h > size[1]:
        raise ValueError(f"Region {value} is too small or outside the reference image.")
    return x, y, w, h


def _contains_row(box: Rect, row: float) -> bool:
    return box[1] <= row < box[1] + box[3]


def _covers_liquid_range(box: Rect, top_row: float, bottom_row: float) -> bool:
    return box[2] >= 5 and _contains_row(box, top_row) and _contains_row(box, bottom_row)


def _parse(data: dict, reference: np.ndarray) -> Calibration:
    size = (reference.shape[1], reference.shape[0])
    if data["version"] != 1 or list(size) != data["size"]:
        raise ValueError("Unsupported calibration version or mismatched reference size.")
    rows = data["anchors"]
    boxes = data["templates"]
    if not isinstance(rows, dict) or set(rows) != {str(v) for v in FIXED_MARKS}:
        raise ValueError("Expected anchor rows at 5, 10, ..., 50 mL.")
    if not isinstance(boxes, dict) or set(boxes) != {str(v) for v in PRINTED_MARKS}:
        raise ValueError("Expected template regions at 10, 20, ..., 50 mL.")
    anchors = {}
    previous = size[1]
    for volume in FIXED_MARKS:
        row = rows[str(volume)]
        if type(row) not in (int, float) or not math.isfinite(row) or not 0 <= row < previous:
            raise ValueError(f"The {volume} mL row must be inside the image and above the previous mark.")
        anchors[volume] = row
        previous = row
    templates = {v: _rect(boxes[str(v)], size) for v in PRINTED_MARKS}
    for volume, box in templates.items():
        if not _contains_row(box, anchors[volume]):
            raise ValueError(f"The {volume} mL template must contain its tick row.")
    low = _rect(data["low_ticks_roi"], size)
    if not all(_contains_row(low, anchors[v]) for v in (5, 10)):
        raise ValueError("The low tick strip must include the 5 and 10 mL tick rows.")
    liquid = _rect(data["liquid_roi"], size)
    if not _covers_liquid_range(liquid, anchors[50], anchors[5]):
        raise ValueError("The liquid search region must cover 5–50 mL and be at least 5 pixels wide.")
    return Calibration(size, liquid, low, anchors, templates, reference)


def load_calibration(path: str | Path) -> Calibration:
    """Load the coordinates and reference together, independently of the current directory."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("reference"), str):
            raise ValueError("Expected a calibration object with a reference image filename.")
        reference_path = path.parent / data["reference"]
        reference = cv2.imread(str(reference_path), IMAGE_FLAGS)
        if reference is None:
            raise ValueError(f"Cannot decode reference image {reference_path}.")
        return _parse(data, reference)
    except (KeyError, ValueError, OSError) as exc:
        raise ValueError(f"Cannot load calibration {path}: {exc}") from exc


def _atomic_write(path: Path, content: bytes) -> None:
    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp_path = Path(temp.name)
    try:
        with temp:
            temp.write(content)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _save(path: Path, data: dict, reference: np.ndarray) -> None:
    _parse(data, reference)
    ok, image = cv2.imencode(".png", reference)
    if not ok:
        raise OSError("Cannot encode reference image.")
    # Publish the immutable reference first. A reader opening the old JSON during
    # replacement can still resolve its original pixels.
    content = image.tobytes()
    name = f"reference-{hashlib.sha256(content).hexdigest()[:20]}.png"
    if path.name == name:
        raise ValueError("The calibration output and reference image paths must differ.")
    data["reference"] = name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not (path.parent / name).exists():
        _atomic_write(path.parent / name, content)
    _atomic_write(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def _select(window, image, title, *, box):
    """Click a point or drag a rectangle. Enter accepts, Esc cancels the session."""
    top = 34
    height, width = image.shape[:2]
    start = end = None
    supports_visibility = None

    def mouse(event, x, y, flags, _):
        nonlocal start, end
        if event == cv2.EVENT_LBUTTONDOWN and y >= top:
            start = end = (x, min(y - top, height - 1))
        elif box and start is not None and (
            flags & cv2.EVENT_FLAG_LBUTTON or event == cv2.EVENT_LBUTTONUP
        ):
            end = (max(0, min(x, width - 1)), max(0, min(y - top, height - 1)))

    cv2.setMouseCallback(window, mouse)
    while True:
        frame = image.copy()
        if start is not None:
            if box:
                cv2.rectangle(frame, start, end, (0, 230, 255), 1)
            else:
                cv2.drawMarker(frame, start, (0, 230, 255), cv2.MARKER_CROSS, 11, 1)
        display = cv2.copyMakeBorder(frame, top, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(display, title, (5, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(window, display)
        if supports_visibility is None:
            # Some HighGUI backends do not expose window properties.
            try:
                supports_visibility = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 0
            except cv2.error:
                supports_visibility = False
        key = cv2.waitKey(40) & 0xFF
        if key == 27:
            raise ValueError("Calibration cancelled.")
        if supports_visibility:
            try:
                visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
            except cv2.error:  # Qt can discard the native window on close.
                visible = 0
            if visible < 1:
                raise ValueError("Calibration window closed.")
        if key in (10, 13, 32) and start is not None:
            if not box:
                return start[1]
            x, y = min(start[0], end[0]), min(start[1], end[1])
            w, h = abs(end[0] - start[0]) + 1, abs(end[1] - start[1]) + 1
            if w >= 2 and h >= 2:
                return (x, y, w, h)


def calibrate(image_path: str | Path, output_json: str | Path) -> None:
    """Interactively annotate one original upright photo; commit after all selections."""
    path = Path(output_json)
    if path.resolve() == Path(image_path).resolve():
        raise ValueError("Choose a calibration output path different from the input photo.")
    image = cv2.imread(str(image_path), IMAGE_FLAGS)
    if image is None:
        raise ValueError(f"Cannot decode {image_path}.")
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise RuntimeError("Interactive calibration requires a graphical desktop.")
    window = "Cylinder calibration"
    height, width = image.shape[:2]
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    except cv2.error as exc:
        raise RuntimeError("Interactive calibration requires an OpenCV build with GUI support.") from exc
    try:
        scale = min(1.0, 1150 / width, 800 / (height + 34))
        cv2.resizeWindow(window, int(width * scale), int((height + 34) * scale))
        print("点横线中心或拖选矩形，按 Enter/空格确认，可重选后确认。Esc 取消本次标定。")
        print("沿刻度面同一侧逐条点线，5 mL 是最低一条真刻线。")
        anchors = {}
        previous = height
        for volume in FIXED_MARKS:
            while True:
                row = _select(window, image, f"Click tick center: {volume} mL", box=False)
                if row < previous:
                    break
                print(f"{volume} mL 应在前一条刻线上方，请重选。")
            anchors[str(volume)] = row
            previous = row
        print("框选筒身中央的液体区域，避开数字、筒壁，覆盖 5 到 50 mL，上下留余量。")
        while True:
            liquid = _select(window, image, "Drag liquid search region", box=True)
            if _covers_liquid_range(liquid, anchors["50"], anchors["5"]):
                break
            print("请框选覆盖 5 到 50 mL 的中央液面区域，宽度至少为 5 个像素。")
        print("框选所有 5 到 10 mL 横线都经过的窄竖带，上下略留空，避开数字和筒壁。")
        while True:
            low = _select(window, image, "Drag narrow 5-10 mL tick strip", box=True)
            if all(_contains_row(low, anchors[str(v)]) for v in (5, 10)):
                break
            print("窄竖带需要同时包含 5 和 10 mL 的刻线。")
        print("每个模板同时框入印刷数字和对应长刻线，尽量少带背景。")
        templates = {}
        for volume in PRINTED_MARKS:
            while True:
                rect = _select(window, image, f"Drag number and tick: {volume} mL", box=True)
                if _contains_row(rect, anchors[str(volume)]):
                    break
                print(f"模板需要包含已标注的 {volume} mL 刻线。")
            templates[str(volume)] = rect
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass  # Closing the native window already released it.
    data = dict(
        version=1, size=[width, height], liquid_roi=liquid, low_ticks_roi=low,
        anchors=anchors, templates=templates,
    )
    _save(path, data, image)
