"""Reference image and pixel coordinates for one cylinder and camera setup."""

import base64
import binascii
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

from .image_input import decode_photo


FIXED_MARKS = tuple(range(5, 51, 5))
PRINTED_MARKS = (10, 20, 30, 40, 50)
Rect = tuple[int, int, int, int]


@dataclass
class BlueReference:
    reference: np.ndarray
    anchors: dict[int, float]
    templates: dict[int, Rect]
    scale: float  # Blue reference pixels per original calibration pixel.


@dataclass
class CylinderReference:
    size: tuple[int, int]
    strips: dict[str, Rect]
    templates: dict[str, np.ndarray]
    rows: np.ndarray  # Confirmed reference rows, ordered from 50 down to 5 mL.
    column: int
    liquid_roi: Rect
    long_marks: tuple[int, ...]


@dataclass
class Calibration:
    size: tuple[int, int]
    liquid_roi: Rect
    low_ticks_roi: Rect
    anchors: dict[int, float]
    templates: dict[int, Rect]
    reference: np.ndarray
    blue: BlueReference | None = None
    cylinder: CylinderReference | None = None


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
        reference = decode_photo(reference_path.read_bytes())
        if reference is None:
            raise ValueError(f"Cannot decode reference image {reference_path}.")
        cal = _parse(data, reference)
        if "blue" in data:
            spec = data["blue"]
            photo = decode_photo((path.parent / spec["reference"]).read_bytes())
            cal.blue = _blue_reference(cal, spec, photo)
        if "cylinder" in data:
            spec = data["cylinder"]
            # Legacy endpoint templates cannot supply the three human-selected strips.
            if spec.get("version") == 2:
                cal.cylinder = _cylinder_reference(spec)
            elif spec.get("version") is not None or "strip" not in spec or "landmarks" not in spec:
                raise ValueError("Unsupported cylinder calibration. Use calibrate-cylinder.")
        return cal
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


def calibrate(image_path: str | Path, output_json: str | Path) -> None:
    """Interactively annotate one original upright photo; commit after all selections."""
    path = Path(output_json)
    if path.resolve() == Path(image_path).resolve():
        raise ValueError("Choose a calibration output path different from the input photo.")
    image = decode_photo(Path(image_path).read_bytes())
    if image is None:
        raise ValueError(f"Cannot decode {image_path}.")
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise RuntimeError("Interactive calibration requires a graphical desktop.")
    try:
        from .calibration_window import CalibrationWindow
    except ImportError as exc:
        raise RuntimeError("Interactive calibration requires Python with Tk support.") from exc
    window = CalibrationWindow(image)
    height, width = image.shape[:2]
    try:
        print("点横线中心；框选可拖动或分别点击两个对角，按 Enter/空格确认，可重选后确认。Esc 取消本次标定。")
        print("沿刻度面同一侧逐条点线，5 mL 是最低一条真刻线。")
        anchors = {}
        previous = height
        for volume in FIXED_MARKS:
            while True:
                row = window.select(f"Click tick center: {volume} mL", box=False)
                if row < previous:
                    break
                print(f"{volume} mL 应在前一条刻线上方，请重选。")
            anchors[str(volume)] = row
            previous = row
        print("框选筒身中央的液体区域，避开数字、筒壁，覆盖 5 到 50 mL，上下留余量。")
        while True:
            liquid = window.select("Select liquid region (5 to 50 mL)", box=True)
            if _covers_liquid_range(liquid, anchors["50"], anchors["5"]):
                break
            print("请框选覆盖 5 到 50 mL 的中央液面区域，宽度至少为 5 个像素。")
        print("框选所有 5 到 10 mL 横线都经过的窄竖带，上下略留空，避开数字和筒壁。")
        while True:
            low = window.select("Select narrow 5-10 mL tick strip", box=True)
            if all(_contains_row(low, anchors[str(v)]) for v in (5, 10)):
                break
            print("窄竖带需要同时包含 5 和 10 mL 的刻线。")
        print("每个模板同时框入印刷数字和对应长刻线，尽量少带背景。")
        templates = {}
        for volume in PRINTED_MARKS:
            while True:
                rect = window.select(f"Select number and tick: {volume} mL", box=True)
                if _contains_row(rect, anchors[str(volume)]):
                    break
                print(f"模板需要包含已标注的 {volume} mL 刻线。")
            templates[str(volume)] = rect
    finally:
        window.root.destroy()
    data = dict(
        version=1, size=[width, height], liquid_roi=liquid, low_ticks_roi=low,
        anchors=anchors, templates=templates,
    )
    _save(path, data, image)

def _blue_reference(cal, spec, photo):
    if photo is None:
        raise ValueError("Invalid blue reference photo.")
    boxes = {int(k): _rect(v, photo.shape[1::-1]) for k, v in spec["templates"].items()}
    rows = {int(k): float(v) for k, v in spec["anchors"].items()}
    if set(rows) != set(PRINTED_MARKS) or set(boxes) != set(rows):
        raise ValueError("Expected five labelled blue templates.")
    if not all(_contains_row(boxes[k], rows[k]) for k in rows):
        raise ValueError("Each blue template must include its tick.")
    spacings = np.diff([rows[k] for k in PRINTED_MARKS])
    if not np.all(spacings < 0):
        raise ValueError("Blue tick rows must decrease from 10 to 50 mL.")
    scale = np.median(spacings / np.diff([cal.anchors[k] for k in PRINTED_MARKS]))
    return BlueReference(photo, rows, boxes, float(scale))


def calibrate_blue(image_path, base_path, output):
    """Add five numbered blue reference patches to a copy of a calibration."""
    from .calibration_window import CalibrationWindow

    cal = load_calibration(base_path)
    image = decode_photo(image_path.read_bytes())
    if image is None:
        raise ValueError("Cannot decode blue reference.")
    if output.resolve() in (image_path.resolve(), base_path.resolve()) or output.suffix.lower() != ".json":
        raise ValueError("Choose a separate output JSON for the combined calibration.")
    window = CalibrationWindow(image)
    rows, boxes = {}, {}
    try:
        for ml in PRINTED_MARKS:
            while True:
                row = window.select(f"Click centre of long tick: {ml} mL", box=False)
                if not rows or row < min(rows.values()):
                    break
                print("该刻线应在上一条主刻线上方，请重选。")
            while True:
                box = window.select(f"Box the digit and its long tick: {ml} mL", box=True)
                if _contains_row(box, row):
                    break
                print("框内需要包含所点的长刻线。")
            rows[ml], boxes[ml] = row, box
    finally:
        window.root.destroy()
    _save_blue(output, base_path, image_path, cal, image, rows, boxes)


def _save_blue(output, base_path, image_path, cal, image, rows, boxes):
    spec = {"anchors": rows, "templates": boxes}
    _blue_reference(cal, spec, image)
    _add_reference(output, base_path, image_path, "blue", spec)


def _add_reference(output, base_path, image_path, key, spec):
    data = json.loads(base_path.read_text(encoding="utf-8"))
    for entry in [data] + [data[k] for k in ("blue", "cylinder") if k in data]:
        if "reference" in entry:
            entry["reference"] = os.path.relpath((base_path.parent / entry["reference"]).resolve(), output.parent)
    if image_path is not None:
        spec["reference"] = os.path.relpath(image_path.resolve(), output.parent)
    output.parent.mkdir(parents=True, exist_ok=True)
    data[key] = spec
    _atomic_write(output, json.dumps(data, indent=2).encode())


def _cylinder_reference(spec):
    from .cylinder_scale import STRIP_ORDER

    size = spec["size"]
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(v) is not int or v < 2 for v in size)):
        raise ValueError("Invalid cylinder calibration size.")
    strips = {name: _rect(spec["strips"][name], size) for name in STRIP_ORDER}
    liquid = _rect(spec["liquid_roi"], size)
    rows = np.asarray(spec["rows"], dtype=float)
    if (rows.shape != (46,) or not np.isfinite(rows).all() or np.any(np.diff(rows) <= 0)
            or rows[-1]-rows[0] < 45*4):
        raise ValueError("Expected 46 increasing rows from 50 to 5 mL, at least 4 pixels/mL.")
    if not _covers_liquid_range(liquid, rows[0], rows[-1]):
        raise ValueError("The liquid region must cover the full graduated range.")
    column = spec["column"]
    x, _, w, _ = strips["center"]
    if type(column) is not int or not x+2 <= column < x+w-2:
        raise ValueError("The measurement column must be inside the central strip.")
    templates = {}
    for name, box in strips.items():
        if not all(_contains_row(box, row) for row in (rows[0], rows[-1])):
            raise ValueError("Every strip must include the full graduated range.")
        if box[2] < (rows[-1]-rows[0])/90:
            raise ValueError(f"The {name} strip must be at least half a division wide for matching.")
        try:
            encoded = base64.b64decode(spec["templates"][name], validate=True)
        except (TypeError, binascii.Error) as exc:
            raise ValueError(f"Invalid {name} template encoding.") from exc
        ink = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_GRAYSCALE) if encoded else None
        if ink is None or ink.shape != (box[3], box[2]) or np.std(ink) < 1:
            raise ValueError(f"Invalid {name} template image.")
        templates[name] = ink
    long_marks = spec["long_marks"]
    if not isinstance(long_marks, list) or any(type(ml) is not int or ml not in FIXED_MARKS for ml in long_marks):
        raise ValueError("Invalid long-tick numbering.")
    return CylinderReference(tuple(size), strips, templates, rows, column, liquid, tuple(long_marks))


def calibrate_cylinder(image_path, base_path, output):
    """Save three full-height ink templates after the operator selects and reviews them."""
    from .calibration_window import CalibrationWindow
    from .cylinder_scale import STRIP_ORDER, prepare_strips

    load_calibration(base_path)
    if output.resolve() in (image_path.resolve(), base_path.resolve()) or output.suffix.lower() != ".json":
        raise ValueError("Choose a separate output JSON for the combined calibration.")
    image = decode_photo(image_path.read_bytes())
    if image is None:
        raise ValueError("Cannot decode the cylinder reference.")
    window = CalibrationWindow(image)
    try:
        print("依次框选中央、左侧、右侧刻线竖条，覆盖完整 5～50 mL，上下各留约一格空白。")
        print("中央竖条的中线应穿过全部 46 条刻线。左右竖条可重叠，避开数字、筒壁和反光。")
        strips = {name: window.select(f"Select full-height {name} tick strip", box=True)
                  for name in STRIP_ORDER}
        liquid = window.select("Central liquid region covering 5 to 50 mL, with margins", box=True)
        templates, rows, column, long_marks = prepare_strips(image, strips)
        encoded = {}
        preview = image.copy()
        for name, ink in templates.items():
            ok, png = cv2.imencode(".png", ink)
            if not ok:
                raise OSError(f"Cannot encode the {name} template.")
            encoded[name] = base64.b64encode(png).decode("ascii")
            x, y, w, h = strips[name]
            display = 255-np.minimum(ink.astype(float)*4, 255).astype(np.uint8)
            preview[y:y+h, x:x+w] = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(preview, (x, y), (x+w-1, y+h-1), (0, 180, 255), 2)
        for ml, row in zip(range(50, 4, -1), rows):
            cv2.circle(preview, (column, round(row)), 3, (0, 0, 255), -1)
            cv2.putText(preview, str(ml), (column+6, round(row)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        spec = {"version": 2, "size": list(image.shape[1::-1]), "strips": strips,
                "liquid_roi": liquid, "rows": rows.tolist(), "column": column,
                "long_marks": long_marks, "templates": encoded}
        _cylinder_reference(spec)
        print("请检查三个模板及全部编号。确认最上方为 50、最下方为 5，每条真刻线只编号一次。")
        window.review("Review templates and all 46 labels before saving", preview)
    finally:
        window.root.destroy()
    _add_reference(output, base_path, None, "cylinder", spec)
