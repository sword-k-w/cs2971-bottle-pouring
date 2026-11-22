"""Compare the three readers against independently labeled photos from a CSV."""

import csv
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from . import METHODS, read_volume


@dataclass(frozen=True)
class Sample:
    path: Path
    reference_ml: float | None
    reference_status: str
    color: str
    pose: str


def load_samples(manifest: Path) -> list[Sample]:
    samples = []
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"image", "reference_ml"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV requires columns image and reference_ml.")
        for row in reader:
            name = (row["image"] or "").strip()
            path = manifest.parent / name
            if not name or not path.is_file():
                raise ValueError(f"CSV line {reader.line_num}: missing image {name!r}")
            label = (row["reference_ml"] or "").strip()
            volume = None
            if label in ("below_range", "above_range", "unreadable"):
                status = label
            else:
                try:
                    volume = float(label)
                except ValueError as exc:
                    raise ValueError(f"CSV line {reader.line_num}: invalid reference {label!r}") from exc
                if not math.isfinite(volume) or volume < 0:
                    raise ValueError(f"CSV line {reader.line_num}: invalid reference {label!r}")
                status = "below_range" if volume < 5 else "above_range" if volume > 50 else "ok"
            samples.append(Sample(path, volume, status, row.get("color") or "", row.get("pose") or ""))
    if not samples:
        raise ValueError("Evaluation CSV is empty.")
    return samples


def _summary(rows: list[dict]) -> dict:
    measured_errors = [r["error_ml"] for r in rows if r["error_ml"] is not None]
    in_range = sum(r["reference_status"] == "ok" for r in rows)
    return {
        "photos": len(rows),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "status_accuracy": sum(r["status"] == r["reference_status"] for r in rows) / len(rows),
        "in_range_read_rate": len(measured_errors) / in_range if in_range else None,
        "mean_abs_error_ml": (
            sum(abs(e) for e in measured_errors) / len(measured_errors) if measured_errors else None
        ),
        "max_underestimate_ml": max(0.0, -min(measured_errors)) if measured_errors else None,
        "mean_latency_ms": sum(r["latency_ms"] for r in rows) / len(rows),
    }


def evaluate(manifest: Path, methods, *, calibration=None, client=None) -> dict:
    """Report overall and per-condition metrics, plus one record per image and method."""
    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        raise ValueError("Choose distinct methods from fixed, template and gpt.")
    if "gpt" in methods and client is None:
        raise ValueError("GPT evaluation requires an authorized client.")
    if any(m != "gpt" for m in methods):
        if calibration is None:
            raise ValueError("Local evaluation requires a calibration.")
        if isinstance(calibration, (str, Path)):
            from .calibration import load_calibration

            calibration = load_calibration(calibration)
    samples = load_samples(Path(manifest))
    records = []
    for sample in samples:
        photo = sample.path.read_bytes()
        for method in methods:
            start = perf_counter()
            reading = read_volume(photo, method, calibration=calibration, client=client)
            duration = (perf_counter() - start) * 1000
            error = None
            if reading.status == "ok" and sample.reference_status == "ok":
                error = reading.volume_ml - sample.reference_ml
            records.append({
                **asdict(reading), "image": str(sample.path),
                "color": sample.color, "pose": sample.pose,
                "reference_status": sample.reference_status, "reference_ml": sample.reference_ml,
                "error_ml": error, "latency_ms": duration,
            })
    summaries = {}
    for method in methods:
        rows = [r for r in records if r["method"] == method]
        groups = {}
        for dimension in ("color", "pose"):
            labels = sorted({r[dimension] for r in rows if r[dimension]})
            groups[dimension] = {
                label: _summary([r for r in rows if r[dimension] == label]) for label in labels
            }
        summaries[method] = {"overall": _summary(rows), **groups}
    return {"summary": summaries, "records": records}
