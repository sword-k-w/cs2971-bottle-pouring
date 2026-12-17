"""Decode sample /read responses without a phone, network or CV dependencies."""

from collections.abc import Iterable, Mapping
from typing import Any

from controller.interfaces import VolumeReader
from controller.types import VolumeReading


def decode_read(record: Mapping[str, Any]) -> VolumeReading:
    """Keep the decision fields and ignore bridge diagnostics such as cv_ms."""
    try:
        reading = VolumeReading(
            status=record["status"], volume_ml=record.get("volume_ml"), reason=record.get("reason")
        )
        if reading.volume_ml is not None and not 4.0 <= reading.volume_ml <= 51.0:
            raise ValueError("Outside the current reader's valid range")
        return reading
    except (KeyError, ValueError):
        return VolumeReading("error", reason="invalid_read_response")


class DemoReader:
    def __init__(self, records: Iterable[Mapping[str, Any]]) -> None:
        self.records = iter(records)

    def read(self) -> VolumeReading:
        record = next(self.records, None)
        if record is None:
            return VolumeReading("error", reason="no_more_samples")
        return decode_read(record)


if __name__ == "__main__":
    reader: VolumeReader = DemoReader([
        {"method": "cv", "status": "ok", "volume_ml": 18.3, "cv_ms": 680.2},
        {"status": "unreadable", "volume_ml": None, "reason": "meniscus_not_visible"},
    ])
    print(reader.read())
    print(reader.read())
