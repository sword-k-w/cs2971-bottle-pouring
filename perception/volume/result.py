from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    """A single observation. Only a successful reading carries a volume."""

    method: str
    status: str
    volume_ml: float | None = None
    reason: str | None = None
