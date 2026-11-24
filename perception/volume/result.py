from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_EVEN


@dataclass(frozen=True)
class Reading:
    """A single observation. Only a successful reading carries a volume."""

    method: str
    status: str
    volume_ml: float | None = None
    reason: str | None = None

    @property
    def reported_volume_ml(self) -> float | None:
        if self.volume_ml is None:
            return None
        return float(Decimal(str(self.volume_ml)).quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN))

    def as_record(self) -> dict:
        return {**asdict(self), "volume_ml": self.reported_volume_ml}
