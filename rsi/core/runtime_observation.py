"""Backend-neutral, unit-specific performance evidence."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Metric:
    value: float
    source: str
    basis: str
    kind: str = "measured"

    def __post_init__(self):
        if (type(self.value) not in (int, float) or not math.isfinite(self.value) or self.value < 0
                or not self.source or not self.basis or self.kind not in ("measured", "estimated")):
            raise ValueError("Invalid runtime metric")


@dataclass(frozen=True)
class RuntimeObservation:
    metrics: dict[str, Metric]
    missing: tuple[str, ...]
