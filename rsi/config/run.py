"""Validation of run inputs; no registry loading or process execution."""
import math
from rsi.core.contracts import RunSpec


def validate(spec: RunSpec):
    b = spec.budget
    if type(b.trials) is not int or b.trials < 1:
        raise ValueError("An explicit positive attempt budget is required")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
           for x in (b.timeout, b.total_seconds)) or b.total_seconds < b.timeout:
        raise ValueError("Invalid explicit time budget")
    if not math.isfinite(spec.min_gain) or spec.min_gain < 0:
        raise ValueError("min_gain must be finite and nonnegative")
    if not spec.identity or type(spec.seed) is not int:
        raise ValueError("Task identity and integer seed required")
    return spec
