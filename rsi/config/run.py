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
    if not isinstance(spec.boundary, bool) or (spec.boundary and spec.stop_above_rate is not None):
        raise ValueError("A boundary measurement cannot claim throughput")
    if spec.gain_audit and (spec.boundary or spec.stop_above_rate is not None or spec.max_peak_gib is None):
        raise ValueError("A gain audit has its own budget and cannot claim a throughput win")
    if spec.random_control and (spec.evolve_neighbors or spec.boundary or spec.gain_audit
                                or spec.stop_above_rate is not None):
        raise ValueError("Random control requires a fixed space and a fixed ordinary budget")
    rate = spec.stop_above_rate
    if rate is not None and (type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0):
        raise ValueError("Invalid throughput stop target")
    return spec
