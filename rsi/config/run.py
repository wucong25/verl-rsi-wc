"""Validation of run inputs; no registry loading or process execution."""
import math
from rsi.core.contracts import BENCHMARK_ARMS, RunSpec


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
    if spec.evolution:
        goal = spec.evolution
        if goal.bayesian_search and not (goal.benchmark_arm or goal.bottleneck_search):
            raise ValueError("Bayesian search requires bottleneck policy or a shared benchmark protocol")
        targets = [v for v in (goal.target_rate, goal.target_gain) if v is not None]
        if goal.benchmark_arm:
            if (goal.benchmark_arm not in BENCHMARK_ARMS or targets or spec.evolve_neighbors
                    or goal.memory_probes or goal.gain_audits):
                raise ValueError("Benchmark requires a fixed space without target or diagnostic attempts")
        elif (len(targets) != 1 or type(targets[0]) not in (float, int)
                or not math.isfinite(targets[0]) or targets[0] <= 0):
            raise ValueError("Auto evolution needs one positive finite throughput target")
        if (spec.boundary or spec.gain_audit or spec.random_control or rate is not None
                or spec.max_peak_gib is None):
            raise ValueError("Auto evolution needs an ordinary campaign with a memory limit")
        if (type(goal.confirmations) is not int or (not goal.benchmark_arm and not 2 <= goal.confirmations <= b.trials)
                or type(goal.plateau_rounds) is not int or goal.plateau_rounds < 1
                or any(type(n) is not int or not 0 <= n <= b.trials
                       for n in (goal.memory_probes, goal.gain_audits))):
            raise ValueError("Invalid confirmation, plateau or diagnostic attempt limits")
    return spec
