"""Ordered, fail-closed checks over observations, never search predictions."""
import math
from dataclasses import dataclass
from typing import Callable
from rsi.core.contracts import Evaluation


def finite(row, fields):
    return all(type(row.get(k)) in (int, float) and math.isfinite(row[k]) for k in fields)


@dataclass(frozen=True)
class Check:
    name: str
    predicate: Callable


class CheckPipeline:
    def __init__(self, checks):
        self.checks = tuple(checks)

    def evaluate(self, result, baseline):
        rows = []
        for check in self.checks:
            try:
                passed = bool(check.predicate(result, baseline))
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                passed = False
            rows.append({"name": check.name, "passed": passed})
            if not passed:
                break
        return Evaluation(all(row["passed"] for row in rows) and bool(rows), tuple(rows))


def performance_checks(capacity, *, require_reward=True):
    fields = ("throughput", "tokens", "hbm_gib") + (("reward",) if require_reward else ())
    checks = [
        Check("successful_execution", lambda r, b: r.get("status") == "ok"),
        Check("finite_measurements", lambda r, b: finite(r, fields) and finite(b, fields)),
        Check("positive_work", lambda r, b: r["throughput"] > 0 and b["throughput"] > 0
              and r["tokens"] > 0 and b["tokens"] > 0 and r["hbm_gib"] >= 0),
        Check("device_capacity", lambda r, b: r["hbm_gib"] <= capacity),
        Check("workload_tolerance", lambda r, b: abs(r["tokens"] / b["tokens"] - 1) <= .05),
    ]
    if require_reward:
        checks.append(Check("reward_tolerance", lambda r, b: r["reward"] >= b["reward"] - .03))
    return CheckPipeline(checks)
