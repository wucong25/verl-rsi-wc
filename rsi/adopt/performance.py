"""Provisional incumbent decisions. Release requires a separate confirmation."""
import math
from rsi.core.contracts import Decision


class PerformanceGoal:
    def __init__(self, min_gain=.03):
        self.min_gain = min_gain

    def decide(self, evaluation, result, parent):
        if not evaluation.passed:
            return Decision(False, "required_check_failed")
        gain = result["throughput"] / parent["throughput"] - 1
        # Equivalent log-ratio criterion; parent is the last adopted candidate.
        passed = math.log1p(gain) > math.log1p(self.min_gain)
        return Decision(passed, "provisional_measured_gain" if passed else "insufficient_parent_gain", gain)
