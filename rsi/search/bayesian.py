"""Small Gaussian-process surrogate for comparable measured configuration gains."""
import math
import statistics
from itertools import combinations


CONTINUOUS = {"kv_utilization", "micro_tokens", "prefill_tokens", "max_seqs",
              "tp", "pp", "ep", "cp", "rollout_tp", "recompute_layers"}


def kernel(left, right, axes):
    factors = []
    for axis in axes:
        a, b = left.get(axis), right.get(axis)
        if (axis in CONTINUOUS and type(a) in (int, float) and type(b) in (int, float)
                and a > 0 and b > 0):
            factors.append(math.exp(-.5*(math.log(a/b)/.5)**2))
        else:
            factors.append(float(a == b))
    return .5*statistics.mean(factors) + .5*math.prod(factors) if factors else 1.


def lower_factor(matrix):
    lower = []
    for i, row in enumerate(matrix):
        values = []
        for j in range(i):
            values.append((row[j]-sum(a*b for a, b in zip(values, lower[j])))/lower[j][j])
        values.append(math.sqrt(row[i]-sum(v*v for v in values)))
        lower.append(values)
    return lower


def forward(lower, values):
    result = []
    for row, value in zip(lower, values):
        result.append((value-sum(a*b for a, b in zip(row, result)))/row[len(result)])
    return result


class GainPosterior:
    """Fixed prior with explicit noise, rebuilt from completed matched samples."""
    def __init__(self, samples, baseline_rate, axes):
        self.samples, self.baseline_rate, self.axes = list(samples), baseline_rate, tuple(axes)
        self.scale = .05
        self.noise = .015
        matrix = [[kernel(a, b, self.axes) + ((self.noise/self.scale)**2 if i == j else 0.)
                   for j, (b, _) in enumerate(self.samples)] for i, (a, _) in enumerate(self.samples)]
        self.lower = lower_factor(matrix)
        self.labels = forward(self.lower, [math.log(rate/baseline_rate) for _, rate in self.samples])

    def predict(self, shape):
        cross = [kernel(shape, old, self.axes) for old, _ in self.samples]
        whitened = forward(self.lower, cross)
        mean = sum(a*b for a, b in zip(whitened, self.labels))
        sigma = self.scale*math.sqrt(max(0., 1-sum(v*v for v in whitened)))
        return self.baseline_rate*math.exp(mean), sigma


def validate_prefix(samples, baseline_rate, axes):
    """Chronological first observations only; no repeat medians from the future."""
    pairs = []
    for i in range(4, len(samples)):
        shape, actual = samples[i]
        model = GainPosterior(samples[:i], baseline_rate, axes)
        estimate, _ = model.predict(shape)
        pairs.append((estimate, actual))
    errors = [abs(math.log(estimate/actual)) for estimate, actual in pairs]
    control = [abs(math.log(baseline_rate/actual)) for _, actual in pairs]
    order = [(a-c)*(b-d) > 0 for (a, b), (c, d) in combinations(pairs, 2)
             if abs(math.log(b/d)) > .005]
    error = statistics.mean(errors) if errors else None
    constant = statistics.mean(control) if control else None
    accuracy = statistics.mean(order) if order else None
    return {"samples": len(pairs), "log_mae": error, "constant_log_mae": constant,
            "ordering_pairs": len(order), "ordering_accuracy": accuracy,
            "trusted": len(pairs) >= 3 and error < .9*constant and len(order) >= 3 and accuracy >= .6}


def feasibility(shape, observations, axes):
    """Smoothed local feasibility score from matched, completed measurements.

    An acquisition weight, not a calibrated probability or a safety override.
    """
    weights = [(kernel(shape, old, axes)**4, passed) for old, passed in observations]
    return (1 + sum(weight*passed for weight, passed in weights))/(2 + sum(weight for weight, _ in weights))
