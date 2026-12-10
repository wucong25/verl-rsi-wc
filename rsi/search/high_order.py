"""Mixed numeric/higher-order kernel models with prospective model selection.

Model selection uses only outcomes already observed by this policy. No target
candidate outcomes or retrospective winner table are available to this module.
"""

import itertools
import math
import random

from rsi.search.baseline import key
from rsi.search.interactions import boundaries, dimensions, solve

VERSION = "numeric-physical-anova-v3"
SETTINGS = {"orders": [1, 2, 3, 4], "lengthscales": [.5, 1., 2.],
            "ridges": [.01, .1, 1.], "epsilon": .2, "physical_weight": .2}


def finite(value, default=0.):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else default


def physical(config, context):
    """Dimensionless descriptors/proxies, NOT an exact memory or traffic model.

    Static model/host inputs carry missingness. No candidate HBM measurement is
    used before running that candidate; headroom comes from the shared baseline.
    """
    off, kv, (method, layers), tp = dimensions(config)
    capacity = max(1., finite(context.get("hbm_capacity_gib"), 64.))
    cards = max(1., finite(context.get("cards"), 16.))
    model_layers = max(1., finite(context.get("model_layers"), 40.))
    hidden = max(1., finite(context.get("hidden_size"), 2048.))
    total_weights = finite(context.get("weight_gib"))
    shard = total_weights / cards
    fraction = 1. if method == "uniform" else min(1., layers / max(1., model_layers / 2))
    h2d = finite(context.get("h2d_gb_s"))
    collective = finite(context.get("allreduce_algorithm_gb_s"))
    resident = shard * (not off) / capacity
    transfer_gb = shard * 2**30 / 1e9 * off
    return [1., kv, math.log2(tp) / 4, fraction, resident,
            (capacity - finite(context.get("baseline_hbm_gib"))) / capacity,
            hidden / 8192, model_layers / 100,
            finite(context.get("num_experts")) / 512,
            finite(context.get("experts_per_token")) / 16,
            finite(context.get("sequence_tokens")) / 8192,
            (1 - fraction) * hidden / 8192 * model_layers / 100,
            transfer_gb / h2d if h2d > 0 else 0.,
            (tp - 1) / collective if collective > 0 else 0.,
            float(h2d <= 0), float(collective <= 0), float(total_weights <= 0),
            resident * kv, resident * (1 - fraction), kv * (1 - fraction) / tp]


def kernel(left, right, context, order, lengthscale):
    a, b = dimensions(left), dimensions(right)
    # Each factor is PSD: equality kernels and Gaussian kernels on numeric axes.
    factors = [float(a[0] == b[0]),
               math.exp(-.5 * ((a[1] - b[1]) / (.2 * lengthscale)) ** 2),
               float(a[2][0] == b[2][0]) * math.exp(-.5 * ((a[2][1] - b[2][1]) / (12 * lengthscale)) ** 2),
               math.exp(-.5 * ((math.log2(a[3]) - math.log2(b[3])) / lengthscale) ** 2)]
    terms = [1.]
    for degree in range(1, order + 1):
        terms.extend(math.prod(factors[i] for i in subset)
                     for subset in itertools.combinations(range(4), degree))
    pa, pb = physical(left, context), physical(right, context)
    numeric = sum(x * y for x, y in zip(pa, pb)) / math.sqrt(sum(x*x for x in pa) * sum(y*y for y in pb))
    return (1 - SETTINGS["physical_weight"]) * sum(terms) / len(terms) + SETTINGS["physical_weight"] * numeric


class Model:
    def __init__(self, records, context, field="gain", default=0.):
        self.context, self.default = context, default
        self.rows = [r for r in records if isinstance(r["result"].get(field), (int, float))
                     and math.isfinite(r["result"][field])]
        self.values = [r["result"][field] - default for r in self.rows]
        self.configs = [r["config"] for r in self.rows]
        self.spec = (1, 1., .1)
        self.cv = []
        if len(self.rows) >= 4:
            for spec in itertools.product(SETTINGS["orders"], SETTINGS["lengthscales"], SETTINGS["ridges"]):
                matrix = self.matrix(spec)
                alpha = solve(matrix, self.values)
                inverse_diagonal = [solve(matrix, [float(i == j) for j in range(len(self.rows))])[i]
                                    for i in range(len(self.rows))]
                error = sum((a / d)**2 for a, d in zip(alpha, inverse_diagonal)) / len(self.rows)
                self.cv.append({"order": spec[0], "lengthscale": spec[1], "ridge": spec[2], "loo_mse": error})
            winner = min(self.cv, key=lambda r: (r["loo_mse"], r["order"], -r["ridge"]))
            self.spec = (winner["order"], winner["lengthscale"], winner["ridge"])
        self.system = self.matrix(self.spec)
        self.alpha = solve(self.system, self.values) if self.rows else []
        self.noise = max(.02, math.sqrt(min((r["loo_mse"] for r in self.cv), default=.0025)))

    def matrix(self, spec):
        order, scale, ridge = spec
        return [[kernel(a, b, self.context, order, scale) + (ridge if i == j else 0)
                 for j, b in enumerate(self.configs)] for i, a in enumerate(self.configs)]

    def predict(self, config):
        if not self.rows:
            return self.default, self.noise
        cross = [kernel(config, c, self.context, *self.spec[:2]) for c in self.configs]
        mean = self.default + sum(a*b for a, b in zip(cross, self.alpha))
        variance = max(0., 1 - sum(a*b for a, b in zip(cross, solve(self.system, cross))))
        return mean, self.noise * math.sqrt(variance)

    def audit(self):
        return {"training_rows": len(self.rows), "order": self.spec[0], "lengthscale": self.spec[1],
                "ridge": self.spec[2], "loo_candidates": self.cv, "residual_scale": self.noise}


class PolicyV3:
    def __init__(self, mode, candidates, base, task, seed, context):
        if mode not in ("random", "high_order"):
            raise ValueError(mode)
        if len({key(c) for c in candidates}) != len(candidates):
            raise ValueError("Duplicate candidates")
        self.mode, self.candidates, self.base, self.task = mode, candidates, base, task
        self.context, self.observed = dict(context), []
        self.rng = random.Random(seed)

    def observe(self, config, result):
        self.observed.append({"task": self.task, "config": config, "result": result})

    def propose(self, baseline):
        seen = {key(r["config"]) for r in self.observed}
        remaining = [c for c in self.candidates if key(c) not in seen]
        fresh = {"task": self.task, "config": self.base, "result": baseline | {"gain": 0.}}
        records = [fresh] + self.observed
        context = self.context | {"baseline_hbm_gib": baseline["hbm_gib"]}
        successes = [r for r in records if r["result"]["status"] == "ok"]
        gain_model = Model(successes, context)
        duration = max(1., baseline["elapsed_seconds"])
        costs = [r | {"result": {"log_cost": math.log(max(1., r["result"]["elapsed_seconds"]))}} for r in records]
        cost_model = Model(costs, context, "log_cost", math.log(duration))
        incumbent = max(0., max(r["result"]["gain"] for r in successes))
        ranking = []
        for config in remaining:
            mean, sigma = gain_model.predict(config)
            cost, _ = cost_model.predict(config)
            seconds = math.exp(max(0., min(math.log(86400), cost)))
            blocked, conflicts = boundaries(config, [(r, 1.) for r in records])
            delta = mean - incumbent
            sigma = max(1e-8, sigma)
            z = delta / sigma
            ei = delta * .5 * (1 + math.erf(z / math.sqrt(2))) + sigma * math.exp(-.5*z*z) / math.sqrt(2*math.pi)
            weights = [(kernel(config, r["config"], context, 4, 1.)**4, r["result"]["status"])
                       for r in records if r["result"]["status"] in ("ok", "oom")]
            risk = sum(w for w, s in weights if s == "oom") / (1 + sum(w for w, _ in weights))
            ranking.append({"config": config, "predicted_gain": mean, "sigma": sigma,
                            "predicted_seconds": seconds, "expected_improvement": max(0., ei),
                            "score": max(0., ei) * (1-risk) / seconds, "soft_risk": risk,
                            "blocked": bool(blocked), "boundaries": blocked, "boundary_conflicts": conflicts})
        eligible = ranking if self.mode == "random" else [r for r in ranking if not r["blocked"]]
        selected = None
        route = "exhausted"
        if eligible:
            explore = self.mode == "random" or self.rng.random() < SETTINGS["epsilon"]
            if explore:
                selected = self.rng.choice(eligible)
                route = "uniform_random" if self.mode == "random" else "epsilon_feasible"
            else:
                self.rng.shuffle(eligible)
                selected = max(eligible, key=lambda r: r["score"])
                route = "cost_normalized_ei"
        for row in ranking:
            row["selected"] = row is selected
        audit = {"version": VERSION, "mode": self.mode, "route": route,
                 "observations_before": len(self.observed), "model": gain_model.audit(),
                 "cost_model": cost_model.audit(), "ranking": ranking,
                 "null_predictions": {"baseline_gain": 0., "observed_mean_gain": sum(r["result"]["gain"] for r in successes) / len(successes)}}
        return selected["config"] if selected else None, audit
