"""Deterministic CPU-only synthetic target for controller integration tests.

Numbers exercise the state machine; they are never hardware performance data.
"""
import copy


class ToyTarget:
    minimum_seconds = .001
    base = {"variant": "baseline"}
    space = [{"variant": name} for name in ("fast", "oom", "wrong_work", "faster")]

    def prepare(self, context):
        if context != {"target": "synthetic-toy-v1"}:
            raise ValueError("Wrong toy context")

    def snapshot(self):
        return {"target": "synthetic-toy-v1", "version": 1}

    def execute(self, directory, config, timeout):
        directory.mkdir(parents=True)
        name = config["variant"]
        if name == "oom":
            return {"status": "oom", "elapsed_seconds": .01}
        return {"status": "ok", "throughput": {"baseline": 100, "fast": 110, "wrong_work": 200, "faster": 120}[name],
                "tokens": 200 if name == "wrong_work" else 100,
                "reward": .5, "hbm_gib": 1, "elapsed_seconds": .01}


class ToyStrategy:
    def __init__(self, history=()):
        self.observed = copy.deepcopy(list(history))

    def propose(self, baseline):
        seen = [row["config"] for row in self.observed]
        remaining = copy.deepcopy([c for c in ToyTarget.space if c not in seen])
        config = remaining[0] if remaining else None
        return config, {"route": "scripted_test" if config else "exhausted", "ranking":
                        [{"config": c, "prediction": {"synthetic": True}, "selected": c == config} for c in remaining]}

    def observe(self, config, result, forecast=None):
        self.observed.append(copy.deepcopy({"config": config, "result": result, "forecast": forecast}))
