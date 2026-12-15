"""Use comparable measured contrasts to decide which candidates earn a run."""

from collections import defaultdict
from itertools import combinations
import statistics

from rsi.core.identity import key


RECOMPUTE = ("recompute_method", "recompute_layers")
ROLLOUT_ENGINE = ("rollout_tp", "rollout_pp", "rollout_ep", "free_cache", "enforce_eager")


def setting_change(old, new):
    fields = tuple(sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k)))
    if fields and all(k in RECOMPUTE for k in fields):
        fields = RECOMPUTE
    if len(fields) == 1 or fields == RECOMPUTE:
        return (fields, tuple(old.get(k) for k in fields), tuple(new.get(k) for k in fields))
    return None


class DecisionEvidence:
    def __init__(self, model):
        groups = defaultdict(list)
        for row, raw, labels in model.rows:
            result = row["result"]
            if "step" in labels and result.get("throughput", 0) > 0 and result.get("tokens", 0) > 0:
                groups[key(raw["config"])].append((raw["config"], result, labels))
        observed = [(rows[0][0], statistics.median(r["throughput"] for _, r, _ in rows),
                     statistics.median(r["tokens"] for _, r, _ in rows))
                    for rows in groups.values()]
        self.changes = defaultdict(list)
        for (old, before, old_tokens), (new, after, new_tokens) in combinations(observed, 2):
            if max(old_tokens, new_tokens) > 1.05 * min(old_tokens, new_tokens):
                continue
            change = setting_change(old, new)
            if change:
                fields, source, target = change
                self.changes[change].append(after / before - 1)
                self.changes[fields, target, source].append(before / after - 1)

        # Actor settings are allowed to differ here. The label is measured
        # generation time, and the contrast holds rollout engine, KV and
        # prefill settings fixed. Each bucket contributes only one contrast.
        buckets = defaultdict(lambda: defaultdict(list))
        for rows in groups.values():
            for profile, _, labels in rows:
                if "gen" in labels:
                    bucket = self.engine(profile), profile["kv_utilization"], profile["prefill_tokens"]
                    buckets[bucket][profile["max_seqs"]].append(labels["gen"])
        self.rollout = defaultdict(lambda: defaultdict(list))
        for (engine, _, _), caps in buckets.items():
            for low, high in combinations(sorted(caps), 2):
                slower, faster = statistics.median(caps[low]), statistics.median(caps[high])
                self.rollout[engine][low, high].append(slower - faster)

    @staticmethod
    def engine(profile):
        return tuple(profile.get(k) for k in ROLLOUT_ENGINE)

    def contrast(self, old, new):
        change = setting_change(old, new)
        samples = self.changes.get(change, ())
        if not samples:
            return None
        return {"fields": list(change[0]), "contexts": len(samples),
                "median_gain": statistics.median(samples), "min_gain": min(samples),
                "max_gain": max(samples)}

    def rollout_penalty(self, profile):
        comparisons = self.rollout.get(self.engine(profile), {})
        cap = profile["max_seqs"]
        supported = [(ref, samples) for (low, ref), samples in comparisons.items()
                     if low == cap and len(samples) >= 2 and min(samples) > 0]
        if not supported:
            return None
        reference, samples = max(supported, key=lambda pair: (len(pair[1]), min(pair[1]), pair[0]))
        return {"reference_cap": reference, "cap": cap, "contexts": len(samples),
                "minimum_added_gen_seconds": min(samples),
                "median_added_gen_seconds": statistics.median(samples)}
