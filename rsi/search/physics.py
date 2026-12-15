"""Physics-guided RSI: prospective residual validation, OOM feedback and cost.

No historical winner is special-cased. Feedback may only come from the same
context fingerprint. Learned residuals are enabled by out-of-sample, pre-run
forecasts, not by their training fit. Failed trials have no invented speed.
"""

import copy
import math
import random
import re
import statistics
from collections import defaultdict

from rsi.analyze.inputs import ACTOR, ALIASES, EXECUTION_FIELDS, ROLLOUT, apply_candidate, task_id
from rsi.analyze.physics import VERSION, predict
from rsi.core.metrics import eligible
from rsi.core.identity import key


from rsi.knowledge.boundary import audit_rejections, probe_candidate
from rsi.knowledge.feedback import FeedbackModel, similarity, classify_oom
from rsi.knowledge.evolution import EvolvingFeedbackModel


def direction(before, after):
    deltas = {phase: before["phases"][phase]-after["phases"][phase] for phase in before["phases"]}
    phase = max(deltas, key=deltas.get)
    hints = {"gen": "Inspect decode batch occupancy, KV capacity, TP collectives and long-tail completion",
             "update_actor": "Inspect recomputation, microbatch GEMM shapes, EP imbalance and exposed collectives",
             "old_log_prob": "Inspect forward batching, logits materialization and parameter transfers",
             "ref": "Inspect reference residency, forward batching and overlap",
             "weight_sync": "Inspect reshard buffer, transfer granularity and exposed weight synchronization",
             "other": "Instrument unaccounted scheduling/CPU/reward time before code changes"}
    return {"predicted_phase_savings_s": deltas, "largest_saving_phase": phase,
            "expected_step_saving_s": before["step_seconds"]-after["step_seconds"],
            "expected_memory_change_gib": after["peak_gib"]-before["peak_gib"],
            "next_code_profiling_target": hints[phase]}


class PhysicsPolicy:
    def __init__(self, context, candidates, base, seed=0, records=(), boundary=False, *,
                 require_reward=True, evolve_neighbors=False, gain_audit=False):
        self.boundary = boundary
        self.require_reward = require_reward
        self.evolve_neighbors = evolve_neighbors
        self.gain_audit = gain_audit
        self.context = copy.deepcopy(context)
        self.base, self.candidates = copy.deepcopy(base), copy.deepcopy(candidates)
        if len({key(apply_candidate(context["script"], c)) for c in candidates}) != len(candidates):
            raise ValueError("Duplicate candidates")
        self.seed, self.observed = seed, copy.deepcopy(list(records))
        self.identity = task_id(context)
        EvolvingFeedbackModel(context, self.observed)  # Reject incompatible history early.

    def observe(self, config, result, forecast=None):
        if not self.boundary and any(not row["result"].get("measurement_only") and key(apply_candidate(self.context["script"], row["config"])) == key(apply_candidate(self.context["script"], config)) for row in self.observed):
            raise ValueError("Duplicate observation; use a new campaign for repeated trials")
        # Validate before appending, and snapshot mutable caller objects.
        predict(self.context, config)
        self.observed.append(copy.deepcopy({"task_id": self.identity, "config": config,
                                           "result": result, "forecast": forecast}))

    def neighborhood(self, anchors, threshold):
        script = self.context["script"]
        paths = {alias: name for name, alias in ALIASES.items() if name in EXECUTION_FIELDS}
        grid = [apply_candidate(script, config) for config in self.candidates]
        for anchor in anchors:
            profile = apply_candidate(script, anchor["config"])
            changed = {name: value for name, value in profile.items() if script.get(name) != value}
            if changed.keys() - paths.keys():
                continue
            config = {paths[name]: value for name, value in changed.items()}
            recompute = ("recompute_method", "recompute_layers")
            for name in sorted(paths.keys() - set(recompute)):
                values = dict.fromkeys(other[name] for other in grid if name in other)
                for value in values:
                    if value != profile.get(name):
                        yield config | {paths[name]: value}, anchor
            # Recompute method and layer count form one setting.
            modes = dict.fromkeys(tuple(other.get(name) for name in recompute) for other in grid)
            for mode in modes:
                if None not in mode and mode != tuple(profile.get(name) for name in recompute):
                    yield config | dict(zip((paths[name] for name in recompute), mode)), anchor
            headroom = threshold - anchor["result"]["hbm_gib"]
            if headroom >= self.context["runtime"]["memory_uncertainty_gib"]:
                kv = round(profile["kv_utilization"] + .05, 4)
                if kv <= .95:
                    yield config | {ROLLOUT+"gpu_memory_utilization": kv}, anchor
                if profile["dynamic_batch"]:
                    yield config | {ACTOR+"ppo_max_token_len_per_gpu": profile["micro_tokens"]*5//4}, anchor

    def historical_anchors(self, baseline, threshold):
        groups = defaultdict(list)
        capacity = self.context["hardware"]["capacity_gib"]
        failed = set()
        for row in self.observed:
            result = row["result"]
            identity = key(apply_candidate(self.context["script"], row["config"]))
            if result.get("status") == "oom" and result.get("oom_kind") == "device":
                failed.add(identity)
            if not (result.get("measurement_only") or result.get("gain_audit")) and eligible(
                    result, baseline, capacity, require_reward=False):
                groups[identity].append(row)
        anchors = []
        for identity, rows in groups.items():
            if identity in failed:
                continue
            results = [r["result"] for r in rows]
            merged = dict(results[0])
            for name in ("throughput", "tokens", "reward"):
                values = [r.get(name) for r in results]
                if all(type(v) in (float, int) and math.isfinite(v) for v in values):
                    merged[name] = statistics.median(values)
                else:
                    merged.pop(name, None)
            merged["hbm_gib"] = max(r["hbm_gib"] for r in results)
            if eligible(merged, baseline, threshold, require_reward=self.require_reward) and merged["throughput"] >= baseline["throughput"]:
                anchors.append(dict(rows[0], result=merged, repeats=len(rows)))
        return anchors

    def propose(self, baseline):
        records = [{"task_id": self.identity, "config": self.base, "result": baseline}] + self.observed
        model = EvolvingFeedbackModel(self.context, records)
        previous_model = EvolvingFeedbackModel(self.context, records[:-1]) if self.observed else None
        reference = model.prediction(self.base)
        capacity = self.context["hardware"]["capacity_gib"]
        threshold = capacity-self.context["runtime"]["safety_margin_gib"]
        valid = self.historical_anchors(baseline, threshold)
        incumbent = max(valid, key=lambda row: row["result"]["throughput"]) if valid else None
        current = model.prediction(incumbent["config"]) if incumbent else reference
        best = incumbent["result"]["throughput"] if incumbent else baseline["throughput"]
        seen = {key(apply_candidate(self.context["script"], row["config"])) for row in self.observed
                if not row["result"].get("measurement_only")}
        if self.boundary:
            seen = {key(apply_candidate(self.context["script"], row["config"])) for row in self.observed
                    if row["result"].get("boundary_probe")}
        seen.add(key(apply_candidate(self.context["script"], self.base)))
        pool = {key(apply_candidate(self.context["script"], c)): (c, None) for c in self.candidates}
        if self.evolve_neighbors and not self.boundary:
            anchors = sorted(valid, key=lambda row: (row["repeats"] >= 2, row["result"]["throughput"]), reverse=True)[:3]
            for config, anchor in self.neighborhood(anchors, threshold):
                identity = key(apply_candidate(self.context["script"], config))
                existing, source = pool.get(identity, (config, None))
                if source is None:
                    pool[identity] = existing, anchor
        anchor_steps = {}
        ranking = []
        for config, anchor in pool.values():
            if key(apply_candidate(self.context["script"], config)) in seen:
                continue
            try:
                estimate = model.prediction(config)
            except ValueError as error:
                ranking.append({"config": config, "blocked": True, "reasons": [str(error)], "selected": False})
                continue
            reasons = []
            if estimate["raw"]["derived"]["rollout_concurrency_per_replica"] < 1:
                reasons.append("Engine budget cannot accommodate one modeled average sequence")
            # Never infer a stage boundary from aggregate peak or an unknown OOM.
            failed = [row for row in self.observed if row["result"].get("status") == "oom"]
            weight = sum(similarity(estimate["raw"], predict(self.context, row["config"]))**4 for row in failed)
            risk = weight/(1+weight)
            for row in failed:
                stage = row["result"].get("oom_stage", "unknown")
                if row["result"].get("oom_kind") != "device" or stage not in estimate["stage_memory"]:
                    continue
                # Stage attribution informs risk, not a hard multi-parameter
                # monotonicity claim across altered layouts or allocators.
                old = predict(self.context, row["config"])
                if estimate["raw"]["memory"][stage]["peak_gib"] >= old["memory"][stage]["peak_gib"]:
                    risk = max(risk, .65*similarity(estimate["raw"], old))
            margin = self.context["runtime"]["safety_margin_gib"]
            memory_safe = estimate["upper_peak_gib"] <= capacity-margin
            pressure = max(0., estimate["upper_peak_gib"]-(capacity-margin))
            risk = max(risk, min(.99, pressure/max(estimate["memory_error_gib"]*2, 1)))
            # Compare at fixed modeled work, anchored to baseline measured rate.
            gain = reference["step_seconds"]/estimate["step_seconds"]-1
            predicted_rate = baseline["throughput"]*(1+gain)
            improvement = predicted_rate/best-1
            uncertainty = estimate["sigma_log_seconds"]
            if anchor:
                anchor_id = key(anchor["config"])
                if anchor_id not in anchor_steps:
                    anchor_steps[anchor_id] = model.prediction(anchor["config"])["step_seconds"]
                predicted_rate = anchor["result"]["throughput"] * anchor_steps[anchor_id] / estimate["step_seconds"]
                improvement = predicted_rate/best-1
            optimistic = max(0., improvement+.5*uncertainty)
            per_trial_steps = self.context["runtime"]["trial_steps"]
            startup = []
            for row in records:
                result = row["result"]
                if result.get("measurement_only"):
                    continue
                if result.get("status") == "ok" and result.get("step_seconds") and result.get("elapsed_seconds"):
                    startup.append(max(0., result["elapsed_seconds"]-per_trial_steps*result["step_seconds"]))
            cost = (statistics.median(startup) if startup else self.context["runtime"]["startup_seconds"]) + per_trial_steps*estimate["step_seconds"]
            ranking.append({"config": config, "prediction": estimate, "predicted_gain": gain,
                            "projected_rate": predicted_rate,
                            "optimistic_rate": predicted_rate * (1 + min(.10, uncertainty)),
                            "neighbor_of": anchor["config"] if anchor else None,
                            "anchor_repeats": anchor["repeats"] if anchor else 0,
                            "predicted_seconds": cost, "score": optimistic*(1-risk)/cost,
                            "blocking_stages": [s for s, limit in estimate["memory_bounds_gib"].items()
                                                if limit > capacity-margin],
                            "risk_heuristic": risk, "memory_safe_estimate": memory_safe,
                            "blocked": bool(reasons), "reasons": reasons,
                            "direction": direction(current, estimate), "selected": False})
        viable = [row for row in ranking if not row["blocked"] and row["memory_safe_estimate"]]
        memory_transition = {"threshold_gib": threshold, "current_expert": model.selection("peak"),
                             "current_safe_count": len(viable), "same_unseen_candidate_set": True}
        if previous_model:
            old_safe = [row["config"] for row in ranking if not row["blocked"]
                        and previous_model.prediction(row["config"])["upper_peak_gib"] <= threshold]
            new_keys = {key(row["config"]) for row in viable}
            old_keys = {key(c) for c in old_safe}
            memory_transition.update(previous_expert=previous_model.selection("peak"),
                previous_safe_count=len(old_safe),
                removed=[c for c in old_safe if key(c) not in new_keys],
                added=[row["config"] for row in viable if key(row["config"]) not in old_keys],
                note="Counterfactual audit only; never relaxes the safety threshold")
        route = "physics_cost_rank"
        # Ordinary campaigns never consume a boundary measurement budget.
        selected = None
        rejection = audit_rejections(model, threshold)
        if self.boundary:
            pool = []
            for item in ranking:
                if item["blocked"]:
                    continue
                probe = probe_candidate(model, item, threshold, rejection)
                if probe:
                    item["probe"] = probe
                    pool.append(item)
            route = "no_boundary_candidate"
            if pool:
                selected = max(pool, key=lambda row: row["probe"]["score"])
                selected["selected"] = True
                route = "boundary_measurement"
        elif self.gain_audit:
            floor = .90*baseline["throughput"]
            audit_pool = [row for row in viable if .95*floor <= row["optimistic_rate"] < floor]
            route = "no_gain_audit_candidate"
            if audit_pool:
                rng = random.Random(self.seed + len(self.observed)*1009)
                selected = rng.choice(audit_pool)
                selected["selected"] = True
                route = "gain_audit"
        elif viable:
            # Cap the uncertainty bonus so it cannot repeatedly rescue slow configurations.
            plausible = [row for row in viable if row["optimistic_rate"] >= .90*baseline["throughput"]]
            # One observed slow attempt consumes the fallback allowance for its rollout shape.
            def family(profile):
                return tuple(profile.get(k) for k in ("rollout_tp", "rollout_pp", "rollout_ep", "max_seqs"))

            slow_families = {family(raw["config"]) for row, raw, values in model.rows
                             if "step" in values
                             and row["result"].get("throughput", baseline["throughput"]) < baseline["throughput"]
                             and (row["result"].get("gain_fallback")
                                  or row["result"].get("throughput", baseline["throughput"]) < .90*baseline["throughput"])}
            plausible = [row for row in plausible if row["projected_rate"] >= baseline["throughput"] or
                         family(row["prediction"]["raw"]["config"]) not in slow_families]
            promising = [row for row in plausible if row["optimistic_rate"] >= baseline["throughput"]]
            rng = random.Random(self.seed + len(self.observed)*1009)
            trusted = model.validation()["ranking_trusted"]
            neighbors = [row for row in promising if row["neighbor_of"] is not None
                         and row["projected_rate"] >= baseline["throughput"]]
            if not plausible:
                route = "no_viable_gain"
            elif neighbors and not trusted and rng.random() >= .2:
                route = "historical_neighbor"
                selected = max(neighbors, key=lambda row: (row["score"], row["projected_rate"]))
            elif not trusted or rng.random() < .2:
                route = "gain_constrained_coverage"
                coverage = promising or plausible
                if not promising:
                    # Restrict fallback coverage to the highest optimistic rates.
                    top = max(row["optimistic_rate"] for row in coverage)
                    coverage = [row for row in coverage if row["optimistic_rate"] >= .99*top]
                selected = min(coverage, key=lambda row: (
                    max(similarity(row["prediction"]["raw"], old) for _, old, _ in model.rows),
                    -row["projected_rate"]))
            else:
                selected = max(promising or plausible, key=lambda row: (row["score"], row["projected_rate"]))
            if selected:
                selected["selected"] = True
        else:
            route = "needs_memory_measurement_or_smaller_candidates"
        return (selected["config"] if selected else None), {
            "version": VERSION, "task_id": self.identity, "observations_before": len(self.observed),
            "model_revision": model.revision, "model_evolution": reference["evolution"],
            "memory_transition": memory_transition, "false_rejections": rejection,
            "recovery": ({"required": True, "action": "python -m rsi recover prepare",
                          "modes": ["measure_known_safe", "smaller_space"],
                          "new_protocol_required": True, "automatic_execution": False}
                         if route == "needs_memory_measurement_or_smaller_candidates" else None),
            "require_reward": self.require_reward,
            "gain_filter": {"floor_rate": .90*baseline["throughput"], "maximum_bonus": .10,
                            "rejected": sum(row["optimistic_rate"] < .90*baseline["throughput"]
                                            for row in viable) if not self.boundary else 0},
            "route": route, "validation": model.validation(), "incumbent_config": incumbent["config"] if incumbent else self.base,
            "gain_fallback": bool(selected and route == "gain_constrained_coverage"
                                  and selected["projected_rate"] < baseline["throughput"]),
            "ranking": ranking, "limits": ["Risk and uncertainty are heuristic, not calibrated probabilities",
                                            "Analytical feasibility does not guarantee no OOM",
                                            "Code optimization targets are profiling advice, not unvalidated code rewrites"]}
