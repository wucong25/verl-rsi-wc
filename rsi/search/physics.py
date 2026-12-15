"""Physics-guided RSI: prospective residual validation, OOM feedback and cost.

No historical winner is special-cased. Feedback may only come from the same
context fingerprint. Learned residuals are enabled by out-of-sample, pre-run
forecasts, not by their training fit. Failed trials have no invented speed.
"""

import copy
import math
import random
import statistics
from collections import defaultdict

from rsi.analyze.inputs import ACTOR, ALIASES, EXECUTION_FIELDS, ROLLOUT, apply_candidate, task_id
from rsi.analyze.physics import VERSION, predict
from rsi.core.metrics import eligible
from rsi.core.identity import key


from rsi.knowledge.boundary import audit_rejections, probe_candidate
from rsi.knowledge.decisions import DecisionEvidence, setting_change
from rsi.knowledge.feedback import FeedbackModel, classify_oom, similarity
from rsi.knowledge.evolution import EvolvingFeedbackModel


POLICY_VERSION = "measured-contrast-v8"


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
                 require_reward=True, evolve_neighbors=False, gain_audit=False, random_control=False):
        if random_control and (boundary or gain_audit or evolve_neighbors):
            raise ValueError("Random control requires the fixed ordinary search space")
        self.boundary = boundary
        self.require_reward = require_reward
        self.evolve_neighbors = evolve_neighbors
        self.gain_audit = gain_audit
        self.random_control = random_control
        self.context = copy.deepcopy(context)
        self.base, self.candidates = copy.deepcopy(base), copy.deepcopy(candidates)
        if len({key(apply_candidate(context["script"], c)) for c in candidates}) != len(candidates):
            raise ValueError("Duplicate candidates")
        self.seed, self.observed = seed, copy.deepcopy(list(records))
        self.identity = task_id(context)
        EvolvingFeedbackModel(context, self.observed)  # Reject incompatible history early.

    def observe(self, config, result, forecast=None, *, confirmation=False):
        if not self.boundary and not confirmation and any(not row["result"].get("measurement_only") and key(apply_candidate(self.context["script"], row["config"])) == key(apply_candidate(self.context["script"], config)) for row in self.observed):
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
        anchors = sorted(valid, key=lambda row: (row["repeats"] >= 2, row["result"]["throughput"]),
                         reverse=True)[:3]
        anchors.append({"config": self.base, "result": baseline, "repeats": 1})
        if self.evolve_neighbors and not self.boundary:
            for config, anchor in self.neighborhood(anchors, threshold):
                identity = key(apply_candidate(self.context["script"], config))
                existing, source = pool.get(identity, (config, None))
                if source is None:
                    pool[identity] = existing, anchor
        script = self.context["script"]
        anchor_profiles = [(apply_candidate(script, row["config"]), row) for row in anchors]
        evidence = DecisionEvidence(model)
        reference_estimates = {}
        per_trial_steps = self.context["runtime"]["trial_steps"]
        startup = [max(0., row["result"]["elapsed_seconds"]-per_trial_steps*values["step"])
                   for row, _, values in model.rows
                   if "step" in values and row["result"].get("elapsed_seconds")]
        startup_seconds = statistics.median(startup) if startup else self.context["runtime"]["startup_seconds"]
        ranking = []
        for config, anchor in pool.values():
            profile = apply_candidate(script, config)
            if key(profile) in seen:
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
            contrasts = [(source, evidence.contrast(old, profile)) for old, source in anchor_profiles
                         if setting_change(old, profile)]
            local = []
            for source, contrast in contrasts:
                if contrast and contrast["contexts"] >= 2:
                    rate = source["result"]["throughput"]
                    local.append(dict(contrast, anchor=source["config"], anchor_repeats=source["repeats"],
                                      projected_rate=rate*(1+contrast["median_gain"]),
                                      lower_observed_rate=rate*(1+contrast["min_gain"])))
            contrast = min(local, key=lambda item: item["lower_observed_rate"], default=None)
            neighbor = anchor or (contrasts[0][0] if contrasts else None)
            mutation = setting_change(apply_candidate(script, neighbor["config"]), profile) if neighbor else None
            rollout = evidence.rollout_penalty(profile)
            decision_step = estimate["step_seconds"]
            if rollout:
                control = {k: v for k, v in config.items() if ALIASES.get(k, k) != "max_seqs"}
                control[ROLLOUT+"max_num_seqs"] = rollout["reference_cap"]
                control_id = key(apply_candidate(script, control))
                if control_id not in reference_estimates:
                    reference_estimates[control_id] = model.prediction(control)["step_seconds"]
                # Apply the observed increment once if whole-step calibration
                # already captures some or all of it.
                decision_step = max(decision_step, reference_estimates[control_id]+rollout["minimum_added_gen_seconds"])
                predicted_rate = baseline["throughput"]*reference["step_seconds"]/decision_step
                improvement = predicted_rate/best-1
            cost = startup_seconds + per_trial_steps*decision_step
            if contrast:
                rate = min(contrast["lower_observed_rate"], predicted_rate) if rollout else contrast["lower_observed_rate"]
                contrast["decision_rate"] = rate
                contrast["gain_per_second"] = max(0., rate-baseline["throughput"])/cost
            ranking.append({"config": config, "prediction": estimate, "predicted_gain": gain,
                            "projected_rate": predicted_rate,
                            "optimistic_rate": predicted_rate * (1 + min(.10, uncertainty)),
                            "neighbor_of": neighbor["config"] if neighbor else None,
                            "anchor_repeats": neighbor["repeats"] if neighbor else 0,
                            "anchor_measured_rate": neighbor["result"]["throughput"] if neighbor else None,
                            "mutation_fields": list(mutation[0]) if mutation else None,
                            "measured_contrast": contrast, "rollout_penalty": rollout,
                            "decision_step_seconds": decision_step,
                            "predicted_seconds": cost, "score": max(0., improvement)*(1-risk)/cost,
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
            rng = random.Random(self.seed + len(self.observed)*1009)
            trusted = model.validation()["ranking_trusted"]
            floor = .90*baseline["throughput"]
            for row in viable:
                contrast = row["measured_contrast"]
                row["gain_deferred"] = (
                    row["projected_rate"] < floor if row["rollout_penalty"] else
                    row["optimistic_rate"] < floor and not (contrast and contrast["decision_rate"] >= floor))
            plausible = [row for row in viable if not row["gain_deferred"]]
            supported = [row for row in plausible if row["measured_contrast"]
                         and row["measured_contrast"]["gain_per_second"] > 0.]
            local = [row for row in plausible if row["mutation_fields"]
                     and row["anchor_measured_rate"] >= 1.01*baseline["throughput"]
                     and (not row["measured_contrast"] or row["measured_contrast"]["decision_rate"] >= baseline["throughput"])]
            if self.random_control:
                route = "memory_safe_random_control"
                selected = rng.choice(sorted(viable, key=lambda row: key(apply_candidate(script, row["config"]))))
            elif not plausible:
                route = "no_viable_gain"
            elif rng.random() >= .2 and (supported or trusted or local):
                if trusted:
                    selected = max(plausible, key=lambda row: (row["score"], row["projected_rate"]))
                elif supported:
                    route = "measured_neighbor_contrast"
                    selected = max(supported, key=lambda row: row["measured_contrast"]["gain_per_second"])
                else:
                    route = "incumbent_local_measurement"
                    # Select a setting before its value so an axis with a large
                    # grid cannot consume most of the local measurement budget.
                    best_anchor = max((row["anchor_repeats"] >= 2, row["anchor_measured_rate"]) for row in local)
                    axes = defaultdict(list)
                    for row in local:
                        if (row["anchor_repeats"] >= 2, row["anchor_measured_rate"]) == best_anchor:
                            axes[tuple(row["mutation_fields"])].append(row)
                    axis = rng.choice(sorted(axes))
                    selected = rng.choice(sorted(axes[axis], key=lambda row: key(apply_candidate(script, row["config"]))))
            else:
                route = "gain_constrained_random"
                selected = rng.choice(sorted(plausible, key=lambda row: key(apply_candidate(script, row["config"]))))
            if selected:
                selected["selected"] = True
        else:
            route = "needs_memory_measurement_or_smaller_candidates"
        return (selected["config"] if selected else None), {
            "version": VERSION, "policy_version": POLICY_VERSION, "task_id": self.identity,
            "observations_before": len(self.observed),
            "model_revision": model.revision, "model_evolution": reference["evolution"],
            "memory_transition": memory_transition, "false_rejections": rejection,
            "recovery": ({"required": True, "action": "python -m rsi recover prepare",
                          "modes": ["measure_known_safe", "smaller_space"],
                          "new_protocol_required": True, "automatic_execution": False}
                         if route == "needs_memory_measurement_or_smaller_candidates" else None),
            "require_reward": self.require_reward,
            "gain_filter": {"floor_rate": .90*baseline["throughput"], "maximum_bonus": .10,
                            "rejected": sum(row.get("gain_deferred", False) for row in viable),
                            "measured_rollout_penalty_count": sum(row.get("rollout_penalty") is not None
                                                                  for row in viable)},
            "route": route, "validation": model.validation(), "incumbent_config": incumbent["config"] if incumbent else self.base,
            "gain_fallback": bool(selected and route == "gain_constrained_random"
                                  and selected["projected_rate"] < baseline["throughput"]),
            "ranking": ranking, "limits": ["Risk and uncertainty are heuristic, not calibrated probabilities",
                                            "Analytical feasibility does not guarantee no OOM",
                                            "Code optimization targets are profiling advice, not unvalidated code rewrites"]}
