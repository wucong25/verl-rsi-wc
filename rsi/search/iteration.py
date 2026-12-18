"""Diagnose and adapt the physics search using only completed measurements."""

from collections import Counter, defaultdict
import math
import random
import statistics

from rsi.analyze.inputs import ACTOR, ALIASES, EXECUTION_FIELDS, ROLLOUT, apply_candidate
from rsi.core.contracts import CONFIRM, GAIN_AUDIT, MEMORY_PROBE
from rsi.core.identity import key
from rsi.core.metrics import eligible
from rsi.core.workload import prompt_receipt
from rsi.knowledge.boundary import probe_candidate
from rsi.knowledge.evolution import EvolvingFeedbackModel
from rsi.knowledge.decisions import setting_change
from rsi.search.physics import PhysicsPolicy
from rsi.search.strategy_manager import choose as select_strategy


PHASE_AXES = {
    "gen": {"rollout_tp", "rollout_pp", "rollout_ep", "kv_utilization", "max_seqs",
            "prefill_tokens", "free_cache", "enforce_eager"},
    "update_actor": {"tp", "pp", "ep", "etp", "param_offload", "optimizer_offload", "micro_batch",
                     "micro_tokens", "dynamic_batch", "recompute_method", "recompute_layers", "overlap_grad_reduce"},
    "ref": {"ref_tp", "ref_pp", "ref_ep", "ref_etp", "micro_tokens"},
    "old_log_prob": {"tp", "pp", "micro_tokens", "param_offload"},
    "weight_sync": {"tp", "pp", "rollout_tp", "rollout_pp", "param_offload"},
    "other": set(),
}
LAUNCH_KEY = {field: path for path, field in ALIASES.items() if path in EXECUTION_FIELDS}


class IterativePhysicsPolicy(PhysicsPolicy):
    def __init__(self, *args, goal, runtime_diagnosis=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.goal = goal
        self.runtime_diagnosis = runtime_diagnosis
        if (goal.bottleneck_search or goal.benchmark_arm in ("tpe", "adaptive")) and runtime_diagnosis is None:
            raise ValueError("Bottleneck search requires runtime diagnosis")
        self.imported = len(self.observed)
        self.pending_confirmation = None

    def profile(self, config):
        return apply_candidate(self.context["script"], config)

    def campaign_rows(self):
        return self.observed[self.imported:]

    def launch_overrides(self, profile):
        changes = {field: value for field, value in profile.items() if self.context["script"].get(field) != value}
        if changes.keys() <= LAUNCH_KEY.keys():
            return {LAUNCH_KEY[field]: value for field, value in changes.items()}
        return None

    def neighborhood(self, anchors, threshold):
        yield from super().neighborhood(anchors, threshold)
        # Give an otherwise exhausted search a way to shrink these two
        # memory-driving settings without introducing new execution knobs.
        for anchor in anchors:
            profile = self.profile(anchor["config"])
            config = self.launch_overrides(profile)
            if config is None:
                continue
            kv = round(profile["kv_utilization"] - .05, 4)
            if kv >= .20:
                yield config | {ROLLOUT+"gpu_memory_utilization": kv}, anchor
            minimum = profile["prompt_tokens"] + profile["response_tokens"]
            micro = max(minimum, profile["micro_tokens"]*3//4)
            if profile["dynamic_batch"] and micro < profile["micro_tokens"]:
                yield config | {ACTOR+"ppo_max_token_len_per_gpu": micro}, anchor

    def progress(self, baseline):
        target = self.goal.target_rate
        if target is None and not self.goal.benchmark_arm:
            target = baseline["throughput"]*(1+self.goal.target_gain)
        if target is not None and (not math.isfinite(target) or target <= baseline["throughput"]):
            raise ValueError("The goal must exceed the measured baseline")
        limit = self.context["hardware"]["capacity_gib"]-self.context["runtime"]["safety_margin_gib"]
        counts = Counter()
        statuses = Counter()
        groups = defaultdict(list)
        speed = []
        phase_values = defaultdict(list)
        expected = prompt_receipt(baseline)
        invalid_receipts = 0
        for row in self.campaign_rows():
            result = row["result"]
            counts[result.get("evolution_mode", "search")] += 1
            statuses[result["status"]] += 1
            if result.get("measurement_only") or result.get("gain_audit"):
                continue
            passed = eligible(result, baseline, limit, require_reward=self.require_reward)
            rate = result["throughput"] if passed else 0.
            receipt = prompt_receipt(result) if passed else None
            if passed and (receipt is None or expected and receipt != expected):
                invalid_receipts += 1
            groups[key(self.profile(row["config"]))].append((row["config"], rate, receipt))
            speed.append(rate)
        for row in self.campaign_rows()[-self.goal.plateau_rounds:]:
            result = row["result"]
            if not result.get("measurement_only") and eligible(result, baseline, limit, require_reward=False):
                for phase, seconds in result.get("phases", {}).items():
                    if phase in PHASE_AXES and type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0:
                        phase_values[phase].append(seconds)
        contenders = []
        for rows in groups.values():
            rates = [rate for _, rate, _ in rows]
            receipt = rows[0][2]
            if (target is not None and min(rates) >= target and receipt and (expected is None or receipt == expected)
                    and all(r[2] == receipt for r in rows)):
                contenders.append(dict(config=rows[0][0], rates=rates, median_rate=statistics.median(rates),
                                       prompt_receipt=receipt))
        # Imported hits and positive audits can nominate a fresh measurement.
        # They contribute zero hits to this campaign's confirmation requirement.
        nominated = set(groups)
        nominations = self.observed[:self.imported] + [row for row in self.campaign_rows()
                                                       if row["result"].get("gain_audit")]
        for row in reversed(nominations):
            result = row["result"]
            if result.get("measurement_only"):
                continue
            identity = key(self.profile(row["config"]))
            if identity in nominated:
                continue
            nominated.add(identity)
            if target is not None and eligible(result, baseline, limit, require_reward=self.require_reward) and result["throughput"] >= target:
                contenders.append(dict(config=row["config"], rates=[], median_rate=result["throughput"],
                                       prompt_receipt=None))
        contenders.sort(key=lambda c: (-len(c["rates"]), -c["median_rate"], key(self.profile(c["config"]))))
        longest = contenders[0] if contenders else None
        stable_best, stagnant = baseline["throughput"], 0
        for rate in speed:
            if rate > stable_best*1.005:
                stable_best, stagnant = rate, 0
            else:
                stagnant += 1
        phases = {phase: statistics.median(values) for phase, values in phase_values.items()}
        return {"target_rate": target, "required_confirmations": self.goal.confirmations,
                "contenders": contenders, "confirmed": longest if longest and len(longest["rates"]) >= self.goal.confirmations else None,
                "best_rate": max([baseline["throughput"], *speed]), "stagnant_trials": stagnant,
                "phase_median_seconds": phases, "bottleneck": max(phases, key=phases.get) if phases else None,
                "mode_attempts": dict(counts), "execution_status_counts": dict(statuses),
                "unverified_prompt_measurements": invalid_receipts,
                "diagnostic_limits": {MEMORY_PROBE: self.goal.memory_probes, GAIN_AUDIT: self.goal.gain_audits}}

    def propose(self, baseline):
        progress = self.progress(baseline)
        config, audit = super().propose(baseline)
        progress.update(base_route=audit["route"], model_revision=audit["model_revision"],
                        ranking_trusted=audit["validation"]["ranking_trusted"],
                        memory_safe_candidates=audit["memory_transition"]["current_safe_count"],
                        gain_deferred_candidates=audit["gain_filter"]["rejected"])
        audit["iteration_diagnosis"] = progress
        self.pending_confirmation = None
        ranking = audit["ranking"]
        rng = random.Random(self.seed + 8191*len(self.observed))
        model = None
        stagnant = progress["stagnant_trials"]
        plateau = stagnant > 0 and stagnant % self.goal.plateau_rounds == 0
        previous = self.observed[-1]["result"].get("evolution_mode") if self.campaign_rows() else None
        diagnose_memory = ((plateau and previous != MEMORY_PROBE)
                           or audit["route"] == "needs_memory_measurement_or_smaller_candidates")
        remaining_probes = progress["mode_attempts"].get(MEMORY_PROBE, 0) < self.goal.memory_probes
        if progress["contenders"] or (diagnose_memory and remaining_probes):
            records = [{"task_id": self.identity, "config": self.base, "result": baseline}, *self.observed]
            model = EvolvingFeedbackModel(self.context, records)

        def choose(item, route):
            for candidate in ranking:
                candidate["selected"] = False
            item["selected"] = True
            audit.update(route=route, gain_fallback=False)
            return item["config"], audit

        arm = self.goal.benchmark_arm
        if arm in ("random", "physics"):
            safe = sorted((row for row in ranking if not row["blocked"] and row["memory_safe_estimate"]),
                          key=lambda row: key(self.profile(row["config"])))
            if safe:
                # All arms share the same feedback-based memory guard. Only
                # the speed selection of the physics control is analytical.
                item = rng.choice(safe) if arm == "random" else min(
                    safe, key=lambda row: row["prediction"]["raw"]["step_seconds"])
                return choose(item, "benchmark_"+arm)
        if arm == "feedback":
            return config, audit
        if progress["confirmed"]:
            audit["route"] = "evolution_goal_confirmed"
            return None, audit
        for contender in progress["contenders"]:
            config_to_confirm = self.launch_overrides(self.profile(contender["config"]))
            if config_to_confirm is None:
                continue
            # Keep the original override form when it is already executable.
            if contender["config"].keys() <= EXECUTION_FIELDS:
                config_to_confirm = contender["config"]
            estimate = model.prediction(config_to_confirm)
            if estimate["upper_peak_gib"] <= audit["memory_transition"]["threshold_gib"]:
                self.pending_confirmation = key(self.profile(config_to_confirm))
                item = dict(config=config_to_confirm, prediction=estimate, goal_confirmation=contender)
                ranking.append(item)
                return choose(item, CONFIRM)
        if diagnose_memory and remaining_probes:
            threshold = audit["memory_transition"]["threshold_gib"]
            probes = []
            prior = {key(self.profile(row["config"])) for row in self.observed
                     if row["result"].get("measurement_only")}
            for item in ranking:
                if not item["blocked"] and key(self.profile(item["config"])) not in prior:
                    probe = probe_candidate(model, item, threshold, audit["false_rejections"])
                    if probe:
                        item["probe"] = probe
                        probes.append(item)
            if probes:
                audit["recovery"] = None
                return choose(max(probes, key=lambda row: row["probe"]["score"]), MEMORY_PROBE)
        if config is None and audit["route"] == "no_viable_gain":
            if progress["mode_attempts"].get(GAIN_AUDIT, 0) < self.goal.gain_audits:
                floor = audit["gain_filter"]["floor_rate"]
                near = [row for row in ranking if not row["blocked"] and row["memory_safe_estimate"]
                        and not row["rollout_penalty"] and .95*floor <= row["optimistic_rate"] < floor]
                if near:
                    return choose(rng.choice(sorted(near, key=lambda row: key(self.profile(row["config"])))), GAIN_AUDIT)
        if (config is not None and self.goal.bottleneck_search) or arm in ("tpe", "adaptive"):
            threshold = audit["memory_transition"]["threshold_gib"]
            source = next((row["result"] for row in reversed(self.observed)
                           if not row["result"].get("measurement_only")
                           and eligible(row["result"], baseline, threshold, require_reward=False)),
                          baseline)
            diagnosis = self.runtime_diagnosis(source)
            audit["runtime_diagnosis"] = diagnosis
            primary = diagnosis["primary"]
            axes = primary["axes"] if primary else sorted(PHASE_AXES.get(progress["bottleneck"], ()))
            if arm == "tpe":
                axes = sorted(set(LAUNCH_KEY).intersection(*(self.profile(c).keys() for c in self.candidates)))
            def qualified(result):
                return eligible(result, baseline, threshold, require_reward=self.require_reward)

            receipt = prompt_receipt(baseline)
            comparable = None
            history = self.observed
            if receipt and arm != "tpe" and (not progress["ranking_trusted"] or self.goal.bayesian_search):
                comparable = lambda result: prompt_receipt(result) == receipt
                history = [{"config": self.base, "result": baseline}, *history]
            selection, allocation = select_strategy(ranking, history, self.campaign_rows(),
                                                     axes, self.profile, qualified, baseline["throughput"],
                                                     progress["ranking_trusted"], self.seed + len(self.observed)*8191,
                                                     fixed_tpe=arm == "tpe", comparable=comparable,
                                                     bayesian=self.goal.bayesian_search)
            audit["adaptive_allocation"] = allocation
            if selection:
                arm, row = selection
                return choose(row, arm)
        if self.goal.benchmark_arm:
            return config, audit
        if config is not None and plateau:
            viable = [row for row in ranking if not row["blocked"] and row["memory_safe_estimate"]
                      and not row.get("gain_deferred")]
            phase_axes = PHASE_AXES.get(progress["bottleneck"], set())
            anchor = self.profile(audit["incumbent_config"])
            tried = Counter(change[0] for row in self.campaign_rows()
                            if (change := setting_change(anchor, self.profile(row["config"]))))
            axes = defaultdict(list)
            for row in viable:
                change = setting_change(anchor, self.profile(row["config"]))
                if change and phase_axes.intersection(change[0]):
                    axes[change[0]].append(row)
            if axes:
                axis = min(axes, key=lambda fields: (tried[fields], fields))
                choices = sorted(axes[axis], key=lambda row: key(self.profile(row["config"])))
                audit["iteration_diagnosis"]["chosen_axis"] = list(axis)
                return choose(rng.choice(choices), "evolution_bottleneck_experiment")
            return choose(rng.choice(sorted(viable, key=lambda row: key(self.profile(row["config"])))),
                          "evolution_plateau_coverage")
        return config, audit

    def observe(self, config, result, forecast=None):
        confirmation = result.get("evolution_mode") == CONFIRM
        if confirmation and self.pending_confirmation != key(self.profile(config)):
            raise ValueError("Confirmation has no matching preceding proposal")
        super().observe(config, result, forecast, confirmation=confirmation)
