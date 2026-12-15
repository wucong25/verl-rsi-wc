import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi.analyze.inputs import ACTOR, ROLLOUT
from rsi.analyze.physics import predict
from rsi.analyze.stage_memory import rollout_summary
from rsi.adopt.performance import PerformanceGoal
from rsi.cli.efficiency import compare_campaigns
from rsi.cli.paired_physics import equal_time, run
from rsi.controller.loop import run as campaign
from rsi.core.contracts import Budget, RunSpec
from rsi.evaluate.checks import performance_checks
from rsi.knowledge.evolution import EvolvingFeedbackModel, nearby_memory
from rsi.plugins.targets.verl.qwen35 import BASE
from rsi.runtime.rollout_telemetry import SchedulerMetrics
from rsi.search.physics import PhysicsPolicy
from test_model_evolution import context, observation


class ValidationTest(unittest.TestCase):
    def test_matched_campaigns_run_and_compare_the_same_candidate_budget(self):
        ctx = context()
        base = observation(ctx, BASE)["result"]
        micro = ACTOR+"ppo_max_token_len_per_gpu"
        candidates = [BASE | {micro: 6144}, BASE | {micro: 7168}]

        class FakeTarget:
            minimum_seconds = 1
            space = candidates

            def prepare(self, _):
                pass

            def snapshot(self):
                return {"test": "frozen"}

            def execute(self, directory, config, timeout):
                directory.mkdir()
                rate = {6144: 11., 7168: 12.}.get(config.get(micro), 10.)
                return dict(base, throughput=rate, elapsed_seconds=2.)

        target = FakeTarget()
        target.base = BASE
        with tempfile.TemporaryDirectory() as directory:
            outputs = [Path(directory)/name for name in ("guided", "random")]
            for output, control in zip(outputs, (False, True)):
                spec = RunSpec(output, ctx, observation(ctx, BASE)["task_id"], 20, Budget(2, 5, 15),
                               max_peak_gib=62., random_control=control)
                campaign(spec, target, lambda rows: PhysicsPolicy(ctx, candidates, BASE, spec.seed, rows,
                                                                   random_control=control),
                         performance_checks(62.), PerformanceGoal(.03))
            report = compare_campaigns(*outputs)
            self.assertEqual(report["common_seconds"], 4.)
            self.assertEqual(report["scores"]["random"]["best_throughput"], 12.)
            self.assertEqual(report["arms"]["guided"]["decision_step"]["samples"], 2)
            with self.assertRaises(ValueError):
                compare_campaigns(*reversed(outputs))

    def test_measured_rollout_cliff_defers_unseen_layout_even_with_optimistic_model(self):
        ctx = context()
        cap = ROLLOUT+"max_num_seqs"
        kv = ROLLOUT+"gpu_memory_utilization"
        low = BASE | {cap: 32, kv: .35}
        base = observation(ctx, BASE)["result"]
        rows = []
        for budget in (.4, .5):
            for concurrency, gen in ((32, 90.), (256, 40.)):
                row = observation(ctx, BASE | {cap: concurrency, kv: budget})
                row["result"]["phases"] = {"gen": gen}
                rows.append(row)

        original = EvolvingFeedbackModel.prediction

        def forecast(model, config):
            return dict(original(model, config), step_seconds=100., upper_peak_gib=50.)

        with patch.object(EvolvingFeedbackModel, "prediction", forecast):
            selected, audit = PhysicsPolicy(ctx, [low], BASE, records=rows).propose(base)
            self.assertIsNone(selected)
            row, = audit["ranking"]
            self.assertTrue(row["memory_safe_estimate"])
            self.assertEqual(row["rollout_penalty"]["contexts"], 2)
            self.assertEqual(row["decision_step_seconds"], 150.)
            self.assertTrue(row["gain_deferred"])
            # One observed layout is not enough for the penalty.
            self.assertEqual(PhysicsPolicy(ctx, [low], BASE, records=rows[:2]).propose(base)[0], low)
            selected, audit = PhysicsPolicy(ctx, [low], BASE, records=rows, random_control=True).propose(base)
            self.assertEqual((selected, audit["route"]), (low, "memory_safe_random_control"))

    def test_rollout_memory_neighborhood_ignores_actor_microbatch(self):
        ctx = context()
        before = predict(ctx, BASE)
        larger = predict(ctx, BASE | {ACTOR+"ppo_max_token_len_per_gpu": 12288})
        different_engine = predict(ctx, BASE | {ROLLOUT+"max_num_seqs": 32})
        self.assertTrue(nearby_memory(before, larger, "gen"))
        self.assertFalse(nearby_memory(before, larger, "update_actor"))
        self.assertFalse(nearby_memory(before, different_engine, "gen"))

    def test_paired_run_resumes_without_reexecution_and_compares_elapsed_budget(self):
        ctx = context()
        actor_tokens = ACTOR + "ppo_max_token_len_per_gpu"
        candidates = [BASE | {actor_tokens: 6144}, BASE | {actor_tokens: 7168}]
        baseline = observation(ctx, BASE)["result"]
        calls = []

        class Target:
            base = BASE
            minimum_seconds = 1

            def prepare(self, _):
                pass

            def snapshot(self):
                return {"test": "same frozen workload"}

            def execute(self, directory, config, timeout):
                calls.append((directory.name, config))
                directory.mkdir()
                rate = {6144: 11., 7168: 12.}.get(config.get(actor_tokens), 10.)
                batches = [{"step": i, "sha256": str(i)} for i in (2, 3)]
                return dict(baseline, throughput=rate, elapsed_seconds=2., prompt_batches=batches)

        original = EvolvingFeedbackModel.prediction

        def forecast(model, config):
            prediction = original(model, config)
            rate = {6144: 11., 7168: 12.}.get(config.get(actor_tokens), 10.)
            return dict(prediction, step_seconds=1000/rate, upper_peak_gib=50.)

        with tempfile.TemporaryDirectory() as directory, patch.object(EvolvingFeedbackModel, "prediction", forecast):
            target = Target()
            target.stage = Path(directory)
            args = SimpleNamespace(output=target.stage/"predicted", history=None, repeats=2, seed=4,
                                   order="predicted", tie_band=.005, timeout=5, total_seconds=25,
                                   compare=None, ignore_reward=False)
            result = run(args, target, ctx, baseline, BASE, candidates)
            self.assertEqual(len(calls), 8)
            self.assertEqual(result["direction_accuracy"], 1.)
            self.assertEqual(result["ranking_accuracy"], 1.)
            self.assertEqual(calls[0][1], BASE)
            self.assertEqual(calls[4][1], candidates[1])
            self.assertEqual(result, run(args, target, ctx, baseline, BASE, candidates))
            self.assertEqual(len(calls), 8)
            other_args = copy.copy(args)
            other_args.output = target.stage/"random"
            other_args.order = "random"
            other_args.total_seconds = 8
            other = run(other_args, target, ctx, baseline, BASE, candidates)
            compared = equal_time(result, other)
            self.assertEqual(compared["seconds"], 8.)
            self.assertEqual(compared["best_throughput"]["predicted"], 12.)

    def test_repeat_median_and_near_threshold_gain_audit(self):
        ctx = context()
        baseline = observation(ctx, BASE)["result"]
        config = BASE | {ACTOR+"ppo_max_token_len_per_gpu": 6144}
        history = [observation(ctx, config) for _ in range(3)]
        for row, rate in zip(history, (11., 12., 50.)):
            row["result"]["throughput"] = rate
        engine = PhysicsPolicy(ctx, [config], BASE, records=history)
        anchor, = engine.historical_anchors(baseline, 62.)
        self.assertEqual((anchor["result"]["throughput"], anchor["repeats"]), (12., 3))

        original = EvolvingFeedbackModel.prediction

        def forecast(model, candidate):
            result = original(model, candidate)
            return dict(result, step_seconds=120. if config == candidate else 100.,
                        sigma_log_seconds=.05, upper_peak_gib=50.)

        with patch.object(EvolvingFeedbackModel, "prediction", forecast):
            selected, audit = PhysicsPolicy(ctx, [config], BASE).propose(baseline)
            self.assertIsNone(selected)
            self.assertEqual(audit["route"], "no_viable_gain")
            selected, audit = PhysicsPolicy(ctx, [config], BASE, gain_audit=True).propose(baseline)
            self.assertEqual(selected, config)
            self.assertEqual(audit["route"], "gain_audit")

    def test_scheduler_occupancy_and_decode_distribution(self):
        events = []
        metrics = SchedulerMetrics(events.append)
        request = SimpleNamespace(request_id="r", num_output_tokens=1, status=SimpleNamespace(name="FINISHED_STOPPED"))
        scheduler = SimpleNamespace(requests={"r": request}, running=[request], max_num_running_reqs=4)
        with patch("time.monotonic", side_effect=[10., 12.]):
            metrics.scheduled_batch(scheduler, SimpleNamespace(num_scheduled_tokens={"r": 1}))
            metrics.finished(request)
        metrics.flush()
        report = rollout_summary(events)
        self.assertEqual(report["sequence_slot_occupancy"], .25)
        self.assertEqual(report["completed_decode_requests"], 1)
        self.assertGreaterEqual(report["decode_seconds_bin_upper"]["0.95"], 2.)
