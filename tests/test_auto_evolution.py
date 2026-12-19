import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsi.adopt.performance import PerformanceGoal
from rsi.analyze.inputs import ACTOR, ROLLOUT, task_id
from rsi.controller.loop import run
from rsi.core.contracts import BENCHMARK_ARMS, Budget, CONFIRM, EvolutionGoal, GAIN_AUDIT, MEMORY_PROBE, RunSpec
from rsi.evaluate.checks import performance_checks
from rsi.knowledge.evolution import EvolvingFeedbackModel
from rsi.search.iteration import IterativePhysicsPolicy
from rsi.runtime.rollout_telemetry import patch_trainer_v1
from types import SimpleNamespace
from test_model_evolution import BASE, context, observation


class AutoEvolutionTests(unittest.TestCase):
    def setUp(self):
        self.ctx = context()
        self.batch = ACTOR+"ppo_max_token_len_per_gpu"
        self.kv = ROLLOUT+"gpu_memory_utilization"
        self.fast = BASE | {self.batch: 6144}
        self.baseline = self.result(10.)

    def result(self, rate, receipt="same"):
        return dict(observation(self.ctx, BASE)["result"], throughput=rate,
                    elapsed_seconds=2., step_seconds=1000/rate, phases={"gen": 60., "update_actor": 20.},
                    prompt_batches=[{"step": step, "sha256": receipt} for step in (2, 3)])

    def test_v1_receipt_hashes_synchronous_prompt_and_media_not_rollout_ids(self):
        class Trainer:
            trainer_mode = "sync"
            global_steps = 2

            def _submit_batch_to_rollout(self, batch):
                return batch

        events = []
        module = SimpleNamespace(PPOTrainer=Trainer)
        patch_trainer_v1(module, events.append)
        patch_trainer_v1(module, events.append)
        trainer = Trainer()
        batch = {"raw_prompt": [[{"role": "user", "content": "problem"}]],
                 "images": [b"image"], "uid": ["one"]}
        with patch.dict("os.environ", RSI_PROMPT_RECEIPTS="1"):
            self.assertIs(trainer._submit_batch_to_rollout(batch), batch)
            trainer._submit_batch_to_rollout(batch | {"uid": ["two"]})
            trainer._submit_batch_to_rollout(batch | {"images": [b"other"]})
            trainer.trainer_mode = "async"
            trainer._submit_batch_to_rollout(batch)
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0], events[1])
        self.assertNotEqual(events[0]["sha256"], events[2]["sha256"])

    def campaign(self, temporary, goal, space, results, history=(), attempts=5, seed=4, runtime_diagnosis=None):
        calls = []
        test = self

        class FakeTarget:
            base = BASE
            minimum_seconds = 1

            def prepare(self, _):
                pass

            def snapshot(self):
                return {"test": "frozen workload"}

            def execute(self, directory, config, timeout):
                directory.mkdir()
                calls.append(config)
                return test.baseline if config == BASE else next(results)

        target = FakeTarget()
        target.space = space
        spec = RunSpec(Path(temporary), self.ctx, task_id(self.ctx), seed, Budget(attempts, 5, 30),
                       max_peak_gib=62., evolution=goal)

        def execute():
            return run(spec, target, lambda rows: IterativePhysicsPolicy(self.ctx, space, BASE, records=rows, goal=goal,
                                                                        runtime_diagnosis=runtime_diagnosis, seed=seed),
                       performance_checks(62.), PerformanceGoal(), history)

        return execute, calls

    def test_confirm_goal_and_resume_without_repeating_completed_work(self):
        goal = EvolutionGoal(target_rate=11.)
        with TemporaryDirectory() as path:
            execute, calls = self.campaign(path, goal, [self.fast], iter([self.result(12.), self.result(11.5)]))
            ledger = execute()
            self.assertEqual(ledger["stop"], "evolution_goal_confirmed")
            self.assertEqual(ledger["evolution"]["confirmed"]["rates"], [12., 11.5])
            self.assertEqual(ledger["seconds"], 6.)
            self.assertEqual(ledger["turns"][-1]["route"], CONFIRM)
            self.assertEqual(execute(), ledger)
            self.assertEqual(calls, [BASE, self.fast, self.fast])

    def test_pause_and_resume_use_the_same_frozen_baseline(self):
        with TemporaryDirectory() as path:
            marker = Path(path)/"stop.request.json"
            marker.write_text("{}", encoding="utf-8")
            execute, calls = self.campaign(path, EvolutionGoal(target_rate=11.), [self.fast],
                                           iter([self.result(12.), self.result(12.)]))
            self.assertEqual(execute()["stop"], "user_stop")
            self.assertEqual(calls, [BASE])
            marker.unlink()
            self.assertEqual(execute()["stop"], "evolution_goal_confirmed")
            self.assertEqual(calls, [BASE, self.fast, self.fast])

    def test_bottleneck_mode_diagnoses_selects_and_confirms_through_controller(self):
        from rsi.analyze.bottleneck_analyzer import diagnose
        from rsi.runtime.runtime_collector import collect

        goal = EvolutionGoal(target_rate=11., bottleneck_search=True)
        with TemporaryDirectory() as path:
            execute, calls = self.campaign(path, goal, [self.fast], iter([self.result(12.), self.result(12.)]),
                                           runtime_diagnosis=lambda result: diagnose(collect(result)))
            ledger = execute()
            self.assertEqual(execute(), ledger)
            self.assertEqual(calls, [BASE, self.fast, self.fast])
            self.assertEqual(ledger["turns"][0]["route"], "adaptive_random")
            proposal = json.loads((Path(path)/"proposal-001.json").read_text())
            self.assertEqual(proposal["runtime_diagnosis"]["primary"]["stage"], "gen")

    def test_fixed_space_five_arm_benchmark_compares_two_seeds(self):
        from rsi.analyze.bottleneck_analyzer import diagnose
        from rsi.cli.benchmark import compare
        from rsi.runtime.runtime_collector import collect
        from rsi.cli.experience import ingest
        from rsi.knowledge.experience import retrieve

        with TemporaryDirectory() as path:
            runs = []
            for seed in (1, 2):
                for arm in BENCHMARK_ARMS:
                    output = Path(path)/f"{seed}-{arm}"
                    runs.append(output)
                    execute, _ = self.campaign(output, EvolutionGoal(benchmark_arm=arm),
                                               [self.fast], iter([self.result(12.)]), attempts=1, seed=seed,
                                               runtime_diagnosis=lambda result: diagnose(collect(result)))
                    self.assertEqual(execute()["stop"], "attempt_budget")
            comparison = compare(runs)
            self.assertEqual(comparison["adaptive_minus_random_gain"], [0., 0.])
            self.assertEqual(comparison["per_seed"][2]["common_seconds"], 2.)
            self.assertEqual(comparison["distinct_selected"], 1)
            self.assertEqual(comparison["seeds_with_distinct_adaptive_random_sequences"], 0)
            paired = compare([run for run in runs if run.name.endswith(("-random", "-adaptive"))], paired=True)
            self.assertEqual(paired["paired_gain_interval"]["ci95"], [0., 0.])
            self.assertTrue(paired["paired_gain_interval"]["small_sample_exploratory"])
            self.assertFalse(paired["supports_repeated_superiority"])
            self.assertEqual(comparison["per_seed"][2]["coverage"]["adaptive"]["rounds"][0]
                             ["admissible_distinct"], 1)
            protocol = json.loads((runs[0]/"protocol.json").read_text())
            experience = ingest(runs[0])
            self.assertEqual(len(retrieve(experience, protocol)["exact_task_experiences"]), 1)
            target = protocol | {"task_id": "another-task"}
            self.assertEqual(len(retrieve(experience, target)["cross_task_hypotheses"]), 1)
            with self.assertRaises(ValueError):
                compare(runs[:-1])

    def test_reject_one_hit_and_mismatched_prompts(self):
        goal = EvolutionGoal(target_gain=.1)
        for second in (self.result(10.5), self.result(12., receipt="different")):
            with self.subTest(second=second), TemporaryDirectory() as path:
                execute, calls = self.campaign(path, goal, [self.fast], iter([self.result(12.), second]), attempts=2)
                ledger = execute()
                self.assertEqual(ledger["stop"], "attempt_budget")
                self.assertFalse(ledger["evolution"]["confirmed"])
                self.assertEqual(calls, [BASE, self.fast, self.fast])

    def test_paired_search_rejects_mismatched_prompt_but_charges_attempt(self):
        from rsi.cli.efficiency import evaluate
        report = evaluate(self.ctx, {"config": BASE, "result": self.baseline}, [],
                          [{"task_id": task_id(self.ctx), "config": self.fast,
                            "result": self.result(30., receipt="different")}],
                          max_peak_gib=62., require_prompt_match=True)
        self.assertEqual(report["prompt_mismatches"], 1)
        self.assertEqual(report["best_rate_including_baseline"], 10.)
        self.assertEqual(report["seconds"], 2.)

    def test_paired_suite_reuses_baseline_and_completed_arms(self):
        from argparse import Namespace
        from rsi.analyze.bottleneck_analyzer import diagnose
        from rsi.cli.paired_search import run as paired_run
        from rsi.runtime.runtime_collector import collect
        with TemporaryDirectory() as path:
            stage = Path(path)
            for name, value in (("ctx", self.ctx), ("space", [self.fast]),
                                ("history", {"task_id": task_id(self.ctx), "records": []})):
                (stage/f"{name}.json").write_text(json.dumps(value))
            args = Namespace(context=stage/"ctx.json", space=stage/"space.json", history=stage/"history.json",
                             stage=stage, output=stage/"paired", seed=[2, 1],
                             trials=1, timeout=120, total_seconds=240, bayesian_search=True)
            launches = []

            def execute(spec):
                launch, calls = self.campaign(spec.output, EvolutionGoal(benchmark_arm=spec.benchmark_arm,
                    bayesian_search=True), [self.fast], iter([self.result(12.)]), attempts=1, seed=spec.seed,
                    runtime_diagnosis=lambda result: diagnose(collect(result)))
                launch()
                launches.append((spec.seed, spec.benchmark_arm, calls))

            report = paired_run(args, execute=execute, seal=lambda _: {"fixture": True})
            self.assertEqual(report["adaptive_minus_random_gain"], [0., 0.])
            self.assertEqual([(seed, arm, len(calls)) for seed, arm, calls in launches],
                             [(1, "random", 2), (1, "adaptive", 1), (2, "adaptive", 2), (2, "random", 1)])
            paired_run(args, execute=execute, seal=lambda _: {"fixture": True})
            self.assertEqual(len(launches), 4)

    def test_historical_hit_only_nominates_fresh_trials(self):
        goal = EvolutionGoal(target_rate=11.)
        history = [dict(observation(self.ctx, self.fast), result=self.result(20.))]
        with TemporaryDirectory() as path:
            execute, calls = self.campaign(path, goal, [self.fast], iter([self.result(12.), self.result(12.)]), history)
            ledger = execute()
            self.assertEqual(ledger["evolution"]["confirmed"]["rates"], [12., 12.])
            self.assertEqual([turn["route"] for turn in ledger["turns"]], [CONFIRM, CONFIRM])
            self.assertEqual(calls, [BASE, self.fast, self.fast])

    def test_stagnation_prioritizes_measured_bottleneck(self):
        goal = EvolutionGoal(target_rate=12., plateau_rounds=1)
        rollout_candidate = BASE | {self.kv: .4}
        engine = IterativePhysicsPolicy(self.ctx, [rollout_candidate], BASE, goal=goal)
        engine.observe(self.fast, self.result(9.))
        chosen, audit = engine.propose(self.baseline)
        self.assertEqual(chosen, rollout_candidate)
        self.assertEqual(audit["route"], "evolution_bottleneck_experiment")
        self.assertEqual(audit["iteration_diagnosis"]["chosen_axis"], ["kv_utilization"])

    def test_gain_audit_uses_budget_and_only_nominates_new_measurements(self):
        goal = EvolutionGoal(target_rate=11., gain_audits=1)
        original = EvolvingFeedbackModel.prediction
        fast = self.fast

        def forecast(model, config):
            return dict(original(model, config), step_seconds=120. if config == fast else 100.,
                        sigma_log_seconds=.05, upper_peak_gib=50.)

        with TemporaryDirectory() as path, patch.object(EvolvingFeedbackModel, "prediction", forecast):
            execute, _ = self.campaign(path, goal, [fast], iter([self.result(12.) for _ in range(3)]))
            ledger = execute()
            self.assertEqual([turn["route"] for turn in ledger["turns"]], [GAIN_AUDIT, CONFIRM, CONFIRM])
            self.assertEqual(ledger["seconds"], 8.)
            self.assertEqual(ledger["evolution"]["confirmed"]["rates"], [12., 12.])
            audit = json.loads((Path(path)/"trial-001/observation.json").read_text())
            self.assertTrue(audit["result"]["gain_audit"])
            self.assertFalse(ledger["turns"][0]["decision"]["adopt"])

    def test_plateau_memory_probe_feeds_memory_without_counting_as_a_goal_hit(self):
        goal = EvolutionGoal(target_rate=11., plateau_rounds=1, memory_probes=1)
        candidate = BASE | {self.kv: .4}
        engine = IterativePhysicsPolicy(self.ctx, [candidate], BASE, goal=goal)
        engine.observe(self.fast, self.result(9.))
        original = EvolvingFeedbackModel.prediction

        def forecast(model, config):
            estimate = original(model, config)
            return dict(estimate, step_seconds=98. if config == candidate else 100.,
                        upper_peak_gib=61., memory_bounds_gib={"aggregate": 61.})

        with patch.object(EvolvingFeedbackModel, "prediction", forecast):
            chosen, audit = engine.propose(self.baseline)
            self.assertEqual((chosen, audit["route"]), (candidate, MEMORY_PROBE))
            engine.observe(candidate, dict(self.result(20.), measurement_only=True, boundary_probe=True,
                                           evolution_mode=MEMORY_PROBE), audit["ranking"][0]["prediction"])
            self.assertFalse(engine.progress(self.baseline)["contenders"])
            chosen, audit = engine.propose(self.baseline)
            self.assertEqual(chosen, candidate)
            self.assertNotEqual(audit["route"], MEMORY_PROBE)
