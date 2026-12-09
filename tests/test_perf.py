import argparse
import json
from pathlib import Path
import random
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from rsi import bandwidth, memory, perf, perf_infer, schedule


class PerformanceSearchTests(unittest.TestCase):
    def test_agent_replay_waits_for_all_parents_with_both_dispatch_implementations(self):
        requests = [
            {"id": "merge", "after": ["slow", "fast"], "workflow": "agent", "arrival_ms": 0,
             "prompt": "merge", "max_tokens": 2},
            {"id": "slow", "workflow": "agent", "arrival_ms": 1, "prompt": "slow", "max_tokens": 2},
            {"id": "fast", "workflow": "agent", "arrival_ms": 0, "prompt": "fast", "max_tokens": 2},
        ]

        def complete(url, row, timeout):
            now = time.monotonic()
            if row["id"] == "slow":
                time.sleep(.015)
            return {"sent_at": now, "first_at": now, "done_at": time.monotonic(), "prompt_tokens": 1,
                    "output_tokens": 2, "output_sha256": row["id"]}

        with patch.object(perf_infer, "streaming_request", side_effect=complete):
            for mode in ("poll", "event"):
                with self.subTest(dispatch=mode):
                    result = perf_infer.replay("", requests, 2, "aged-short", 5, 1, "heap", 1,
                                               dispatch=mode, e2e_ms=10)
                    rows = result["requests"]
                    self.assertGreaterEqual(rows[0]["sent_at"], max(rows[1]["done_at"], rows[2]["done_at"]))
                    self.assertEqual(result["outputs"], ["merge", "slow", "fast"])
                    self.assertGreaterEqual(result["p99_workflow_ms"], 15)
                    self.assertLess(result["slo_request_fraction"], 1)

    def test_agent_trace_rejects_cycles(self):
        rows = [{"id": name, "workflow": "agent", "after": [other]}
                for name, other in [("a", "b"), ("b", "a")]]
        with self.assertRaisesRegex(ValueError, "cycle"):
            perf_infer.dependency_graph(rows)

    def test_vllm_candidate_threads_chunk_budget_into_server(self):
        config = {"tp": 2, "dp": 2, "ep": True, "spec": 3, "max_seqs": 16,
                  "max_batched_tokens": 512, "chunked_prefill": True}
        command = perf_infer.server_command("/model", 8000, config, 2048)
        self.assertIn("--enable-chunked-prefill", command)
        self.assertEqual(command[command.index("--max-num-batched-tokens") + 1], "512")
        self.assertIn("--speculative-config", command)

    def test_workflow_tail_blocks_throughput_winner(self):
        args = argparse.Namespace(mode="infer", min_gain=.03, throughput_tradeoff=.03, tail_regression=.10)
        baseline = {"throughput": 100, "p95_ttft_ms": 100, "p99_e2e_ms": 100, "p99_workflow_ms": 200}
        candidate = baseline | {"throughput": 120, "p99_workflow_ms": 230}
        self.assertEqual(perf.confirmed_choice(args, "base", "candidate", baseline, candidate), "base")

    def test_heap_matches_scan_with_aging_and_unsorted_ids(self):
        rng = random.Random(42)
        requests = [{"prompt": "test", "max_tokens": rng.randrange(1, 25), "arrival_ms": rng.randrange(50)}
                    for _ in range(500)]
        order = sorted(range(len(requests)), key=lambda index: (requests[index]["arrival_ms"], index))
        queues = [perf_infer.AdmissionQueue(requests, "aged-short", 25, implementation)
                  for implementation in ("scan", "heap")]
        for index in order:
            for queue in queues:
                queue.push(index)
        for tick in range(50, 550):
            self.assertEqual(queues[0].pop(tick), queues[1].pop(tick))
        self.assertFalse(any(queues))

    def test_peak_hbm_uses_physical_id_and_hbm_column(self):
        line = "| 1     15  | 0000:83:00.0 | 50   0 / 0  45056 / 65536  |"
        self.assertEqual(memory.parse_hbm(line + "\n| unrelated |"), {"15": 44})

    def test_training_measures_prefixed_actor_allocator_metrics(self):
        with tempfile.TemporaryDirectory() as output:
            args = argparse.Namespace(output=Path(output), data=Path(output), steps=2,
                                      timeout=30, launch_arg=[], workload_seed=42)

            def trial(directory, *_, **_options):
                directory.mkdir(parents=True)
                data = {"perf/throughput": 5, "perf/total_num_tokens": 20, "perf/time_per_step": 4,
                        "actor/perf/max_memory_allocated_gb": 6, "actor/perf/max_memory_reserved_gb": 8}
                (directory / "metrics.jsonl").write_text(
                    "".join(json.dumps({"step": step, "data": data}) + "\n" for step in (1, 2))
                )
                return {"score": 1, "throughput": [5, 5], "elapsed_seconds": 9}

            with patch.object(schedule, "trial", side_effect=trial):
                result = schedule.measure(args, "train", 0, "0", [])
            self.assertEqual(result["actor_allocator_peak_gib"], {"allocated": 6, "reserved": 8})

    def test_link_rates_ignore_aggregate_and_h2d_without_size(self):
        with tempfile.TemporaryDirectory() as output:
            folder = Path(output)
            op = {"Communication Time Info": {"Wait Time(ms)": 4, "Elapse Time(ms)": 6},
                  "Communication Bandwidth Info": {"HCCS": {"Transit Size(MB)": 20, "Transit Time(ms)": 2}}}
            (folder / "communication.json").write_text(json.dumps({"step": {"allreduce": op, "Total Op Info": op}}))
            events = [{"name": "Memcpy HtoD", "ph": "X", "dur": 1000, "args": {"bytes": 10_000_000}},
                      {"name": "Memcpy HtoD", "ph": "X", "dur": 1000}]
            (folder / "trace_view.json").write_text(json.dumps({"traceEvents": events}))
            result = bandwidth.summarize(folder, {"HCCS": 20, "H2D": 20})
        link = result["communication"]["communication.json"]
        self.assertEqual(link["sum_wait_ms"], 4)
        self.assertAlmostEqual(link["transports"]["HCCS"]["rate_vs_reference"], .524288)
        self.assertEqual(result["h2d"]["trace_view.json"]["active_gb_s"], 10)
        self.assertIn("param_offload", perf.profile_focus(result))
        self.assertIn("tp", perf.profile_focus(result))

    def test_reads_cann_sqlite_profile_and_only_counts_host_to_device_tasks(self):
        with tempfile.TemporaryDirectory() as output:
            folder = Path(output)
            for name, script in {
                "analysis.db": """
                    CREATE TABLE CommAnalyzerTime(hccl_op_name, elapse_time, wait_time);
                    CREATE TABLE CommAnalyzerBandwidth(hccl_op_name, transport_type, transit_size, transit_time);
                    INSERT INTO CommAnalyzerTime VALUES ('allreduce', 10., 4.), ('Total Op Info', 10., 4.);
                    INSERT INTO CommAnalyzerBandwidth VALUES ('allreduce', 'HCCS', 16., 2.);
                """,
                "ascend_pytorch_profiler_0.db": """
                    CREATE TABLE MEMCPY_INFO(globalTaskId, size, memcpyOperation);
                    CREATE TABLE ENUM_MEMCPY_OPERATION(id, name);
                    CREATE TABLE TASK(globalTaskId, startNs, endNs);
                    INSERT INTO ENUM_MEMCPY_OPERATION VALUES (1, 'host to device'), (2, 'device to host');
                    INSERT INTO MEMCPY_INFO VALUES (17, 10000000, 1), (18, 20000000, 2);
                    INSERT INTO TASK VALUES (17, 0, 1000000), (18, 0, 1000000);
                """,
            }.items():
                db = sqlite3.connect(folder / name)
                db.executescript(script)
                db.close()
            trace = bandwidth.summarize(folder, {"H2D": 25})
        self.assertEqual(trace["communication"]["analysis.db"]["sum_wait_ms"], 4)
        copies = trace["h2d"]["ascend_pytorch_profiler_0.db"]
        self.assertEqual(copies["count"], 1)
        self.assertEqual(copies["active_gb_s"], 10)
        self.assertEqual(copies["rate_vs_reference"], .4)

    def test_training_can_trade_small_throughput_loss_for_hbm(self):
        args = argparse.Namespace(mode="train", min_gain=.03, throughput_tradeoff=.03)
        baseline = {"throughput": 100, "memory_objective_gib": 60}
        candidate = {"throughput": 98, "memory_objective_gib": 54}
        self.assertEqual(perf.confirmed_choice(args, "base", "candidate", baseline, candidate), "candidate")
        candidate["throughput"] = 96
        self.assertEqual(perf.confirmed_choice(args, "base", "candidate", baseline, candidate), "base")

    def test_seed_config_can_change_numeric_and_nullable_baseline_genes(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "config.json"
            schema = {"optimizer_offload_fraction": 1.0, "vpp": None}
            path.write_text('{"optimizer_offload_fraction":1,"vpp":2}')
            baseline = perf.read_config(path, schema)
            path.write_text('{"optimizer_offload_fraction":0.5,"vpp":null}')
            self.assertEqual(perf.read_config(path, baseline, schema),
                             {"optimizer_offload_fraction": .5, "vpp": None})

    def test_candidate_profile_steers_its_descendants(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            for name in ("train", "validation", "holdout"):
                (folder / f"{name}.parquet").write_text(name)
            config = folder / "candidate.json"
            config.write_text('{"optimizer_offload_fraction":0.5}')
            args = argparse.Namespace(
                mode="train", model=folder, output=folder, data=folder, devices="0,1", seed=42,
                base_config=None, candidate_config=config, resume_run=False, generations=2, width=1,
                repeats=1, confirms=1, min_gain=.03, throughput_tradeoff=.03, work_tolerance=.1,
                memory_objective="actor", memory_gib=0, hbm_cap_gib=0, accuracy_tolerance=.02,
                profile_baseline=False, profile_candidates=1, confirm_validation="holdout.parquet",
                kernel_search=0, kernel_report=None,
            )
            focus_by_fraction = {}

            def candidates(parent, cards, focus, kernel):
                focus_by_fraction[parent["optimizer_offload_fraction"]] = focus
                yield parent | {"micro": 2}, 0

            def measure(_, candidate, directory, *rest, profile=False, **kwargs):
                if profile:
                    self.assertEqual(directory.name, "profile-g001-01")
                    return [{"profile": {"communication": {}, "h2d": {"rank0": {"sum_duration_us": 1200}}}}]
                return [{"actor_allocator_peak_gib": {"reserved": 10}, "score": .5,
                         "steps": {2: {"tokens": 100}},
                         "median_throughput": 100 if candidate["optimizer_offload_fraction"] == 1 else 120}]

            with patch.object(perf, "evaluate", side_effect=measure), patch.object(
                perf, "train_candidates", side_effect=candidates
            ):
                perf.run(args)
            self.assertIn("optimizer_offload_fraction", focus_by_fraction[.5])
            self.assertEqual(focus_by_fraction[1.0], set())

    def test_inference_tail_regression_blocks_throughput_winner(self):
        args = argparse.Namespace(mode="infer", min_gain=.03, throughput_tradeoff=.03, tail_regression=.10)
        baseline = {"throughput": 100, "p95_ttft_ms": 100, "p99_e2e_ms": 100}
        candidate = baseline | {"throughput": 120, "p99_e2e_ms": 120}
        self.assertEqual(perf.confirmed_choice(args, "base", "candidate", baseline, candidate), "base")

    def test_inference_campaign_rechecks_candidate_on_held_out_trace(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            trace = folder / "workload.jsonl"
            heldout = folder / "heldout.jsonl"
            config = folder / "candidate.json"
            for path, prompt in [(trace, "search"), (heldout, "heldout")]:
                path.write_text(json.dumps({"prompt": prompt, "max_tokens": 2, "arrival_ms": 0}))
            config.write_text('{"admission":"aged-short","queue":"heap"}')
            args = argparse.Namespace(
                mode="infer", model=folder, output=folder, devices="0,1", seed=42, base_config=None,
                candidate_config=config, workload=trace, confirm_workload=heldout, context=512,
                resume_run=False, ngram=False, generations=1, width=1, repeats=1, confirms=2,
                min_gain=.03, throughput_tradeoff=.03, work_tolerance=.1, min_output_match=1,
                tail_regression=.1, ttft_ms=0, e2e_ms=0,
            )
            calls = []

            def measure(_, candidate, directory, requests):
                optimized = candidate["queue"] == "heap"
                prompt = requests[0]["prompt"]
                calls.append((prompt, optimized))
                return {"outputs": ["changed" if optimized and prompt == "heldout" else "correct"],
                        "output_tokens": 2, "prompt_tokens": 2, "output_tokens_per_second": 120 if optimized else 100,
                        "p95_ttft_ms": 20, "p99_e2e_ms": 30, "p99_queue_ms": 5, "p95_tpot_ms": 10,
                        "scheduler_cpu_ms": .01}

            with patch.object(perf_infer, "measure", side_effect=measure):
                perf.run(args)
                args.resume_run = True
                perf.run(args)
            self.assertEqual(calls, [("search", False), ("search", True), ("heldout", False),
                                     ("heldout", True), ("heldout", True), ("heldout", False)])
            selection = json.loads((folder / "selection.json").read_text())
            self.assertEqual(selection["proposed"]["queue"], "heap")
            self.assertEqual(selection["selected"]["queue"], "scan")
            self.assertIn("output match", selection["confirmation"]["reason"])
