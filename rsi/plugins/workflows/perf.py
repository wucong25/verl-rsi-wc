"""Evolve measured training and inference configurations under workload constraints."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import os
from rsi.sandbox import process as subprocess
import sys
import urllib.error

import rsi.plugins.hardware.bandwidth as bandwidth

import rsi.plugins.hardware.memory as memory

import rsi.plugins.targets.serving.inference as perf_infer

import rsi.plugins.hardware.placement as placement

import rsi.plugins.workflows.schedule as schedule
from rsi.plugins.targets.verl.launch import MODEL
from rsi.record.io import write as write_json
from rsi.runtime.ppo_kernel import GENOMES


def training_args(config):
    arguments = []
    for key in ("tp", "pp", "ep", "micro", "recompute", "recompute_layers", "vpp", "pipeline_group",
                "pipeline_overlap", "rollout_tp"):
        if config.get(key) is not None:
            arguments += ["--" + key.replace("_", "-"), str(config[key])]
    arguments += ["--param-offload" if config["param_offload"] else "--no-param-offload"]
    arguments += ["--" + config["optimizer"] + "-adam"]
    if config["optimizer"] == "cpu" and config.get("optimizer_offload_fraction", 1) != 1:
        arguments += ["--optimizer-offload-fraction", str(config["optimizer_offload_fraction"])]
    if config["kernel"]:
        arguments += ["--policy-kernel", config["kernel"]]
    if config.get("placement"):
        arguments += ["--placement", config["placement"]]
    return arguments


def train_candidates(parent, cards, focus, kernel):
    updates = [
        {"micro": value} for value in (1, 2, 4)
    ] + [
        {"recompute": value, "recompute_layers": layers}
        for value, layers in (("uniform", 1), ("uniform", 2), ("block", 1), ("selective", 1), ("none", 1))
    ] + [
        {"param_offload": not parent["param_offload"]},
        {"optimizer": "bf16" if parent["optimizer"] == "cpu" else "cpu", "optimizer_offload_fraction": 1.0},
        *({"optimizer": "cpu", "optimizer_offload_fraction": fraction} for fraction in (.25, .5, .75, 1.0)),
        *({"ep": ep} for ep in (1, 2, 4, 8, 16)),
        *({"rollout_tp": tp} for tp in (1, 2, 4, 8) if cards % tp == 0),
    ]
    if kernel:
        updates.append({"kernel": None if parent["kernel"] else kernel})
    if parent.get("vpp"):
        updates.extend({"pipeline_group": group, "pipeline_overlap": overlap}
                       for group in (parent["pp"], 2 * parent["pp"]) for overlap in ("off", "steady", "all"))
    for tp in (1, 2, 4, 8):
        for pp in (1, 2, 4):
            if cards % (tp * pp):
                continue
            ep = parent["ep"] if cards % (parent["ep"] * pp) == 0 else math.gcd(cards // pp, parent["ep"])
            updates.append({"tp": tp, "pp": pp, "ep": ep, "vpp": None,
                            "pipeline_group": None, "pipeline_overlap": None})
            if pp == 2:
                updates.append({"tp": tp, "pp": pp, "ep": ep, "vpp": 2,
                                "pipeline_group": 4, "pipeline_overlap": "steady"})
    for update in updates:
        proposal = parent | update
        if cards % (proposal["ep"] * proposal["pp"]) or proposal == parent:
            continue
        yield proposal, len(focus & update.keys())


def inference_candidates(parent, cards, allow_ngram, concurrency=16):
    updates = [
        {"tp": tp, "dp": cards // tp} for tp in (1, 2, 4, 8, 16) if cards % tp == 0
    ] + [
        {"ep": not parent["ep"]},
        *({"max_seqs": maximum} for maximum in (8, 16, 32, 64)),
        *({"concurrency": limit} for limit in sorted({max(1, concurrency // 4), max(1, concurrency // 2), concurrency})),
        *({"chunked_prefill": True, "max_batched_tokens": tokens} for tokens in (512, 2048, 4096, 8192)),
        {"chunked_prefill": None, "max_batched_tokens": 0},
        {"dispatch": "event" if parent["dispatch"] == "poll" else "poll"},
        {"admission": "fifo", "aging_ms": 150, "queue": "scan"},
        *({"admission": "aged-short", "aging_ms": age, "queue": queue}
          for age in (25, 100, 250) for queue in ("scan", "heap")),
    ]
    if allow_ngram:
        updates.extend({"spec": count} for count in (0, 3, 5))
    for update in updates:
        proposal = parent | update
        if proposal != parent and (cards > 1 or not proposal["ep"]):
            yield proposal, int("dispatch" in update and update["dispatch"] == "event")


def key(config):
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_config(path, defaults, schema=None):
    if path is None:
        return defaults
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or config.keys() - defaults.keys():
        raise ValueError(f"{path}: expected a JSON object with supported configuration keys")
    schema = defaults if schema is None else schema
    for name, value in config.items():
        sample = schema[name]
        valid_types = (bool, type(None)) if name == "chunked_prefill" else (
            (int, float) if isinstance(sample, float) else (type(sample),)
        )
        if (sample is not None or name == "chunked_prefill") and type(value) not in valid_types:
            raise ValueError(f"{path}: invalid value for {name}")
    return defaults | config


def validate_config(mode, config, cards):
    if mode == "infer":
        if (min(config["tp"], config["dp"], config["max_seqs"]) < 1
                or config["tp"] * config["dp"] != cards
                or config["spec"] < 0 or config["aging_ms"] < 0
                or config["concurrency"] < 0 or config["max_batched_tokens"] < 0
                or (0 < config["max_batched_tokens"] < config["max_seqs"])
                or type(config["chunked_prefill"]) not in (bool, type(None))
                or config["dispatch"] not in ("poll", "event")
                or config["admission"] not in ("fifo", "aged-short") or config["queue"] not in ("scan", "heap")
                or (cards == 1 and config["ep"])):
            raise ValueError("inference configuration has incompatible topology or scheduling values")
        return
    tp, pp, ep = (config[key] for key in ("tp", "pp", "ep"))
    vpp, group, overlap = (config[key] for key in ("vpp", "pipeline_group", "pipeline_overlap"))
    if (min(tp, pp, ep, config["rollout_tp"], config["micro"], config["recompute_layers"]) < 1
            or cards % (tp * pp) or cards % (ep * pp) or cards % config["rollout_tp"]
            or (vpp is not None and (type(vpp) is not int or vpp < 2 or pp < 2))
            or (group is not None and (type(group) is not int or group < pp))
            or ((group is not None or overlap is not None) and vpp is None)
            or overlap not in (None, "off", "steady", "all")
            or config["optimizer"] not in ("cpu", "bf16", "device")
            or not 0 < config["optimizer_offload_fraction"] <= 1
            or (config["optimizer"] != "cpu" and config["optimizer_offload_fraction"] != 1)
            or config["recompute"] not in ("none", "selective", "uniform", "block")
            or (config.get("placement") is not None and not isinstance(config["placement"], str))
            or config["kernel"] not in (None, *GENOMES)):
        raise ValueError("training configuration has incompatible topology or backend settings")


def search_kernel(args):
    report = args.output / "kernel.json"
    if not report.exists():
        with (args.output / "kernel.log").open("a", encoding="utf-8") as log:
            completed = subprocess.run(
                [sys.executable, "-m", "rsi.kernel", "--evolve-rounds", str(args.kernel_search),
                 "--seed", str(args.seed), "--output", str(report)],
                env={**os.environ, "ASCEND_RT_VISIBLE_DEVICES": args.devices.split(",")[0]},
                stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout, check=False,
            )
        if completed.returncode:
            raise RuntimeError(f"NPU kernel search exited {completed.returncode}; see {args.output / 'kernel.log'}")
    return schedule.kernel_candidate(report)


def objectives(mode, row):
    if mode == "train":
        return row["throughput"], -row["memory_objective_gib"]
    return (row["throughput"], row.get("goodput", 0), -row["p95_ttft_ms"], -row["p99_e2e_ms"],
            -(row.get("p99_workflow_ms") or 0))


def frontier(mode, rows):
    points = [objectives(mode, row) for row in rows]
    return [
        row for index, row in enumerate(rows)
        if not any(all(a >= b for a, b in zip(point, points[index])) and point != points[index] for point in points)
    ]


def assess(args, runs, reference):
    if not runs or not reference or any("error" in row for row in [*runs, *reference]):
        return None, "incomplete measurement"
    if args.mode == "train":
        allocated = [row.get("actor_allocator_peak_gib", {}).get("reserved") for row in runs]
        actor_peak = max(allocated) if all(bandwidth.positive(value) for value in allocated) else None
        if actor_peak is None and (args.memory_gib or args.memory_objective == "actor"):
            return None, "missing actor peak reserved memory"
        hbm = [row.get("hbm", {}) for row in runs]
        complete_hbm = all(row.get("samples", 0) >= 2 and row.get("peak_gib_per_device") for row in hbm)
        hbm_peak = max(max(row["peak_gib_per_device"].values()) for row in hbm) if complete_hbm else None
        if args.hbm_cap_gib and (hbm_peak is None or hbm_peak > args.hbm_cap_gib):
            return None, "sampled HBM missing or exceeds cap"
        memory_objective = hbm_peak if args.memory_objective == "hbm" else actor_peak
        if memory_objective is None:
            return None, "missing sampled HBM"
        score = statistics.mean(row["score"] for row in runs)
        if score < statistics.mean(row["score"] for row in reference) - args.accuracy_tolerance:
            return None, "validation accuracy below paired baseline tolerance"
        ref_tokens = statistics.median(sum(step["tokens"] for step in row["steps"].values()) for row in reference)
        if any(abs(sum(step["tokens"] for step in row["steps"].values()) / ref_tokens - 1) > args.work_tolerance
               for row in runs):
            return None, "token work differs from baseline"
        if args.memory_gib and actor_peak > args.memory_gib:
            return None, "actor peak reserved memory exceeds cap"
        return {"throughput": statistics.median(row["median_throughput"] for row in runs),
                "peak_reserved_gib": actor_peak, "sampled_peak_hbm_gib": hbm_peak,
                "memory_objective_gib": memory_objective, "accuracy": score}, None

    expected = reference[0]["outputs"]
    match = min(sum(left == right for left, right in zip(expected, row["outputs"])) / len(expected)
                if len(row["outputs"]) == len(expected) else 0 for row in [*runs, *reference])
    if match < args.min_output_match:
        return None, "greedy output match below configured floor"
    ttft = max(row["p95_ttft_ms"] for row in runs)
    e2e = max(row["p99_e2e_ms"] for row in runs)
    workflow_tail = max((row["p99_workflow_ms"] for row in runs if row.get("p99_workflow_ms") is not None),
                        default=None)
    workflow_slo = getattr(args, "workflow_ms", 0)
    if (args.ttft_ms and ttft > args.ttft_ms) or (args.e2e_ms and e2e > args.e2e_ms):
        return None, "latency SLO exceeded"
    if workflow_slo and (workflow_tail is None or workflow_tail > workflow_slo):
        return None, "workflow P99 missing or exceeds SLO"
    slo_fraction = min(row.get("slo_request_fraction", 1) for row in runs)
    if slo_fraction < getattr(args, "min_slo_fraction", 0):
        return None, "fraction of requests meeting both SLOs is below the floor"
    if any(row["prompt_tokens"] != reference[0]["prompt_tokens"] for row in runs):
        return None, "prompt token count differs from baseline"
    if any(abs(row["output_tokens"] / reference[0]["output_tokens"] - 1) > args.work_tolerance for row in runs):
        return None, "generated token work differs from baseline"
    return {"throughput": statistics.median(row["output_tokens_per_second"] for row in runs),
            "p95_ttft_ms": ttft, "p99_e2e_ms": e2e, "output_match": match,
            "p99_workflow_ms": workflow_tail, "slo_request_fraction": slo_fraction,
            "goodput": statistics.median(row.get("slo_requests_per_second", 0) for row in runs),
            "p99_queue_ms": max(row["p99_queue_ms"] for row in runs),
            "p95_tpot_ms": max((row["p95_tpot_ms"] for row in runs if row["p95_tpot_ms"] is not None), default=None),
            "scheduler_cpu_ms": statistics.median(row["scheduler_cpu_ms"] for row in runs)}, None


def profile_focus(profile):
    if not profile:
        return set()
    links = list(profile["communication"].values())
    copies = list(profile["h2d"].values())
    focus = set()
    if any((row["sum_collective_ms"] and row["sum_wait_ms"] / row["sum_collective_ms"] > .3)
           or any(0 < channel.get("rate_vs_reference", 1) < .7 for channel in row["transports"].values())
           for row in links):
        focus.update(("tp", "ep", "pp", "pipeline_overlap", "rollout_tp"))
    if any(row["sum_duration_us"] >= 1000 or 0 < row.get("rate_vs_reference", 1) < .7 for row in copies):
        focus.update(("param_offload", "optimizer", "optimizer_offload_fraction", "recompute", "micro"))
    return focus


def evaluate(args, config, directory, request_rows, repetitions, workload_seed, profile=False,
             confirmation=False, first_rep=0):
    results = []
    stable_failure = directory.name not in ("baseline", "confirm-baseline", "paired-baseline", "paired-candidate")
    for rep in range(first_rep, first_rep + repetitions):
        trial_dir = directory / f"rep-{rep}"
        if args.resume_run and (trial_dir / "result.json").is_file():
            saved = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
            if "error" not in saved or stable_failure:
                results.append(saved)
                continue
        attempt = 2
        while trial_dir.exists():
            trial_dir = directory / f"rep-{rep}-attempt-{attempt}"
            if args.resume_run and (trial_dir / "result.json").is_file():
                saved = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
                if "error" not in saved or stable_failure:
                    break
            attempt += 1
        else:
            saved = None
        if saved is not None:
            results.append(saved)
            continue
        trial_dir.mkdir(parents=True)
        try:
            if args.mode == "train":
                extra = ["--model", str(args.model), "--response", str(args.response)]
                if confirmation:
                    extra += ["--validation", args.confirm_validation]
                if args.val_samples:
                    extra.append(f"data.val_max_samples={args.val_samples}")
                if profile:
                    prefix = "actor_rollout_ref.actor.profiler."
                    actor_ranks = (f"{prefix}ranks=[{','.join(map(str, args.profile_ranks))}]"
                                   if args.profile_ranks else f"{prefix}all_ranks=true")
                    extra += ["global_profiler.tool=npu", "global_profiler.steps=[2]",
                              f"global_profiler.save_path={trial_dir.resolve() / 'profile'}",
                              "actor_rollout_ref.actor.profiler.enable=true",
                              actor_ranks,
                              "actor_rollout_ref.actor.profiler.tool_config.npu.contents=[npu,memory]",
                              "actor_rollout_ref.actor.profiler.tool_config.npu.level=level2",
                              "actor_rollout_ref.actor.profiler.tool_config.npu.analysis=true"]
                context = argparse.Namespace(output=trial_dir, data=args.data, steps=args.steps,
                                             timeout=args.timeout, launch_arg=extra, workload_seed=workload_seed)
                with memory.sample_hbm(args.devices, args.hbm_interval) as hbm:
                    row = schedule.measure(context, "train", 0, args.devices, training_args(config))
                row["hbm"] = hbm
                if config.get("placement") and "error" not in row:
                    reports = list((trial_dir / "train").glob("rep-*/placement-observed.json"))
                    if len(reports) != 1:
                        raise ValueError(f"{trial_dir}: missing or ambiguous placement evidence")
                    row["placement"] = json.loads(reports[0].read_text(encoding="utf-8"))
                if profile and "error" not in row:
                    row["profile"] = bandwidth.summarize(trial_dir / "profile")
            else:
                row = perf_infer.measure(args, config, trial_dir, request_rows)
        except (OSError, RuntimeError, ValueError, urllib.error.URLError) as error:
            row = {"error": str(error)}
        write_json(trial_dir / "result.json", row)
        results.append(row)
    return results


def confirmed_choice(args, reference, challenger, baseline_summary, candidate_summary):
    if candidate_summary is None:
        return reference
    if baseline_summary is None:
        return challenger
    ratio = candidate_summary["throughput"] / baseline_summary["throughput"]
    if args.mode == "infer":
        tails = ("p95_ttft_ms", "p99_e2e_ms", "p99_workflow_ms")
        if any(baseline_summary.get(key) is not None
               and (candidate_summary.get(key) is None
                    or candidate_summary[key] > baseline_summary[key] * (1 + args.tail_regression))
               for key in tails):
            return reference
        if getattr(args, "ttft_ms", 0) or getattr(args, "e2e_ms", 0):
            if candidate_summary["goodput"] < baseline_summary["goodput"] * (1 - args.throughput_tradeoff):
                return reference
    if ratio >= 1 + args.min_gain:
        return challenger
    if args.mode == "train":
        memory_ratio = candidate_summary["memory_objective_gib"] / baseline_summary["memory_objective_gib"]
        if ratio >= 1 - args.throughput_tradeoff and memory_ratio <= 1 - args.min_gain:
            return challenger
    elif ratio >= 1 - args.throughput_tradeoff:
        if (getattr(args, "ttft_ms", 0) or getattr(args, "e2e_ms", 0)) and (
            candidate_summary["goodput"] > baseline_summary["goodput"]
            and candidate_summary["goodput"] >= baseline_summary["goodput"] * (1 + args.min_gain)
        ):
            return challenger
        primary_tail = "p99_workflow_ms" if baseline_summary.get("p99_workflow_ms") is not None else "p99_e2e_ms"
        if (candidate_summary[primary_tail] <= baseline_summary[primary_tail] * (1 - args.min_gain)
                and candidate_summary["p95_ttft_ms"] <= baseline_summary["p95_ttft_ms"]):
            return challenger
    return reference


def steady_training_metrics(row, cards):
    # Keep warmup and the final evaluation step out of steady throughput.
    steps = sorted(row["steps"].items(), key=lambda item: int(item[0]))
    steady = [step for _, step in steps[1:-1]]
    tokens = sum(step["tokens"] for step in steady)
    seconds = sum(step["step_seconds"] for step in steady)
    return {"tokens": tokens, "seconds": seconds, "throughput": tokens / seconds / cards,
            "step_numbers": [int(number) for number, _ in steps[1:-1]]}


def paired_training(args, reference, candidate, cards, reject_candidate_errors=False):
    configs = {"baseline": reference, "candidate": candidate}
    pairs = []
    report = args.output / "paired-comparison.json"
    for rep in range(args.repeats):
        order = ["baseline", "candidate"] if rep % 2 == 0 else ["candidate", "baseline"]
        pair = {"seed": args.seed + rep, "order": order, "runs": {}}
        pairs.append(pair)
        for side in order:
            row, = evaluate(args, configs[side], args.output / ("paired-" + side),
                            None, 1, pair["seed"], confirmation=True, first_rep=rep)
            pair["runs"][side] = {"raw": row}
            if "error" not in row:
                pair["runs"][side]["steady"] = steady_training_metrics(row, cards)
            write_json(report, {"complete": False, "pairs": pairs})
            if "error" in row:
                if reject_candidate_errors and side == "candidate":
                    write_json(report, {"complete": False, "pairs": pairs, "candidate_accepted": False,
                                        "reason": row["error"]})
                    return
                raise SystemExit(f"Paired measurement failed for {side} in pair {rep + 1}; inspect {report}")
        base, tuned = (pair["runs"][side] for side in ("baseline", "candidate"))
        base_metrics, base_reason = assess(args, [base["raw"]], [base["raw"]])
        tuned_metrics, tuned_reason = assess(args, [tuned["raw"]], [base["raw"]])
        pair["baseline_metrics"], pair["candidate_metrics"] = base_metrics, tuned_metrics
        pair["gain"] = tuned["steady"]["throughput"] / base["steady"]["throughput"] - 1
        work_delta = tuned["steady"]["tokens"] / base["steady"]["tokens"] - 1
        pair["steady_token_delta"] = work_delta
        pair["reason"] = base_reason or tuned_reason
        if abs(work_delta) > args.work_tolerance:
            pair["reason"] = pair["reason"] or "steady token work differs from baseline"
        write_json(report, {"complete": False, "pairs": pairs})
    gains = [pair["gain"] for pair in pairs]
    accepted = all(not pair["reason"] and pair["gain"] >= args.min_gain for pair in pairs)
    baseline_feasible = all(pair["baseline_metrics"] is not None for pair in pairs)
    selected = candidate if accepted else reference if baseline_feasible else None
    write_json(report, {"complete": True, "pairs": pairs, "min_gain": args.min_gain,
                        "median_gain": statistics.median(gains), "gain_range": [min(gains), max(gains)],
                        "candidate_accepted": accepted, "baseline_feasible": baseline_feasible})
    if selected:
        write_json(args.output / "selected-config.json", selected)
    write_json(args.output / "selection.json", {"selected": selected, "proposed": candidate,
                                                "paired_report": report.name,
                                                "launch_args": training_args(selected) if selected else None})


def run(args):
    cards = len(args.devices.split(","))
    parallel = max(tp for tp in (1, 2, 4) if cards % tp == 0)
    rng = random.Random(args.seed)
    workload = perf_infer.load_requests(args.workload) if args.mode == "infer" else None
    heldout = perf_infer.load_requests(args.confirm_workload) if getattr(args, "confirm_workload", None) else workload
    profile = (bandwidth.summarize(args.trace, args.link_reference_data, args.trace_scope_data)
               if getattr(args, "trace", None) else None)
    if args.mode == "train":
        reference = {"tp": parallel, "pp": 1, "ep": math.gcd(cards, 8), "micro": 1,
                     "recompute": "uniform", "recompute_layers": 1, "param_offload": True,
                     "optimizer": "cpu", "optimizer_offload_fraction": 1.0, "kernel": None, "rollout_tp": parallel,
                     "vpp": None, "pipeline_group": None, "pipeline_overlap": None, "placement": None}
    else:
        reference = {"tp": parallel, "dp": cards // parallel, "ep": False, "spec": 0, "max_seqs": 16,
                     "admission": "fifo", "aging_ms": 150, "queue": "scan", "dispatch": "poll",
                     "concurrency": 0, "max_batched_tokens": 0, "chunked_prefill": None}
    schema = reference
    reference = read_config(args.base_config, schema)
    seed_candidate = read_config(args.candidate_config, reference, schema) if args.candidate_config else None
    validate_config(args.mode, reference, cards)
    if seed_candidate:
        validate_config(args.mode, seed_candidate, cards)
    if args.mode == "infer" and any(config["concurrency"] > getattr(args, "concurrency", 16)
                                    for config in (reference, seed_candidate) if config is not None):
        raise ValueError("configuration concurrency exceeds the campaign concurrency limit")
    metadata = {k: str(v.resolve()) if isinstance(v, Path) else v
                for k, v in vars(args).items() if k != "resume_run"}
    from rsi.record.integrity import source_digest
    metadata["sources"] = {"rsi_tree": source_digest()}
    topology_file = getattr(args, "placement_search", None)
    if topology_file:
        metadata["topology_sha256"] = digest(topology_file)
        if reference.get("placement"):
            raise ValueError("Placement search requires an unbound base configuration")
    if args.mode == "train":
        metadata["placement_plan_sha256"] = {
            config["placement"]: digest(Path(config["placement"]))
            for config in (reference, seed_candidate) if config and config.get("placement")
        }
    if workload:
        metadata["workload_sha256"] = digest(args.workload)
    if getattr(args, "confirm_workload", None):
        metadata["confirm_workload_sha256"] = digest(args.confirm_workload)
    if args.mode == "train":
        data_files = {args.data / name for name in ("train.parquet", "validation.parquet", args.confirm_validation)}
        metadata["data_sha256"] = {str(path): digest(path) for path in sorted(data_files)}
        if args.kernel_report:
            metadata["kernel_report_sha256"] = digest(args.kernel_report)
    experiment = {"arguments": metadata, "baseline": reference, "candidate": seed_candidate, "profile": profile}
    ledger = args.output / "experiment.json"
    if args.resume_run:
        if json.loads(ledger.read_text(encoding="utf-8")) != experiment:
            raise ValueError("configuration or workload changed since the experiment started")
        # A finished campaign preserves its decision and all measurements.
        if (args.output / "selection.json").exists():
            return
    else:
        write_json(ledger, experiment)
    if topology_file:
        placement.search(args, reference, json.loads(topology_file.read_text(encoding="utf-8")), cards)
        return
    if getattr(args, "paired", False):
        paired_training(args, reference, seed_candidate, cards)
        return
    baseline = evaluate(args, reference, args.output / "baseline", workload, args.repeats, args.seed)
    if any("error" in row for row in baseline):
        raise SystemExit("Baseline measurement failed; see baseline trial results")
    initial, initial_reason = assess(args, baseline, baseline)
    archive = [{"name": "baseline", "config": reference, "metrics": initial, "reason": initial_reason}]
    write_json(args.output / "archive.json", archive)
    if args.mode == "train" and args.profile_baseline:
        diagnostic, = evaluate(args, reference, args.output / "profile-baseline", None, 1, args.seed, profile=True)
        profile = diagnostic.get("profile", profile)
    kernel = None
    if args.mode == "train" and args.kernel_search:
        try:
            kernel = search_kernel(args)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            write_json(args.output / "kernel-error.json", {"error": str(error)})
    elif args.mode == "train" and args.kernel_report:
        kernel = schedule.kernel_candidate(args.kernel_report)
    seen = {key(reference)}
    pool = [archive[0]]
    profiles = {"baseline": profile}
    profile_budget = getattr(args, "profile_candidates", 0)
    for generation in range(1, args.generations + 1):
        choices = {}
        for member in pool:
            candidates = (
                train_candidates(member["config"], cards, profile_focus(profiles.get(member["name"]) or profile), kernel)
                if args.mode == "train"
                else inference_candidates(member["config"], cards, args.ngram, getattr(args, "concurrency", 16))
            )
            for proposal, focus in candidates:
                fingerprint = key(proposal)
                if fingerprint not in seen and (fingerprint not in choices or focus > choices[fingerprint][0]):
                    choices[fingerprint] = focus, member["name"], proposal
        forced = None
        if generation == 1 and seed_candidate and key(seed_candidate) not in seen:
            choices.pop(key(seed_candidate), None)
            forced = (0, "baseline", seed_candidate)
        elif kernel and not any(member["config"]["kernel"] == kernel for member in pool):
            parent = max(pool, key=lambda member: (member["metrics"] or {}).get("throughput", 0))
            code = parent["config"] | {"kernel": kernel}
            if key(code) not in seen:
                choices.pop(key(code), None)
                forced = (0, parent["name"], code)
        options = list(choices.values())
        rng.shuffle(options)
        options.sort(key=lambda option: -option[0])
        if forced:
            options.insert(0, forced)
        if not options:
            break
        for index, (_, parent, proposal) in enumerate(options[:args.width], start=1):
            name = f"g{generation:03d}-{index:02d}"
            seen.add(key(proposal))
            write_json(args.output / "plan.json", {"name": name, "parent": parent, "config": proposal})
            runs = evaluate(args, proposal, args.output / name, workload, args.repeats, args.seed)
            metrics, reason = assess(args, runs, baseline)
            archive.append({"name": name, "parent": parent, "config": proposal, "metrics": metrics, "reason": reason})
            write_json(args.output / "archive.json", archive)
        feasible = [row for row in archive if row["metrics"] is not None]
        if feasible:
            fitted = [{"entry": row, **row["metrics"]} for row in feasible]
            pool = [row["entry"] for row in frontier(args.mode, fitted)]
        if profile_budget and generation < args.generations:
            unprofiled = [member for member in pool if member["name"] not in profiles]
            if unprofiled:
                member = max(unprofiled, key=lambda row: row["metrics"]["throughput"])
                diagnostic, = evaluate(args, member["config"], args.output / ("profile-" + member["name"]),
                                       None, 1, args.seed, profile=True)
                profiles[member["name"]] = diagnostic.get("profile")
                profile_budget -= 1
    fitted = [{"entry": row, **row["metrics"]} for row in archive if row["metrics"] is not None]
    pareto = sorted(frontier(args.mode, fitted), key=lambda row: objectives(args.mode, row), reverse=True)
    write_json(args.output / "pareto.json", pareto)
    proposed = reference
    for row in reversed(pareto):
        proposed = confirmed_choice(args, proposed, row["entry"]["config"], initial, row)
    selected, confirmed = proposed, None
    if proposed != reference:
        seed = args.seed + 1 if args.mode == "train" else args.seed
        comparison, challenger = [], []
        targets = [(reference, "confirm-baseline", comparison), (proposed, "confirm-candidate", challenger)]
        for rep in range(args.confirms):
            for config, name, results in targets[::(-1 if rep % 2 else 1)]:
                results.extend(evaluate(args, config, args.output / name, heldout, 1, seed,
                                        confirmation=True, first_rep=rep))
        if any("error" in row for row in comparison):
            raise SystemExit("Confirmation baseline failed; see confirm-baseline trial results")
        reference_metrics, reference_reason = assess(args, comparison, comparison)
        proposal_metrics, reason = assess(args, challenger, comparison)
        selected = confirmed_choice(args, reference, proposed, reference_metrics, proposal_metrics)
        confirmed = {"baseline": reference_metrics, "baseline_reason": reference_reason,
                     "challenger": proposal_metrics, "reason": reason}
        if reference_metrics is None and proposal_metrics is None:
            selected = None
    elif initial is None:
        selected = None
    if selected and getattr(args, "profile_final", False):
        evaluate(args, selected, args.output / "profile-final", None, 1, args.seed, profile=True)
    if selected:
        write_json(args.output / "selected-config.json", selected)
    write_json(args.output / "selection.json", {
        "selected": selected, "proposed": proposed, "confirmation": confirmed,
        "hbm_cap_gib": getattr(args, "hbm_cap_gib", 0) or None,
        "hbm_cap_source": getattr(args, "hbm_cap_source", None),
        "launch_args": training_args(selected) if selected and args.mode == "train" else None,
        "server_command": (perf_infer.server_command(args.model, 8000, selected, args.context)
                           if selected and args.mode == "infer" else None),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("train", "infer"):
        cli = modes.add_parser(mode)
        cli.add_argument("--model", default=MODEL, type=Path)
        cli.add_argument("--output", required=True, type=Path)
        cli.add_argument("--devices", default="0,1,2,3,4,5,6,7")
        cli.add_argument("--base-config", type=Path)
        cli.add_argument("--candidate-config", type=Path, help="Measure this proposal first, then evolve its peers")
        cli.add_argument("--resume-run", action="store_true")
        cli.add_argument("--generations", type=int, default=3)
        cli.add_argument("--width", type=int, default=3)
        cli.add_argument("--repeats", type=int, default=2)
        cli.add_argument("--confirms", type=int, default=2)
        cli.add_argument("--timeout", type=int, default=1800)
        cli.add_argument("--seed", type=int, default=42)
        cli.add_argument("--min-gain", type=float, default=.03)
        cli.add_argument("--throughput-tradeoff", type=float, default=.03)
        cli.add_argument("--work-tolerance", type=float, default=.1)
        if mode == "train":
            cli.add_argument("--data", required=True, type=Path)
            cli.add_argument("--paired", action="store_true",
                             help="Compare the supplied candidate and baseline on alternating pairs")
            cli.add_argument("--placement-search", type=Path, metavar="TOPOLOGY_JSON",
                             help="Search rank order and NUMA placement with fixed training parameters")
            cli.add_argument("--placement-variants", nargs="+", choices=placement.VARIANTS,
                             default=["rank", "cpu", "preferred", "combined"])
            cli.add_argument("--placement-cores", nargs="+", type=int, default=[0],
                             help="Physical cores per rank; 0 shares all available cores between local ranks")
            cli.add_argument("--steps", type=int, default=3)
            cli.add_argument("--response", type=int, default=128)
            cli.add_argument("--val-samples", type=int, default=0)
            cli.add_argument("--memory-gib", type=float, default=0)
            cli.add_argument("--hbm-cap-gib", type=float, default=0,
                             help="Maximum sampled device HBM GiB, including runtime and rollout")
            cli.add_argument("--hbm-interval", type=float, default=2,
                             help="Seconds between npu-smi samples, or 0 to disable")
            cli.add_argument("--memory-objective", choices=("actor", "hbm"), default="actor")
            cli.add_argument("--accuracy-tolerance", type=float, default=.02)
            code = cli.add_mutually_exclusive_group()
            code.add_argument("--kernel-report", type=Path)
            code.add_argument("--kernel-search", type=int, default=0, metavar="ROUNDS")
            cli.add_argument("--confirm-validation", default="holdout.parquet")
            cli.add_argument("--trace", type=Path)
            cli.add_argument("--profile-baseline", action="store_true")
            cli.add_argument("--profile-final", action="store_true")
            cli.add_argument("--profile-candidates", type=int, default=0,
                             help="Maximum extra profiles of feasible Pareto parents to steer later mutations")
            cli.add_argument("--profile-ranks", nargs="+", type=int, help="Limit Level2 capture to these actor ranks")
            cli.add_argument("--link-reference", "--link-ceilings", type=Path, help="Scoped reference trace observations")
            cli.add_argument("--trace-scope", type=Path, help="Scope manifest for an imported --trace")
        else:
            cli.add_argument("--workload", required=True, type=Path)
            cli.add_argument("--confirm-workload", type=Path)
            cli.add_argument("--context", type=int, default=2048)
            cli.add_argument("--request-timeout", type=int, default=120)
            cli.add_argument("--concurrency", type=int, default=16)
            cli.add_argument("--ttft-ms", type=float, default=0)
            cli.add_argument("--e2e-ms", type=float, default=0)
            cli.add_argument("--workflow-ms", type=float, default=0, help="P99 workflow duration SLO in ms")
            cli.add_argument("--min-slo-fraction", type=float, default=0,
                             help="Minimum fraction of requests meeting both TTFT and E2E SLOs")
            cli.add_argument("--min-output-match", type=float, default=1)
            cli.add_argument("--tail-regression", type=float, default=.10)
            cli.add_argument("--ngram", action="store_true")
    args = parser.parse_args()
    args.hbm_cap_source = None
    if getattr(args, "link_reference", None) and not args.trace_scope:
        parser.error("--link-reference requires --trace-scope")
    if getattr(args, "trace_scope", None) and not args.trace:
        parser.error("--trace-scope requires --trace")
    args.link_reference_data = (json.loads(args.link_reference.read_text(encoding="utf-8"))
                                if getattr(args, "link_reference", None) else None)
    args.trace_scope_data = (json.loads(args.trace_scope.read_text(encoding="utf-8"))
                             if getattr(args, "trace_scope", None) else None)
    devices = args.devices.split(",")
    if len(set(devices)) != len(devices) or any(not item.isdecimal() or str(int(item)) != item for item in devices):
        parser.error("devices must be distinct nonnegative IDs")
    if args.mode == "train" and args.memory_objective == "hbm" and not args.hbm_cap_gib:
        # No explicit cap: derive one from the measured per-device HBM capacity
        # of the detected chip family instead of any hardcoded generation.
        from rsi.plugins.hardware import chips
        from rsi.plugins.hardware.base import backend as hardware_backend
        try:
            details, _, _ = hardware_backend().discover_devices([int(item) for item in devices])
            capacities = [info.get("hbm_capacity_gib") for info in details.values()]
            if not capacities or not all(capacities):
                raise ValueError("incomplete HBM capacity report")
            args.hbm_cap_gib = chips.suggested_hbm_cap_gib(min(capacities))
            args.hbm_cap_source = {"capacity_gib": min(capacities), "margin": 0.85,
                                   "families": sorted({info.get("chip_family") or "unknown"
                                                       for info in details.values()})}
        except (ValueError, OSError) as error:
            parser.error(f"--memory-objective hbm needs an explicit --hbm-cap-gib: {error}")
    if (min(args.width, args.repeats, args.confirms, args.timeout) < 1 or args.generations < 0
            or not 0 <= args.seed < 2**64 - 1
            or any(not 0 <= v < 1 for v in (args.work_tolerance, args.throughput_tradeoff, args.min_gain))):
        parser.error("invalid budget or fitness threshold")
    if args.mode == "train" and (args.steps < 2 or args.response < 1 or args.val_samples < 0 or args.kernel_search < 0
                                 or args.profile_candidates < 0
                                 or Path(args.confirm_validation).name != args.confirm_validation
                                 or any(not 0 <= v < math.inf for v in
                                        (args.memory_gib, args.hbm_cap_gib, args.hbm_interval))
                                 or ((args.hbm_cap_gib or args.memory_objective == "hbm") and not args.hbm_interval)
                                 or (args.profile_ranks and (min(args.profile_ranks) < 0
                                                            or max(args.profile_ranks) >= len(devices)))
                                 or not 0 <= args.accuracy_tolerance <= 1):
        parser.error("invalid training workload or guardrails")
    if getattr(args, "paired", False) and (
        not args.candidate_config or args.repeats < 2 or args.steps < 4 or args.seed + args.repeats > 2**64
        or args.profile_baseline or args.profile_final or args.profile_candidates or args.kernel_search
        or args.kernel_report or args.trace
    ):
        parser.error("--paired requires a candidate, at least two pairs and four steps with profiling disabled")
    if getattr(args, "placement_search", None) and (
        args.paired or args.candidate_config or args.repeats < 2 or args.steps < 4
        or args.seed + args.repeats > 2**64 or min(args.placement_cores) < 0
        or args.profile_baseline or args.profile_final or args.profile_candidates
        or args.kernel_search or args.kernel_report or args.trace
    ):
        parser.error("--placement-search requires at least two pairs and four steps, a fixed base config and no profiling")
    if args.mode == "infer" and (min(args.context, args.request_timeout, args.concurrency) < 1
                                 or not 0 <= args.min_output_match <= 1
                                 or not 0 <= args.min_slo_fraction <= 1
                                 or any(not 0 <= v < math.inf for v in
                                        (args.ttft_ms, args.e2e_ms, args.workflow_ms, args.tail_regression))):
        parser.error("invalid inference workload or SLO")
    import fcntl

    args.output.mkdir(parents=True, exist_ok=args.resume_run)
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("an experiment is already running in this output directory")
        run(args)


if __name__ == "__main__":
    main()
