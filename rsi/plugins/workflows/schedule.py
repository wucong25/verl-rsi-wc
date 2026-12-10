"""Benchmark and evolve fixed-work verl topologies."""

import argparse
import concurrent.futures
import json
import math
import random
import statistics
from pathlib import Path

from rsi.plugins.workflows.population import trial
from rsi.record.io import write as write_json
from rsi.runtime.ppo_kernel import GENOMES


def mutations(parent, size):
    settings = dict(zip(parent[::2], parent[1::2]))
    changes = [
        {"--micro": str(value)} for value in (1, 2, 4)
    ] + [
        {"--pp": str(pp), "--tp": str(tp), "--vpp": "0",
         "--pipeline-group": "0", "--pipeline-overlap": "default"}
        for pp, tp in ((1, 4), (2, 2), (2, 1), (4, 1))
    ] + [
        {"--pp": "2", "--tp": "2", "--vpp": "2", "--pipeline-group": str(group),
         "--pipeline-overlap": overlap}
        for group, overlap in ((0, "default"), (2, "off"), (4, "off"), (4, "steady"), (4, "all"))
    ] + [
        {"--pipeline-group": str(group)} for group in (0, 2, 4)
    ] + [
        {"--pipeline-overlap": overlap} for overlap in ("default", "off", "steady", "all")
    ] + [
        {"--mode": mode, "--rollout-devices": "0"} for mode in ("sync", "colocate_async")
    ] + [
        {"--rollout-devices": str(count), "--mode": "sync"} for count in range(4, size - 3, 4)
    ] + [
        {"--rollout-tp": str(value)} for value in (2, 4)
    ]
    defaults = {"--micro": "1", "--pp": "1", "--tp": "4", "--vpp": "0", "--mode": "sync",
                "--pipeline-group": "0", "--pipeline-overlap": "default",
                "--rollout-devices": "0", "--rollout-tp": "4"}
    for update in changes:
        candidate = {**defaults, **settings, **update}
        split = int(candidate["--rollout-devices"])
        train = size - split
        group = int(candidate["--pipeline-group"])
        if (group or candidate["--pipeline-overlap"] != "default") and candidate["--vpp"] == "0":
            continue
        if group and group < int(candidate["--pp"]):
            continue
        if train % (int(candidate["--pp"]) * int(candidate["--tp"])):
            continue
        if (split or size) % int(candidate["--rollout-tp"]):
            continue
        yield tuple(token for key, value in sorted(candidate.items())
                    if value != defaults[key] for token in (key, value))


def fitness(results, baseline, tolerance, work_tolerance=None, accuracy_floor=0):
    reference = statistics.mean(row["score"] for row in baseline)
    scores = {}
    for name, runs in results.items():
        if not runs or any("score" not in row for row in runs):
            continue
        threshold = max(reference - tolerance, accuracy_floor)
        if statistics.mean(row["score"] for row in runs) < threshold:
            continue
        if work_tolerance is not None:
            groups = {row["devices"] for row in baseline}
            by_group = {group: statistics.median(
                sum(step["tokens"] for step in row["steps"].values())
                for row in baseline if row["devices"] == group
            ) for group in groups}
            if any(abs(sum(step["tokens"] for step in row["steps"].values()) / by_group[row["devices"]] - 1)
                   > work_tolerance for row in runs):
                continue
            speeds = {group: statistics.median(row["median_throughput"] for row in baseline
                                               if row["devices"] == group) for group in groups}
            scores[name] = statistics.median(row["median_throughput"] / speeds[row["devices"]] for row in runs)
        else:
            scores[name] = statistics.median(row["median_throughput"] for row in runs)
    return dict(sorted(scores.items(), key=lambda item: (-item[1], item[0])))


def run(args):
    groups = args.groups or [args.devices]
    cards = [[int(device) for device in group.split(",")] for group in groups]
    devices = [device for group in cards for device in group]
    if min(devices) < 0 or len(set(devices)) != len(devices) or len({len(group) for group in cards}) != 1:
        raise ValueError("device groups must be disjoint and equally sized")
    size = len(cards[0])
    if args.evolve_rounds:
        return evolve(args, groups, size)
    candidates = {
        "baseline": [],
        "microbatch-2": ["--micro", "2"],
        "pipeline-2": ["--pp", "2", "--tp", "2"],
        "interleaved-2": ["--pp", "2", "--tp", "2", "--vpp", "2"],
        "interleaved-group-4": ["--pp", "2", "--tp", "2", "--vpp", "2", "--pipeline-group", "4"],
        "interleaved-overlap": ["--pp", "2", "--tp", "2", "--vpp", "2",
                                "--pipeline-group", "4", "--pipeline-overlap", "steady"],
        "colocate-async": ["--mode", "colocate_async"],
        "ratio-clip": ["--ratio-clip"],
    }
    if getattr(args, "kernel_report", None):
        genome = kernel_candidate(args.kernel_report)
        candidates[f"kernel-{genome}"] = ["--policy-kernel", genome]
    for rollout_devices in range(4, size - 3, 4):
        candidates[f"separate-{size-rollout_devices}-{rollout_devices}"] = [
            "--rollout-devices", str(rollout_devices),
        ]
    if args.candidate:
        unknown = set(args.candidate) - candidates.keys()
        if unknown:
            raise ValueError(f"unknown candidates {sorted(unknown)}; available: {sorted(candidates)}")
        candidates = {"baseline": candidates["baseline"], **{
            name: candidates[name] for name in args.candidate
        }}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "experiment.json", {
        "groups": groups, "steps": args.steps, "repetitions": args.repetitions,
        "launch_args": args.launch_arg, "candidates": candidates, "workload_seed": args.workload_seed,
    })
    results = {name: [] for name in candidates}
    rng = random.Random(42)
    order = list(candidates)
    rng.shuffle(order)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as executor:
        for repetition in range(args.repetitions):
            assigned = groups[repetition % len(groups):] + groups[:repetition % len(groups)]
            for start in range(0, len(order), len(groups)):
                batch = order[start:start + len(groups)]
                futures = {
                    executor.submit(measure, args, name, repetition, group, candidates[name]): name
                    for group, name in zip(assigned, batch)
                }
                for future in concurrent.futures.as_completed(futures):
                    results[futures[future]].append(future.result())
                    write_json(args.output / "measurements.json", results)
    successful = {name: runs for name, runs in results.items() if all("score" in r for r in runs)}
    if "baseline" not in successful:
        raise RuntimeError("The fixed-work baseline did not qualify")
    write_json(args.output / "ranking.json", fitness(results, successful["baseline"], args.accuracy_tolerance))


def kernel_candidate(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    genome = report.get("selected")
    if (report.get("device") != "npu" or genome not in GENOMES
            or report.get("launch_args") != ["--policy-kernel", genome]):
        raise ValueError("the report must contain an Ascend kernel search winner")
    return genome


def benchmark_round(config, groups, candidates, executor, rng):
    path = config.output / "measurements.json"
    results = {name: {} for name in candidates}
    order = list(candidates)
    rng.shuffle(order)
    repetitions = math.ceil(config.repetitions / len(groups)) * len(groups)
    if getattr(config, "resume_run", False) and path.exists():
        for name, rows in json.loads(path.read_text(encoding="utf-8")).items():
            for row in rows:
                # Single-repetition rounds produced before sample IDs are unambiguous.
                index = row.get("repetition", 0 if repetitions == 1 else None)
                if index is not None and ("score" in row or config.replay_completed):
                    results[name][index] = row
    for repetition in range(repetitions):
        # Each candidate visits each group once per cycle of repetitions.
        for start in range(0, len(order), len(groups)):
            futures = {}
            for index, name in enumerate(order[start:start + len(groups)]):
                group = groups[(start + index + repetition) % len(groups)]
                previous = results[name].get(repetition)
                if previous is not None:
                    if previous["devices"] != group:
                        raise ValueError(f"{path}: recorded device group for {name} has changed")
                    continue
                futures[executor.submit(measure, config, name, repetition, group, candidates[name])] = name
            for future in concurrent.futures.as_completed(futures):
                results[futures[future]][repetition] = {"repetition": repetition, **future.result()}
                write_json(path, {name: list(rows.values()) for name, rows in results.items()})
    return {name: list(rows.values()) for name, rows in results.items()}


def bottleneck(runs):
    phases = {}
    for row in runs:
        for step in list(row["steps"].values())[1:]:
            for name, seconds in step.get("timings_seconds", {}).items():
                phases.setdefault(name, []).append(seconds)
    preferred = {
        "gen": ("--rollout-devices", "--mode", "--rollout-tp"),
        "update_weights": ("--rollout-devices", "--mode", "--rollout-tp", "--pp"),
        "update_actor": ("--micro", "--pipeline-group", "--pipeline-overlap", "--vpp", "--pp"),
        "ref": ("--micro", "--pp", "--tp"),
        "old_log_prob": ("--micro", "--pp", "--tp"),
    }
    if available := preferred.keys() & phases.keys():
        phase = max(sorted(available), key=lambda name: statistics.median(phases[name]))
        return phase, preferred[phase]
    return None, ()


def evolve(args, groups, size):
    from rsi.sandbox.locks import exclusive

    if args.candidate:
        raise ValueError("choose named candidates or enable evolution")
    if any(token.split("=")[0] in {
        "--mode", "--rollout-devices", "--rollout-tp", "--tp", "--pp", "--vpp", "--micro", "--ep",
        "--pipeline-group", "--pipeline-overlap", "--policy-kernel", "--ratio-clip",
        "--validation", "--evaluate", "--resume", "--exploit", "--devices", "--output", "--steps",
    } or (not token.startswith("--") and "=" in token and
          token.split("=")[0].lstrip("+").startswith(("trainer.", "actor_rollout_ref.", "data.val_files")))
           for token in args.launch_arg):
        raise ValueError("launch arguments cannot override the topology or measured trainer workload")

    kernel = kernel_candidate(args.kernel_report) if getattr(args, "kernel_report", None) else None
    resume = getattr(args, "resume_run", False)
    args.output.mkdir(parents=True, exist_ok=resume)
    manifest = {
        "data": str(args.data.resolve()), "groups": groups, "steps": args.steps,
        "repetitions": args.repetitions, "rounds": args.evolve_rounds, "width": args.width,
        "seed": args.seed, "min_gain": args.min_gain, "work_tolerance": args.work_tolerance,
        "accuracy_tolerance": args.accuracy_tolerance, "launch_args": args.launch_arg,
        "kernel": kernel, "workload_seed": getattr(args, "workload_seed", 42),
    }
    with exclusive(args.output / ".lock"):
        validate_record(args.output / "experiment.json", manifest)
        evolve_rounds(args, groups, size, kernel)


def validate_record(path, record):
    normalized = json.loads(json.dumps(record))
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != normalized:
            raise ValueError(f"{path}: run configuration changed")
    else:
        write_json(path, record)


def evolve_rounds(args, groups, size, kernel):
    rng = random.Random(args.seed)
    parent = ()
    seen = {parent}
    archive = []
    search_path = args.output / "search.json"
    previous_rounds = set()
    if getattr(args, "resume_run", False) and search_path.exists():
        previous_rounds = {row["round"] for row in json.loads(search_path.read_text(encoding="utf-8"))}
    initial_accuracy = None
    phase, preferred = None, ()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as executor:
        for number in range(1, args.evolve_rounds + 1):
            topology = tuple(token for key, value in zip(parent[::2], parent[1::2])
                             if key != "--policy-kernel" for token in (key, value))
            policy = parent[parent.index("--policy-kernel"):] if "--policy-kernel" in parent else ()
            options = sorted({option + policy for option in mutations(topology, size)} - seen)
            rng.shuffle(options)
            parent_settings = dict(zip(parent[::2], parent[1::2]))

            def focus(option):
                settings = dict(zip(option[::2], option[1::2]))
                return not any(settings.get(key) != parent_settings.get(key) for key in preferred)

            options.sort(key=focus)
            if kernel and not policy and (*topology, "--policy-kernel", kernel) not in seen:
                options.insert(0, (*topology, "--policy-kernel", kernel))
            candidates = {"incumbent": parent, **{
                f"candidate-{i:02d}": option for i, option in enumerate(options[:args.width], start=1)
            }}
            if len(candidates) == 1:
                break
            seen.update(candidates.values())
            config = argparse.Namespace(**vars(args))
            config.output = args.output / f"round-{number:03d}"
            config.replay_completed = number in previous_rounds
            config.output.mkdir(exist_ok=getattr(args, "resume_run", False))
            validate_record(config.output / "proposals.json", candidates)
            results = benchmark_round(config, groups, candidates, executor, rng)
            baseline = results["incumbent"]
            if any("score" not in row for row in baseline):
                raise RuntimeError(f"Incumbent failed during round {number}. See {config.output}")
            if initial_accuracy is None:
                initial_accuracy = statistics.mean(row["score"] for row in baseline)
            scores = fitness(results, baseline, args.accuracy_tolerance, args.work_tolerance,
                             initial_accuracy - args.accuracy_tolerance)
            winner = next(iter(scores), None)
            if winner and scores[winner] >= 1 + args.min_gain:
                parent = candidates[winner]
            archive.append({"round": number, "relative_throughput": scores,
                            "selected_launch_args": parent, "initial_accuracy": initial_accuracy,
                            "focus_phase": phase})
            selected = winner if winner and parent == candidates[winner] else "incumbent"
            phase, preferred = bottleneck(results[selected])
            write_json(search_path, archive)
        if parent:
            config = argparse.Namespace(**vars(args))
            config.output = args.output / "confirmation"
            config.replay_completed = (args.output / "selection.json").exists()
            config.output.mkdir(exist_ok=getattr(args, "resume_run", False))
            validate_record(config.output / "proposals.json", {"baseline": (), "challenger": parent})
            evidence = benchmark_round(config, groups, {"baseline": (), "challenger": parent}, executor, rng)
            if any("score" not in row for row in evidence["baseline"]):
                raise RuntimeError(f"Confirmation baseline failed. See {config.output}")
            confirmed = fitness(evidence, evidence["baseline"], args.accuracy_tolerance, args.work_tolerance)
        else:
            confirmed = {"baseline": 1.0}
    accepted = bool(parent) and confirmed.get("challenger", 0) >= 1 + args.min_gain
    write_json(args.output / "selection.json", {
        "proposed_launch_args": parent, "selected_launch_args": parent if accepted else (),
        "confirmed_relative_throughput": confirmed,
    })


def measure(args, name, repetition, devices, candidate):
    directory = args.output / name / f"rep-{repetition}"
    attempt = 2
    while directory.exists():
        directory = args.output / name / f"rep-{repetition}-attempt-{attempt}"
        attempt += 1
    try:
        record = trial(
            directory, args.data, devices, args.steps,
            {"lr": 1e-6, "kl": 0.001, "clip": 0.2, "normalize": True},
            timeout=args.timeout, extra=[*args.launch_arg, f"data.seed={args.workload_seed}", *candidate], save=False,
        )
        steps = {}
        kernel_active = False
        peaks = {"allocated": [], "reserved": []}
        with (directory / "metrics.jsonl").open(encoding="utf-8") as metrics:
            for line in metrics:
                row = json.loads(line)
                data = row["data"]
                kernel_active |= data.get("actor/rsi_policy_kernel_active", 0) > 0
                for kind, samples in peaks.items():
                    metric = f"perf/max_memory_{kind}_gb"
                    value = data.get(f"actor/{metric}", data.get(metric))
                    if value is not None and math.isfinite(value) and value > 0:
                        samples.append(value)
                if "perf/throughput" in data:
                    steps[row["step"]] = {
                        "tokens_per_second_per_npu": data["perf/throughput"],
                        "tokens": data["perf/total_num_tokens"],
                        "step_seconds": data["perf/time_per_step"],
                        "timings_seconds": {key.removeprefix("timing_s/"): value
                                            for key, value in data.items() if key.startswith("timing_s/")},
                    }
        if sorted(steps) != list(range(1, args.steps + 1)) or len(record["throughput"]) != args.steps:
            raise ValueError("Missing complete throughput samples")
        if "--policy-kernel" in candidate and not kernel_active:
            raise ValueError("Selected policy kernel never ran on the workload")
        return {
            "devices": devices, "score": record["score"],
            "median_throughput": statistics.median(record["throughput"][1:]),
            "elapsed_seconds": record["elapsed_seconds"],
            "actor_allocator_peak_gib": {kind: max(samples) for kind, samples in peaks.items() if samples},
            "kernel_active": kernel_active,
            "steps": steps,
        }
    except (OSError, ValueError, RuntimeError) as error:
        return {"devices": devices, "error": str(error)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    cli.add_argument("--groups", nargs="+", help="Run candidates on disjoint device groups")
    cli.add_argument("--steps", type=int, default=3)
    cli.add_argument("--repetitions", type=int, default=2)
    cli.add_argument("--timeout", type=int, default=3600)
    cli.add_argument("--accuracy-tolerance", type=float, default=0.02)
    cli.add_argument("--launch-arg", action="append", default=[])
    cli.add_argument("--candidate", action="append", help="Limit search to the named candidates and baseline")
    cli.add_argument("--kernel-report", type=Path,
                     help="Include the winner of an Ascend PPO kernel search in the training benchmark")
    cli.add_argument("--evolve-rounds", type=int, default=0, help="Iteratively mutate the measured incumbent")
    cli.add_argument("--resume-run", action="store_true", help="Reuse successful runs in an existing evolution")
    cli.add_argument("--width", type=int, default=2, help="New topologies per round")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--workload-seed", type=int, default=42, help="Common training and validation sampling seed")
    cli.add_argument("--min-gain", type=float, default=0.03)
    cli.add_argument("--work-tolerance", type=float, default=0.1)
    args = cli.parse_args()
    if (args.steps < 2 or args.repetitions < 1 or args.timeout < 1 or args.evolve_rounds < 0 or args.width < 1
            or not 0 <= args.workload_seed < 2**64 or not math.isfinite(args.min_gain) or args.min_gain < 0
            or not 0 <= args.accuracy_tolerance <= 1 or not 0 <= args.work_tolerance < 1):
        cli.error("invalid search budget or fitness thresholds")
    if any(token.split("=")[0].lstrip("+~") == "data.seed" for token in args.launch_arg):
        cli.error("use --workload-seed to set the common data sampling seed")
    if args.resume_run and not args.evolve_rounds:
        cli.error("--resume-run requires --evolve-rounds")
    run(args)
