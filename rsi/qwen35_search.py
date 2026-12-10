"""Frozen Qwen3.5 workload adapter and resumable search-policy comparison.

Run inside the existing training container. A campaign is a single writer;
its lock prevents overlapping controllers. Existing run-arm.sh is unmodified.
"""

import argparse
from contextlib import contextmanager
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import signal
import statistics
import subprocess
import time

from .search_policy import Policy, eligible, fingerprint, summarize, write
from .search_policy_v2 import PolicyV2, SETTINGS, VERSION, classify_oom

ACTOR = "actor_rollout_ref.actor.megatron."
TRANSFORMER = ACTOR + "override_transformer_config."
ROLLOUT = "actor_rollout_ref.rollout."
BASE = {ACTOR + "param_offload": True, ROLLOUT + "gpu_memory_utilization": .6,
        TRANSFORMER + "recompute_method": "uniform", TRANSFORMER + "recompute_num_layers": 1,
        ROLLOUT + "tensor_model_parallel_size": 8}
POLICIES = ("random", "fixed", "rsi", "rsi-memory")


def candidates():
    # Precommitted factorial space, independent of observed performance values.
    # No batch, precision, sequence, reward, optimizer or algorithm mutations.
    result = []
    for offload, kv, recompute, tp in itertools.product(
            (True, False), (.6, .4), (("uniform", 1), ("block", 1), ("block", 12)), (8, 4)):
        config = dict(zip(BASE, (offload, kv, recompute[0], recompute[1], tp)))
        if config != BASE:
            result.append(config)
    # Fixed control: single-variable candidates before combinations; lexicographic ties.
    return sorted(result, key=lambda c: (sum(c[k] != BASE[k] for k in BASE), fingerprint(c)))


def flatten(value, prefix=""):
    result = {}
    for name, child in value.items():
        path = f"{prefix}.{name}" if prefix else str(name)
        if isinstance(child, dict):
            result.update(flatten(child, path))
        else:
            result[path] = child
    return result


def audit_config(baseline, candidate, config, allowed_fields=None):
    before, after = flatten(baseline), flatten(candidate)
    fields = set(BASE) if allowed_fields is None else set(allowed_fields)
    if set(config) - fields:
        raise ValueError("Unexpected search dimensions")
    allowed = (set(BASE) if allowed_fields is None else set(config)) | {"trainer.default_local_dir",
                          "ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH"}
    # Hydra interpolations propagate options; allow only the expected values.
    aliases = {ROLLOUT + "standalone_gpu_memory_utilization": ROLLOUT + "gpu_memory_utilization"}
    for prefix in ("actor_rollout_ref.ref.megatron.override_transformer_config.",):
        for field in ("recompute_method", "recompute_num_layers"):
            name = prefix + field
            if name in before and before[name] == BASE[TRANSFORMER + field]:
                aliases[name] = TRANSFORMER + field
    for alias, source in aliases.items():
        if alias in before and before[alias] == before.get(source):
            allowed.add(alias)
            if after.get(alias) != config.get(source, before.get(source)):
                raise ValueError(f"Unexpected alias value: {alias}")
    changed = {k: [before.get(k), after.get(k)] for k in before.keys() | after.keys()
               if before.get(k) != after.get(k)}
    if set(changed) - allowed:
        raise ValueError(f"Frozen fields changed: {sorted(set(changed) - allowed)}")
    if allowed_fields is None and set(config) != set(BASE):
        raise ValueError("Unexpected or missing search dimensions")
    for name, value in config.items():
        if after.get(name) != value:
            raise ValueError(f"Override did not take effect: {name}")
    return changed


def tree_digest(root):
    if not Path(root).is_dir():
        raise ValueError(f"Missing frozen source tree: {root}")
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix in (".py", ".yaml", ".yml", ".sh", ".json", ".toml"):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def code_snapshot(stage):
    return {str(p): tree_digest(p) for p in
            (Path("/verl/verl"), Path("/verl/examples/grpo_trainer"), Path("/vllm/vllm"), stage / "mindspeed-bridge")}


def search_snapshot():
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("search_policy.py", "search_policy_v2.py", "qwen35_search.py")}


def read_result(directory):
    rows = {}
    for line in (directory / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "perf/total_num_tokens" in row["data"]:
            rows[int(row["step"])] = row["data"]
    if set(rows) != {1, 2, 3, 4}:
        raise ValueError(f"Incomplete four-step measurement: {sorted(rows)}")
    steady = [rows[2], rows[3]]
    tokens = sum(r["perf/total_num_tokens"] for r in steady)
    seconds = sum(r["perf/time_per_step"] for r in steady)
    samples = [json.loads(line) for line in (directory / "hbm.jsonl").read_text().splitlines()]
    if len(samples) < 2 or any(len(r["hbm_gib"]) != 16 for r in samples):
        raise ValueError("Incomplete physical memory measurements")
    return {"status": "ok", "throughput": tokens / seconds / 16, "tokens": tokens,
            "reward": statistics.mean(r["critic/score/mean"] for r in steady),
            "hbm_gib": max(max(r["hbm_gib"].values()) for r in samples),
            "phases": {p: statistics.mean(r["timing_s/" + p] for r in steady)
                       for p in ("gen", "update_actor", "old_log_prob", "ref")}}


def stop_group(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def cleanup_trial(marker):
    """Kill only detached descendants bearing this trial's unique environment tag."""
    tag = ("RSI_SEARCH_TRIAL=" + marker).encode()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for path in Path("/proc").glob("[0-9]*/environ"):
            try:
                if tag in path.read_bytes().split(b"\0"):
                    os.kill(int(path.parent.name), sig)
            except (ProcessLookupError, FileNotFoundError, PermissionError):
                pass
        if sig == signal.SIGTERM:
            time.sleep(2)


def execute(stage, arm, config, timeout, snapshot, allowed_fields=None, configuration_validator=None):
    import yaml
    directory = stage / arm
    directory.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    baseline_config = yaml.safe_load((stage / "baseline/resolved.yaml").read_text())
    base_values = BASE if allowed_fields is None else flatten(baseline_config)
    if set(config) - (set(BASE) if allowed_fields is None else set(allowed_fields)):
        raise ValueError("Unapproved launch override")
    command = ["bash", str(stage / "run-arm.sh"), str(stage), arm]
    command += [k + "=" + ("null" if v is None else str(v)) for k, v in config.items() if v != base_values.get(k)]
    env = dict(os.environ, GEN_TP="8", RSI_SEARCH_TRIAL=str(directory))
    if code_snapshot(stage) != snapshot:
        raise RuntimeError("Frozen source fingerprint changed")
    with (directory / "compose-audit.log").open("w") as log:
        subprocess.run(command, env=env | {"RSI_Q35_COMPOSE_ONLY": "1"}, stdout=log,
                       stderr=subprocess.STDOUT, timeout=min(timeout, 120), check=True)
    resolved = yaml.safe_load((directory / "resolved.yaml").read_text())
    changes = audit_config(baseline_config, resolved, config, allowed_fields)
    if configuration_validator is not None:
        configuration_validator(resolved)
    write(directory / "constraint-audit.json", changes)
    from .memory import sample_hbm
    status = None
    with (directory / "run.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            with sample_hbm(",".join(map(str, range(16))), 2) as memory:
                try:
                    code = process.wait(timeout=max(1, timeout - (time.monotonic() - start)))
                except subprocess.TimeoutExpired:
                    status = "timeout"
                    stop_group(process)
                    code = -1
        finally:
            stop_group(process)
            cleanup_trial(str(directory))
    # Preserve the physical sampler summary without manufacturing raw samples.
    write(directory / "memory-summary.json", memory)
    elapsed = time.monotonic() - start
    if code_snapshot(stage) != snapshot:
        raise RuntimeError("Frozen source fingerprint changed during experiment")
    text = (directory / "run.log").read_text(errors="replace")
    if status is None and code:
        status = "oom" if any(s in text for s in ("out of memory", "Out of memory", "207001")) else "error"
    if status:
        return {"status": status, "elapsed_seconds": elapsed, "exit_code": code,
                "hbm_gib": max(memory["peak_gib_per_device"].values(), default=0),
                **(classify_oom(text) if status == "oom" else {})}
    if memory.get("error") or memory["samples"] < 2 or len(memory["peak_gib_per_device"]) != 16:
        return {"status": "invalid_measurement", "elapsed_seconds": elapsed, "memory": memory}
    # read_result also accepts historical per-sample records; current summary is
    # handled directly without manufacturing samples.
    rows = {}
    for line in (directory / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "perf/total_num_tokens" in row["data"]:
            rows[int(row["step"])] = row["data"]
    if set(rows) != {1, 2, 3, 4}:
        return {"status": "invalid_measurement", "elapsed_seconds": elapsed}
    steady = [rows[2], rows[3]]
    tokens = sum(r["perf/total_num_tokens"] for r in steady)
    seconds = sum(r["perf/time_per_step"] for r in steady)
    return {"status": "ok", "elapsed_seconds": elapsed, "throughput": tokens / seconds / 16,
            "tokens": tokens, "reward": statistics.mean(r["critic/score/mean"] for r in steady),
            "hbm_gib": max(memory["peak_gib_per_device"].values()),
            "phases": {p: statistics.mean(r["timing_s/" + p] for r in steady)
                       for p in ("gen", "update_actor", "old_log_prob", "ref")}}


@contextmanager
def exclusive(path):
    import fcntl
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def campaign(args):
    stage, output = args.stage.resolve(), args.output.resolve()
    if not output.is_relative_to(stage):
        raise ValueError("Campaign directory must be under the existing stage")
    output.mkdir(parents=True, exist_ok=True)
    with exclusive(output / "controller.lock"):
        baseline = read_result(stage / "baseline")
        task = json.loads(args.experience.read_text())["task"]
        memories = json.loads(args.experience.read_text())["observations"]
        protocol = {"version": 1, "seed": args.seed, "trials": args.trials,
                    "timeout": args.timeout, "device_seconds_cap": args.trials * args.timeout * 16,
                    "policies": POLICIES, "space": candidates(), "task": task,
                    "experience_sha256": hashlib.sha256(args.experience.read_bytes()).hexdigest(),
                    "code": code_snapshot(stage), "search_code": search_snapshot(), "baseline": baseline,
                    "note": "Equal trial and device-time ceilings, not equal realized consumption. Warm history cost excluded and disclosed."}
        policy_version = getattr(args, "policy_version", "v1")
        if policy_version == "v2":
            protocol.update(version=2, policy_version=VERSION, policy_settings=SETTINGS)
        protocol_path = output / "protocol.json"
        if protocol_path.exists():
            previous = json.loads(protocol_path.read_text())
            proposed = json.loads(json.dumps(protocol))
            if previous != proposed:
                mutable = {"trials", "device_seconds_cap"}
                same = ({k: v for k, v in previous.items() if k not in mutable}
                        == {k: v for k, v in proposed.items() if k not in mutable})
                completion = output / "complete.json"
                finished = json.loads(completion.read_text()) if completion.exists() else {}
                if not (getattr(args, "extend_budget", False) and same
                        and proposed["trials"] > previous["trials"]
                        and finished.get("complete") is True and finished.get("source_unchanged") is True
                        and finished.get("search_unchanged") is True):
                    raise ValueError("Resume protocol differs; only explicit budget extension of a completed campaign is allowed")
                write(output / "budget-amendments" / f"{previous['trials']}-to-{proposed['trials']}.json",
                      {"before": previous, "after": proposed, "reason": args.budget_reason,
                       "timestamp": time.time(), "reuse": "Completed measurements remain charged; all policies receive the same extension"})
                completion.unlink()
        write(protocol_path, protocol)
        if policy_version == "v2":
            history_path = output / "experience-input.json"
            if history_path.exists():
                if hashlib.sha256(history_path.read_bytes()).hexdigest() != protocol["experience_sha256"]:
                    raise ValueError("Frozen input experience changed")
            else:
                history_path.write_bytes(args.experience.read_bytes())
        reference_path = output / "reference.json"
        if reference_path.exists():
            baseline = json.loads(reference_path.read_text())
        else:
            reference = execute(stage, str((output / "reference").relative_to(stage)), BASE,
                                args.timeout, protocol["code"])
            if reference["status"] != "ok":
                write(output / "reference-failure.json", reference)
                raise RuntimeError("Fresh common baseline failed; campaign not started")
            baseline = reference
            write(reference_path, baseline)
        results = {p: [] for p in POLICIES}
        policy_class = PolicyV2 if policy_version == "v2" else Policy
        engines = {p: policy_class(p, candidates(), BASE, task, args.seed, memories) for p in POLICIES}
        stopped = set()
        order = list(POLICIES)
        random.Random(args.seed).shuffle(order)
        # Round-robin policies avoid assigning all time drift to one strategy.
        for iteration in range(args.trials):
            for mode in order[iteration % 4:] + order[:iteration % 4]:
                if mode in stopped:
                    continue
                if search_snapshot() != protocol["search_code"]:
                    raise RuntimeError("Search implementation changed during campaign")
                engine = engines[mode]
                config, ranking = engine.propose(baseline)
                if config is None:
                    write(output / mode / "exhausted.json", {"reason": "no admissible untried candidate",
                          "observations": len(results[mode]), "ranking": ranking})
                    stopped.add(mode)
                    continue
                directory = output / mode / f"trial-{iteration + 1:03d}"
                record_path = directory / "observation.json"
                if record_path.exists():
                    record = json.loads(record_path.read_text())
                    if record["config"] != config:
                        raise ValueError("Resume proposal mismatch")
                else:
                    if directory.exists():
                        raise RuntimeError(f"Interrupted trial requires accounting/cleanup before resume: {directory}")
                    write(output / mode / f"proposal-{iteration + 1:03d}.json", ranking)
                    remaining = args.trials * args.timeout - sum(r["result"]["elapsed_seconds"] for r in results[mode])
                    if remaining <= 0:
                        continue
                    print(f"START {mode} {iteration + 1} {json.dumps(config)}", flush=True)
                    started = time.monotonic()
                    try:
                        result = execute(stage, str(directory.relative_to(stage)), config,
                                         min(args.timeout, remaining), protocol["code"])
                    except (ValueError, subprocess.SubprocessError) as error:
                        result = {"status": "invalid_config", "error": str(error),
                                  "elapsed_seconds": time.monotonic() - started}
                    result["gain"] = (result["throughput"] / baseline["throughput"] - 1
                                      if eligible(result, baseline, 64) else -.25)
                    record = {"task": task, "config": config, "result": result,
                              "source": str(directory.relative_to(stage))}
                    write(record_path, record)
                    print(f"DONE {mode} {iteration + 1} {json.dumps(result)}", flush=True)
                engine.observe(config, record["result"])
                results[mode].append(record)
                write(output / "summary.json", {p: summarize(rows, baseline, 64, 16)
                                               for p, rows in results.items()})
                write(output / "experience-next.json", {"task": task, "observations": memories +
                      [r for rows in results.values() for r in rows]})
        write(output / "complete.json", {"complete": True, "source_unchanged": code_snapshot(stage) == protocol["code"],
                                         "search_unchanged": search_snapshot() == protocol["search_code"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experience", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--policy-version", choices=("v1", "v2"), default="v1",
                        help="v2 uses feasibility boundaries, interaction regression and cost-aware exploration; use a NEW campaign")
    parser.add_argument("--extend-budget", action="store_true",
                        help="Audited extension after the prior campaign finishes; no policy/space/seed changes")
    parser.add_argument("--budget-reason", default="Explicitly requested equal-budget extension")
    args = parser.parse_args()
    if args.trials < 1 or args.timeout < 120:
        parser.error("positive trials and timeout >=120 required")
    campaign(args)


if __name__ == "__main__":
    main()
