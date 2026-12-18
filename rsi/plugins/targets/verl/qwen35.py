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
from rsi.sandbox import process as subprocess
import time

from rsi.core.identity import fingerprint
from rsi.record.io import write
from rsi.core.failures import classify_oom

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


def audit_config(baseline, candidate, config, allowed_fields=None, telemetry_env=None):
    before, after = flatten(baseline), flatten(candidate)
    fields = set(BASE) if allowed_fields is None else set(allowed_fields)
    if set(config) - fields:
        raise ValueError("Unexpected search dimensions")
    allowed = (set(BASE) if allowed_fields is None else set(config)) | {"trainer.default_local_dir",
                          "ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH"}
    for name, value in (telemetry_env or {}).items():
        field = "ray_kwargs.ray_init.runtime_env.env_vars." + name
        if name == "PYTHONPATH":
            parts = after.get(field, "").split(":")
            # CANN may move its own paths to the front when sourced again.
            # Only the two exact instrumenter roots may be added to the frozen path.
            valid = (all(parts.count(v) == 1 for v in value)
                     and parts.index(value[1]) == parts.index(value[0])+1
                     and ":".join(p for p in parts if p not in value) == before.get(field, ""))
        else:
            valid = after.get(field) == value
        if not valid:
            raise ValueError(f"Telemetry environment not propagated: {name}")
        allowed.add(field)
    # Hydra interpolations propagate options; allow only the expected values.
    aliases = {ROLLOUT + "standalone_gpu_memory_utilization": ROLLOUT + "gpu_memory_utilization"}
    if allowed_fields is not None and "actor_rollout_ref.actor.ppo_max_token_len_per_gpu" in config:
        for role in ("ref", "rollout"):
            aliases[f"actor_rollout_ref.{role}.log_prob_max_token_len_per_gpu"] = "actor_rollout_ref.actor.ppo_max_token_len_per_gpu"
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
    # Include implementation modules, not only compatibility entry points.
    return {"rsi_tree": tree_digest(Path(__file__).resolve().parents[3])}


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
    phases = {p: statistics.mean(r["timing_s/" + p] for r in steady)
              for p in ("gen", "update_actor", "old_log_prob", "ref")}
    for phase in ("reward", "critic", "weight_sync", "checkpoint", "data_transfer"):
        field = "timing_s/" + phase
        if all(field in r for r in steady):
            phases[phase] = statistics.mean(r[field] for r in steady)
    return {"status": "ok", "throughput": tokens / seconds / 16, "tokens": tokens,
            "reward": statistics.mean(r["critic/score/mean"] for r in steady),
            "hbm_gib": max(max(r["hbm_gib"].values()) for r in samples),
            "phases": phases}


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


def execute(stage, arm, config, timeout, snapshot, allowed_fields=None, configuration_validator=None, telemetry=False):
    import yaml
    directory = stage / arm
    directory.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    baseline_config = yaml.safe_load((stage / "baseline/resolved.yaml").read_text())
    base_values = BASE if allowed_fields is None else flatten(baseline_config)
    if set(config) - (set(BASE) if allowed_fields is None else set(allowed_fields)):
        raise ValueError("Unapproved launch override")
    command = ["bash", str(stage / "run-arm.sh"), str(stage), arm]
    for k, v in config.items():
        if v != base_values.get(k):
            prefix = "++" if k == ACTOR + "override_ddp_config.overlap_grad_reduce" else ""
            command.append(prefix + k + "=" + ("null" if v is None else str(v)))
    env = dict(os.environ, GEN_TP="8", RSI_SEARCH_TRIAL=str(directory))
    telemetry_env = None
    if telemetry:
        root = Path(__file__).resolve().parents[4]
        telemetry_paths = [str(root / "compat"), str(root)]
        inherited_paths = env.get("PYTHONPATH", "").split(":")
        env["PYTHONPATH"] = ":".join(telemetry_paths + [
            path for path in inherited_paths if path not in telemetry_paths
        ])
        env["RSI_STAGE_EVENTS"] = str(directory / "stage-events")
        extra = [v for v in env.get("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", "").split(",") if v]
        env["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"] = ",".join(dict.fromkeys(extra + ["RSI_STAGE_EVENTS", "PYTHONPATH"]))
        telemetry_env = {"RSI_STAGE_EVENTS": env["RSI_STAGE_EVENTS"],
                         "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY": env["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"],
                         "PYTHONPATH": telemetry_paths}
        if telemetry in ("light", "paired"):
            env["RSI_TELEMETRY_MODE"] = "light"
            telemetry_env["RSI_TELEMETRY_MODE"] = "light"
            if telemetry == "paired":
                env["RSI_PROMPT_RECEIPTS"] = "1"
                telemetry_env["RSI_PROMPT_RECEIPTS"] = "1"
            extra.extend(name for name in telemetry_env if name.startswith("RSI_"))
            env["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"] = ",".join(dict.fromkeys(extra + ["PYTHONPATH"]))
            telemetry_env["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"] = env["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"]
        for name in sorted(telemetry_env.keys() - {"PYTHONPATH"}):
            command.append("++ray_kwargs.ray_init.runtime_env.env_vars." + name + "=" + json.dumps(env[name]))
    if code_snapshot(stage) != snapshot:
        raise RuntimeError("Frozen source fingerprint changed")
    with (directory / "compose-audit.log").open("w") as log:
        subprocess.run(command, env=env | {"RSI_Q35_COMPOSE_ONLY": "1"}, stdout=log,
                       stderr=subprocess.STDOUT, timeout=min(timeout, 120), check=True)
    resolved = yaml.safe_load((directory / "resolved.yaml").read_text())
    changes = audit_config(baseline_config, resolved, config, allowed_fields, telemetry_env)
    if configuration_validator is not None:
        configuration_validator(resolved)
    write(directory / "constraint-audit.json", changes)
    from rsi.plugins.hardware.memory import sample_hbm
    status = None
    with (directory / "run.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            with sample_hbm(",".join(map(str, range(16))), 2,
                            trace_path=directory / "hbm-trace.jsonl" if telemetry else None) as memory:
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
    stage_data = {}
    if telemetry:
        from rsi.analyze.stage_memory import collect, STAGES
        try:
            report = collect(directory, range(16))
        except (ValueError, KeyError, OSError) as error:
            report = {"stage_hbm_gib": {}, "failures": [], "missing_stages": list(STAGES),
                      "telemetry_error": str(error)}
        write(directory / "stage-memory.json", report)
        stage_data = {"stage_hbm_gib": report["stage_hbm_gib"],
                      "stage_failures": report["failures"], "missing_stages": report["missing_stages"],
                      "rollout_scheduler": report.get("rollout_scheduler", {}),
                      "actor_microbatch": report.get("actor_microbatch", {}),
                      "prompt_batches": report.get("prompt_batches", []),
                      "worker_trace": report.get("worker_trace"),
                      "measurement_only": telemetry is True}
    elapsed = time.monotonic() - start
    if code_snapshot(stage) != snapshot:
        raise RuntimeError("Frozen source fingerprint changed during experiment")
    text = (directory / "run.log").read_text(errors="replace")
    if status is None and code:
        status = "oom" if any(s in text for s in ("out of memory", "Out of memory", "207001")) else "error"
    if status:
        return {"status": status, "elapsed_seconds": elapsed, "exit_code": code,
                **stage_data,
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
            **stage_data,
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
