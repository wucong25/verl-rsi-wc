"""Run synchronous PBT generations with isolated verl processes."""

import argparse
import concurrent.futures
import json
import math
import os
import random
import shutil
import signal
import statistics
from rsi.sandbox import process as subprocess
import sys
import time
from pathlib import Path

from rsi.plugins.targets.verl.launch import ESTIMATORS

SCORE = "val-core/openai/gsm8k/{}/mean@1"


def metrics(log, step):
    with log.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    scores = [
        row["data"][SCORE.format(key)]
        for row in rows if row["step"] == step
        for key in ("acc", "reward") if SCORE.format(key) in row["data"]
    ]
    throughput = [row["data"].get("perf/throughput") for row in rows]
    if not scores or not 0 <= scores[-1] <= 1:
        raise ValueError(f"{log}: missing GSM8K validation score")
    return scores[-1], [value for value in throughput if value and math.isfinite(value) and value > 0]


def trial(directory, data, devices, step, parameters, donor=None, timeout=3600, extra=(), save=True,
          optimizer_state=False, continue_optimizer=False):
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / "train.log"
    cmd = [
        sys.executable, "-m", "rsi.launch", "--data", str(data), "--output", str(directory),
        "--devices", devices, "--steps", str(step),
        "actor_rollout_ref.actor.checkpoint.save_contents="
        + ("[model,optimizer,extra]" if optimizer_state else "[model]"),
    ]
    for key in ("lr", "kl", "clip"):
        cmd += [f"--{key}", str(parameters[key])]
    cmd += ["--normalize" if parameters["normalize"] else "--no-normalize"]
    if "estimator" in parameters:
        cmd += ["--estimator", parameters["estimator"]]
    if donor:
        cmd += ["--resume", str(donor)]
        if not continue_optimizer:
            cmd += ["--exploit"]
    if not save:
        cmd += ["trainer.save_freq=-1"]
    cmd += list(extra)
    env = os.environ.copy()
    # Sockets for independent HCCL jobs on the same host.
    offset = 100 * int(devices.split(",")[0])
    env["HCCL_HOST_SOCKET_PORT_RANGE"] = f"{50000+offset}-{50049+offset}"
    env["HCCL_NPU_SOCKET_PORT_RANGE"] = f"{53000+offset}-{53049+offset}"
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            cmd, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise RuntimeError(f"Trial exceeded {timeout} seconds. See {log}")
    if code:
        raise RuntimeError(f"Trial exited {code}. See {log}")
    result = completed_trial(directory, step, save, optimizer_state)
    result["elapsed_seconds"] = time.monotonic() - started
    return result


def completed_trial(directory, step, save=True, optimizer_state=False):
    checkpoint = directory / f"global_step_{step}"
    if save and (not (checkpoint / "actor").is_dir() or not (checkpoint / "data.pt").is_file()):
        raise ValueError(f"Incomplete checkpoint at {checkpoint}")
    if optimizer_state and not (checkpoint / "actor" / "optimizer").is_dir():
        raise ValueError(f"Missing optimizer checkpoint at {checkpoint}")
    score, throughput = metrics(directory / "metrics.jsonl", step)
    return {
        "score": score, "throughput": throughput,
        "checkpoint": str(checkpoint.resolve()) if save else None,
    }


def perturb(params, rng, estimators=()):
    bounds = {"lr": (1e-8, 1e-4), "kl": (1e-5, 0.1), "clip": (0.05, 0.4)}
    candidate = {}
    for key, (low, high) in bounds.items():
        candidate[key] = min(high, max(low, params[key] * rng.choice((0.8, 1.2))))
    candidate["normalize"] = params["normalize"] if rng.random() >= 0.25 else not params["normalize"]
    if estimators:
        candidate["estimator"] = rng.choice(estimators)
    elif "estimator" in params:
        candidate["estimator"] = params["estimator"]
    return candidate


def rank_trials(results, tolerance=0.0):
    best = max(result["score"] for result in results)

    def key(index):
        trial_result = results[index]
        speeds = trial_result["throughput"]
        speed = statistics.median(speeds) if speeds else 0
        score = trial_result["score"]
        if score >= best - tolerance:
            return (0, -speed, -score, index)
        return (1, -score, -speed, index)

    return sorted(range(len(results)), key=key)


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(args):
    from rsi.sandbox.locks import exclusive

    estimators = tuple(getattr(args, "estimators", ()))
    tolerance = getattr(args, "accuracy_tolerance", 0.0)
    groups = [tuple(int(device) for device in group.split(",")) for group in args.groups]
    devices = [device for group in groups for device in group]
    if (len(groups) < 2 or len(set(devices)) != len(devices)
            or len({len(group) for group in groups}) != 1
            or min(devices) < 0 or args.generations < 1 or args.interval < 1 or args.timeout < 1):
        raise ValueError("PBT needs at least two disjoint, equally sized device groups")
    if not 0 <= tolerance <= 1 or set(estimators) - set(ESTIMATORS):
        raise ValueError("invalid PBT accuracy tolerance or advantage estimator")
    if any(token.split("=")[0].lstrip("+") in {
        "--estimator", "--lr", "--kl", "--clip", "--normalize", "--no-normalize",
        "--validation", "--output", "--data", "--devices", "--steps", "--resume", "--exploit",
        "--evaluate", "--compose", "data.val_files", "algorithm.adv_estimator", "algorithm.norm_adv_by_std_in_grpo",
        "trainer.resume_mode", "trainer.resume_from_path", "trainer.save_freq", "trainer.total_training_steps",
        "trainer.val_only", "actor_rollout_ref.actor.checkpoint.save_contents",
        "actor_rollout_ref.actor.checkpoint.load_contents",
        "actor_rollout_ref.actor.optim.lr", "actor_rollout_ref.actor.kl_loss_coef",
        "actor_rollout_ref.actor.clip_ratio", "actor_rollout_ref.actor.clip_ratio_low",
        "actor_rollout_ref.actor.clip_ratio_high",
    } for token in args.launch_arg):
        raise ValueError("launch arguments cannot override PBT genes or the tuning split")
    bootstrap = None
    optimizer_state = getattr(args, "keep_elite_optimizer", False)
    estimated_gib = getattr(args, "checkpoint_gib", 0)
    if not math.isfinite(estimated_gib) or estimated_gib < 0 or getattr(args, "serial_retries", 0) < 0:
        raise ValueError("invalid checkpoint size estimate or retry budget")
    if args.bootstrap:
        bootstrap = json.loads(args.bootstrap.read_text(encoding="utf-8"))
        if not isinstance(bootstrap, list) or len(bootstrap) != len(groups):
            raise ValueError("provide a completed trial for each device group")
        sources = set()
        for founder in bootstrap:
            source = Path(founder["directory"]).resolve(strict=True)
            parameters = founder["parameters"]
            if (source in sources or parameters.keys() - {"lr", "kl", "clip", "normalize", "estimator"}
                    or {"lr", "kl", "clip", "normalize"} - parameters.keys()
                    or parameters.get("estimator", "grpo") not in ESTIMATORS
                    or type(parameters["normalize"]) is not bool
                    or any(not math.isfinite(parameters[key]) or parameters[key] <= 0
                           for key in ("lr", "kl", "clip"))):
                raise ValueError(f"{source}: invalid or duplicate founder")
            sources.add(source)
            founder["directory"] = str(source)
            completed_trial(source, args.interval, optimizer_state=optimizer_state)
    args.output.mkdir(parents=True, exist_ok=args.resume_run)
    manifest_path = args.output / "experiment.json"
    manifest = {
        "data": str(args.data.resolve()), "groups": args.groups, "seed": args.seed,
        "interval": args.interval, "launch_args": args.launch_arg, "bootstrap": bootstrap,
    }
    if estimators or tolerance:
        manifest.update(estimators=list(estimators), accuracy_tolerance=tolerance)
    if optimizer_state:
        manifest["keep_elite_optimizer"] = True
    with exclusive(args.output / ".lock"):
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("the existing experiment has a different configuration")
        else:
            write_json(manifest_path, manifest)
        generations(args, groups, bootstrap)


def generations(args, groups, bootstrap):
    rng = random.Random(args.seed)
    estimators = tuple(getattr(args, "estimators", ()))
    tolerance = getattr(args, "accuracy_tolerance", 0.0)
    optimizer_state = getattr(args, "keep_elite_optimizer", False)
    base = {"lr": 1e-6, "kl": 0.001, "clip": 0.2, "normalize": True}
    if estimators:
        base["estimator"] = estimators[0]
    if bootstrap:
        members = [{"parameters": founder["parameters"], "donor": None} for founder in bootstrap]
    else:
        members = [{"parameters": base if i == 0 else perturb(base, rng, estimators), "donor": None}
                   for i in range(len(groups))]
    for generation in range(1, args.generations + 1):
        step = args.interval * generation
        folder = args.output / f"generation-{generation:03d}"
        folder.mkdir(exist_ok=True)
        plan = folder / "plan.json"
        if plan.exists():
            if json.loads(plan.read_text(encoding="utf-8")) != members:
                raise ValueError(f"{plan}: inconsistent lineage")
        else:
            write_json(plan, members)
        if generation == 1 and bootstrap:
            results = [completed_trial(Path(founder["directory"]), step) for founder in bootstrap]
        else:
            results = run_generation(args, folder, groups, members, step, optimizer_state)
        ranking = rank_trials(results, tolerance)
        write_json(folder / "results.json", {"trials": results, "rank": ranking})
        write_json(args.output / "champion.json", {
            "generation": generation, "step": step, "trial": ranking[0],
            **results[ranking[0]], **members[ranking[0]],
        })
        for i in ranking[: (len(groups) + 1) // 2]:
            members[i]["donor"] = results[i]["checkpoint"]
            if optimizer_state:
                members[i]["continue_optimizer"] = True
        for i in ranking[(len(groups) + 1) // 2 :]:
            donor = rng.choice(ranking[: (len(groups) + 1) // 2])
            members[i] = {
                "parameters": perturb(members[donor]["parameters"], rng, estimators),
                "donor": results[donor]["checkpoint"],
            }


def run_generation(args, folder, groups, members, step, optimizer_state):
    def run(index):
        return run_member(
            folder / f"trial-{index:02d}", args.data, ",".join(map(str, groups[index])),
            step, members[index], args.timeout, args.launch_arg, optimizer_state,
        )

    def reserve(count):
        required = count * getattr(args, "checkpoint_gib", 0) * 1024**3
        if required and shutil.disk_usage(folder).free < required:
            raise RuntimeError(f"{folder} needs about {required / 1024**3:.1f} GiB free")

    pending = sum(not (folder / f"trial-{i:02d}" / "result.json").exists() for i in range(len(groups)))
    reserve(pending)
    results = [None] * len(groups)
    failed = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as executor:
        futures = {executor.submit(run, index): index for index in range(len(groups))}
        for future in concurrent.futures.as_completed(futures):
            index = futures[future]
            try:
                results[index] = future.result()
            except RuntimeError as error:
                failed[index] = error
    for index in sorted(failed):
        for _ in range(getattr(args, "serial_retries", 0)):
            reserve(1)
            try:
                results[index] = run(index)
            except RuntimeError as error:
                failed[index] = error
            else:
                del failed[index]
                break
    if failed:
        write_json(folder / "failures.json", {index: str(error) for index, error in failed.items()})
        raise RuntimeError(f"Trials {sorted(failed)} did not finish. See {folder / 'failures.json'}")
    return results


def run_member(directory, data, devices, step, member, timeout, launch_args, optimizer_state=False):
    directory.mkdir(exist_ok=True)
    result_path = directory / "result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        checkpoint = Path(result["checkpoint"])
        if not (checkpoint / "actor").is_dir() or not (checkpoint / "data.pt").is_file():
            raise ValueError(f"Recorded checkpoint is missing at {checkpoint}")
        if optimizer_state and not (checkpoint / "actor" / "optimizer").is_dir():
            raise ValueError(f"Recorded optimizer checkpoint is missing at {checkpoint}")
        return result
    attempt = 1
    while (directory / f"attempt-{attempt:03d}").exists():
        attempt += 1
    checkpoint_options = {}
    if optimizer_state:
        checkpoint_options = {"optimizer_state": True, "continue_optimizer": member.get("continue_optimizer", False)}
    result = trial(
        directory / f"attempt-{attempt:03d}", data, devices, step, member["parameters"],
        member["donor"], timeout, extra=launch_args, **checkpoint_options,
    )
    write_json(result_path, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--groups", nargs="+", required=True)
    cli.add_argument("--generations", type=int, default=2)
    cli.add_argument("--interval", type=int, default=2)
    cli.add_argument("--timeout", type=int, default=3600)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--resume-run", action="store_true")
    cli.add_argument("--launch-arg", action="append", default=[], help="Extra token for rsi.launch")
    cli.add_argument("--bootstrap", type=Path, help="Reuse completed first-generation trials")
    cli.add_argument("--keep-elite-optimizer", action="store_true",
                     help="Save full state and continue it for survivors with unchanged hyperparameters")
    cli.add_argument("--checkpoint-gib", type=float, default=0,
                     help="Estimated GiB per checkpoint for the per-generation free-space check")
    cli.add_argument("--serial-retries", type=int, default=1,
                     help="Retry failed trials individually after the parallel cohort finishes")
    cli.add_argument("--estimators", nargs="+", choices=ESTIMATORS, default=(),
                     help="Advantage estimators available for exploration")
    cli.add_argument("--accuracy-tolerance", type=float, default=0.0,
                     help="Rank by throughput within this absolute accuracy gap from the leader")
    run(cli.parse_args())
