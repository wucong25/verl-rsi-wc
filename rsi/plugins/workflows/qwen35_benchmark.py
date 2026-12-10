import hashlib
import json
from pathlib import Path
import random
import time
from rsi.sandbox import process as subprocess
from rsi.core.identity import fingerprint
from rsi.core.metrics import eligible
from rsi.core.statistics import summarize
from rsi.record.io import write
from rsi.search.baseline import Policy
from rsi.search.interactions import PolicyV2, SETTINGS, VERSION

def campaign(args, adapter):
    exclusive, read_result = adapter.exclusive, adapter.read_result
    candidates, code_snapshot = adapter.candidates, adapter.code_snapshot
    search_snapshot, execute = adapter.search_snapshot, adapter.execute
    BASE, POLICIES = adapter.BASE, adapter.POLICIES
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
