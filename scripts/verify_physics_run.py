"""Read-only verification against raw metrics, memory summaries and frozen records.

Run inside the original source environment after the controller exits.
Early policy stops require an explicit flag and deterministic stop replay.
HBM summaries are sensor aggregates, not independent per-sample traces.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(stage, run, history_path=None, allow_policy_stop=False):
    import yaml
    from rsi.core.identity import fingerprint
    from rsi.record.integrity import source_digest
    from rsi.plugins.targets.verl.qwen35 import audit_config, code_snapshot
    from rsi.cli.physics import LAUNCH_FIELDS, validate_composed
    from rsi.evaluate.checks import performance_checks
    from rsi.adopt.performance import PerformanceGoal
    from dataclasses import asdict

    protocol, complete = load(run / "protocol.json"), load(run / "complete.json")
    assert complete["integrity"]
    attempts = complete["attempts"]
    early = not complete["complete"]
    if early:
        assert allow_policy_stop and complete["stop"] == "needs_memory_measurement_or_smaller_candidates"
        assert 0 < attempts < protocol["budget"]["trials"]
    else:
        assert attempts == protocol["budget"]["trials"]
    assert len(list(run.glob("trial-*/observation.json"))) == attempts
    assert len(list((run / "intents").glob("*.json"))) == attempts + 1
    if history_path is None:
        assert not protocol["history"], "Warm runs require the original --history file"
    else:
        history = load(history_path)
        assert history["task_id"] == protocol["task_id"]
        assert history["records"] == protocol["history"]
    from rsi.search.physics import PhysicsPolicy
    policy = PhysicsPolicy(protocol["context"], protocol["space"], protocol["base"],
                           protocol["seed"], protocol["history"])
    assert protocol["seal"]["rsi"] == source_digest()
    assert protocol["seal"]["target"]["code"] == code_snapshot(stage)
    import hashlib
    assert protocol["seal"]["target"]["launcher"] == hashlib.sha256((stage / "run-arm.sh").read_bytes()).hexdigest()
    original = yaml.safe_load((stage / "baseline/resolved.yaml").read_text())
    baseline = load(run / "reference.json")
    assert load(run / "baseline-receipt.json")["sha256"] == fingerprint(baseline)
    records = [(run / "baseline", protocol["base"], baseline)]
    checks = performance_checks(protocol["context"]["hardware"]["capacity_gib"])
    assert checks.evaluate(baseline, baseline).passed
    goal = PerformanceGoal(protocol["min_gain"])
    parent = baseline
    for i in range(1, attempts + 1):
        directory = run / f"trial-{i:03d}"
        row, proposal = load(directory / "observation.json"), load(run / f"proposal-{i:03d}.json")
        expected_config, expected_proposal = policy.propose(baseline)
        assert expected_config == row["config"]
        assert expected_proposal == proposal, "Prefix replay mismatch"
        assert row["task_id"] == protocol["task_id"]
        assert row["proposal_sha"] == fingerprint(proposal)
        chosen = [r for r in proposal["ranking"] if r.get("selected")]
        assert len(chosen) == 1 and chosen[0]["config"] == row["config"]
        assert chosen[0]["prediction"] == row["forecast"]
        verdict = load(run / f"turns/{i:04d}/verdict.json")
        assert verdict["observation_sha256"] == fingerprint(row)
        evaluation = checks.evaluate(row["result"], baseline)
        decision = goal.decide(evaluation, row["result"], parent)
        assert verdict["evaluation"] == json.loads(json.dumps(asdict(evaluation)))
        assert verdict["decision"] == asdict(decision)
        if decision.adopt:
            parent = row["result"]
        records.append((directory, row["config"], row["result"]))
        policy.observe(row["config"], row["result"], row["forecast"])
    assert load(run / "history.json")["records"] == policy.observed
    if early:
        config, audit = policy.propose(baseline)
        assert config is None and audit == load(run / "stop.json")
        assert audit["route"] == complete["stop"]
    verified = []
    for directory, config, result in records:
        assert load(run / f"intents/{directory.name}.json")["config"] == config
        resolved = yaml.safe_load((directory / "resolved.yaml").read_text())
        expected_audit = audit_config(original, resolved, config, LAUNCH_FIELDS)
        assert load(directory / "constraint-audit.json") == expected_audit
        validate_composed(protocol["context"], config, resolved)
        memory = load(directory / "memory-summary.json")
        assert not memory.get("error") and memory["samples"] >= 2
        assert set(memory["peak_gib_per_device"]) == set(map(str, range(16)))
        peak = max(memory["peak_gib_per_device"].values())
        assert math.isclose(peak, result["hbm_gib"], rel_tol=1e-10)
        if result["status"] == "ok":
            metrics = {}
            for line in (directory / "metrics.jsonl").read_text().splitlines():
                row = json.loads(line)
                if "perf/total_num_tokens" in row["data"]:
                    metrics[int(row["step"])] = row["data"]
            assert set(metrics) == {1, 2, 3, 4}
            samples = [metrics[2], metrics[3]]
            tokens = sum(r["perf/total_num_tokens"] for r in samples)
            seconds = sum(r["perf/time_per_step"] for r in samples)
            assert result["tokens"] == tokens
            assert math.isclose(result["throughput"], tokens / seconds / 16, rel_tol=1e-10)
            assert math.isclose(result["step_seconds"], seconds / 2, rel_tol=1e-10)
            assert math.isclose(result["reward"], statistics.mean(r["critic/score/mean"] for r in samples), rel_tol=1e-10)
            for name in ("gen", "update_actor", "old_log_prob", "ref"):
                assert math.isclose(result["phases"][name], statistics.mean(r["timing_s/" + name] for r in samples), rel_tol=1e-10)
        elif result["status"] == "oom":
            text = (directory / "run.log").read_text(errors="replace")
            assert any(marker in text for marker in ("out of memory", "Out of memory", "207001"))
        elif result["status"] == "error":
            text = (directory / "run.log").read_text(errors="replace")
            assert result["exit_code"] != 0 and "ray.exceptions.ActorDiedError" in text
            assert result.get("throughput") is None
        else:
            raise ValueError(f"Status requires additional manual verification: {result['status']}")
        verified.append({"trial": directory.name, "status": result["status"], "peak_gib": peak,
                         "memory_samples": memory["samples"], "throughput": result.get("throughput")})
    assert math.isclose(complete["seconds"], sum(r[2]["elapsed_seconds"] for r in records), rel_tol=1e-10)
    assert load(run / "ledger.json")["incumbent_throughput"] == parent["throughput"]
    return {"verified": True, "campaign_complete": not early, "stop": complete["stop"],
            "attempts": attempts, "runs": verified, "protocol_sha256": fingerprint(protocol),
            "limits": ["Same-account integrity checks, not independent trusted hardware capture",
                       "Worker exit is verified as an error, not attributed to device or host OOM",
                       "HBM peak independently recalculated from saved sensor aggregate; no per-sample HBM trace"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Original sealed source checkout")
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--history", type=Path, help="Exact warm-start history used at launch")
    parser.add_argument("--allow-policy-stop", action="store_true", help="Verify a replayable policy stop without claiming all trials completed")
    args = parser.parse_args()
    if args.source:
        sys.path.insert(0, str(args.source.resolve()))
    result = verify(args.stage, args.run, args.history, args.allow_policy_stop)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("VERIFIED", len(result["runs"]), "runs")


if __name__ == "__main__":
    main()
