"""Recover scored phase and quality evidence into a new warm-start history."""
import argparse
import hashlib
import math
from pathlib import Path
import statistics

from rsi.analyze.inputs import apply_candidate, load_document
from rsi.analyze.scored_metrics import read_trial_steps, read_steps, scored_metrics
from rsi.cli.experience import ingest
from rsi.core.identity import fingerprint
from rsi.core.metrics import eligible
from rsi.core.workload import prompt_receipt
from rsi.evaluate.fidelity import audit_proxy
from rsi.record.io import write


def enrich(result, directory, cards):
    steady = read_steps(directory)
    tokens = sum(row["perf/total_num_tokens"] for row in steady)
    seconds = sum(row["perf/time_per_step"] for row in steady)
    reward = statistics.mean(row["critic/score/mean"] for row in steady)
    values = {"tokens": tokens, "throughput": tokens/seconds/cards, "reward": reward}
    if any(not math.isclose(result[name], value, rel_tol=1e-8, abs_tol=1e-9) for name, value in values.items()):
        raise ValueError(f"Raw scored metrics differ from archived result: {directory}")
    scores = scored_metrics(steady)
    for phase, value in result.get("phases", {}).items():
        if phase in scores["phases"] and not math.isclose(value, scores["phases"][phase], rel_tol=1e-8):
            raise ValueError(f"Raw historical phase differs: {phase}")
    return result | scores | {"phases": result.get("phases", {}) | scores["phases"]}


def build(run, baseline_dir=None):
    protocol = load_document(run/"protocol.json")
    complete = load_document(run/"complete.json")
    if not complete.get("integrity"):
        raise ValueError("Require an intact completed campaign")
    ingest(run)
    history = list(protocol["history"])
    cards = protocol["context"]["hardware"]["cards"]
    sources = []
    fidelity_samples = []
    base = load_document(run/"reference.json")

    def append(config, result, directory, receipt):
        recovered = enrich(result, directory, cards)
        record = {"task_id": protocol["task_id"], "config": config, "result": recovered}
        existing = next((i for i, row in enumerate(history)
                         if row["config"] == config and row["result"] == result), None)
        if existing is None:
            history.append(record)
        else:
            history[existing] = record
        sources.append({"directory": str(directory), "metrics_sha256": hashlib.sha256(
            (directory/"metrics.jsonl").read_bytes()).hexdigest(), "archived_receipt": receipt,
            "recovered_phase_sources": recovered["phase_sources"]})
        if (prompt_receipt(base) and prompt_receipt(result) == prompt_receipt(base)
                and eligible(result, base, protocol.get("max_peak_gib", protocol["context"]["hardware"]["capacity_gib"]))
                and not result.get("measurement_only") and not result.get("gain_audit")):
            steps = read_trial_steps(directory)
            row = steps[2]
            proxy = row["perf/total_num_tokens"]/row["perf/time_per_step"]/cards
            future = steps[3]["perf/total_num_tokens"]/steps[3]["perf/time_per_step"]/cards
            if all(value > 0 and math.isfinite(value) for value in (proxy, future)):
                fidelity_samples.append({"identity": fingerprint(apply_candidate(protocol["context"]["script"], config)),
                                         "proxy_rate": proxy, "full_rate": result["throughput"],
                                         "future_rate": future})

    if baseline_dir is not None:
        append(protocol["base"], base, baseline_dir, fingerprint(base))
    for i in range(1, complete["attempts"]+1):
        directory = run/f"trial-{i:03d}"
        row = load_document(directory/"observation.json")
        # Preserve failures as censored evidence. Never fabricate missing phase labels.
        if row["result"]["status"] == "ok":
            append(row["config"], row["result"], directory, fingerprint(row))
        else:
            history.append({"task_id": protocol["task_id"], "config": row["config"], "result": row["result"]})
    proxy_audit = audit_proxy(fidelity_samples, base["throughput"])
    future_audit = audit_proxy([row | {"full_rate": row["future_rate"]} for row in fidelity_samples],
                               base["throughput"])
    return {"task_id": protocol["task_id"], "records": history,
            "enrichment": {"source_protocol": fingerprint(protocol), "sources": sources,
                           "step2_proxy_audit": proxy_audit, "independent_step3_audit": future_audit,
                           "pilot_promotion_gate_passed": (proxy_audit["promotion_gate_passed"]
                                                           and future_audit["promotion_gate_passed"]),
                           "limits": ["Raw throughput, tokens, reward and overlapping phases checked against archive",
                                      "Recovered labels are warm-start observations, never a new prospective prediction"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.run.resolve()):
        parser.error("Write enriched history outside the immutable run directory")
    write(args.output, build(args.run, args.baseline_dir))


if __name__ == "__main__":
    main()
