"""Import a completed campaign and replay model evolution without training."""
import argparse
import hashlib
import statistics
from pathlib import Path

from rsi.analyze.inputs import load_document, task_id
from rsi.core.contracts import CONFIRM
from rsi.core.identity import fingerprint
from rsi.knowledge.evolution import EvolvingFeedbackModel, VERSION
from rsi.knowledge.feedback import FeedbackModel
from rsi.record.io import write
from rsi.search.physics import PhysicsPolicy


def evolve(run, output):
    run, output = run.resolve(), output.resolve()
    if output == run or output.is_relative_to(run) or run.is_relative_to(output):
        raise ValueError("Evolution output must be separate from immutable campaign evidence")
    protocol = load_document(run/"protocol.json")
    complete = load_document(run/"complete.json")
    context, base = protocol["context"], protocol["base"]
    identity = task_id(context)
    if protocol["task_id"] != identity or not complete.get("complete") or not complete.get("integrity"):
        raise ValueError("Require complete campaign with compatible context and integrity record")
    paths = sorted(run.glob("trial-*/observation.json"))
    if len(paths) != complete["attempts"]:
        raise ValueError("Missing campaign observations")
    history = load_document(run/"history.json")
    rows = [load_document(p) for p in paths]
    previous = protocol.get("history", [])
    # Controller histories omit proposal_sha but preserve measured records.
    fields = ("task_id", "config", "result", "forecast")
    normalized = lambda row: {k: row.get(k) for k in fields}
    if history["task_id"] != identity or [normalized(r) for r in history["records"]] != [normalized(r) for r in previous+rows]:
        raise ValueError("History differs from individual measured observations")
    baseline = load_document(run/"reference.json")
    records = [{"task_id": identity, "config": base, "result": baseline}] + previous
    legacy_records = list(records)
    table, evolved_history = [], list(previous)
    for path, row in zip(paths, rows):
        if row["task_id"] != identity:
            raise ValueError("Observation context mismatch")
        repeat = protocol.get("evolution") and row["result"].get("evolution_mode") == CONFIRM
        if any(r["config"] == row["config"] and not r["result"].get("measurement_only") for r in records) and not repeat:
            raise ValueError("Duplicate observation configuration")
        # All three forecasts are made from the prefix BEFORE seeing this result.
        model = EvolvingFeedbackModel(context, records)
        prediction = model.prediction(row["config"])
        legacy = FeedbackModel(context, legacy_records).prediction(row["config"])
        measured = row["result"]
        item = {"trial": path.parent.name, "status": measured["status"],
                "actual_step_seconds": measured.get("step_seconds"), "actual_peak_gib": measured.get("hbm_gib"),
                "old_online_step_seconds": (row.get("forecast") or {}).get("step_seconds"),
                "legacy_replay_step_seconds": legacy["step_seconds"],
                "evolved_step_seconds": prediction["step_seconds"],
                "legacy_replay_peak_gib": legacy["peak_gib"], "evolved_peak_gib": prediction["peak_gib"],
                "evolved_upper_peak_gib": prediction["upper_peak_gib"],
                "step_expert": prediction["evolution"]["selection"]["step"]["selected"],
                "peak_expert": prediction["evolution"]["selection"]["peak"]["selected"],
                "ranking_trusted": prediction["validation"]["ranking_trusted"], "revision": model.revision}
        table.append(item)
        # Never relabel reconstructed forecasts as measured-before-run forecasts.
        updated = {**normalized(row), "forecast": prediction, "forecast_origin": "retrospective_prefix_replay",
                   "source_observation_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        records.append(updated)
        legacy_records.append({**normalized(row), "forecast": legacy})
        evolved_history.append(updated)
    final = EvolvingFeedbackModel(context, records)
    successful = [r for r in table if r["status"] == "ok"]
    errors = {}
    for name in ("legacy_replay", "evolved"):
        if successful:
            errors[name] = {"step_mape": statistics.mean(abs(r[name+"_step_seconds"]/r["actual_step_seconds"]-1) for r in successful),
                            "peak_mae_gib": statistics.mean(abs(r[name+"_peak_gib"]-r["actual_peak_gib"]) for r in successful)}
    if successful:
        errors["fixed_baseline"] = {"step_mape": statistics.mean(
            abs(baseline["step_seconds"]/r["actual_step_seconds"]-1) for r in successful)}
    manifest = {p.relative_to(run).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [run/"protocol.json", run/"complete.json", run/"reference.json", run/"history.json", *paths]}
    report = {"version": VERSION, "task_id": identity, "revision": final.revision,
              "kind": "retrospective fixed-order prefix replay; NOT a new search experiment",
              "table": table, "errors": errors, "source_files": manifest,
              "source_digest": fingerprint(manifest),
              "state": final.prediction(base)["evolution"],
              "limits": ["Integrity record and history consistency checked; raw training verification remains separate",
                         "Algorithm developed after this experiment; replay is not a blind test",
                         "No counterfactual throughput inferred for unmeasured configurations"]}
    write(output/"evolution.json", report)
    write(output/"context.json", context)
    write(output/"baseline.json", baseline)
    write(output/"space.json", protocol["space"])
    write(output/"history.json", {"task_id": identity, "records": evolved_history})
    engine = PhysicsPolicy(context, protocol["space"], base, protocol["seed"], evolved_history)
    config, audit = engine.propose(baseline)
    write(output/"next-proposal.json", {"next_config": config, **audit})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evolve(args.run, args.output)
    print(f"Model {report['revision']}; replay only, no training launched")
    print(report["errors"])


if __name__ == "__main__":
    main()
