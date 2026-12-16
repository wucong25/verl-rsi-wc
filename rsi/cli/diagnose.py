"""Diagnose a saved training observation or replay a historical report."""
import argparse
from dataclasses import asdict
from pathlib import Path

from rsi.analyze.bottleneck_analyzer import diagnose
from rsi.analyze.inputs import load_document
from rsi.record.io import write
from rsi.runtime.runtime_collector import collect


def report(result, profiler=None):
    observation = collect(result.get("result", result), profiler)
    return {"runtime": asdict(observation), "diagnosis": diagnose(observation)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--profiler", type=Path, help="Normalized metrics with source and measurement basis")
    parser.add_argument("--cann-directory", type=Path, help="MindStudio/CANN export for a single observation")
    parser.add_argument("--allocator-windows", type=Path, help="Matched JSON windows from memory_estimator.profiler.verl_trace")
    parser.add_argument("--v7-replay", action="store_true", help="Diagnose measured archive rows without candidate re-execution")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = load_document(args.input)
    if args.v7_replay:
        if args.profiler or args.cann_directory or args.allocator_windows:
            parser.error("Profiler evidence must be scoped to one observation")
        result = {"mode": "historical_diagnosis_replay", "rows": [
            {"trial": row["trial"], **report(row["observation"])} for row in data["search"]["rows"]]}
    else:
        result = report(data, load_document(args.profiler) if args.profiler else None)
        if args.cann_directory:
            from rsi.plugins.hardware.bandwidth import summarize
            # Keep rank-local active/elapsed event summaries distinct from
            # exposed wall time required by the bottleneck rules.
            result["cann_profile"] = summarize(args.cann_directory)
        if args.allocator_windows:
            from rsi.runtime.allocator_evidence import summarize
            result["allocator_profile"] = summarize(load_document(args.allocator_windows))
    write(args.output, result)


if __name__ == "__main__":
    main()
