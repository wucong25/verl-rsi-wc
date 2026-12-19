"""Diagnose a saved training observation or replay a historical report."""
import argparse
from dataclasses import asdict
from pathlib import Path

from rsi.analyze.bottleneck_analyzer import diagnose, trace_hints
from rsi.analyze.inputs import load_document
from rsi.record.io import write
from rsi.runtime.runtime_collector import collect


def report(result, profiler=None, peak_limit_gib=None):
    data = result.get("result", result)
    observation = collect(data, profiler)
    output = {"runtime": asdict(observation), "diagnosis": diagnose(observation, peak_limit_gib=peak_limit_gib)}
    if data.get("worker_trace"):
        output["worker_trace"] = data["worker_trace"]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--profiler", type=Path, help="Normalized metrics with source and measurement basis")
    parser.add_argument("--cann-directory", type=Path, help="MindStudio/CANN export for a single observation")
    parser.add_argument("--allocator-windows", type=Path, help="Matched JSON windows from memory_estimator.profiler.verl_trace")
    parser.add_argument("--event-trace", type=Path, help="Aligned normalized profiler events with explicit dependencies")
    parser.add_argument("--chrome-trace", type=Path, help="Single Torch/Kineto Chrome trace")
    parser.add_argument("--trace-bindings", type=Path, help="Explicit category/name bindings and scored window")
    parser.add_argument("--cann-db", type=Path, help="One Ascend device-task profiler SQLite export")
    parser.add_argument("--cann-window-ns", nargs=2, type=int, metavar=("START", "END"))
    parser.add_argument("--v7-replay", action="store_true", help="Diagnose measured archive rows without candidate re-execution")
    parser.add_argument("--peak-limit-gib", type=float, help="Hardware memory safety limit for capacity diagnosis")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = load_document(args.input)
    if args.v7_replay:
        if (args.profiler or args.cann_directory or args.allocator_windows or args.event_trace
                or args.chrome_trace or args.trace_bindings or args.cann_db or args.cann_window_ns):
            parser.error("Profiler evidence must be scoped to one observation")
        result = {"mode": "historical_diagnosis_replay", "rows": [
            {"trial": row["trial"], **report(row["observation"], peak_limit_gib=args.peak_limit_gib)} for row in data["search"]["rows"]]}
    else:
        result = report(data, load_document(args.profiler) if args.profiler else None, args.peak_limit_gib)
        if args.event_trace:
            from rsi.analyze.observed_dag import analyze_trace
            result["observed_dag"] = analyze_trace(load_document(args.event_trace))
        if bool(args.chrome_trace) != bool(args.trace_bindings) or (args.chrome_trace and args.event_trace):
            parser.error("Use a Chrome trace with bindings, or one normalized event trace")
        if args.chrome_trace:
            from rsi.analyze.observed_dag import chrome_trace
            result["observed_dag"] = chrome_trace(load_document(args.chrome_trace), load_document(args.trace_bindings))
        if bool(args.cann_db) != bool(args.cann_window_ns) or (args.cann_db and (args.chrome_trace or args.event_trace)):
            parser.error("Use a bounded CANN database window or one other trace source")
        if args.cann_db:
            from rsi.plugins.hardware.cann_events import read_window
            result["observed_dag"] = read_window(args.cann_db, *args.cann_window_ns)
        if "observed_dag" in result:
            result["trace_hints"] = trace_hints(result["observed_dag"])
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
