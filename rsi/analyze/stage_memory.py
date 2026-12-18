"""Join physical sensor windows with worker spans; ambiguous coverage is excluded."""
import bisect
import json
import math
from pathlib import Path
import re
import statistics

STAGES = ("parameter_load", "gen", "update_actor")


def rollout_summary(events):
    rows = [e for e in events if e.get("event") == "rollout_scheduler"]
    ticks = sum(r["ticks"] for r in rows)
    capacity = sum(r["capacity"] for r in rows)
    histogram = {}
    for row in rows:
        for key, count in row["decode_log2_quarter_histogram"].items():
            index = int(key)
            histogram[index] = histogram.get(index, 0) + count
    requests = sum(histogram.values())

    def percentile(q):
        rank = math.ceil(q * requests)
        for index, count in sorted(histogram.items()):
            rank -= count
            if rank <= 0:
                return 2 ** ((index + 1) / 4)
        return None

    return {"scheduler_ticks": ticks, "scheduled_sequences_mean": sum(r["scheduled"] for r in rows) / ticks if ticks else None,
            "scheduled_sequences_max": max((r["peak"] for r in rows), default=None),
            "running_requests_mean": sum(r["running"] for r in rows) / ticks if ticks else None,
            "sequence_slot_occupancy": sum(r["scheduled"] for r in rows) / capacity if capacity else None,
            "completed_decode_requests": requests,
            "decode_seconds_bin_upper": {str(q): percentile(q) for q in (.5, .95, .99)},
            "decode_log2_quarter_histogram": histogram}


def failure(event):
    message = event.get("message", "")
    if re.search(r"(?:NPU|CUDA) out of memory|ACL_ERROR_RT_MEMORY_ALLOCATION|\b207001\b", message, re.I):
        kind = "device_oom"
    elif event.get("exception_type") == "MemoryError":
        kind = "host_allocation_failure"
    else:
        kind = "worker_exception"
    return {"kind": kind, "stage": event["stage"], "pid": event["pid"],
            "device": event.get("device"), "span": event["span"],
            "exception_type": event.get("exception_type"), "evidence": message}


def summarize(events, samples, devices):
    devices = set(map(str, devices))
    # Synchronized driver samples cover short decode calls that the external
    # sensor may miss. Allocator allocated/reserved are deliberately excluded.
    boundary_samples = [{"start_ns": e["sample_start_ns"], "end_ns": e["sample_end_ns"],
                         "hbm_gib": {e["device"]: e["physical_hbm_gib"]}}
                        for e in events if e.get("physical_source") == "driver_mem_get_info"
                        and e.get("device") in devices and e.get("event") == "end"]
    samples = list(samples) + boundary_samples
    spans, errors, incomplete = {}, [], []
    intervals = {s: {d: [] for d in devices} for s in STAGES}
    for event in events:
        if event.get("stage") not in STAGES or event.get("event") not in ("begin", "end", "error"):
            continue
        key = (event["pid"], event["span"])
        if event["event"] == "begin":
            if key in spans:
                raise ValueError("Duplicate span")
            spans[key] = event
            continue
        begin = spans.pop(key, None)
        if begin is None or begin["stage"] != event["stage"] or begin["time_ns"] > event["time_ns"]:
            raise ValueError("Unmatched or reversed stage event")
        device = event.get("device") or begin.get("device")
        if begin.get("device") and event.get("device") and begin["device"] != event["device"]:
            raise ValueError("Device changed within stage")
        if event["event"] == "error":
            errors.append(failure(event))
        if event.get("snapshot_error") or begin.get("snapshot_error"):
            errors.append({"kind": "telemetry_read_error", "stage": event["stage"],
                           "pid": event["pid"], "span": event["span"], "device": device})
        if device in devices:
            intervals[event["stage"]][device].append((begin["time_ns"], event["time_ns"]))
    incomplete = [{"kind": "incomplete_span", "stage": e["stage"], "pid": e["pid"],
                   "device": e.get("device"), "span": e["span"]} for e in spans.values()]
    # Union nested spans of the same stage, retaining overlaps between stages.
    for per_device in intervals.values():
        for device, windows in per_device.items():
            merged = []
            for start, end in sorted(windows):
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
                else:
                    merged.append((start, end))
            per_device[device] = merged
    counts = {s: {d: 0 for d in devices} for s in STAGES}
    peaks = {s: {} for s in STAGES}
    def covers(windows, start, end):
        index = bisect.bisect_right(windows, (start, float("inf"))) - 1
        return index >= 0 and windows[index][1] >= end
    def overlaps(windows, start, end):
        index = bisect.bisect_right(windows, (end, float("inf"))) - 1
        return index >= 0 and windows[index][1] >= start
    ambiguous = 0
    for sample in samples:
        start, end = sample["start_ns"], sample["end_ns"]
        if start > end:
            raise ValueError("Reversed sensor window")
        for device, value in sample["hbm_gib"].items():
            if device not in devices:
                continue
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid HBM sample")
            active = [s for s in STAGES if covers(intervals[s][device], start, end)]
            mixed = [s for s in STAGES if overlaps(intervals[s][device], start, end)]
            if len(active) != 1 or len(mixed) != 1:
                ambiguous += 1
                continue
            stage = active[0]
            counts[stage][device] += 1
            peaks[stage][device] = max(peaks[stage].get(device, 0), value)
    valid = {s: max(peaks[s].values()) for s in STAGES
             if all(n >= 2 for n in counts[s].values()) and devices
             and not any(e["stage"] == s for e in errors + incomplete)}
    return {"schema": "physical-stage-memory-v1", "stage_hbm_gib": valid,
            "counts": counts, "sampled_peak_gib_per_device": peaks,
            "failures": errors + incomplete, "ambiguous_device_samples": ambiguous,
            "driver_boundary_samples": len(boundary_samples),
            "missing_stages": sorted(set(STAGES)-set(valid)),
            "limits": ["Physical sampled HBM, not allocator or instantaneous peak",
                       "Overlapping stages and incomplete spans are not regression labels",
                       "Same-host clock and device mapping required; external device activity is not isolated"]}


def collect(directory, devices):
    directory = Path(directory)
    events, samples = [], []
    malformed = []
    for path in sorted((directory / "stage-events").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                malformed.append(path.name)
    trace = directory / "hbm-trace.jsonl"
    if trace.exists():
        samples = [json.loads(line) for line in trace.read_text().splitlines()]
    result = summarize(events, samples, devices)
    result["rollout_scheduler"] = rollout_summary(events)
    plans = [row for row in events if row.get("event") == "actor_microbatch_plan"]
    if plans and not malformed:
        result["actor_microbatch"] = {
            "samples": len(plans),
            "batches_mean": statistics.mean(row["batches"] for row in plans),
            "batches_max": max(row["batches"] for row in plans),
            "sequences_mean": statistics.mean(row["sequences"] for row in plans),
            "prepare_seconds_mean": statistics.mean(row["prepare_seconds"] for row in plans),
        }
    result["prompt_batches"] = sorted([{"step": e["step"], "sha256": e["sha256"]}
                                       for e in events if e.get("event") == "prompt_batch"],
                                      key=lambda e: (e["step"], e["sha256"]))
    result["malformed_event_files"] = malformed
    if not malformed:
        from .observed_dag import worker_trace
        trace_summary = worker_trace(events)
        if trace_summary:
            result["worker_trace"] = trace_summary
    if malformed:
        result["stage_hbm_gib"] = {}
        result["missing_stages"] = list(STAGES)
        result["prompt_batches"] = []
    return result
