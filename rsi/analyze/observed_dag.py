"""Reconstruct timing evidence without substituting a simulated schedule."""
from collections import defaultdict
from graphlib import TopologicalSorter
import math


KINDS = {"compute", "communication", "h2d", "d2h", "weight_sync", "rollout",
         "scheduler", "worker_scope", "other"}


def union_ns(intervals):
    total, end = 0, None
    for left, right in sorted(intervals):
        if end is None or left >= end:
            total += right-left
        elif right > end:
            total += right-end
        end = right if end is None else max(end, right)
    return total


def analyze_trace(document):
    """A single aligned clock, explicit dependency edges, optional exclusive lanes.

    The longest evidenced chain is a lower bound when edges or events are absent.
    Event active time is an interval union, never a sum across devices.
    """
    if document.get("schema") != 1 or not document.get("clock_domain"):
        raise ValueError("An explicit trace clock domain is required")
    start, end = document["window_ns"]
    if type(start) is not int or type(end) is not int or end <= start:
        raise ValueError("Invalid trace window")
    events, kinds, lanes, phases, sources = {}, defaultdict(list), defaultdict(list), defaultdict(list), set()
    for event in document["events"]:
        identifier, left, right = event["id"], event["start_ns"], event["end_ns"]
        if (not identifier or identifier in events or event["kind"] not in KINDS
                or not event["source"] or not event["phase"] or not event["lane"]
                or type(left) is not int or type(right) is not int or not start <= left < right <= end):
            raise ValueError(f"Invalid event {identifier}")
        events[identifier] = event
        kinds[event["kind"]].append((left, right))
        phases[event["phase"]].append((left, right))
        sources.add(event["source"])
        lanes[event["lane"]].append(event)
    dependencies = {identifier: set(event.get("after", ())) for identifier, event in events.items()}
    for lane in document.get("exclusive_lanes", []):
        ordered = sorted(lanes[lane], key=lambda event: event["start_ns"])
        for before, after in zip(ordered, ordered[1:]):
            if before["end_ns"] > after["start_ns"]:
                raise ValueError(f"Overlap on exclusive lane {lane}")
            dependencies[after["id"]].add(before["id"])
    for identifier, parents in dependencies.items():
        if any(parent not in events or events[parent]["end_ns"] > events[identifier]["start_ns"]
               for parent in parents):
            raise ValueError(f"Unaligned dependency for {identifier}")
    longest, predecessor = {}, {}
    for identifier in TopologicalSorter(dependencies).static_order():
        event = events[identifier]
        parent = max(sorted(dependencies[identifier]), key=longest.__getitem__, default=None)
        longest[identifier] = (longest[parent] if parent else 0) + event["end_ns"]-event["start_ns"]
        predecessor[identifier] = parent
    chain = []
    current = max(longest, key=longest.__getitem__, default=None)
    while current is not None:
        chain.append(current)
        current = predecessor[current]
    covered = union_ns((event["start_ns"], event["end_ns"]) for event in events.values())
    return {"mode": "measured_trace_partial_dag", "clock_domain": document["clock_domain"],
            "window_seconds": (end-start)/1e9, "events": len(events),
            "observed_union_seconds": covered/1e9, "unobserved_seconds": (end-start-covered)/1e9,
            "active_seconds_by_kind": {kind: union_ns(rows)/1e9 for kind, rows in kinds.items()},
            "active_seconds_by_phase": {phase: union_ns(rows)/1e9 for phase, rows in phases.items()},
            "sources": sorted(sources),
            "active_seconds_by_lane": {lane: union_ns((e["start_ns"], e["end_ns"]) for e in rows)/1e9
                                       for lane, rows in lanes.items()},
            "longest_evidenced_chain": list(reversed(chain)),
            "chain_active_seconds": max(longest.values(), default=0)/1e9,
            "dependency_edges": sum(map(len, dependencies.values())),
            "limits": ["Unobserved time is not proven idle time",
                       "Active union is not exposed communication or hardware utilization",
                       "Longest evidenced chain is incomplete without all causal edges"]}


def worker_trace(events):
    """Existing synchronized boundary instrumentation, scoped to one host trial."""
    starts, complete = {}, []
    for event in events:
        if event.get("event") not in ("begin", "end", "error"):
            continue
        identity = (event["pid"], event["span"])
        if event["event"] == "begin":
            starts[identity] = event
            continue
        begin = starts.pop(identity, None)
        if (begin is None or event["event"] != "end" or begin.get("snapshot_error")
                or event.get("snapshot_error") or event["time_ns"] <= begin["time_ns"]):
            continue
        complete.append({"id": f"{identity[0]}:{identity[1]}", "phase": begin["stage"],
                         "kind": "worker_scope", "source": begin.get("source_binding") or "verl_vllm_worker_boundary",
                         "lane": str(identity[0]), "start_ns": begin["time_ns"], "end_ns": event["time_ns"]})
    if not complete:
        return None
    result = analyze_trace({"schema": 1, "clock_domain": "single_host_worker_wall_ns",
                            "window_ns": [min(e["start_ns"] for e in complete),
                                          max(e["end_ns"] for e in complete)], "events": complete})
    result["scope"] = "trial_worker_boundary_coverage"
    result["unclosed_spans"] = len(starts)
    return result


def chrome_trace(document, mapping):
    """Import one aligned Torch/Kineto Chrome trace with explicit source bindings.

    The mapping names exact category/name pairs; no guessing the meaning of
    operators from substrings or aligning different rank clocks.
    """
    bindings = {(row["category"], row["name"]): row for row in mapping["bindings"]}
    if len(bindings) != len(mapping["bindings"]):
        raise ValueError("Duplicate trace binding")
    start, end = mapping["window_ns"]
    events = []
    rows = document if isinstance(document, list) else document["traceEvents"]
    for index, row in enumerate(rows):
        binding = bindings.get((row.get("cat"), row.get("name")))
        if row.get("ph") != "X" or binding is None:
            continue
        ts, dur = row["ts"], row["dur"]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (ts, dur)) or dur <= 0:
            raise ValueError("Invalid Chrome timestamp")
        left, right = round(ts*1000), round((ts+dur)*1000)
        if right <= start or left >= end:
            continue
        # Clipping an interval would fabricate its start or completion.
        if left < start or right > end:
            continue
        events.append({"id": str(index), "phase": binding["phase"], "kind": binding["kind"],
                       "source": binding["source"], "lane": f"{row['pid']}:{row['tid']}",
                       "start_ns": left, "end_ns": right})
    return analyze_trace({"schema": 1, "clock_domain": mapping["clock_domain"],
                          "window_ns": [start, end], "events": events,
                          "exclusive_lanes": mapping.get("exclusive_lanes", [])})
