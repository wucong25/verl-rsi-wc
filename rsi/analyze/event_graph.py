"""Replay an explicit RL event graph on exclusive resource lanes."""
from dataclasses import dataclass
from graphlib import TopologicalSorter
import heapq
import math
from typing import Any


@dataclass(frozen=True)
class Event:
    id: str
    phase: str
    seconds: float
    source: str
    dependencies: tuple[str, ...]
    resources: tuple[str, ...]


def simulate(plan: dict[str, Any], phases: dict[str, float] | None = None,
             hardware: dict[str, Any] | None = None) -> dict[str, Any]:
    if plan.get("schema") != 1 or not plan["events"]:
        raise ValueError("A version 1 nonempty event plan is required")
    lanes = set(plan["resources"])
    events = {}
    warnings = set()
    for row in plan["events"]:
        seconds = row.get("seconds")
        observed_phase = row.get("observed_phase")
        collective = row.get("collective")
        if sum(value is not None for value in (seconds, observed_phase, collective)) != 1:
            raise ValueError(f"Declare exactly one duration source for {row['id']}")
        if observed_phase is not None:
            if not phases or observed_phase not in phases:
                raise ValueError(f"Missing observed duration for {row['id']}")
            seconds = phases[observed_phase]
        if collective is not None:
            from rsi.analyze.physics import communication
            group, size, calls = (collective[k] for k in ("group", "payload_bytes", "calls"))
            if (not hardware or any(type(v) is not int or v <= 0 for v in (group, size, calls))
                    or group < 2):
                raise ValueError(f"Invalid collective evidence for {row['id']}")
            seconds = communication(hardware, collective["operation"], group, size, calls, warnings)
        event = Event(row["id"], row["phase"], seconds, row["source"],
                      tuple(row.get("after", ())), tuple(row.get("resources", ())))
        if (not event.id or event.id in events or not event.phase or not event.source
                or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
                or not set(event.resources) <= lanes or len(set(event.resources)) != len(event.resources)):
            raise ValueError(f"Invalid event {event.id}")
        events[event.id] = event
    if any(set(event.dependencies) - events.keys() for event in events.values()):
        raise ValueError("Event depends on an undeclared predecessor")
    graph = TopologicalSorter({k: e.dependencies for k, e in events.items()})
    graph.prepare()
    ready = set(graph.get_ready())
    running, busy, ended, last_lane, timeline = [], set(), {}, {}, {}
    now = 0.
    while ready or running:
        for identifier in sorted(ready):
            event = events[identifier]
            if busy.intersection(event.resources):
                continue
            ready.remove(identifier)
            predecessors = set(event.dependencies)
            predecessors.update(last_lane[lane] for lane in event.resources if lane in last_lane)
            blocker = max(sorted(predecessors), key=ended.__getitem__, default=None)
            end = now + event.seconds
            timeline[identifier] = {"start": now, "end": end, "phase": event.phase,
                                    "source": event.source, "resources": list(event.resources),
                                    "critical_predecessor": blocker}
            busy.update(event.resources)
            heapq.heappush(running, (end, identifier))
        now = running[0][0]
        while running and running[0][0] == now:
            _, identifier = heapq.heappop(running)
            event = events[identifier]
            ended[identifier] = now
            busy.difference_update(event.resources)
            last_lane.update({lane: identifier for lane in event.resources})
            graph.done(identifier)
        ready.update(graph.get_ready())
    critical = []
    current = max(sorted(ended), key=ended.__getitem__)
    while current is not None:
        critical.append(current)
        current = timeline[current]["critical_predecessor"]
    memory = memory_peaks(plan, timeline)
    periods = [timeline[k]["end"] for k in plan.get("completed_updates", ())]
    if periods != sorted(set(periods)):
        raise ValueError("Completed updates must be in strictly increasing order")
    return {"mode": "event_simulation", "makespan_seconds": now, "timeline": timeline,
            "critical_path": list(reversed(critical)), "memory": memory, "warnings": sorted(warnings),
            "update_intervals_seconds": [b-a for a, b in zip(periods, periods[1:])]}


def memory_peaks(plan, timeline):
    changes = {device: [] for device in plan.get("memory_domains", {})}
    for buffer in plan.get("buffers", ()):
        start = timeline[buffer["start"]]["start"]
        end = timeline[buffer["release"]]["end"]
        size = buffer["bytes"]
        if type(size) is not int or size < 0 or start >= end or buffer["domain"] not in changes:
            raise ValueError("Invalid buffer lifetime, size, or domain")
        changes[buffer["domain"]].extend(((start, size), (end, -size)))
    output = {}
    for domain, spec in plan.get("memory_domains", {}).items():
        capacity, resident = spec["capacity_bytes"], spec.get("resident_bytes", 0)
        if type(capacity) is not int or type(resident) is not int or capacity <= 0 or resident < 0:
            raise ValueError("Invalid memory capacity or resident size")
        current = peak = resident
        # A release at an exact boundary happens before the next allocation.
        for _, change in sorted(changes[domain]):
            current += change
            peak = max(peak, current)
        output[domain] = {"peak_bytes": peak, "capacity_bytes": capacity, "feasible": peak <= capacity}
    return output
