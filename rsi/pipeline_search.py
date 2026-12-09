"""Evolve legal forward/backward schedules in a trace-based simulator."""

import argparse
import heapq
import json
import math
import random
from itertools import combinations
from pathlib import Path


def simulate(durations, placement, microbatches, capacity, priorities):
    stages = len(placement)
    tasks = {(phase, batch, stage) for phase in ("F", "B")
             for batch in range(microbatches) for stage in range(stages)}
    done = set()
    busy = set()
    events = []
    activations = [0] * stages
    timeline = []
    now = 0.0
    while tasks or events:
        while events and events[0][0] <= now:
            _, phase, batch, stage = heapq.heappop(events)
            busy.remove(placement[stage])
            if phase == "B":
                activations[stage] -= 1
            done.add((phase, batch, stage))
        ready = []
        for phase, batch, stage in tasks:
            if placement[stage] in busy:
                continue
            if phase == "F":
                legal = activations[stage] < capacity and (
                    stage == 0 or ("F", batch, stage - 1) in done
                )
            else:
                legal = ("F", batch, stage) in done and (
                    stage == stages - 1 or ("B", batch, stage + 1) in done
                )
            if legal:
                bias = priorities[stage] if phase == "F" else 0
                ready.append((batch + bias, phase, batch, stage))
        for _, phase, batch, stage in sorted(ready):
            device = placement[stage]
            if device in busy:
                continue
            busy.add(device)
            tasks.remove((phase, batch, stage))
            if phase == "F":
                activations[stage] += 1
            end = now + durations[stage][phase]
            heapq.heappush(events, (end, phase, batch, stage))
            timeline.append({"device": device, "phase": phase, "microbatch": batch,
                             "stage": stage, "start": now, "end": end})
        if not events and tasks:
            return None
        if events:
            now = events[0][0]
    return {"makespan": now, "timeline": timeline}


def search(trace, attempts, seed, microbatches, capacity):
    durations = trace["durations"]
    placement = trace["placement"]
    if not placement or len(durations) != len(placement) or min(placement) < 0:
        raise ValueError("the trace needs a device and positive F/B durations for every stage")
    if any(not math.isfinite(entry[phase]) or entry[phase] <= 0
           for entry in durations for phase in ("F", "B")):
        raise ValueError("stage durations must be finite and positive")
    rng = random.Random(seed)
    initial = [microbatches] * len(placement)
    baseline = simulate(durations, placement, microbatches, capacity, initial)
    best = None
    best_priorities = initial
    history = []
    proposals = {tuple(initial)}
    for attempt in range(attempts):
        trial = best_priorities.copy()
        if attempt:
            stage = rng.randrange(len(placement))
            trial[stage] = rng.randint(-microbatches, microbatches)
            if tuple(trial) in proposals:
                continue
            proposals.add(tuple(trial))
        result = simulate(durations, placement, microbatches, capacity, trial)
        history.append({"priorities": trial, "makespan": result["makespan"] if result else None})
        if result and (best is None or result["makespan"] < best["makespan"]):
            best, best_priorities = result, trial
    return {"baseline": baseline, "best": best, "priorities": best_priorities, "history": history}


def simulate_split(durations, placement, microbatches, capacity, priorities, communication, overlap):
    """Schedule forward, input gradients, and weight gradients with explicit dependencies."""
    stages = len(placement)
    graph = {}
    for batch in range(microbatches):
        for stage, device in enumerate(placement):
            forward = ("F", batch, stage)
            backward = ("I", batch, stage)
            for phase, direction in (("F", -1), ("I", 1)):
                previous = stage + direction
                dependencies = set()
                if 0 <= previous < stages:
                    predecessor = (phase, batch, previous)
                    if placement[previous] != device and communication[phase]:
                        transfer = (phase + "-transfer", batch, stage)
                        link = ("link", *sorted((placement[previous], device)))
                        graph[transfer] = (link, communication[phase], {predecessor})
                        predecessor = transfer
                    dependencies.add(predecessor)
                if phase == "I":
                    dependencies.add(forward)
                graph[(phase, batch, stage)] = (("compute", device), durations[stage][phase], dependencies)
            graph[("W", batch, stage)] = (("compute", device), durations[stage]["W"], {backward})

    done, busy = set(), set()
    activations = dict.fromkeys(placement, 0)
    peaks = activations.copy()
    timeline, events = [], []
    now = 0.0
    phase_index = {"F": 0, "I": 1, "W": 2}
    while graph or events:
        while events and events[0][0] <= now:
            _, resource, tasks = heapq.heappop(events)
            busy.remove(resource)
            for task in tasks:
                phase, _, stage = task
                if phase == "W":
                    activations[placement[stage]] -= 1
                done.add(task)

        ready = {}
        for task, (resource, _, needs) in graph.items():
            if resource not in busy and needs <= done:
                phase, _, stage = task
                if phase != "F" or activations[placement[stage]] < capacity:
                    ready.setdefault(resource, []).append(task)
        for resource, tasks in sorted(ready.items()):
            def priority(task):
                phase, batch, stage = task
                return (batch + priorities[stage][phase_index[phase]] if phase in phase_index else batch, task)

            tasks.sort(key=priority)
            head = tasks[0]
            chosen = (head,)
            if overlap and head[0] in ("F", "I"):
                partner_phase = "I" if head[0] == "F" else "F"
                partner = next((task for task in tasks[1:] if task[0] == partner_phase), None)
                if partner is not None:
                    chosen += (partner,)
            costs = [graph.pop(task)[1] for task in chosen]
            end = now + sum(costs) - (overlap * min(costs) if len(chosen) == 2 else 0)
            busy.add(resource)
            heapq.heappush(events, (end, resource, chosen))
            for phase, batch, stage in chosen:
                device = placement[stage]
                if phase == "F":
                    activations[device] += 1
                    peaks[device] = max(peaks[device], activations[device])
                timeline.append({"resource": resource, "phase": phase, "microbatch": batch,
                                 "stage": stage, "start": now, "end": end, "paired": len(chosen) == 2})
        if not events and graph:
            return None
        if events:
            now = events[0][0]
    return {"makespan": now, "activation_peaks": peaks, "timeline": timeline}


def discover(trace, attempts, seed, microbatches, capacity):
    durations = trace["durations"]
    placements = [tuple(trace["placement"]), *(tuple(row) for row in trace.get("placements", []))]
    communication = {phase: trace.get("communication", {}).get(phase, 0) for phase in ("F", "I")}
    overlap = trace.get("overlap_fraction", 0)
    if not durations or any(len(row) != len(durations) or min(row) < 0 for row in placements):
        raise ValueError("each placement must assign every stage to a nonnegative device")
    if any(not math.isfinite(row[key]) or row[key] <= 0 for row in durations for key in ("F", "I", "W")):
        raise ValueError("split backward requires positive F, I and W durations per stage")
    if not 0 <= overlap <= 1 or any(not math.isfinite(t) or t < 0 for t in communication.values()):
        raise ValueError("invalid measured communication or overlap costs")
    # Reflecting a second equal-sized chunk adds a V-shaped candidate automatically.
    initial_devices = placements[0]
    device_order = tuple(dict.fromkeys(initial_devices))
    if len(initial_devices) == 2 * len(device_order):
        placements.append(device_order + device_order[::-1])
    rng = random.Random(seed)
    initial = (placements[0], ((microbatches, 0, 0),) * len(durations), False)
    seen = set()
    history = []
    best = None
    genome = initial
    baseline = None
    beam = []
    for attempt in range(attempts):
        if attempt:
            for _, parent in beam or [(0, initial)]:
                available = sorted(set(split_mutations(parent, placements, overlap, microbatches)) - seen)
                if available:
                    break
            if not available:
                break
            candidate = rng.choice(available)
        else:
            candidate = initial
            parent = None
        seen.add(candidate)
        placement, priorities, paired = candidate
        result = simulate_split(durations, placement, microbatches, capacity, priorities,
                                communication, overlap if paired else 0)
        if attempt == 0:
            baseline = result
        history.append({"placement": placement, "priorities": priorities, "overlap": paired,
                        "parent": parent,
                        "makespan": result["makespan"] if result else None})
        if result:
            beam.append((result["makespan"], candidate))
            beam.sort()
            del beam[4:]
            if best is None or result["makespan"] < best["makespan"]:
                best, genome = result, candidate
    return {"baseline": baseline, "best": best, "genome": genome, "history": history}


def split_mutations(parent, placements, overlap, microbatches):
    placement, priorities, paired = parent
    for row in placements:
        yield row, priorities, paired
    # A swap preserves the number of virtual stages assigned to each device.
    for left, right in combinations(range(len(placement)), 2):
        if placement[left] != placement[right]:
            swapped = list(placement)
            swapped[left], swapped[right] = swapped[right], swapped[left]
            yield tuple(swapped), priorities, paired
    if overlap:
        yield placement, priorities, not paired
    for stage, priority in enumerate(priorities):
        for phase in range(3):
            for bias in (-microbatches, 0, microbatches):
                row = (*priority[:phase], bias, *priority[phase + 1:])
                yield placement, (*priorities[:stage], row, *priorities[stage + 1:]), paired


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("--microbatches", type=int, default=8)
    cli.add_argument("--activations-per-stage", type=int, default=4)
    cli.add_argument("--attempts", type=int, default=256)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--discover", action="store_true", help="Search split-backward and V-shaped placements")
    args = cli.parse_args()
    if min(args.microbatches, args.activations_per_stage, args.attempts) < 1:
        cli.error("microbatches, activation capacity and attempts must be positive")
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    searcher = discover if args.discover else search
    result = searcher(trace, args.attempts, args.seed, args.microbatches, args.activations_per_stage)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["best"] else 1)
