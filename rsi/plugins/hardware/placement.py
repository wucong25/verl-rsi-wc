"""Generate rank and NUMA placement candidates for a fixed training configuration."""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

from rsi.plugins.hardware.base import backend


VARIANTS = ("rank", "cpu", "preferred", "combined", "bind", "interleave")


def ordered_devices(inventory, devices, tp, pp, rollout_tp):
    """Prefer tight TP groups, then tight PP peers; costs are ordering hints."""
    devices = tuple(devices)
    if len(devices) % (tp * pp):
        raise ValueError("Placement cohort must divide evenly into TP × PP")
    links = inventory["links"]
    hardware = backend(inventory.get("backend", "ascend"))
    if not any(peer in row for device, row in links.items() for peer in devices if peer != device):
        return []
    device_info = inventory.get("devices", {})

    def family_of(device):
        info = device_info.get(str(device)) or {}
        return info.get("chip_family")

    def cost(left, right):
        return max(hardware.link_cost(links.get(left, {}).get(right), family_of(left) or family_of(right)),
                   hardware.link_cost(links.get(right, {}).get(left), family_of(right) or family_of(left)))

    def score(order):
        # Megatron default rank order places TP first and PP last. EP is left unchanged.
        width = len(order) // pp
        tp_cost = sum(cost(a, b) for offset in range(0, len(order), tp)
                      for a, b in combinations(order[offset:offset + tp], 2))
        pp_cost = sum(cost(order[index], order[index + width]) for index in range(len(order) - width))
        return tp_cost, pp_cost

    order = devices
    while True:
        candidates = []
        for left, right in combinations(range(len(order)), 2):
            proposal = list(order)
            proposal[left], proposal[right] = proposal[right], proposal[left]
            candidates.append(hardware.rollout_order(proposal, rollout_tp))
        updated = min(candidates, key=lambda proposal: (score(proposal), proposal), default=order)
        if score(updated) >= score(order):
            break
        order = updated
    # Keep each vLLM replica's CANN device list sorted while moving it to another rank block.
    alternate = order[rollout_tp:] + order[:rollout_tp]
    return list(dict.fromkeys(candidate for candidate in (order, alternate) if candidate != devices))


def closest_nodes(inventory, devices):
    available = {int(node) for node, info in inventory["numa"].items() if info["cpus"] and info["memory_allowed"]}
    selected = {}
    loads = dict.fromkeys(available, 0)
    for device in devices:
        info = inventory["devices"][device]
        found = [row for row in info.get("h2d_samples", []) if row.get("active_gb_s", 0) > 0
                 and row["source_numa"] in available]
        if found:
            best = max(row["active_gb_s"] for row in found)
            # Balance ranks among near-tied nodes rather than concentrating host optimizer buffers.
            eligible = [row["source_numa"] for row in found if row["active_gb_s"] >= .95 * best]
        else:
            eligible = [info["numa_node"]] if info["numa_node"] in available else []
        if eligible:
            node = min(eligible, key=lambda value: (loads[value], value))
            selected[device] = node
            loads[node] += 1
    return selected


def cpu_slices(inventory, locality, cpu_count):
    slices = {}
    for node in sorted(set(locality.values())):
        devices = [device for device, local in locality.items() if node == local]
        info = inventory["numa"][str(node)]
        cores = info.get("cores", [[cpu] for cpu in info["cpus"]])
        quota = len(cores) // len(devices)
        if not quota or cpu_count > quota:
            raise ValueError(f"NUMA node {node} has too few distinct cores for {len(devices)} ranks")
        for index, device in enumerate(devices):
            first = index * quota
            slices[device] = sorted(cpu for core in cores[first:first + (cpu_count or quota)] for cpu in core)
    return slices


def plans(inventory, devices, tp, pp, variants, cpu_counts, rollout_tp=1):
    devices = tuple(devices)
    if not set(devices) <= inventory["devices"].keys():
        raise ValueError("Requested NPUs are missing from the topology inventory")
    hardware_name = inventory.get("backend", "ascend")
    if backend(hardware_name).rollout_order(devices, rollout_tp) != devices:
        raise ValueError("Baseline device order is incompatible with the rollout backend")
    locality = closest_nodes(inventory, devices)
    ranked = ordered_devices(inventory, devices, tp, pp, rollout_tp)
    nodes = sorted({int(node) for node, info in inventory["numa"].items() if info["memory_allowed"]})
    result, skipped = {}, {}

    def create(order, bindings, strict=False):
        return {"version": 1, "backend": hardware_name, "host": inventory["host"], "visibility_order": list(order),
                "require_rank_order": strict, "bindings": bindings}

    result["baseline"] = create(devices, {}, True)
    for variant in variants:
        if variant in ("rank", "combined") and not ranked:
            skipped[variant] = "no distinct rank order from the available fabric"
            continue
        if variant == "rank":
            result.update({f"rank-{index}": create(order, {}, True) for index, order in enumerate(ranked, 1)})
            continue
        if len(locality) != len(devices):
            skipped[variant] = "one or more NPUs have unknown CPU NUMA locality; collect H2D locality first"
            continue
        if variant == "interleave" and len(nodes) < 2:
            skipped[variant] = "interleave requires multiple memory nodes"
            continue
        policy = {"cpu": "default", "combined": "preferred"}.get(variant, variant)
        for count in cpu_counts:
            name = f"{variant}-{count or 'share'}"
            try:
                slices = cpu_slices(inventory, locality, count)
            except ValueError as error:
                skipped[name] = str(error)
                continue
            bindings = {
                device: {"cpus": slices[device], "policy": policy,
                         "nodes": nodes if policy == "interleave"
                         else [] if policy == "default" else [locality[device]]}
                for device in devices
            }
            # One combined rank order per CPU budget keeps the full-training budget bounded.
            result[name] = create(ranked[0] if variant == "combined" else devices, bindings, True)
    return result, skipped


def search(args, reference, inventory, cards):
    from rsi.plugins.workflows.perf import paired_training, training_args
    from rsi.record.io import write as write_json

    output = args.output.resolve()
    proposals, skipped = plans(inventory, args.devices.split(","), reference["tp"], reference["pp"],
                               args.placement_variants, args.placement_cores, reference["rollout_tp"])
    write_json(output / "topology.json", inventory)
    write_json(output / "placement-search.json", {"plans": proposals, "skipped": skipped})
    if len(proposals) == 1:
        raise SystemExit("No viable placement candidate; see placement-search.json")
    config = reference | {"placement": str(output / "baseline-placement.json")}
    write_json(output / "baseline-placement.json", proposals.pop("baseline"))
    results = {}
    for name, plan in proposals.items():
        directory = output / name
        directory.mkdir(exist_ok=True)
        plan_file = directory / "placement.json"
        write_json(plan_file, plan)
        candidate = reference | {"placement": str(plan_file)}
        previous = args.output
        try:
            args.output = directory
            paired_training(args, config, candidate, cards, reject_candidate_errors=True)
        finally:
            args.output = previous
        report = json.loads((directory / "paired-comparison.json").read_text(encoding="utf-8"))
        results[name] = {key: report.get(key)
                         for key in ("complete", "median_gain", "candidate_accepted", "baseline_feasible", "reason")}
        results[name]["report"] = f"{name}/paired-comparison.json"
        write_json(output / "placement-search.json", {"results": results, "plans": proposals, "skipped": skipped})
    winner = max((name for name, row in results.items() if row["candidate_accepted"]),
                 key=lambda name: results[name]["median_gain"], default=None)
    selected = (reference | {"placement": str(output / winner / "placement.json")}) if winner else (
        config if any(row["baseline_feasible"] for row in results.values()) else None
    )
    if selected:
        write_json(output / "selected-config.json", selected)
    write_json(output / "selection.json", {"winner": winner, "selected": selected, "results": results,
                                           "launch_args": training_args(selected) if selected else None})
    if selected is None:
        raise SystemExit("No viable placement measured; see placement-search.json")


def cluster_plans(nodes, config, fabric, budget):
    """Search contiguous host blocks accepted by verl's strictly packed Ray groups."""
    from rsi.runtime.affinity import validate_cluster

    template = {"version": 1, "backend": "ascend", "require_rank_order": True, "nodes": nodes}
    hosts, local = validate_cluster(template)
    tp, pp, ep = (config[key] for key in ("tp", "pp", "ep"))
    world = local * hosts
    if min(tp, pp, ep, budget) < 1 or world % (tp * pp) or world % (ep * pp):
        raise ValueError("TP, PP and EP must fit the Ray cluster, with a positive search budget")
    stage_size = world // pp
    rates = {}
    for link in fabric:
        key = tuple(sorted((link["left"], link["right"])))
        rate = link["gb_s"]
        if (key in rates or key[0] == key[1] or not set(key) <= {node["node_id"] for node in nodes}
                or not math.isfinite(rate) or rate <= 0):
            raise ValueError("Fabric entries require unique Ray-node pairs and positive measured bandwidth")
        rates[key] = rate
    group_edges = [
        [(base + a, base + b) for base in range(0, world, size) for a, b in combinations(range(size), 2)]
        for size in (tp, ep)
    ] + [[(rank, rank + stage_size) for rank in range(world - stage_size)]]

    def score(order):
        costs = []
        for edges in group_edges:
            unknown = cross = 0
            inverse_rate = 0.
            for a, b in edges:
                left, right = order[a // local], order[b // local]
                if left == right:
                    continue
                cross += 1
                rate = rates.get(tuple(sorted((nodes[left]["node_id"], nodes[right]["node_id"]))))
                if rate is None:
                    unknown += 1
                else:
                    inverse_rate += 1 / rate
            costs.append((cross, unknown, inverse_rate))
        return tuple(costs)

    start = tuple(range(hosts))
    archive = {start: score(start)}
    beam = [start]
    for _ in range(hosts):
        next_round = {}
        for parent in beam:
            for left, right in combinations(range(hosts), 2):
                order = list(parent)
                order[left], order[right] = order[right], order[left]
                key = tuple(order)
                if key not in archive:
                    next_round[key] = score(key)
        if not next_round:
            break
        archive.update(next_round)
        beam = sorted(next_round, key=lambda key: (next_round[key], key))[:budget]
    ranked = sorted(archive, key=lambda key: (archive[key], key))[:budget]
    return [(template | {"nodes": [nodes[index] for index in order]}, archive[order]) for order in ranked]


def main():
    from rsi.record.io import write as write_json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cluster", required=True, type=Path, help="List of Ray node IDs, topology files and device orders")
    cli.add_argument("--base-config", required=True, type=Path, help="Training config with TP, PP and EP")
    cli.add_argument("--fabric", type=Path, help="Optional same-benchmark cross-host measurements")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--width", type=int, default=3)
    args = cli.parse_args()
    nodes = []
    for entry in json.loads(args.cluster.read_text(encoding="utf-8")):
        inventory = json.loads((args.cluster.parent / entry["topology"]).read_text(encoding="utf-8"))
        if inventory.get("backend", "ascend") != "ascend":
            raise ValueError("Cluster rank placement currently requires Ascend inventories")
        order = list(map(str, entry["devices"]))
        if not set(order) <= inventory["devices"].keys():
            raise ValueError("Cluster node order contains devices absent from its inventory")
        nodes.append({"node_id": entry["node_id"], "host": inventory["host"],
                      "visibility_order": order, "bindings": {}})
    fabric = json.loads(args.fabric.read_text(encoding="utf-8")) if args.fabric else {"links": []}
    if fabric["links"] and not fabric.get("benchmark"):
        raise ValueError("Cross-node measurements must identify their common benchmark")
    config = json.loads(args.base_config.read_text(encoding="utf-8"))
    candidates = cluster_plans(nodes, config, fabric["links"], args.width)
    args.output.mkdir(parents=True, exist_ok=False)
    ranked = []
    for index, (candidate, score) in enumerate(candidates, 1):
        filename = f"cluster-placement-{index}.json"
        write_json(args.output / filename, candidate)
        ranked.append({"plan": filename, "topology_cost": dict(zip(("tp", "ep", "pp"), score))})
    write_json(args.output / "cluster-search.json", {"candidates": ranked, "fabric_benchmark": fabric.get("benchmark"),
                                                    "measured_training": False})


if __name__ == "__main__":
    main()
