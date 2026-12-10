"""Measure reference Ascend link rates or summarize workload profiler exports."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import time


def positive(value):
    return value if type(value) in (float, int) and math.isfinite(value) and value > 0 else 0


def collect_links(node, totals, histograms):
    for name, child in node.items():
        if not isinstance(child, dict) or name.lower() == "total op info":
            continue
        if "Communication Bandwidth Info" not in child:
            collect_links(child, totals, histograms)
            continue
        times = child.get("Communication Time Info", {})
        totals["wait_ms"] += positive(times.get("Wait Time(ms)"))
        totals["elapsed_ms"] += positive(times.get("Elapse Time(ms)"))
        for transport, data in child["Communication Bandwidth Info"].items():
            size = positive(data.get("Transit Size(MB)"))
            duration = positive(data.get("Transit Time(ms)"))
            if size and duration:
                totals[transport + "_mb"] += size
                totals[transport + "_ms"] += duration
                histograms[transport][size] += 1


def transport_rate(mib, duration_ms):
    rate = mib * 1024**2 / duration_ms / 1e6
    return {"active_gb_s": rate, "mebibytes": mib, "active_ms": duration_ms}


def database_profile(root):
    ranks, copies = {}, {}
    for path in sorted(root.rglob("analysis.db")):
        if (path.parent / "communication.json").is_file():
            continue
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"CommAnalyzerTime", "CommAnalyzerBandwidth"} <= tables:
                continue
            elapsed, wait, count = db.execute("""
                SELECT SUM(elapse_time), SUM(wait_time), COUNT(*) FROM CommAnalyzerTime
                WHERE LOWER(hccl_op_name) <> 'total op info'
            """).fetchone()
            if not count:
                continue
            transports = {
                name: transport_rate(mib, duration)
                for name, mib, duration in db.execute("""
                    SELECT transport_type, SUM(transit_size), SUM(transit_time) FROM CommAnalyzerBandwidth
                    WHERE transit_size > 0 AND transit_time > 0 AND LOWER(hccl_op_name) <> 'total op info'
                    GROUP BY transport_type
                """)
            }
            for name, mib, count in db.execute("""
                SELECT transport_type, transit_size, COUNT(*) FROM CommAnalyzerBandwidth
                WHERE transit_size > 0 AND transit_time > 0 AND LOWER(hccl_op_name) <> 'total op info'
                GROUP BY transport_type, transit_size ORDER BY transport_type, transit_size
            """):
                transports[name].setdefault("transit_size_counts_mib", []).append([mib, count])
            ranks[str(path.relative_to(root))] = {
                "sum_collective_ms": elapsed or 0, "sum_wait_ms": wait or 0, "transports": transports,
            }
    for path in sorted(root.rglob("ascend_pytorch_profiler*.db")):
        if (path.parent / "trace_view.json").is_file():
            continue
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"MEMCPY_INFO", "ENUM_MEMCPY_OPERATION", "TASK"} <= tables:
                continue
            stats = db.execute("""
                SELECT m.size, COUNT(*), SUM(t.endNs - t.startNs)
                FROM MEMCPY_INFO m
                JOIN ENUM_MEMCPY_OPERATION op ON m.memcpyOperation = op.id
                JOIN TASK t ON m.globalTaskId = t.globalTaskId
                WHERE LOWER(op.name) IN ('host to device', 'host to device ex') AND t.endNs > t.startNs
                GROUP BY m.size ORDER BY m.size
            """).fetchall()
            if not stats:
                continue
            sized = [(size, count, ns) for size, count, ns in stats if positive(size)]
            byte_count = sum(size * count for size, count, _ in sized)
            sized_ns = sum(ns for _, _, ns in sized)
            row = {"count": sum(count for _, count, _ in stats), "sum_duration_us": sum(ns for _, _, ns in stats) / 1000,
                   "bytes_with_size": byte_count, "size_counts_bytes": [[size, count] for size, count, _ in sized]}
            if sized_ns:
                row["active_gb_s"] = byte_count / sized_ns
            copies[str(path.relative_to(root))] = row
    return ranks, copies


def summarize(root, reference=None, scope=None):
    ranks = {}
    for path in sorted(root.rglob("communication.json")):
        totals = defaultdict(float)
        histograms = defaultdict(Counter)
        collect_links(json.loads(path.read_text(encoding="utf-8")), totals, histograms)
        transports = {}
        for key in list(totals):
            if key.endswith("_mb"):
                name = key.removesuffix("_mb")
                transports[name] = transport_rate(totals[key], totals[name + "_ms"])
                transports[name]["transit_size_counts_mib"] = [list(row) for row in sorted(histograms[name].items())]
        ranks[str(path.relative_to(root))] = {
            "sum_collective_ms": totals["elapsed_ms"], "sum_wait_ms": totals["wait_ms"], "transports": transports,
        }

    copies = {}
    for path in sorted(root.rglob("trace_view.json")):
        trace = json.loads(path.read_text(encoding="utf-8"))
        entries = trace if isinstance(trace, list) else trace.get("traceEvents", [])
        byte_count = count = 0
        total_us = sized_us = 0
        sizes = Counter()
        for event in entries:
            name = event.get("name", "").lower()
            duration = positive(event.get("dur"))
            if event.get("ph") != "X" or not duration or not any(
                word in name for word in ("host to device", "host-to-device", "hosttodevice", "h2d", "htod")
            ):
                continue
            fields = {key.lower(): value for key, value in (event.get("args") or {}).items()}
            size = positive(fields.get("bytes")) or positive(fields.get("size(bytes)"))
            total_us += duration
            count += 1
            if size:
                byte_count += size
                sized_us += duration
                sizes[size] += 1
        if count:
            row = {"count": count, "sum_duration_us": total_us, "bytes_with_size": byte_count,
                   "size_counts_bytes": [list(item) for item in sorted(sizes.items())]}
            if sized_us:
                row["active_gb_s"] = byte_count / sized_us / 1000
            copies[str(path.relative_to(root))] = row
    db_ranks, db_copies = database_profile(root)
    if not ranks and not copies and not db_ranks and not db_copies:
        raise ValueError(f"{root}: no supported communication or H2D profiler events")
    report = {"communication": ranks | db_ranks, "h2d": copies | db_copies}
    if scope is not None or reference:
        attach_references(report, scope, reference)
    return report


def scope_key(basis, transport, scope, transit_sizes=None):
    common = {"hardware", "concurrency"}
    dimensions = ({"devices", "rank", "operations"} if basis == "cann_transport_active"
                  else {"source_numa", "destination", "pinned", "async", "sizes_bytes"})
    if set(scope) != common | dimensions or not isinstance(scope["hardware"], str) or not scope["hardware"]:
        raise ValueError(f"{basis}: missing or unknown scope dimensions")
    if type(scope["concurrency"]) is not int or scope["concurrency"] < 1:
        raise ValueError("Reference scope concurrency must be a positive integer")
    if basis == "cann_transport_active":
        if (not isinstance(transit_sizes, list) or not transit_sizes
                or any(not isinstance(row, list) or len(row) != 2 or not positive(row[0])
                       or type(row[1]) is not int or row[1] < 1 for row in transit_sizes)):
            raise ValueError("Communication reference requires a measured transit-size histogram")
        devices, rank, operations = (scope[name] for name in ("devices", "rank", "operations"))
        if (not isinstance(devices, list) or not devices or any(not isinstance(item, str) or not item for item in devices)
                or len(set(devices)) != len(devices) or type(rank) is not int or not 0 <= rank < len(devices)
                or not isinstance(operations, list) or not operations):
            raise ValueError("Communication scope requires ordered devices, rank and a collective workload")
        for operation in operations:
            if (not isinstance(operation, dict) or set(operation) != {"name", "dtype", "group", "bytes", "count"}
                    or not isinstance(operation["name"], str) or not operation["name"]
                    or not isinstance(operation["dtype"], str) or not operation["dtype"]
                    or not isinstance(operation["group"], list) or rank not in operation["group"]
                    or any(type(peer) is not int or not 0 <= peer < len(devices) for peer in operation["group"])
                    or len(set(operation["group"])) != len(operation["group"])
                    or any(type(operation[name]) is not int or operation[name] < 1 for name in ("bytes", "count"))):
                raise ValueError("Invalid collective operation in communication scope")
    elif basis == "cann_h2d_task_active":
        sizes = scope["sizes_bytes"]
        if (type(scope["source_numa"]) is not int or scope["source_numa"] < 0
                or not isinstance(scope["destination"], str) or not scope["destination"]
                or any(type(scope[name]) is not bool for name in ("pinned", "async"))
                or not isinstance(sizes, list) or not sizes
                or any(not isinstance(row, list) or len(row) != 2 or any(type(v) is not int or v < 1 for v in row)
                       for row in sizes)):
            raise ValueError("Invalid NUMA source, transfer mode or message sizes in H2D scope")
    else:
        raise ValueError(f"Unknown rate basis: {basis}")
    if transit_sizes:
        transit_sizes = [[float(size), count] for size, count in transit_sizes]
    return json.dumps([basis, transport, scope, transit_sizes], sort_keys=True, separators=(",", ":"), allow_nan=False)


def attach_references(report, scope, reference):
    if not isinstance(scope, dict) or set(scope) - {"communication", "h2d"}:
        raise ValueError("Supply a profiler scope manifest with communication and/or h2d rows")
    by_scope = {}
    if reference:
        if not isinstance(reference, dict) or reference.get("version") != 1 or not isinstance(reference.get("observations"), list):
            raise ValueError("Use scoped observations from rsi.bandwidth --trace --scope as references")
        for row in reference["observations"]:
            key = scope_key(row["basis"], row["transport"], row["scope"], row.get("transit_size_counts_mib"))
            if key in by_scope or not positive(row["active_gb_s"]):
                raise ValueError("Reference observations must have unique scopes and positive rates")
            by_scope[key] = row["active_gb_s"]
    observations = []
    for kind, paths in scope.items():
        for path, entry in paths.items():
            if path not in report[kind]:
                raise ValueError(f"Scope points to an absent profiler row: {path}")
            row = report[kind][path]
            channels = row["transports"] if kind == "communication" else {"H2D": row}
            entries = entry if kind == "communication" else {"H2D": entry}
            for transport, dimensions in entries.items():
                if transport not in channels or not positive(channels[transport].get("active_gb_s")):
                    raise ValueError(f"Scope points to a profiler row without measured bytes: {path} {transport}")
                stats = channels[transport]
                basis = "cann_transport_active" if kind == "communication" else "cann_h2d_task_active"
                transit_sizes = stats.get("transit_size_counts_mib")
                key = scope_key(basis, transport, dimensions, transit_sizes)
                if kind == "h2d":
                    sizes = dimensions["sizes_bytes"]
                    if (sizes != stats["size_counts_bytes"]
                            or sum(count for _, count in sizes) != stats["count"]):
                        raise ValueError(f"H2D message sizes do not cover the trace row: {path}")
                record = {"path": path, "basis": basis, "transport": transport,
                          "scope": deepcopy(dimensions), "active_gb_s": stats["active_gb_s"]}
                if transit_sizes:
                    record["transit_size_counts_mib"] = transit_sizes
                observations.append(record)
                if key in by_scope:
                    stats["reference_gb_s"] = by_scope[key]
                    stats["rate_vs_reference"] = stats["active_gb_s"] / by_scope[key]
                elif reference:
                    stats["reference_status"] = "no_matching_scope"
    report.update(version=1, observations=observations)


def probe(sizes, repeats):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.npu.set_device(rank)
    if world > 1:
        dist.init_process_group("hccl")
    results = []
    try:
        for mib in sizes:
            byte_count = mib * 1024**2
            host = torch.zeros(byte_count // 4, dtype=torch.float32, pin_memory=True)
            device = torch.empty_like(host, device=f"npu:{rank}")

            def rate(operation):
                samples = []
                for iteration in range(repeats + 2):
                    device.zero_()
                    torch.npu.synchronize()
                    if world > 1:
                        dist.barrier()
                    started = time.perf_counter()
                    operation()
                    torch.npu.synchronize()
                    if iteration >= 2:
                        samples.append(byte_count / (time.perf_counter() - started) / 1e9)
                return statistics.median(samples)

            row = {"mib": mib, "h2d_gb_s": rate(lambda: device.copy_(host, non_blocking=True))}
            if world > 1:
                bandwidth = rate(lambda: dist.all_reduce(device))
                row.update(allreduce_algorithm_gb_s=bandwidth, allreduce_bus_gb_s=bandwidth * 2 * (world - 1) / world)
            results.append(row)
        return {"local_rank": rank, "world_size": world, "samples": results}
    finally:
        if world > 1:
            dist.destroy_process_group()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trace", type=Path)
    cli.add_argument("--scope", type=Path, help="Trace manifest with exact scope for rows to export or compare")
    cli.add_argument("--reference", type=Path, help="Scoped observations exported from a matching reference trace")
    cli.add_argument("--sizes-mib", nargs="+", type=int, default=[4, 32, 128])
    cli.add_argument("--repeats", type=int, default=8)
    cli.add_argument("--numa-nodes", help="JSON mapping eligible NUMA nodes to effective CPUs for a pinned H2D probe")
    args = cli.parse_args()
    if min(args.sizes_mib) < 1 or args.repeats < 1:
        cli.error("sizes and repetitions must be positive")
    if (args.reference and not args.scope) or (args.scope and not args.trace):
        cli.error("a reference requires --scope for the observed --trace")
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    scope = json.loads(args.scope.read_text(encoding="utf-8")) if args.scope else None
    if args.numa_nodes:
        if args.trace or args.reference or args.scope or len(args.sizes_mib) != 1:
            cli.error("--numa-nodes requires one transfer size and a standalone probe")
        from rsi.plugins.hardware.ascend import numa_probe

        result = numa_probe(json.loads(args.numa_nodes), args.sizes_mib[0], args.repeats)
    else:
        result = summarize(args.trace, reference, scope) if args.trace else probe(args.sizes_mib, args.repeats)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
