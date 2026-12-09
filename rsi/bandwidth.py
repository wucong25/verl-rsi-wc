"""Measure reference Ascend link rates or summarize workload profiler exports."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import time


def positive(value):
    return value if type(value) in (float, int) and math.isfinite(value) and value > 0 else 0


def collect_links(node, totals):
    for name, child in node.items():
        if not isinstance(child, dict) or name.lower() == "total op info":
            continue
        if "Communication Bandwidth Info" not in child:
            collect_links(child, totals)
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


def transport_rate(mib, duration_ms, reference):
    rate = mib * 1024**2 / duration_ms / 1e6
    result = {"active_gb_s": rate, "mebibytes": mib, "active_ms": duration_ms}
    if reference:
        result["rate_vs_reference"] = rate / reference
    return result


def database_profile(root, ceilings):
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
                name: transport_rate(mib, duration, ceilings.get(name))
                for name, mib, duration in db.execute("""
                    SELECT transport_type, SUM(transit_size), SUM(transit_time) FROM CommAnalyzerBandwidth
                    WHERE transit_size > 0 AND transit_time > 0 AND LOWER(hccl_op_name) <> 'total op info'
                    GROUP BY transport_type
                """)
            }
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
            count, duration_ns, byte_count, sized_ns = db.execute("""
                SELECT COUNT(*), SUM(t.endNs - t.startNs),
                       SUM(CASE WHEN m.size > 0 THEN m.size END),
                       SUM(CASE WHEN m.size > 0 THEN t.endNs - t.startNs END)
                FROM MEMCPY_INFO m
                JOIN ENUM_MEMCPY_OPERATION op ON m.memcpyOperation = op.id
                JOIN TASK t ON m.globalTaskId = t.globalTaskId
                WHERE LOWER(op.name) IN ('host to device', 'host to device ex') AND t.endNs > t.startNs
            """).fetchone()
            if not count:
                continue
            row = {"count": count, "sum_duration_us": duration_ns / 1000, "bytes_with_size": byte_count or 0}
            if sized_ns:
                row["active_gb_s"] = byte_count / sized_ns
                if "H2D" in ceilings:
                    row["rate_vs_reference"] = row["active_gb_s"] / ceilings["H2D"]
            copies[str(path.relative_to(root))] = row
    return ranks, copies


def summarize(root, ceilings=None):
    ceilings = ceilings or {}
    ranks = {}
    for path in sorted(root.rglob("communication.json")):
        totals = defaultdict(float)
        collect_links(json.loads(path.read_text(encoding="utf-8")), totals)
        transports = {}
        for key in list(totals):
            if key.endswith("_mb"):
                name = key.removesuffix("_mb")
                transports[name] = transport_rate(totals[key], totals[name + "_ms"], ceilings.get(name))
        ranks[str(path.relative_to(root))] = {
            "sum_collective_ms": totals["elapsed_ms"], "sum_wait_ms": totals["wait_ms"], "transports": transports,
        }

    copies = {}
    for path in sorted(root.rglob("trace_view.json")):
        trace = json.loads(path.read_text(encoding="utf-8"))
        entries = trace if isinstance(trace, list) else trace.get("traceEvents", [])
        byte_count = count = 0
        total_us = sized_us = 0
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
        if count:
            row = {"count": count, "sum_duration_us": total_us, "bytes_with_size": byte_count}
            if sized_us:
                row["active_gb_s"] = byte_count / sized_us / 1000
                if "H2D" in ceilings:
                    row["rate_vs_reference"] = row["active_gb_s"] / ceilings["H2D"]
            copies[str(path.relative_to(root))] = row
    db_ranks, db_copies = database_profile(root, ceilings)
    if not ranks and not copies and not db_ranks and not db_copies:
        raise ValueError(f"{root}: no supported communication or H2D profiler events")
    return {"communication": ranks | db_ranks, "h2d": copies | db_copies}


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
    cli.add_argument("--reference", type=Path, help="JSON mapping transport names and H2D to reference GB/s")
    cli.add_argument("--sizes-mib", nargs="+", type=int, default=[4, 32, 128])
    cli.add_argument("--repeats", type=int, default=8)
    args = cli.parse_args()
    if min(args.sizes_mib) < 1 or args.repeats < 1:
        cli.error("sizes and repetitions must be positive")
    ceilings = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else {}
    if any(not positive(value) for value in ceilings.values()):
        cli.error("reference bandwidths must be positive")
    result = summarize(args.trace, ceilings) if args.trace else probe(args.sizes_mib, args.repeats)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
