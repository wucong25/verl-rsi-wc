"""Discover accelerator fabric and Linux CPU/NUMA resources visible to a trial."""

import argparse
import os
from pathlib import Path
import re
import socket

from .hardware import backend
from .population import write_json


def cpu_list(value):
    cpus = set()
    for item in value.strip().split(","):
        if item:
            low, _, high = item.partition("-")
            cpus.update(range(int(low), int(high or low) + 1))
    return sorted(cpus)


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def discover(devices, sysfs=Path("/sys"), proc=Path("/proc"), hardware="ascend"):
    allowed = set(os.sched_getaffinity(0))
    status = dict(line.split(":", 1) for line in read(proc / "self/status").splitlines() if ":" in line)
    memory_nodes = cpu_list(status.get("Mems_allowed_list", ""))
    nodes = {}
    for path in sorted((sysfs / "devices/system/node").glob("node[0-9]*")):
        node = int(path.name[4:])
        cpus = sorted(allowed.intersection(cpu_list(read(path / "cpulist"))))
        cores = {}
        for cpu in cpus:
            siblings = cpu_list(read(sysfs / f"devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"))
            cores.setdefault(tuple(siblings or [cpu]), []).append(cpu)
        total = re.search(r"MemTotal:\s+(\d+)", read(path / "meminfo"))
        nodes[str(node)] = {
            "cpus": cpus, "cores": list(cores.values()), "memory_allowed": node in memory_nodes,
            "memory_gib": int(total[1]) / 1024**2 if total else None,
        }
    details, fabric, fabric_source = backend(hardware).discover_devices(devices)
    for device in details.values():
        bdf = device.get("pci_bdf")
        pci = sysfs / "bus/pci/devices" / bdf if bdf else None
        numa = read(pci / "numa_node") if pci else ""
        locality = cpu_list(read(pci / "local_cpulist")) if pci else []
        # A nonempty mask entirely inside one node is evidence only when it narrows the CPU set.
        if numa.isdecimal() and numa in nodes:
            numa_node, source = int(numa), "pci_numa_node"
        else:
            numa_node = source = None
            for candidate, origin in ((locality, "pci_local_cpulist"),
                                      (cpu_list(device.get("fabric_cpu_list") or ""), "fabric_cpu_affinity")):
                intersection = allowed.intersection(candidate)
                matches = [int(node) for node, info in nodes.items() if intersection.issubset(info["cpus"])]
                if intersection and intersection != allowed and len(matches) == 1:
                    numa_node, source = matches[0], origin
                    break
        device.update(numa_node=numa_node, numa_source=source)
    return {
        "version": 1, "backend": hardware, "host": socket.gethostname(), "effective_cpus": sorted(allowed),
        "effective_memory_nodes": memory_nodes, "numa": nodes, "devices": details,
        "fabric_source": fabric_source, "links": fabric,
    }


def h2d_locality(inventory, devices, size_mib, repeats):
    nodes = {node: info["cpus"] for node, info in inventory["numa"].items() if info["cpus"] and info["memory_allowed"]}
    if not nodes:
        raise ValueError("No NUMA nodes have both allocatable memory and CPUs")
    hardware = backend(inventory.get("backend", "ascend"))
    for device in devices:
        info = inventory["devices"][str(device)]
        try:
            samples = hardware.probe_h2d(device, nodes, size_mib, repeats)
        except (OSError, RuntimeError, ValueError) as error:
            info["h2d_error"] = str(error)[-2500:]
            continue
        info["h2d_samples"] = samples
        rates = [row for row in samples if row.get("active_gb_s", 0) > 0]
        if rates:
            info["best_h2d_numa"] = max(rates, key=lambda row: row["active_gb_s"])["source_numa"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend", default="ascend", help="Hardware backend used for accelerator discovery")
    cli.add_argument("--devices", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--measure-h2d", action="store_true", help="Probe each allowed NUMA source for each selected NPU")
    cli.add_argument("--h2d-mib", type=int, default=32)
    cli.add_argument("--repeats", type=int, default=8)
    args = cli.parse_args()
    devices = [int(item) for item in args.devices.split(",")]
    if min(devices) < 0 or len(set(devices)) != len(devices) or min(args.h2d_mib, args.repeats) < 1:
        cli.error("devices must be distinct nonnegative IDs; probe budget must be positive")
    inventory = discover(devices, hardware=args.backend)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, inventory)
    if args.measure_h2d:
        h2d_locality(inventory, devices, args.h2d_mib, args.repeats)
        write_json(args.output, inventory)


if __name__ == "__main__":
    main()
