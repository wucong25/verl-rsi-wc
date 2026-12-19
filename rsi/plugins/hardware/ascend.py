"""Ascend hardware adapters selected by observed driver capabilities."""

from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
import json
import os
import re
import statistics
from rsi.sandbox import process as subprocess
import sys

from rsi.plugins.hardware import chips
from rsi.plugins.hardware.base import HardwareBackend

ACL_HOST_REG_PINNED = 0x10000000
ACL_MEMCPY_HOST_TO_DEVICE = 1
# Kept for backward compatibility; chips.GENERIC_LINK_COST is the union table.
LINK_COST = chips.GENERIC_LINK_COST


def smi(*args, required=False, timeout=15):
    try:
        result = subprocess.run(["npu-smi", "info", *args], capture_output=True, text=True,
                                errors="replace", timeout=timeout, check=True, env=os.environ | {"LC_ALL": "C"})
        return result.stdout
    except (OSError, subprocess.SubprocessError):
        if required:
            raise
        return ""


def parse_mapping(output):
    columns = ["NPU ID", "Chip ID", "Chip Logic ID", "Chip Phy-ID", "Chip Name"]
    devices = {}
    for line in output.splitlines():
        line = line.strip()
        if line.startswith("NPU ID"):
            columns = re.split(r"\s{2,}", line)
            continue
        fields = line.split(maxsplit=len(columns) - 1)
        if len(fields) != len(columns):
            continue
        row = dict(zip(columns, fields))
        card = row.get("NPU ID", "")
        chip = row.get("Chip ID", "0")
        logical = row.get("Chip Logic ID", card)
        physical = row.get("Chip Phy-ID", "")
        if not (card.isdecimal() and chip.isdecimal() and logical.isdecimal()):
            continue
        if logical in devices:
            raise ValueError(f"Ambiguous npu-smi mapping for logical device {logical}")
        devices[logical] = {"card": int(card), "chip": int(chip),
                            "physical": int(physical) if physical.isdecimal() else None,
                            "chip_name": row.get("Chip Name"),
                            "addressing": "chip_logic_id" if "Chip Logic ID" in row else "npu_id"}
    return devices


def parse_topology(output, devices):
    physical = {f"Phy-ID{row['physical']}": logical for logical, row in devices.items() if row["physical"] is not None}
    logical_ids = {f"NPU{logical}": logical for logical in devices}
    columns, affinity_column = [], None
    fabric = {}
    cpu_affinity = {}
    for line in output.splitlines():
        fields = line.split()
        if not fields:
            continue
        labels, affinity, _ = line.partition("CPU Affinity")
        candidate = labels.split()
        if candidate and all(re.fullmatch(r"(?:Phy-ID|NPU|NIC)\d+", field) for field in candidate):
            columns = candidate
            affinity_column = len(columns) + 1 if affinity else None
            continue
        row = fields[0]
        ids = physical if row.startswith("Phy-ID") else logical_ids
        if row not in ids or not columns or len(fields) <= len(columns):
            continue
        logical = ids[row]
        links = {ids[peer]: link for peer, link in zip(columns, fields[1:])
                 if peer in ids and re.fullmatch(r"[A-Z][A-Z0-9_]*", link) and link not in {"NA", "UNKNOWN"}}
        if links:
            fabric.setdefault(logical, {}).update(links)
        if affinity_column is not None and affinity_column < len(fields):
            mask = fields[affinity_column]
            if re.fullmatch(r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*", mask):
                cpu_affinity[logical] = mask
    return fabric, cpu_affinity


def parse_hbm(output, devices):
    by_card_chip = {(row["card"], row["chip"]): logical for logical, row in devices.items()}
    by_npu = {row["card"]: logical for logical, row in devices.items() if row["addressing"] == "npu_id"}
    card = None
    readings = {}
    if "HBM-Usage(MB)" not in output:
        return readings
    for line in output.splitlines():
        fields = [field.strip() for field in line.strip().strip("|").split("|")]
        if len(fields) not in (3, 4):
            continue
        if not re.fullmatch(r"(?:[\da-fA-F]+:[\da-fA-F:.]+|NA)", fields[-2]):
            match = re.match(r"^(\d+)(?:\s|$)", fields[0])
            if match:
                card = int(match[1])
            continue
        usage = re.search(r"(\d+)\s*/\s*(\d+)$", fields[-1])
        if not usage or card is None:
            continue
        slot = fields[0].split()
        chip = int(slot[0]) if slot and slot[0].isdecimal() else 0
        logical = by_card_chip.get((card, chip)) if slot else by_npu.get(card)
        used, capacity = map(int, usage.groups())
        if logical in devices and capacity and used <= capacity:
            readings[logical] = (used / 1024, capacity / 1024)
        card = None
    return readings


class AscendBackend(HardwareBackend):
    @cached_property
    def mapping(self):
        return parse_mapping(smi("-m", required=True))

    def discover_devices(self, devices):
        mapping = self.mapping
        unknown = {str(device) for device in devices} - mapping.keys()
        if unknown:
            raise ValueError(f"NPU logical IDs absent in npu-smi mapping: {sorted(unknown)}")
        fabric, cpu_affinity = parse_topology(smi("-t", "topo"), mapping)
        selected = {str(device): mapping[str(device)] | {"fabric_cpu_list": cpu_affinity.get(str(device))}
                    for device in devices}

        def describe(device):
            selector = ("-i", str(device["card"]))
            if device["addressing"] == "chip_logic_id":
                selector += ("-c", str(device["chip"]))
            board = smi("-t", "board", *selector)
            memory = smi("-t", "memory", *selector)
            bdf = re.search(r"PCIe Bus Info\s*:\s*([0-9a-f:.]+)", board, re.I)
            product = re.search(r"NPU Name\s*:\s*(\S[^\r\n]*)", board)
            firmware = re.search(r"Firmware Version\s*:\s*(\S+)", board)
            hbm = re.search(r"HBM Capacity\(MB\)\s*:\s*(\d+)", memory)
            profile = chips.identify(device.get("chip_name"), product[1].strip() if product else None)
            return device | {
                "pci_bdf": bdf[1].lower() if bdf else None,
                "product_id": product[1].strip() if product else None,
                "chip_family": profile.family if profile else None,
                "firmware": firmware[1] if firmware else None,
                "hbm_capacity_gib": int(hbm[1]) / 1024 if hbm else None,
            }

        with ThreadPoolExecutor(max_workers=4) as executor:
            details = dict(zip(selected, executor.map(describe, selected.values())))
        if any(device["hbm_capacity_gib"] is None for device in details.values()):
            for logical, (_, capacity) in parse_hbm(smi(), mapping).items():
                if logical in details and details[logical]["hbm_capacity_gib"] is None:
                    details[logical]["hbm_capacity_gib"] = capacity
        links = {logical: {peer: label for peer, label in fabric.get(logical, {}).items() if peer in selected}
                 for logical in selected}
        return details, links, "npu-smi info -t topo" if fabric else None

    def read_hbm(self):
        return {device: used for device, (used, _) in parse_hbm(smi(required=True, timeout=5), self.mapping).items()}

    def probe_h2d(self, device, nodes, size_mib, repeats):
        try:
            result = subprocess.run(
                [sys.executable, "-m", "rsi.bandwidth", "--numa-nodes", json.dumps(nodes),
                 "--sizes-mib", str(size_mib), "--repeats", str(repeats)],
                capture_output=True, text=True, timeout=180, env=os.environ | {"ASCEND_RT_VISIBLE_DEVICES": str(device)},
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"H2D probe timed out for device {device}") from error
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or f"H2D probe exited {result.returncode} for device {device}")
        if not result.stdout.strip():
            raise RuntimeError(f"H2D probe produced no report for device {device}")
        return json.loads(result.stdout.splitlines()[-1])["samples"]

    def link_cost(self, link, family=None):
        return chips.link_cost(link, family)

    def rollout_order(self, devices, width):
        # The CANN runtime on the supported colocated vLLM path requires ascending IDs.
        return tuple(device for start in range(0, len(devices), width)
                     for device in sorted(devices[start:start + width], key=int))


def numa_probe(nodes, mib, repeats):
    """Measure one isolated NPU, with the host allocation verified on each tested node."""
    import ctypes
    import mmap

    import torch
    import torch_npu  # noqa: F401

    from rsi.runtime.affinity import MemoryPolicy

    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    if len(visible) != 1 or not visible[0].isdecimal():
        raise ValueError("NUMA probe requires one NPU in ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    byte_count = mib * 1024**2
    accelerator = torch.empty(byte_count, dtype=torch.uint8, device="npu:0")
    stream = torch.npu.current_stream()
    acl = ctypes.CDLL("libascendcl.so")
    if not hasattr(acl, "aclrtHostRegisterV2"):
        raise RuntimeError("CANN does not expose aclrtHostRegisterV2 for the verified pinned H2D probe")
    acl.aclrtHostRegisterV2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    acl.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
    acl.aclrtMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                   ctypes.c_int, ctypes.c_void_p]

    def check(code, name):
        if code:
            raise RuntimeError(f"{name} returned ACL error {code}")

    policy = MemoryPolicy()
    initial = policy.current()
    initial_cpus = os.sched_getaffinity(0)
    results = []
    try:
        for node in nodes:
            cpus = set(nodes[node]) & initial_cpus
            os.sched_setaffinity(0, cpus)
            policy.set("bind", [int(node)])
            # Driver-owned torch pinned mappings can be PFN-mapped, which hides their NUMA residency.
            with mmap.mmap(-1, byte_count, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as host:
                address = ctypes.addressof(ctypes.c_ubyte.from_buffer(host))
                ctypes.memset(address, 1, byte_count)
                check(acl.aclrtHostRegisterV2(address, byte_count, ACL_HOST_REG_PINNED), "aclrtHostRegisterV2")
                try:
                    sample_nodes = {policy.page_node(address + offset) for offset in range(0, byte_count, 1024**2)}
                    if sample_nodes != {int(node)}:
                        results.append({"source_numa": int(node), "observed_numa": sorted(sample_nodes),
                                        "reason": "pinned pages differ from requested source node"})
                        continue
                    start = torch.npu.Event(enable_timing=True)
                    end = torch.npu.Event(enable_timing=True)
                    samples = []
                    for iteration in range(repeats + 2):
                        start.record(stream)
                        check(acl.aclrtMemcpyAsync(accelerator.data_ptr(), byte_count, address,
                                                 byte_count, ACL_MEMCPY_HOST_TO_DEVICE, stream.npu_stream), "aclrtMemcpyAsync")
                        end.record(stream)
                        end.synchronize()
                        elapsed_ms = start.elapsed_time(end)
                        if iteration >= 2 and elapsed_ms > 0:
                            samples.append(byte_count / elapsed_ms / 1e6)
                finally:
                    stream.synchronize()
                    check(acl.aclrtHostUnregister(address), "aclrtHostUnregister")
            if len(samples) != repeats:
                raise RuntimeError("H2D probe did not produce the expected NPU event timings")
            results.append({"source_numa": int(node), "observed_numa": sorted(sample_nodes),
                            "bytes": byte_count, "active_gb_s": statistics.median(samples),
                            "timing": "npu_event", "pinned": True, "async": True, "concurrency": 1})
    finally:
        os.sched_setaffinity(0, initial_cpus)
        policy.set(*initial)
    return {"device": visible[0], "samples": results}
