"""Apply and attest resource placement inside verl's Ray training actors."""

import ctypes
from functools import wraps
from importlib.machinery import PathFinder
import json
import mmap
import os
from pathlib import Path
import re
import socket
import sys

from rsi.runtime.io import write as write_json
from rsi.runtime.osinfo import cpu_list, read

PLAN_ENV = "VERL_RSI_PLACEMENT"
REPORT_ENV = "VERL_RSI_PLACEMENT_REPORT"
POLICIES = {"default": 0, "preferred": 1, "bind": 2, "interleave": 3}
WORKER_MODULE = "verl.single_controller.base.worker"
WORKER_GROUP_MODULE = "verl.single_controller.ray.base"


class MemoryPolicy:
    def __init__(self):
        self.lib = ctypes.CDLL("libnuma.so.1", use_errno=True)
        self.words = ctypes.sizeof(ctypes.c_ulong) * 8
        max_node = self.lib.numa_max_node()
        if max_node < 0:
            raise RuntimeError("Linux NUMA policy is unavailable")
        self.bits = (max_node // self.words + 1) * self.words
        self.mask_type = ctypes.c_ulong * (self.bits // self.words)
        self.lib.set_mempolicy.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong]
        self.lib.get_mempolicy.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulong),
                                          ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong]

    def current(self):
        mode = ctypes.c_int()
        mask = self.mask_type()
        if self.lib.get_mempolicy(ctypes.byref(mode), mask, self.bits, None, 0):
            raise OSError(ctypes.get_errno(), "get_mempolicy failed")
        return mode.value, [node for node in range(self.bits) if mask[node // self.words] & (1 << (node % self.words))]

    def set(self, policy, nodes):
        mode = POLICIES[policy] if isinstance(policy, str) else policy
        mask = self.mask_type()
        for node in nodes:
            if not 0 <= node < self.bits:
                raise ValueError(f"NUMA node {node} outside kernel node mask")
            mask[node // self.words] |= 1 << (node % self.words)
        if self.lib.set_mempolicy(mode, mask if nodes else None, self.bits if nodes else 0):
            raise OSError(ctypes.get_errno(), f"set_mempolicy failed for {policy} on nodes {nodes}")
        observed = self.current()
        if observed != (mode, nodes):
            raise RuntimeError(f"NUMA policy mismatch: requested {(mode, nodes)}, got {observed}")
        return observed

    def page_node(self, address):
        node = ctypes.c_int()
        if self.lib.get_mempolicy(ctypes.byref(node), None, 0, address, 3):
            raise OSError(ctypes.get_errno(), "cannot determine page NUMA residency")
        return node.value


def validate_plan(plan, devices):
    if (plan.get("version") != 1 or plan.get("host") != socket.gethostname()
            or type(plan.get("require_rank_order")) is not bool):
        raise ValueError("Placement must be a version 1 plan for this host")
    order = plan["visibility_order"]
    if len(order) != len(devices) or set(map(int, order)) != set(devices):
        raise ValueError("Placement must use the exact trial device cohort")
    if not set(plan["bindings"]) <= set(order):
        raise ValueError("Binding has a device outside the trial cohort")
    for binding in plan["bindings"].values():
        policy, nodes = binding["policy"], binding["nodes"]
        cpus = binding["cpus"]
        if (policy not in POLICIES or nodes != sorted(set(nodes)) or not cpus or cpus != sorted(set(cpus))
                or any(type(value) is not int or value < 0 for value in [*cpus, *nodes])
                or (policy == "default" and nodes)
                or (policy in ("preferred", "bind") and len(nodes) != 1)
                or (policy == "interleave" and len(nodes) < 2)):
            raise ValueError("Invalid NUMA binding in placement plan")


def rank_targets(plan):
    if "nodes" not in plan:
        return [(None, plan, device) for device in plan["visibility_order"]]
    return [(node["node_id"], node, device) for node in plan["nodes"] for device in node["visibility_order"]]


def validate_cluster(plan):
    nodes = plan["nodes"]
    if plan.get("version") != 1 or plan.get("require_rank_order") is not True or len(nodes) < 2:
        raise ValueError("Cluster placement needs at least two version 1 node plans")
    size = len(nodes[0]["visibility_order"])
    ids = set()
    for node in nodes:
        node_id = node["node_id"]
        order = node["visibility_order"]
        if (not re.fullmatch(r"[a-f0-9]{56}", node_id) or node_id in ids or not node["host"]
                or not size or len(order) != size or len(set(order)) != size
                or any(not item.isdecimal() for item in order) or node["bindings"]):
            raise ValueError("Cluster placement requires distinct Ray nodes with equal-sized device cohorts")
        ids.add(node_id)
    return len(nodes), size


def ordered_ray_groups(groups, plan):
    import ray
    from ray.util import placement_group_table

    nodes, slots = validate_cluster(plan)
    expected = [node["node_id"] for node in plan["nodes"]]
    actual = {node["NodeID"]: node["Resources"]["NPU"] for node in ray.nodes()
              if node["Alive"] and node["Resources"].get("NPU", 0)}
    if actual != dict.fromkeys(expected, slots) or len(groups) != nodes:
        raise RuntimeError(f"Live Ray NPU resources differ from the placement plan: {actual}")
    by_node = {}
    for group in groups:
        bundles = placement_group_table(group)["bundles_to_node_id"]
        node_ids = set(bundles.values())
        if len(node_ids) != 1 or group.bundle_count != slots:
            raise RuntimeError("Cross-node placement requires one full, strictly packed resource pool per node")
        node_id = node_ids.pop()
        if node_id not in actual or node_id in by_node:
            raise RuntimeError("Ray allocated an unexpected or duplicate placement-group node")
        by_node[node_id] = group
    return [by_node[node_id] for node_id in expected]


def apply_worker():
    plan_path = os.environ.get(PLAN_ENV)
    if not plan_path or os.environ.get("WG_BACKEND") != "ray" or os.environ.get("DISABLE_WORKER_INIT") == "1":
        return
    import ray

    context = ray.get_runtime_context()
    ids = context.get_accelerator_ids().get("NPU", [])
    if not ids:  # CPU-only verl Worker
        return
    if len(ids) != 1 or os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != ids[0]:
        raise RuntimeError(f"Expected a single Ray-owned NPU; got {ids} and "
                           f"{os.environ.get('ASCEND_RT_VISIBLE_DEVICES')}")
    device = ids[0]
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    rank = int(os.environ["RANK"])
    targets = rank_targets(plan)
    if not 0 <= rank < len(targets):
        raise RuntimeError(f"Ray rank {rank} outside the requested placement")
    node_id, local_plan, requested = targets[rank]
    actual_node = context.get_node_id()
    if (device not in local_plan["visibility_order"] or (plan["require_rank_order"] and requested != device)
            or (node_id is not None and actual_node != node_id) or socket.gethostname() != local_plan["host"]):
        raise RuntimeError(f"Ray rank {rank} got {actual_node}/{device}; requested {node_id}/{requested}")
    binding = local_plan["bindings"].get(device, {"cpus": [], "policy": "default", "nodes": []})
    cpus = binding["cpus"]
    if cpus:
        if not set(cpus) <= os.sched_getaffinity(0):
            raise RuntimeError(f"CPU binding for NPU {device} falls outside worker cpuset")
        for task in Path("/proc/self/task").iterdir():
            try:
                os.sched_setaffinity(int(task.name), cpus)
            except ProcessLookupError:
                continue
        if sorted(os.sched_getaffinity(0)) != cpus:
            raise RuntimeError("Worker CPU affinity differs from the requested mask")
    policy, nodes = binding["policy"], binding["nodes"]
    memory_observation = None
    sampled_nodes = []
    if policy != "default":
        status = read(Path("/proc/self/status"))
        match = re.search(r"^Mems_allowed_list:\s*(.+)$", status, re.M)
        if not match or not set(nodes) <= set(cpu_list(match[1])):
            raise RuntimeError(f"Memory binding for NPU {device} falls outside worker cpuset")
        memory = MemoryPolicy()
        memory_observation = memory.set(policy, nodes)
        pages = max(16, 2 * len(nodes))
        with mmap.mmap(-1, pages * mmap.PAGESIZE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as scratch:
            address = ctypes.addressof(ctypes.c_ubyte.from_buffer(scratch))
            ctypes.memset(address, 1, len(scratch))
            sampled_nodes = sorted({memory.page_node(address + page * mmap.PAGESIZE) for page in range(pages)})
        if policy == "bind" and sampled_nodes != nodes:
            raise RuntimeError(f"Strict memory binding used unexpected NUMA nodes: {sampled_nodes}")
    group = os.environ["WG_PREFIX"]
    write_json(Path(os.environ[REPORT_ENV]) / f"{context.get_actor_id()}.json", {
        "group": group, "rank": rank, "world_size": int(os.environ["WORLD_SIZE"]),
        "node_id": actual_node, "host": socket.gethostname(), "device": device,
        "effective_cpus": sorted(os.sched_getaffinity(0)), "memory_policy": memory_observation,
        "first_touch_nodes": sampled_nodes,
    })


def verify_reports(directory, plan):
    groups = {}
    for path in directory.glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        ranks = groups.setdefault(row["group"], {})
        if row["rank"] in ranks:
            raise ValueError(f"Duplicate rank evidence in {row['group']}")
        ranks[row["rank"]] = row
    targets = rank_targets(plan)
    for ranks in groups.values():
        if set(ranks) != set(range(len(targets))):
            continue
        rows = [ranks[rank] for rank in range(len(targets))]
        if len({(row["node_id"], row["device"]) for row in rows}) != len(rows):
            raise ValueError("Worker evidence conflicts with placement plan")
        if "nodes" not in plan and len({row["node_id"] for row in rows}) != 1:
            raise ValueError("Single-host placement spans multiple Ray nodes")
        for row, (node_id, node, device) in zip(rows, targets):
            if (row["device"] not in node["visibility_order"] or (plan["require_rank_order"] and row["device"] != device)
                    or (node_id is not None and row["node_id"] != node_id)
                    or row["host"] != node["host"] or row["world_size"] != len(targets)):
                raise ValueError("Worker evidence conflicts with placement plan")
            binding = node["bindings"].get(row["device"])
            if binding and (row["effective_cpus"] != binding["cpus"] or (
                binding["policy"] != "default" and row["memory_policy"] != [POLICIES[binding["policy"]], binding["nodes"]]
            )):
                raise ValueError("Worker evidence conflicts with CPU/NUMA binding")
        return rows
    raise ValueError(f"Missing complete Ray worker placement reports in {directory}")


class WorkerImportHook:
    """Hook the opt-in verl base constructor after import and before model allocation."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (WORKER_MODULE, WORKER_GROUP_MODULE):
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None:
            return None
        execute = spec.loader.exec_module

        def exec_module(module):
            execute(module)
            if fullname == WORKER_GROUP_MODULE:
                plan = json.loads(Path(os.environ[PLAN_ENV]).read_text(encoding="utf-8"))
                if "nodes" in plan:
                    module.sort_placement_group_by_node_ip = lambda groups: ordered_ray_groups(groups, plan)
                return
            initialize = module.Worker.__init__

            @wraps(initialize)
            def bound_initialize(self, *args, **kwargs):
                apply_worker()
                return initialize(self, *args, **kwargs)

            module.Worker.__init__ = bound_initialize

        spec.loader.exec_module = exec_module
        return spec


def install():
    sys.meta_path.insert(0, WorkerImportHook())
