import json
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi import affinity, hardware_ascend, placement


class PlacementTests(unittest.TestCase):
    def test_ascend_reports_raw_product_capabilities_without_guessing_soc(self):
        def smi(*args, **kwargs):
            if not args:
                return ""
            return {
                "-m": "0 0 0 19 Ascend910B\n1 0 1 32 Ascend910C\n2 0 2 43 Ascend950",
                "topo": ("    Phy-ID19 Phy-ID32 Phy-ID43\nPhy-ID19 X NEW_FABRIC NA\n"
                         "Phy-ID32 NEW_FABRIC X NA\nPhy-ID43 NA NA X"),
                "board": "NPU Name : product-code\nPCIe Bus Info : 0000:8D:00.0\nFirmware Version : 1.2.3",
                "memory": "HBM Capacity(MB) : 65536" if len(args) == 6 and args[3] == "0" else "",
            }[args[1] if args[0] == "-t" else args[0]]

        with patch.object(hardware_ascend, "smi", side_effect=smi):
            devices, links, source = hardware_ascend.AscendBackend().discover_devices([0, 1, 2])
        self.assertEqual(source, "npu-smi info -t topo")
        self.assertEqual(devices["0"]["chip_name"], "Ascend910B")
        self.assertEqual(devices["0"]["hbm_capacity_gib"], 64)
        self.assertEqual(devices["1"]["chip_name"], "Ascend910C")
        self.assertEqual(devices["2"]["chip_name"], "Ascend950")
        self.assertIsNone(devices["1"]["hbm_capacity_gib"])
        self.assertEqual(links["0"]["1"], "NEW_FABRIC")

    def test_device_mapping_and_unknown_fabric(self):
        devices = hardware_ascend.parse_mapping("4 0 8 26 Ascend910\n4 1 9 27 Ascend910\n4 2 - - Mcu\n")
        self.assertEqual(devices["8"], {"card": 4, "chip": 0, "physical": 26, "chip_name": "Ascend910",
                                        "addressing": "chip_logic_id"})
        links, _ = hardware_ascend.parse_topology("    Phy-ID26 Phy-ID27\nPhy-ID26 X SIO\nPhy-ID27 NA X\n", devices)
        self.assertEqual(links, {"8": {"8": "X", "9": "SIO"}, "9": {"9": "X"}})

    def test_ascend950_npu_id_addressing_and_optional_cpu_affinity(self):
        mapping = ("NPU ID    Slot ID    Chip ID    Chip Phy-ID    Chip Name\n"
                   "4         0          0          26             Ascend 950DT\n"
                   "7         1          0          31             Ascend 950DT\n")
        topology = ("      NPU4 NPU7 NIC0 CPU Affinity\n"
                    "NPU4  X    UB   PIX 0-23,48-71\nNPU7  UB   X    PIX -\n")
        summary = ("|        |             | Bus-Id | NPU Util(%) Memory-Usage(MB) HBM-Usage(MB) |\n"
                   "| 4      | Ascend950DT | OK     | 300 48 0 / 0 |\n"
                   "|        |             | NA     | 0 0 / 0 4096 / 98304 |\n")
        with patch.object(hardware_ascend, "smi", side_effect=lambda *args, **kwargs: {
                (): summary,
                ("-m",): mapping, ("-t", "topo"): topology, ("-t", "board", "-i", "7"): "NPU Name : 950DT",
                ("-t", "memory", "-i", "7"): "HBM Capacity(MB) : 131072",
                ("-t", "board", "-i", "4"): "", ("-t", "memory", "-i", "4"): "",
        }[args]):
            adapter = hardware_ascend.AscendBackend()
            devices, links, _ = adapter.discover_devices([4, 7])
            self.assertEqual(adapter.read_hbm(), {"4": 4})
        self.assertEqual(devices["4"]["chip_name"], "Ascend 950DT")
        self.assertEqual(devices["4"]["fabric_cpu_list"], "0-23,48-71")
        self.assertEqual(devices["4"]["hbm_capacity_gib"], 96)
        self.assertIsNone(devices["7"]["fabric_cpu_list"])
        self.assertEqual(devices["7"]["hbm_capacity_gib"], 128)
        self.assertEqual(links["4"], {"4": "X", "7": "UB"})

    def test_rank_and_cpu_plans_change_independent_dimensions(self):
        inventory = {
            "host": socket.gethostname(),
            "numa": {"0": {"cpus": [0, 1, 2, 3], "cores": [[0, 1], [2, 3]], "memory_allowed": True},
                     "1": {"cpus": [4, 5, 6, 7], "cores": [[4, 5], [6, 7]], "memory_allowed": True}},
            "devices": {str(n): {"numa_node": n // 2} for n in range(4)},
            "links": {"0": {"1": "SIO"}, "1": {"0": "SIO"}, "2": {"3": "SIO"}, "3": {"2": "SIO"}},
        }
        plans, skipped = placement.plans(inventory, ["0", "2", "1", "3"], 2, 2, ["rank", "cpu", "preferred"], [1, 2])
        self.assertEqual(plans["rank-1"]["visibility_order"], ["0", "1", "2", "3"])
        self.assertEqual(plans["cpu-1"]["visibility_order"], plans["baseline"]["visibility_order"])
        self.assertEqual(plans["preferred-1"]["bindings"]["1"], {"cpus": [2, 3], "policy": "preferred", "nodes": [0]})
        self.assertIn("cpu-2", skipped)

    def test_verification_rejects_ray_swap_or_incomplete_evidence(self):
        host = socket.gethostname()
        plan = {"version": 1, "host": host, "visibility_order": ["8", "9"], "require_rank_order": True, "bindings": {}}
        with tempfile.TemporaryDirectory() as output:
            path = Path(output)
            for rank, device in enumerate(("9", "8")):
                row = {"group": "actor", "rank": rank, "world_size": 2, "host": host, "node_id": "node",
                       "device": device, "effective_cpus": [0, 1], "memory_policy": None}
                (path / f"{rank}.json").write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "conflicts"):
                affinity.verify_reports(path, plan)
            (path / "1.json").unlink()
            with self.assertRaisesRegex(ValueError, "Missing complete"):
                affinity.verify_reports(path, plan)

    def test_cluster_candidates_use_rank_blocks_and_measured_paths(self):
        nodes = [{"node_id": label * 56, "host": label, "visibility_order": ["0", "1"], "bindings": {}}
                 for label in "abcd"]
        links = [{"left": a * 56, "right": b * 56, "gb_s": 100 if a + b in ("ac", "bd") else 10}
                 for a, b in ("ab", "ac", "ad", "bc", "bd", "cd")]
        plans = placement.cluster_plans(nodes, {"tp": 2, "ep": 2, "pp": 4}, links, 3)
        plan, cost = plans[0]
        self.assertEqual(len(plans), 3)
        self.assertEqual(cost[:2], ((0, 0, 0), (0, 0, 0)))
        self.assertEqual(cost[2][0], 6)
        targets = affinity.rank_targets(plan)
        self.assertEqual([row[2] for row in targets], ["0", "1"] * 4)
        self.assertEqual(targets[0][0], targets[1][0])
        self.assertNotEqual(targets[1][0], targets[2][0])

    def test_ray_resource_groups_follow_the_cluster_plan(self):
        left, right = "a" * 56, "b" * 56
        nodes = [{"node_id": node, "host": host, "visibility_order": ["0", "1"], "bindings": {}}
                 for node, host in ((right, "right"), (left, "left"))]
        plan = {"version": 1, "require_rank_order": True, "nodes": nodes}
        groups = [SimpleNamespace(bundle_count=2, node_id=node) for node in (left, right)]
        live = [{"NodeID": node, "Alive": True, "Resources": {"NPU": 2}} for node in (left, right)]
        ray = SimpleNamespace(nodes=lambda: live)
        util = SimpleNamespace(placement_group_table=lambda group: {"bundles_to_node_id": dict.fromkeys(range(2), group.node_id)})
        with patch.dict("sys.modules", {"ray": ray, "ray.util": util}):
            self.assertEqual(affinity.ordered_ray_groups(groups, plan), groups[::-1])
            live[0]["Resources"]["NPU"] = 1
            with self.assertRaisesRegex(RuntimeError, "resources differ"):
                affinity.ordered_ray_groups(groups, plan)


if __name__ == "__main__":
    unittest.main()
