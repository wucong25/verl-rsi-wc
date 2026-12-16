import unittest

from rsi.analyze.event_graph import simulate


class EventGraphTest(unittest.TestCase):
    def test_overlap_serialization_and_buffer_peak(self):
        events = [
            dict(id="generate", phase="gen", observed_phase="gen", source="training_log", resources=["rollout"]),
            dict(id="update", phase="update_actor", seconds=3, source="fixture", resources=["actor"]),
            dict(id="sync", phase="weight_sync", seconds=1, source="fixture", resources=["link"],
                 after=["generate", "update"]),
            dict(id="next", phase="gen", seconds=2, source="fixture", resources=["rollout"], after=["sync"]),
        ]
        plan = {"schema": 1, "events": events, "resources": ["rollout", "actor", "link"],
                "memory_domains": {"rollout": {"capacity_bytes": 110, "resident_bytes": 80}},
                "buffers": [{"domain": "rollout", "start": "generate", "release": "sync", "bytes": 31}],
                "completed_updates": ["update", "next"]}
        result = simulate(plan, {"gen": 2})
        self.assertEqual(result["makespan_seconds"], 6)
        self.assertEqual(result["critical_path"], ["update", "sync", "next"])
        self.assertEqual(result["update_intervals_seconds"], [3])
        self.assertEqual(result["memory"]["rollout"]["peak_bytes"], 111)
        self.assertFalse(result["memory"]["rollout"]["feasible"])
        plan["events"][1]["resources"] = ["rollout"]
        self.assertEqual(simulate(plan, {"gen": 2})["makespan_seconds"], 8)

    def test_missing_duration_and_cycles_fail(self):
        row = dict(id="a", phase="gen", observed_phase="gen", source="log")
        plan = {"schema": 1, "resources": [], "events": [row]}
        with self.assertRaises(ValueError):
            simulate(plan)
        row["after"] = ["a"]
        with self.assertRaises(ValueError):
            simulate(plan, {"gen": 1})

    def test_weight_sync_uses_placement_scoped_collective(self):
        row = dict(id="sync", phase="weight_sync", source="hardware_profile", resources=["link"],
                   collective=dict(operation="all_gather", group=4, payload_bytes=1000000000, calls=2))
        plan = {"schema": 1, "resources": ["link"], "events": [row]}
        hardware = {"placement": "across-nodes", "collectives": [
            dict(operation="all_gather", group=4, placement="across-nodes",
                 payload_bytes=1000000000, algorithm_gb_s=2)]}
        self.assertAlmostEqual(simulate(plan, hardware=hardware)["makespan_seconds"], 1.)
        with self.assertRaisesRegex(ValueError, "Missing"):
            simulate(plan, hardware=hardware | {"placement": "unknown"})
