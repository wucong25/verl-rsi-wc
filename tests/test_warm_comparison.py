import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.compare_warm_search import build


class WarmComparisonTest(unittest.TestCase):
    def test_inherited_winner_gets_no_new_credit_and_history_is_exact(self):
        def write(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value), encoding="utf-8")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            warm, old, random = [root / n for n in ("warm", "old", "random")]
            base = dict(status="ok", throughput=100, tokens=1000, reward=.5,
                        hbm_gib=50, elapsed_seconds=20)
            inherited = []
            for arm in (warm, old, random):
                write(arm / "reference.json", base)
                write(arm / "complete.json", dict(complete=True, integrity=True, attempts=6, seconds=80))
                for i in range(1, 7):
                    result = dict(base, throughput=150 if arm == old else 101, elapsed_seconds=10)
                    row = dict(config={"candidate": i}, result=result)
                    trial_root = arm / "random" if arm == random else arm
                    write(trial_root / f"trial-{i:03d}/observation.json", row)
                    if arm == old:
                        inherited.append(row)
            protocol = dict(task_id="same", context={}, space=[], seed=42, base={}, history=[])
            write(old / "protocol.json", protocol)
            write(random / "protocol.json", protocol)
            write(warm / "protocol.json", dict(protocol, history=inherited))
            history = root / "history.json"
            write(history, dict(task_id="same", records=inherited))
            with patch("scripts.compare_warm_search.diagnostics", return_value={}):
                report = build(warm, old, random, history)
                run = report["runs"]["warm_evolved"]
                self.assertEqual(run["rows"][-1]["best_throughput"], 101)
                self.assertEqual(run["rows"][-1]["end_to_end_seconds"], 80)
                self.assertEqual(report["history"]["prior_candidate_seconds"], 60)
                changed = json.loads(history.read_text())
                changed["records"][0]["result"]["throughput"] = 999
                write(history, changed)
                with self.assertRaisesRegex(ValueError, "differs from frozen"):
                    build(warm, old, random, history)
                write(warm / "protocol.json", dict(protocol, history=changed["records"]))
                with self.assertRaisesRegex(ValueError, "exactly the historical"):
                    build(warm, old, random, history)
                write(history, dict(task_id="same", records=inherited))
                write(warm / "protocol.json", dict(protocol, history=inherited))
                write(warm / "complete.json", dict(complete=False, integrity=True, attempts=2,
                      stop="needs_memory_measurement_or_smaller_candidates", seconds=40))
                for i in range(3, 7):
                    (warm / f"trial-{i:03d}/observation.json").unlink()
                with self.assertRaisesRegex(ValueError, "requires independent"):
                    build(warm, old, random, history)
                from rsi.core.identity import fingerprint
                proof = root / "verified.json"
                write(proof, dict(verified=True, campaign_complete=False, attempts=2,
                      protocol_sha256=fingerprint(dict(protocol, history=inherited)),
                      stop="needs_memory_measurement_or_smaller_candidates"))
                partial = build(warm, old, random, history, verification=proof)
                self.assertFalse(partial["warm_completion"]["complete"])
                self.assertEqual(partial["comparisons"]["end_to_end_seconds"]["common_seconds"], 40)


if __name__ == "__main__":
    unittest.main()
