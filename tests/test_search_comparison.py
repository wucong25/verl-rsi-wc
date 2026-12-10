import json
from pathlib import Path
import tempfile
import unittest
import csv
from unittest.mock import patch

from scripts.compare_search_runs import at_time, main, mean_gain, trajectory


class SearchComparisonTest(unittest.TestCase):
    def test_future_winner_has_no_earlier_credit(self):
        run = {"baseline": {"throughput": 100}, "rows": [
            {"candidate_seconds": 10, "best_gain_percent": 0, "best_throughput": 100},
            {"candidate_seconds": 30, "best_gain_percent": 20, "best_throughput": 120},
            {"candidate_seconds": 50, "best_gain_percent": 20, "best_throughput": 120}]}
        self.assertEqual(at_time(run, 29, "candidate_seconds")["gain_percent"], 0)
        self.assertEqual(at_time(run, 30, "candidate_seconds")["gain_percent"], 20)
        self.assertEqual(mean_gain(run, 30, "candidate_seconds"), 0)
        self.assertEqual(mean_gain(run, 40, "candidate_seconds"), 5)
        self.assertEqual(mean_gain(run, 50, "candidate_seconds"), 8)

    def test_failures_charge_cost_and_unqualified_speed_cannot_win(self):
        base = dict(status="ok", throughput=100, tokens=1000, reward=.5, hbm_gib=50, elapsed_seconds=20)
        results = [dict(base, throughput=110, elapsed_seconds=10),
                   dict(status="oom", elapsed_seconds=7),
                   dict(base, throughput=200, tokens=500, elapsed_seconds=8),
                   dict(base, throughput=300, reward=.1, elapsed_seconds=9),
                   dict(base, throughput=400, hbm_gib=65, elapsed_seconds=11),
                   dict(base, throughput=120, elapsed_seconds=15)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "reference.json").write_text(json.dumps(base))
            for index, result in enumerate(results, 1):
                path = root / f"trial-{index:03d}"
                path.mkdir()
                (path / "observation.json").write_text(json.dumps({"result": result, "config": {}}))
            run = trajectory(root, startup_seconds=3)
            self.assertEqual(run["rows"][-1]["candidate_seconds"], 60)
            self.assertEqual(run["rows"][-1]["end_to_end_seconds"], 83)
            self.assertEqual(run["rows"][-1]["best_throughput"], 120)
            self.assertEqual(sum(r["qualified"] for r in run["rows"]), 2)
            self.assertEqual(at_time(run, 59, "candidate_seconds")["throughput"], 110)

    def test_missing_attempts_are_not_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "reference.json").write_text(json.dumps(dict(
                status="ok", throughput=100, tokens=1000, reward=.5, hbm_gib=50, elapsed_seconds=20)))
            with self.assertRaisesRegex(ValueError, "six completed"):
                trajectory(root)

    def test_cli_writes_all_twelve_csv_rows_and_json_configs(self):
        base = dict(status="ok", throughput=100, tokens=1000, reward=.5, hbm_gib=50, elapsed_seconds=20)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("random", "physics"):
                arm = root / name
                arm.mkdir()
                (arm / "reference.json").write_text(json.dumps(base))
                (arm / "protocol.json").write_text(json.dumps(dict(history=[], space=[{}], seed=1)))
                (arm / "complete.json").write_text(json.dumps(dict(complete=True, integrity=True)))
                for i in range(1, 7):
                    trial = (arm / "random" if name == "random" else arm) / f"trial-{i:03d}"
                    trial.mkdir(parents=True)
                    (trial / "observation.json").write_text(json.dumps(dict(config={"tp": 8}, result=base)))
            output = root / "output"
            with patch("sys.argv", ["compare", "--random", str(root / "random"),
                                    "--physics", str(root / "physics"), "--output", str(output)]):
                main()
            with (output / "trials.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 12)
            self.assertEqual(json.loads(rows[-1]["config"]), {"tp": 8})
            self.assertEqual(json.loads((output / "comparison.json").read_text())["baseline_drift_percent"], 0)
            self.assertTrue((output / "comparison.md").is_file())


if __name__ == "__main__":
    unittest.main()
