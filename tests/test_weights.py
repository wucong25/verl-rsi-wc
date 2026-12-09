import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from rsi.population import write_json
from rsi.weights import INDEX, stage

SHARD = "model-00001-of-00001.safetensors"


class WeightTest(unittest.TestCase):
    def test_receives_weights_and_keeps_trusted_configuration(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            base, candidate, output = (root / name for name in ("base", "candidate", "output"))
            for path, config in ((base, "trusted"), (candidate, "candidate")):
                path.mkdir()
                write_json(path / INDEX, {"weight_map": {"weight": SHARD}})
                write_json(path / "tokenizer_config.json", {"owner": config})
                save_file({"weight": torch.zeros((2, 4))}, path / SHARD)
            stage(base, candidate, output)
            self.assertEqual(
                (output / "tokenizer_config.json").read_bytes(),
                (base / "tokenizer_config.json").read_bytes(),
            )
            self.assertTrue((output / "qualification.json").is_file())
            save_file({"weight": torch.zeros((4, 2))}, candidate / SHARD)
            with self.assertRaisesRegex(ValueError, "shapes or dtypes"):
                stage(base, candidate, root / "bad-shape")
            (candidate / SHARD).unlink()
            (candidate / SHARD).symlink_to(base / SHARD)
            with self.assertRaises(OSError):
                stage(base, candidate, root / "bad-link")
