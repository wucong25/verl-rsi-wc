import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rsi.evaluate.code_candidate import review


class CodeCandidateTest(unittest.TestCase):
    def test_cpu_receipt_verifies_bytes_but_never_adopts(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            candidate = root/"pipeline.py"
            candidate.write_text("answer = 42\n")
            receipt = root/"receipt.json"
            receipt.write_text(json.dumps({"status": "passed_cpu_oracle",
                                           "candidate": hashlib.sha256(candidate.read_bytes()).hexdigest()}))
            result = review(receipt, root, Path("pipeline.py"), [])
            self.assertEqual(result["state"], "cpu_qualified")
            self.assertEqual(result["measured_attempts"], 0)
            self.assertFalse(result["adopt"])
            candidate.write_text("answer = 43\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                review(receipt, root, Path("pipeline.py"), [])
