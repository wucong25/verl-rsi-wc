"""Connect CPU-qualified code to immutable real-training evidence for review."""
import argparse
from pathlib import Path

from hashlib import sha256

from rsi.analyze.inputs import load_document
from rsi.core.identity import fingerprint
from rsi.cli.experience import ingest
from rsi.plugins.targets.verl.qwen35 import tree_digest
from rsi.record.io import write


def review(oracle: Path, tree: Path, candidate: Path, runs: list[Path]) -> dict:
    tree = tree.resolve()
    candidate = (tree / candidate).resolve()
    if not candidate.is_relative_to(tree) or not candidate.is_file() or candidate.suffix != '.py':
        raise ValueError("Candidate file must be inside the backend source tree")
    digest = sha256(candidate.read_bytes()).hexdigest()
    receipt = load_document(oracle)
    if receipt.get("status") != "passed_cpu_oracle" or receipt.get("candidate") != digest:
        raise ValueError("CPU qualification does not match the candidate bytes")
    source = tree_digest(tree)
    evidence = []
    for run in runs:
        protocol = load_document(run/"protocol.json")
        code = protocol["seal"]["target"].get("code", {})
        if source not in code.values():
            raise ValueError("Candidate tree was not sealed by this training run")
        for record in ingest(run):
            evidence.append(record)
    measured = [row for row in evidence if row["outcome"] == "qualified_measurement"
                and not row["measurement_only"]]
    return {"schema": 1, "candidate_sha256": digest, "tree_sha256": source,
            "oracle_receipt_sha256": fingerprint(receipt), "training_evidence": evidence,
            "measured_attempts": len(measured),
            "state": "training_evidence_collected" if measured else "cpu_qualified",
            "required_for_review": ["matched_control_replications", "gradient_logprob_and_kl",
                                    "independent_reward_and_convergence", "manual_review"],
            "adopt": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oracle", "tree", "candidate", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append", default=[])
    args = parser.parse_args()
    write(args.output, review(args.oracle, args.tree, args.candidate, args.run))


if __name__ == "__main__":
    main()
