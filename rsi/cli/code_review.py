"""Connect CPU-qualified code to immutable real-training evidence for review."""
import argparse
from pathlib import Path

from rsi.evaluate.code_candidate import review
from rsi.record.io import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oracle", "tree", "candidate", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append", default=[])
    args = parser.parse_args()
    write(args.output, review(args.oracle, args.tree, args.candidate, args.run))


if __name__ == "__main__":
    main()
