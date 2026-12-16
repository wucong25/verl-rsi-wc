"""Locate source symbols associated with resolved training configuration."""
import argparse
from pathlib import Path

from rsi.analyze.inputs import load_document
from rsi.analyze.source_adapter import audit
from rsi.record.io import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "resolved", "manifest", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    write(args.output, audit(args.root, load_document(args.resolved), load_document(args.manifest)))


if __name__ == "__main__":
    main()
