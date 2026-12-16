"""Build or query a scoped RSI experience archive."""
import argparse
from pathlib import Path

from rsi.analyze.inputs import load_document
from rsi.knowledge.experience import ingest, retrieve
from rsi.record.io import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, action="append")
    source.add_argument("--archive", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.run:
        records = {row["id"]: row for directory in args.run for row in ingest(directory)}
        result = {"schema": 1, "records": list(records.values())}
    else:
        if not args.protocol:
            parser.error("--archive requires --protocol")
        archive = load_document(args.archive)
        if archive.get("schema") != 1:
            parser.error("Unsupported experience archive schema")
        result = retrieve(archive["records"], load_document(args.protocol))
    write(args.output, result)


if __name__ == "__main__":
    main()
