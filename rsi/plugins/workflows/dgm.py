"""Explore a bounded tree of pipeline patches with an independent CPU judge."""

import argparse
import json
import re
from rsi.sandbox import process as subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from rsi.record.io import write as write_json
from rsi.sandbox.pipeline import run as qualify

IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")


def run(args):
    proposals = json.loads(args.proposals.read_text(encoding="utf-8"))
    if not isinstance(proposals, list) or not 1 <= len(proposals) <= args.max_candidates:
        raise ValueError("proposal count is outside the experiment budget")
    seen = {"baseline"}
    for proposal in proposals:
        name, parent = proposal["id"], proposal["parent"]
        if not IDENTIFIER.fullmatch(name) or name in seen or parent not in seen:
            raise ValueError(f"{name}: proposal IDs must be unique and parents must appear first")
        seen.add(name)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "experiment.json", {
        "image": args.image, "budget_seconds": args.budget_seconds,
        "timeout_seconds": args.timeout, "max_candidates": args.max_candidates,
    })
    parents = {"baseline": args.baseline}
    archive_path = args.output / "archive.json"
    records = []
    deadline = time.monotonic() + args.budget_seconds
    for proposal in proposals:
        name, parent = proposal["id"], proposal["parent"]
        record = {"id": name, "parent": parent}
        if time.monotonic() >= deadline:
            record["status"] = "budget_exhausted"
        elif parent not in parents:
            record["status"] = "parent_unqualified"
        else:
            output = args.output / name
            patch_path = args.proposals.resolve().parent / proposal["patch"]
            options = SimpleNamespace(
                image=args.image, parent=parents[parent], patch=patch_path, output=output,
                timeout=args.timeout, deadline=deadline,
            )
            try:
                qualify(options)
                parents[name] = output / "pipeline.py"
                record["status"] = "passed_cpu_oracle"
                record["report"] = f"{name}/report.json"
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                record["status"] = (
                    "budget_exhausted"
                    if isinstance(error, subprocess.TimeoutExpired) and time.monotonic() >= deadline
                    else "rejected"
                )
                record["error"] = str(error)[:1024]
        records.append(record)
        write_json(archive_path, records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--proposals", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--image", required=True)
    cli.add_argument("--baseline", type=Path, default=Path("pipeline.py"))
    cli.add_argument("--max-candidates", type=int, default=8)
    cli.add_argument("--budget-seconds", type=int, default=240)
    cli.add_argument("--timeout", type=int, default=30)
    args = cli.parse_args()
    if min(args.max_candidates, args.budget_seconds, args.timeout) < 1 or args.timeout > 120:
        cli.error("candidate and time limits must be positive, with timeout at most 120 seconds")
    run(args)
