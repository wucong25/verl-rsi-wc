"""Execute a sealed, sequential random/adaptive paired experiment suite."""
import argparse
import hashlib
from pathlib import Path

from rsi.cli.benchmark import compare
from rsi.cli.physics import campaign
from rsi.analyze.inputs import load_document
from rsi.core.identity import fingerprint
from rsi.record.integrity import source_digest
from rsi.record.store import RunStore
from rsi.sandbox.locks import exclusive


def snapshot(stage):
    from rsi.plugins.targets.verl.qwen35 import code_snapshot
    return {"rsi": source_digest(), "target": code_snapshot(stage),
            "launcher": hashlib.sha256((stage/"run-arm.sh").read_bytes()).hexdigest()}


def run(args, execute=campaign, seal=snapshot):
    output, stage = args.output.resolve(), args.stage.resolve()
    seeds = sorted(set(args.seed))
    if len(seeds) != len(args.seed) or len(seeds) < 2:
        raise ValueError("Provide at least two unique paired seeds")
    if output == stage or not output.is_relative_to(stage):
        raise ValueError("Suite output must be inside the training stage")
    if args.trials < 1 or args.timeout < 120 or args.total_seconds < args.timeout:
        raise ValueError("Invalid explicit per-arm budget")
    store = RunStore(output)
    with exclusive(output/"suite.lock"):
        protocol = {"seeds": seeds, "trials": args.trials, "timeout": args.timeout,
                    "total_seconds_per_arm": args.total_seconds, "bayesian_search": args.bayesian_search,
                    "inputs": {name: fingerprint(load_document(getattr(args, name)))
                               for name in ("context", "history", "space")},
                    "seal": seal(stage)}
        store.freeze("suite-protocol.json", protocol)
        runs = []
        for index, seed in enumerate(seeds):
            reference = None
            arms = ("random", "adaptive") if index % 2 == 0 else ("adaptive", "random")
            for arm in arms:
                if seal(stage) != protocol["seal"] or any(
                        fingerprint(load_document(getattr(args, name))) != value
                        for name, value in protocol["inputs"].items()):
                    raise ValueError("Suite inputs changed after sealing")
                directory = output/f"seed-{seed}-{arm}"
                target_store = RunStore(directory)
                if reference is not None:
                    target_store.freeze("reference.json", reference)
                complete = directory/"complete.json"
                if not complete.exists():
                    execute(argparse.Namespace(context=args.context, history=args.history, space=args.space,
                                               stage=stage, output=directory, seed=seed, trials=args.trials,
                                               timeout=args.timeout, total_seconds=args.total_seconds,
                                               benchmark_arm=arm, bayesian_search=args.bayesian_search))
                result = target_store.load("complete.json")
                if (not result.get("complete") or not result.get("integrity") or not result.get("attempts")
                        or result["stop"] in ("user_stop", "UNVERIFIED")):
                    raise RuntimeError(f"Suite arm needs reconciliation: {directory}")
                reference = target_store.load("reference.json")
                runs.append(directory)
        report = compare(runs, paired=True)
        store.put("paired-report.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("context", "history", "space", "stage", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--trials", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--total-seconds", type=int, required=True, help="Each arm including shared baseline cost")
    parser.add_argument("--bayesian-search", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
