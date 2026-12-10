"""Composition root and lazy entry points."""
import argparse
import json
from pathlib import Path
import runpy
import sys


def dispatch(module, arguments):
    previous = sys.argv
    try:
        sys.argv = [module, *arguments]
        runpy.run_module(module, run_name="__main__")
    finally:
        sys.argv = previous


def main(argv=None):
    from rsi.plugins.registry import COMMANDS
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("--help", "-h"):
        print("Usage: python -m rsi <command> [options]\n"
              "  optimize / resume   physics campaign (explicit budgets required)\n"
              "  stop --run DIR      request stop after the current trial\n"
              "  report --run DIR    render a controller ledger\n"
              "  doctor [--stage DIR] / validate --context FILE\n"
              "  toy --output DIR    CPU synthetic integration example\n"
              "  plugins             list registered commands\n"
              "  " + " / ".join(COMMANDS))
        return
    command, rest = argv[0], argv[1:]
    if command == "plugins":
        from dataclasses import asdict
        print(json.dumps({k: asdict(v) for k, v in COMMANDS.items()}, indent=2))
    elif command in COMMANDS:
        dispatch(COMMANDS[command].module, rest)
    elif command in ("optimize", "resume"):
        # Resume has exactly the same immutable arguments. Stop removal is an
        # explicit separate action so a paused run cannot resume accidentally.
        dispatch("rsi.cli.physics", ["campaign", *rest])
    elif command in ("stop", "clear-stop", "report"):
        parser = argparse.ArgumentParser(prog=f"rsi {command}")
        parser.add_argument("--run", type=Path, required=True)
        args = parser.parse_args(rest)
        if not (args.run / "protocol.json").exists():
            parser.error("Not an initialized controller run")
        from rsi.record.io import write
        if command == "stop":
            write(args.run / "stop.request.json", {"requested": True})
            print("Stop requested; the active trial will finish and be charged.")
        elif command == "clear-stop":
            (args.run / "stop.request.json").unlink(missing_ok=True)
            print("Stop request cleared; invoke resume with the original arguments.")
        else:
            from rsi.record.view import render
            print(render(json.loads((args.run / "ledger.json").read_text(encoding="utf-8"))))
    elif command == "doctor":
        from rsi.doctor.checks import inspect
        parser = argparse.ArgumentParser()
        parser.add_argument("--stage", type=Path)
        args = parser.parse_args(rest)
        print(json.dumps(inspect(args.stage), indent=2))
    elif command == "validate":
        from rsi.analyze.inputs import load_document
        from rsi.analyze.physics import predict
        parser = argparse.ArgumentParser()
        parser.add_argument("--context", type=Path, required=True)
        args = parser.parse_args(rest)
        predict(load_document(args.context), {})
        print("Context and baseline model validated; no training executed.")
    elif command == "toy":
        from rsi.core.contracts import Budget, RunSpec
        from rsi.core.identity import fingerprint
        from rsi.controller.loop import run
        from rsi.evaluate.checks import performance_checks
        from rsi.adopt.performance import PerformanceGoal
        from rsi.plugins.targets.toy import ToyTarget, ToyStrategy
        parser = argparse.ArgumentParser()
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args(rest)
        context = {"target": "synthetic-toy-v1"}
        spec = RunSpec(args.output.resolve(), context, fingerprint(context), 0, Budget(4, 1, 10))
        run(spec, ToyTarget(), ToyStrategy, performance_checks(2), PerformanceGoal())
        print(f"Synthetic controller example complete: {args.output / 'report.md'}")
    else:
        raise SystemExit(f"Unknown command: {command}; use --help")


if __name__ == "__main__":
    main()
