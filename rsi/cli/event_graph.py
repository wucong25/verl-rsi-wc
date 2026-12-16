"""Simulate a declared RL lifecycle and report critical path and memory peaks."""
import argparse
from pathlib import Path

from rsi.analyze.event_graph import simulate
from rsi.analyze.inputs import load_document
from rsi.record.io import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--observation", type=Path)
    parser.add_argument("--hardware", type=Path, help="Physics hardware profile for declared collective events")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = load_document(args.observation) if args.observation else {}
    observation = data.get("result", data)
    hardware = load_document(args.hardware) if args.hardware else None
    result = simulate(load_document(args.plan), observation.get("phases"), hardware)
    result["observed_step_seconds"] = observation.get("step_seconds")
    write(args.output, result)


if __name__ == "__main__":
    main()
