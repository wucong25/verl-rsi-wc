"""Compatibility facade for historical Qwen search commands."""
import sys
import argparse
from pathlib import Path
import rsi.plugins.targets.verl.qwen35 as _target
from rsi.plugins.workflows.qwen35_benchmark import campaign as _campaign


def campaign(args):
    return _campaign(args, _target)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experience", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--policy-version", choices=("v1", "v2"), default="v1",
                        help="v2 uses feasibility boundaries, interaction regression and cost-aware exploration; use a NEW campaign")
    parser.add_argument("--extend-budget", action="store_true",
                        help="Audited extension after the prior campaign finishes; no policy/space/seed changes")
    parser.add_argument("--budget-reason", default="Explicitly requested equal-budget extension")
    args = parser.parse_args()
    if args.trials < 1 or args.timeout < 120:
        parser.error("positive trials and timeout >=120 required")
    campaign(args)


if __name__ == "__main__":
    main()

# Preserve patches to target.execute made through the old public module.
_target.campaign = campaign
_target.main = main
if __name__ != "__main__":
    sys.modules[__name__] = _target
