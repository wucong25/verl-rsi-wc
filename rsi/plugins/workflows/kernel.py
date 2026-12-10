"""Compare equivalent masked PPO objectives on Ascend."""

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch

from rsi.runtime.ppo_kernel import GENOMES, clipped_loss


def reference(logp, old, advantage, mask, clip):
    ratio = (logp - old).clamp(-20, 20).exp()
    loss = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(1 - clip, 1 + clip))
    return (loss * mask).sum() / mask.sum()


def sign_split(logp, old, advantage, mask, clip):
    ratio = (logp - old).clamp(-20, 20).exp()
    bounded = torch.where(
        advantage >= 0, ratio.clamp(max=1 + clip), ratio.clamp(min=1 - clip),
    )
    return -(bounded * (advantage * mask)).sum() / mask.sum()


def single_clamp(logp, old, advantage, mask, clip):
    ratio = (logp - old).clamp(-20, 20).exp()
    bound = torch.where(advantage >= 0, 1 + clip, 1 - clip)
    preferred = torch.where(advantage >= 0, ratio <= bound, ratio >= bound)
    return -(torch.where(preferred, ratio, bound) * (advantage * mask)).sum() / mask.sum()


def test(loss, inputs):
    value = loss(*inputs, 0.2)
    gradient, = torch.autograd.grad(value, inputs[0])
    return value, gradient


def run(tokens, repetitions):
    torch.manual_seed(42)
    old = -torch.rand(tokens, device="npu") * 12
    logp = (old + 0.2 * torch.randn_like(old)).requires_grad_()
    advantage = torch.randn_like(old)
    mask = torch.rand_like(old) > 0.25
    inputs = logp, old, advantage, mask
    expected = test(reference, inputs)
    candidates = {"reference": reference, "sign_split": sign_split, "single_clamp": single_clamp}
    for candidate in candidates.values():
        for left, right in zip(test(candidate, inputs), expected):
            torch.testing.assert_close(left, right, rtol=2e-5, atol=1e-7)
    timing = {name: [] for name in candidates}
    for loss in candidates.values():
        for _ in range(5):
            test(loss, inputs)
    for iteration in range(repetitions):
        order = list(candidates)
        rotation = iteration % len(order)
        order = order[rotation:] + order[:rotation]
        for name in order:
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            test(candidates[name], inputs)
            torch.npu.synchronize()
            timing[name].append((time.perf_counter_ns() - start) / 1000)
    return {name: {"median_us": statistics.median(times), "samples_us": times}
            for name, times in timing.items()}


def measure_kernels(names, tokens, repetitions, device, seed):
    generator = torch.Generator().manual_seed(seed)
    ratio = (0.8 * torch.randn(tokens, generator=generator)).exp()
    # Include the branch boundaries and extreme ratios on every profile.
    ratio[:6] = torch.tensor([0.85, 1.25, 2.5, 1.0, 0.0001, 1000.0])
    old = -torch.rand(tokens, generator=generator).to(device) * 12
    logp = (old + ratio.log().to(device)).requires_grad_()
    advantage = torch.randn(tokens, generator=generator)
    advantage[:6] = torch.tensor([-1.0, 1.0, -1.0, 0.0, -1.0, 1.0])
    advantage = advantage.to(device)
    mask = torch.rand(tokens, generator=generator) > 0.25
    mask[:6] = True
    mask = mask.to(device)
    low, high, dual = 0.15, 0.25, 2.5

    def objective(name):
        ratio = (logp - old).clamp(-20, 20).exp()
        losses, _ = clipped_loss(ratio, advantage, low, high, dual, name)
        value = (losses * mask).sum() / mask.sum()
        gradient, = torch.autograd.grad(value, logp)
        return value, gradient

    ratio = (logp - old).clamp(-20, 20).exp()
    raw = -advantage * ratio
    vanilla = torch.maximum(raw, -advantage * ratio.clamp(1 - low, 1 + high))
    expected = (torch.where(advantage < 0, torch.minimum(vanilla, -advantage * dual), vanilla) * mask).sum()
    expected = expected / mask.sum()
    expected_grad, = torch.autograd.grad(expected, logp)
    timings = {}
    errors = {}
    for name in names:
        try:
            loss, gradient = objective(name)
            torch.testing.assert_close(loss, expected, rtol=2e-5, atol=1e-7)
            torch.testing.assert_close(gradient, expected_grad, rtol=2e-5, atol=1e-7)
        except AssertionError as error:
            errors[name] = str(error)[:512]
        else:
            timings[name] = []
            for _ in range(5):
                objective(name)
    synchronize = torch.npu.synchronize if device == "npu" else lambda: None
    order = list(timings)
    rng = random.Random(seed)
    for _ in range(repetitions):
        rng.shuffle(order)
        for name in order:
            synchronize()
            start = time.perf_counter_ns()
            objective(name)
            synchronize()
            timings[name].append((time.perf_counter_ns() - start) / 1000)
    return {**{name: {"median_us": statistics.median(times), "samples_us": times}
               for name, times in timings.items()},
            **{name: {"error": error} for name, error in errors.items()}}


def evolve(args):
    rng = random.Random(args.seed)
    baseline = incumbent = GENOMES[0]
    seen = {incumbent}
    archive = []
    for number in range(1, args.evolve_rounds + 1):
        parent_genes = incumbent.split("-")
        proposals = sorted(name for name in set(GENOMES) - seen
                           if sum(a != b for a, b in zip(name.split("-"), parent_genes)) == 1)
        rng.shuffle(proposals)
        proposals = proposals[:args.width]
        if not proposals:
            break
        seen.update(proposals)
        cases = {tokens: measure_kernels([incumbent, *proposals], tokens, args.repetitions,
                                         args.device, args.seed + number) for tokens in args.tokens}
        scores = speedups(cases, incumbent, [incumbent, *proposals])
        winner = max(scores, key=scores.get)
        parent = incumbent
        if scores[winner] >= 1 + args.min_gain:
            incumbent = winner
        archive.append({"round": number, "parent": parent, "selected": incumbent,
                        "relative_throughput": scores, "cases": cases})
    heldout = sorted({tokens + tokens // 8 for tokens in args.tokens} - set(args.tokens))
    if not heldout:
        heldout = [max(args.tokens) + 1]
    confirmation = {tokens: measure_kernels(list(dict.fromkeys((baseline, incumbent))), tokens,
                                             args.repetitions, args.device, args.seed + args.evolve_rounds + 1)
                    for tokens in heldout}
    confirmed = speedups(confirmation, baseline, [baseline, incumbent])
    selected = incumbent if confirmed.get(incumbent, 0) >= 1 + args.min_gain else baseline
    return {"selected": selected, "launch_args": ["--policy-kernel", selected],
            "device": args.device, "seed": args.seed, "archive": archive,
            "confirmation": confirmation, "confirmed_speedup": confirmed.get(selected, 1.0)}


def speedups(cases, parent, names):
    if any("error" in data[parent] for data in cases.values()):
        raise ValueError(f"Kernel incumbent {parent} failed the numerical oracle")
    return {
        name: min(data[parent]["median_us"] / data[name]["median_us"] for data in cases.values())
        for name in names if all("median_us" in data[name] for data in cases.values())
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tokens", nargs="+", type=int, default=[2048, 8192, 32768])
    cli.add_argument("--repetitions", type=int, default=30)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--evolve-rounds", type=int, default=0)
    cli.add_argument("--width", type=int, default=2)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--min-gain", type=float, default=0.03)
    cli.add_argument("--device", choices=("npu", "cpu"), default="npu")
    args = cli.parse_args()
    if (min(args.tokens) < 16 or args.repetitions < 5 or args.evolve_rounds < 0 or args.width < 1
            or not math.isfinite(args.min_gain) or args.min_gain < 0):
        cli.error("invalid kernel search budget or profile")
    if args.device == "npu":
        import torch_npu  # noqa: F401
    if args.evolve_rounds:
        results = evolve(args)
    else:
        if args.device != "npu":
            cli.error("CPU execution is available for the evolutionary search")
        cases = {tokens: run(tokens, args.repetitions) for tokens in args.tokens}
        names = next(iter(cases.values())).keys()
        fitness = {
            candidate: min(result["reference"]["median_us"] / result[candidate]["median_us"]
                           for result in cases.values())
            for candidate in names
        }
        results = {"selected": max(fitness, key=fitness.get), "worst_case_speedup": fitness, "cases": cases}
    report = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
