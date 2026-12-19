"""Profile, inspect, replay or run physics-guided RSI with sealed proposals.

Plan/replay never launch training. Campaign uses the existing frozen Qwen
adapter and requires an explicit attempt and wall-clock budget.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import rsi.plugins.targets.verl.qwen35 as adapter
from rsi.analyze.inputs import EXECUTION_FIELDS, apply_candidate, load_document, model_profile, script_profile, tensor_inventory, task_id
from rsi.analyze.physics import VERSION, predict
from rsi.core.contracts import BENCHMARK_ARMS
from rsi.search.physics import FeedbackModel, PhysicsPolicy, classify_oom
from rsi.record.io import write

# Freeze optimizer semantics and training workload. Allow only modeled execution
# knobs, with actual Hydra composition checked before starting accelerator work.
LAUNCH_FIELDS = EXECUTION_FIELDS


def validate_composed(context, config, resolved):
    expected = apply_candidate(context["script"], config)
    actual = script_profile(resolved)
    if actual != expected:
        fields = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
        raise ValueError(f"Composed configuration differs from modeled configuration: {fields}")


def enrich(result, directory=None, measured_steps=2, cards=16):
    result = dict(result)
    if result.get("status") == "ok" and result.get("tokens", 0) > 0 and result.get("throughput", 0) > 0:
        result["tokens_per_step"] = result["tokens"] / measured_steps
        result["step_seconds"] = result["tokens_per_step"] / result["throughput"] / cards
    if result.get("status") == "oom" and directory and (directory / "run.log").exists():
        original = {k: result[k] for k in ("oom_kind", "oom_stage", "oom_evidence") if k in result}
        result.update(classify_oom((directory / "run.log").read_text(encoding="utf-8", errors="replace")))
        result["previous_classifier"] = original
    structured = [e for e in result.get("stage_failures", []) if e.get("kind") == "device_oom"]
    if structured:
        stages = {e["stage"] for e in structured}
        result.update(status="oom", oom_kind="device", oom_stage=next(iter(stages)) if len(stages) == 1 else "unknown",
                      oom_evidence=structured, classifier="structured-worker-stage-v1")
    return result


from rsi.knowledge.history import read_history


def verify_stage_context(stage, context):
    resolved = load_document(stage / "baseline/resolved.yaml")
    if context["script"] != script_profile(resolved):
        raise ValueError("Context script differs from frozen stage resolved config")
    model_path = Path(resolved["actor_rollout_ref"]["model"]["path"])
    tensors, _ = tensor_inventory(model_path)
    if model_profile(load_document(model_path/"config.json"), tensors) != context["model"]:
        raise ValueError("Model tensor structure differs from modeling context")


def extended_space(context, seeds):
    """Expand around explicit anchors, keeping training semantics fixed."""
    from itertools import product
    from rsi.analyze.inputs import ACTOR, MEGATRON, ROLLOUT
    script = context["script"]
    if not script["dynamic_batch"]:
        raise ValueError("Dynamic token search needs dynamic batching enabled")
    unique = {}
    for seed in seeds:
        base = apply_candidate(script, seed)
        if not base["dynamic_batch"]:
            raise ValueError("Static microbatch seed")
        seq = base["prompt_tokens"] + base["response_tokens"]
        sizes = sorted({base["micro_tokens"], max(seq, base["micro_tokens"]*3//4),
                        base["micro_tokens"]*3//2})
        for size, limit, prefill, overlap in product(
                sizes, sorted({base["max_seqs"], min(32, base["max_seqs"])}),
                sorted({base["prefill_tokens"], max(seq, base["prefill_tokens"]//2)}), (False, True)):
            if size < seq or prefill < max(seq, limit):
                continue
            cfg = seed | {ACTOR+"ppo_max_token_len_per_gpu": size, ROLLOUT+"max_num_seqs": limit,
                          ROLLOUT+"max_num_batched_tokens": prefill,
                          MEGATRON+"override_ddp_config.overlap_grad_reduce": overlap}
            raw = predict(context, cfg)
            if raw["derived"]["rollout_concurrency_per_replica"] >= 1:
                unique[json.dumps(raw["config"], sort_keys=True)] = cfg
    if not unique:
        raise ValueError("No compatible candidates")
    return list(unique.values())


def plan(context, baseline, history=(), space=None, seed=0, boundary=False, *,
         require_reward=True, evolve_neighbors=None, gain_audit=False):
    if boundary and gain_audit:
        raise ValueError("Choose either boundary or gain audit")
    if evolve_neighbors is None:
        evolve_neighbors = space is None
    engine = PhysicsPolicy(context, adapter.candidates() if space is None else space, adapter.BASE, seed,
                           history, boundary, require_reward=require_reward, evolve_neighbors=evolve_neighbors,
                           gain_audit=gain_audit)
    chosen, audit = engine.propose(baseline)
    ranked = audit["ranking"]
    safe = [row for row in ranked if not row["blocked"] and row.get("memory_safe_estimate")]
    audit["coverage"] = {"ranked": len(ranked), "admissible": len(safe),
                         "gain_admissible": sum(not row.get("gain_deferred") for row in safe)}
    return {"next_config": chosen, **audit}


def replay(context, evidence, output, arm):
    """Fixed-order prequential replay. Never substitutes unknown candidate results.

    This assesses predictions on the historical arm's queried configurations;
    it does NOT measure the performance of a new policy's alternate choices.
    """
    baseline = enrich(load_document(evidence / "reference.json"))
    engine = PhysicsPolicy(context, adapter.candidates(), adapter.BASE, 0)
    table = []
    for path in sorted((evidence / arm).glob("trial-*/observation.json")):
        observed = load_document(path)
        model = FeedbackModel(context, [{"task_id": task_id(context), "config": adapter.BASE, "result": baseline}] + engine.observed)
        forecast = model.prediction(observed["config"])
        # Obtain result only AFTER freezing the prediction for this trial.
        result = enrich(observed["result"], path.parent)
        table.append({"trial": path.parent.name, "config": observed["config"], "status": result["status"],
                      "predicted_step_seconds": forecast["step_seconds"], "actual_step_seconds": result.get("step_seconds"),
                      "predicted_peak_gib": forecast["peak_gib"], "actual_peak_gib": result.get("hbm_gib"),
                      "predicted_phases": forecast["phases"], "actual_phases": result.get("phases"),
                      "stage": result.get("oom_stage"), "local_enabled": forecast["validation"]["local_enabled"]})
        engine.observe(observed["config"], result, forecast)
    completed = [row for row in table if row["status"] == "ok"]
    errors = {"success_count": len(completed)}
    if completed:
        errors.update(step_mape=statistics.mean(abs(row["predicted_step_seconds"]/row["actual_step_seconds"]-1) for row in completed),
                      peak_mae_gib=statistics.mean(abs(row["predicted_peak_gib"]-row["actual_peak_gib"]) for row in completed),
                      constant_baseline_step_mape=statistics.mean(abs(baseline["step_seconds"]/row["actual_step_seconds"]-1) for row in completed))
    report = {"version": VERSION, "task_id": task_id(context), "arm": arm, "table": table, "errors": errors,
              "kind": "historical fixed-order prequential diagnostic, NOT a new search-policy experiment",
              "limits": ["Model implementation designed after historical experiment; replay is not prospective evidence",
                         "Hardware compute/HBM rates and residency constants include explicit unmeasured priors",
                         "OOM peak is a censored observation; excluded from successful peak calibration"]}
    write(output / "replay.json", report)
    write(output / "history.json", {"task_id": task_id(context), "records": engine.observed})
    write(output / "next-proposal.json", plan(context, baseline, engine.observed))
    lines = ["# 物理模型历史回放", "", report["kind"], "", f"历史组：{arm}；成功样本：{len(completed)}。",
             "", "| 候选 | 状态 | 预测 step 秒 | 实测 step 秒 | 预测峰值 GiB | 实测峰值 GiB | OOM 阶段 |",
             "|---|---|---:|---:|---:|---:|---|"]
    for row in table:
        actual = f"{row['actual_step_seconds']:.2f}" if row["actual_step_seconds"] else "—"
        peak = f"{row['actual_peak_gib']:.2f}" if row["actual_peak_gib"] else "—"
        lines.append(f"| {row['trial']} | {row['status']} | {row['predicted_step_seconds']:.2f} | {actual} | {row['predicted_peak_gib']:.2f} | {peak} | {row['stage'] or '—'} |")
    lines += ["", "误差（只统计成功候选）：", "", "```json", json.dumps(errors, indent=2), "```", "",
              "OOM 峰值是受容量限制的观测，不是真实需求。阶段分类是新解析器的诊断结果，原始历史记录未修改。",
              "", "此表不能证明新策略优于随机搜索；新推荐未运行，不能复用其他候选的结果替代。"]
    (output / "replay.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return report


def campaign(args):
    # CLI is the composition root; the controller imports no concrete target.
    from rsi.core.contracts import Budget, EvolutionGoal, RunSpec
    from rsi.controller.loop import run
    from rsi.evaluate.checks import performance_checks
    from rsi.adopt.performance import PerformanceGoal
    from rsi.plugins.targets.verl.physics import FrozenVerlTarget
    from rsi.search.iteration import IterativePhysicsPolicy

    stage, output = args.stage.resolve(), args.output.resolve()
    if not output.is_relative_to(stage):
        raise ValueError("Output must be inside the frozen training stage")
    if args.timeout < 120:
        raise ValueError("Training timeout must be at least 120 seconds")
    context = load_document(args.context)
    predict(context, adapter.BASE)
    space = load_document(args.space) if getattr(args, "space", None) else adapter.candidates()
    boundary = getattr(args, "boundary", False)
    history = read_history(args.history, task_id(context))
    if boundary and not history:
        raise ValueError("Boundary campaigns need explicit prior measurements")
    gain = getattr(args, "min_gain", .03)
    require_reward = not getattr(args, "ignore_reward", False)
    gain_audit = getattr(args, "gain_audit", False)
    random_control = getattr(args, "random_control", False)
    if random_control and not args.space:
        raise ValueError("Random control requires an explicit --space shared with the RSI arm")
    evolution = None
    if getattr(args, "auto_evolve", False):
        settings = ("target_rate", "target_gain", "confirmations", "plateau_rounds", "memory_probes", "gain_audits")
        evolution = EvolutionGoal(**{name: getattr(args, name) for name in settings if getattr(args, name) is not None},
                                  bottleneck_search=getattr(args, "bottleneck_search", False),
                                  bayesian_search=getattr(args, "bayesian_search", False))
    elif any(getattr(args, name, None) is not None
             for name in ("target_rate", "target_gain", "confirmations", "plateau_rounds", "memory_probes", "gain_audits")):
        raise ValueError("Evolution settings require --auto-evolve")
    if not evolution and getattr(args, "bottleneck_search", False):
        raise ValueError("--bottleneck-search requires --auto-evolve")
    benchmark_arm = getattr(args, "benchmark_arm", None)
    if benchmark_arm:
        if not args.space or getattr(args, "evolve_neighbors", False):
            raise ValueError("Benchmark requires an explicit fixed --space")
        evolution = EvolutionGoal(benchmark_arm=benchmark_arm, bayesian_search=getattr(args, "bayesian_search", False))
    if getattr(args, "bayesian_search", False) and not (benchmark_arm or evolution and evolution.bottleneck_search):
        raise ValueError("--bayesian-search requires a benchmark arm or --auto-evolve --bottleneck-search")
    target_kwargs = {"telemetry": "paired"} if evolution else {}
    target = FrozenVerlTarget(stage, context, space, adapter, verify_stage_context,
                              validate_composed, enrich, LAUNCH_FIELDS, **target_kwargs)
    evolve_neighbors = not boundary and not benchmark_arm and (evolution is not None or getattr(args, "evolve_neighbors", False)
                                         or not getattr(args, "space", None))
    peak_limit = context["hardware"]["capacity_gib"] - context["runtime"]["safety_margin_gib"]
    spec = RunSpec(output, context, task_id(context), args.seed,
                   Budget(args.trials, args.timeout, args.total_seconds), gain, getattr(args, "stop_above_rate", None),
                   boundary, require_reward, evolve_neighbors, peak_limit, gain_audit, random_control, evolution)
    policy_type = IterativePhysicsPolicy if evolution else PhysicsPolicy
    policy_kwargs = {"goal": evolution} if evolution else {}
    if evolution and (evolution.bottleneck_search or benchmark_arm in ("tpe", "adaptive")):
        from rsi.analyze.bottleneck_analyzer import diagnose
        from rsi.runtime.runtime_collector import collect
        policy_kwargs["runtime_diagnosis"] = lambda result: diagnose(collect(result), peak_limit_gib=peak_limit)
    return run(spec, target,
               lambda history: policy_type(context, space, adapter.BASE, args.seed, history, boundary,
                                           require_reward=require_reward, evolve_neighbors=evolve_neighbors,
                                           gain_audit=gain_audit, random_control=random_control, **policy_kwargs),
               performance_checks(peak_limit, require_reward=require_reward), PerformanceGoal(gain),
               history)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("profile")
    profile.add_argument("--model", type=Path, required=True)
    profile.add_argument("--resolved", type=Path, required=True)
    profile.add_argument("--template", type=Path, required=True, help="Hardware/runtime context with explicit provenance")
    profile.add_argument("--output", type=Path, required=True)
    expand = commands.add_parser("expand")
    expand.add_argument("--context", type=Path, required=True)
    expand.add_argument("--space", type=Path, help="Optional anchor list")
    expand.add_argument("--output", type=Path, required=True)
    paired = commands.add_parser("paired", help="Repeat alternating single-setting comparisons")
    paired.add_argument("--context", type=Path, required=True)
    paired.add_argument("--baseline", type=Path, required=True, help="Frozen baseline for pre-run forecasts")
    paired.add_argument("--reference-config", type=Path, help="Common measured reference, default frozen baseline")
    paired.add_argument("--space", type=Path, required=True, help="At least two configs one setting away from the reference")
    paired.add_argument("--stage", type=Path, required=True)
    paired.add_argument("--output", type=Path, required=True)
    paired.add_argument("--history", type=Path)
    paired.add_argument("--compare", type=Path, help="Completed paired report from the other ordering")
    paired.add_argument("--order", choices=("predicted", "random"), default="predicted")
    paired.add_argument("--repeats", type=int, default=2)
    paired.add_argument("--seed", type=int, default=20261210)
    paired.add_argument("--timeout", type=float, default=1800)
    paired.add_argument("--total-seconds", type=float, required=True)
    paired.add_argument("--tie-band", type=float, default=.005)
    paired.add_argument("--ignore-reward", action="store_true")
    for name in ("plan", "replay", "campaign"):
        sub = commands.add_parser(name)
        sub.add_argument("--context", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if name == "replay":
            sub.add_argument("--evidence", type=Path, required=True)
            sub.add_argument("--arm", choices=("random", "high_order"), required=True)
        else:
            modes = sub.add_mutually_exclusive_group()
            modes.add_argument("--boundary", action="store_true", help="Separate memory measurement")
            modes.add_argument("--gain-audit", action="store_true", help="Separate budget to sample just below the gain filter")
            if name == "campaign":
                modes.add_argument("--random-control", action="store_true",
                                   help="Sample uniformly from candidates passing the same memory safety gate")
                modes.add_argument("--auto-evolve", action="store_true",
                                   help="Diagnose completed runs and iterate until a repeated goal or budget stop")
                modes.add_argument("--benchmark-arm", choices=BENCHMARK_ARMS,
                                   help="Run one fixed-space control arm without early goal stopping")
            sub.add_argument("--ignore-reward", action="store_true", help="Throughput-only experiment; retain workload and memory checks")
            sub.add_argument("--evolve-neighbors", action="store_true", default=None,
                             help="Generate local mutations even with an explicit --space")
            sub.add_argument("--history", type=Path)
            sub.add_argument("--seed", type=int, default=20261210)
        if name == "plan":
            sub.add_argument("--baseline", type=Path, required=True)
            sub.add_argument("--space", type=Path, help="Explicit JSON list of candidate overrides; no training")
            sub.add_argument("--minimum-admissible", type=int, default=0,
                             help="Exit nonzero if fewer memory-admissible candidates are available")
        if name == "campaign":
            sub.add_argument("--stage", type=Path, required=True)
            goals = sub.add_mutually_exclusive_group()
            goals.add_argument("--target-rate", type=float, help="Auto evolution goal in tokens/s/device")
            goals.add_argument("--target-gain", type=float, help="Auto evolution goal as a baseline fraction, e.g. .10")
            sub.add_argument("--confirmations", type=int, help="Fresh matched-prompt hits per configuration (default: 2)")
            sub.add_argument("--plateau-rounds", type=int, help="Rounds without >=0.5%% improvement (default: 3)")
            sub.add_argument("--bottleneck-search", action="store_true",
                             help="Select and learn search strategies from runtime diagnoses")
            sub.add_argument("--bayesian-search", action="store_true",
                             help="Enable matched-data posterior acquisition in adaptive search")
            sub.add_argument("--memory-probes", type=int, help="Measurement-only attempts within the total budget (default: 0)")
            sub.add_argument("--gain-audits", type=int, help="Near-cutoff attempts within the total budget (default: 0)")
            sub.add_argument("--min-gain", type=float, default=.03)
            sub.add_argument("--stop-above-rate", type=float, help="Stop on a qualified trial strictly above this tokens/s/device rate")
            sub.add_argument("--trials", type=int, required=True)
            sub.add_argument("--total-seconds", type=int, required=True)
            sub.add_argument("--timeout", type=int, default=1500)
            sub.add_argument("--space", type=Path, help="Explicit JSON execution-only overrides, composed/audited before launch")
    args = cli.parse_args()
    if args.command == "profile":
        context = load_document(args.template)
        config = load_document(args.model / "config.json")
        tensors, sources = tensor_inventory(args.model)
        context.update(model=model_profile(config, tensors), script=script_profile(load_document(args.resolved)))
        context["provenance"] = {"model_config_sha": hashlib.sha256((args.model/"config.json").read_bytes()).hexdigest(),
                                 "tensor_header_sha256": sources,
                                 "resolved_sha": hashlib.sha256(args.resolved.read_bytes()).hexdigest(),
                                 "template_sha": hashlib.sha256(args.template.read_bytes()).hexdigest()}
        predict(context, {})
        write(args.output, context)
    elif args.command == "expand":
        write(args.output, extended_space(load_document(args.context),
                                          load_document(args.space) if args.space else [adapter.BASE]))
    elif args.command == "campaign":
        campaign(args)
    elif args.command == "paired":
        from rsi.cli.paired_physics import run
        from rsi.plugins.targets.verl.physics import FrozenVerlTarget
        context = load_document(args.context)
        reference = load_document(args.reference_config) if args.reference_config else adapter.BASE
        candidates = load_document(args.space)
        target = FrozenVerlTarget(args.stage.resolve(), context, [reference, *candidates], adapter,
                                  verify_stage_context, validate_composed, enrich, LAUNCH_FIELDS, telemetry="paired")
        run(args, target, context, enrich(load_document(args.baseline)), reference, candidates)
    else:
        context = load_document(args.context)
        if args.command == "plan":
            if args.minimum_admissible < 0:
                cli.error("--minimum-admissible must be nonnegative")
            baseline = enrich(load_document(args.baseline))
            result = plan(context, baseline, read_history(args.history, task_id(context)),
                          load_document(args.space) if args.space else None, args.seed, args.boundary,
                          require_reward=not args.ignore_reward, evolve_neighbors=args.evolve_neighbors,
                          gain_audit=args.gain_audit)
            write(args.output, result)
            if result["coverage"]["admissible"] < args.minimum_admissible:
                cli.error(f"Only {result['coverage']['admissible']} memory-admissible configurations; see {args.output}")
        else:
            replay(context, args.evidence, args.output, args.arm)


if __name__ == "__main__":
    main()
