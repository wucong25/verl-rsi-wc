"""Profile, inspect, replay or run physics-guided RSI with sealed proposals.

Plan/replay never launch training. Campaign uses the existing frozen Qwen
adapter and requires an explicit attempt and wall-clock budget.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

from . import qwen35_search as adapter
from .physics_inputs import ALIASES, apply_candidate, load_document, model_profile, script_profile, tensor_inventory, task_id
from .physics_model import VERSION, predict
from .physics_policy import FeedbackModel, PhysicsPolicy, classify_oom
from .search_policy import eligible, fingerprint, write

# Freeze optimizer semantics and training workload. Allow only modeled execution
# knobs, with actual Hydra composition checked before starting accelerator work.
LAUNCH_FIELDS = {name for name, alias in ALIASES.items() if alias not in ("mini_batch", "epochs", "cp", "rollout_ep")}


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
    return result


def read_history(path, identity):
    if path is None:
        return []
    doc = load_document(path)
    if doc["task_id"] != identity:
        raise ValueError("History context differs")
    return doc["records"]


def verify_stage_context(stage, context):
    resolved = load_document(stage / "baseline/resolved.yaml")
    if context["script"] != script_profile(resolved):
        raise ValueError("Context script differs from frozen stage resolved config")
    model_path = Path(resolved["actor_rollout_ref"]["model"]["path"])
    tensors, _ = tensor_inventory(model_path)
    if model_profile(load_document(model_path/"config.json"), tensors) != context["model"]:
        raise ValueError("Model tensor structure differs from modeling context")


def plan(context, baseline, history=(), space=None, seed=0):
    engine = PhysicsPolicy(context, space or adapter.candidates(), adapter.BASE, seed, history)
    chosen, audit = engine.propose(baseline)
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
    stage, output = args.stage.resolve(), args.output.resolve()
    if not output.is_relative_to(stage):
        raise ValueError("Output must be inside the frozen training stage")
    if args.trials < 1 or args.timeout < 120 or args.total_seconds < args.timeout:
        raise ValueError("Invalid explicit campaign budget")
    context = load_document(args.context)
    verify_stage_context(stage, context)
    predict(context, adapter.BASE)
    space = load_document(args.space) if getattr(args, "space", None) else adapter.candidates()
    for config in space:
        if set(config) - LAUNCH_FIELDS:
            raise ValueError("Live search space contains unmodeled or semantic overrides")
    output.mkdir(parents=True, exist_ok=True)
    with adapter.exclusive(output / "controller.lock"):
        protocol = {"version": VERSION, "context": context, "task_id": task_id(context),
                    "seed": args.seed, "trials": args.trials, "timeout": args.timeout, "total_seconds": args.total_seconds,
                    "code": adapter.code_snapshot(stage), "search": adapter.tree_digest(Path(__file__).parent),
                    "launcher": hashlib.sha256((stage / "run-arm.sh").read_bytes()).hexdigest(),
                    "history": read_history(args.history, task_id(context)), "space": space}
        if (output / "protocol.json").exists() and load_document(output / "protocol.json") != protocol:
            raise ValueError("Immutable campaign protocol changed")
        write(output / "protocol.json", protocol)
        baseline_path = output / "reference.json"
        if baseline_path.exists():
            baseline = load_document(baseline_path)
        else:
            if (output / "baseline").exists():
                raise RuntimeError("Interrupted baseline requires process/cost reconciliation; refusing duplicate run")
            baseline = enrich(adapter.execute(stage, str((output/"baseline").relative_to(stage)), adapter.BASE,
                                              min(args.timeout, args.total_seconds), protocol["code"]))
            write(baseline_path, baseline)
        if baseline["status"] != "ok":
            raise RuntimeError("Baseline failed")
        engine = PhysicsPolicy(context, space, adapter.BASE, args.seed, protocol["history"])
        spent = baseline["elapsed_seconds"]
        completed = []
        stop = "attempt_budget"
        for iteration in range(args.trials):
            if adapter.tree_digest(Path(__file__).parent) != protocol["search"] or adapter.code_snapshot(stage) != protocol["code"]:
                raise RuntimeError("Frozen source changed")
            if hashlib.sha256((stage / "run-arm.sh").read_bytes()).hexdigest() != protocol["launcher"]:
                raise RuntimeError("Frozen launcher changed")
            config, audit = engine.propose(baseline)
            if config is None:
                stop = audit["route"]
                write(output / "stop.json", audit)
                break
            directory = output / f"trial-{iteration+1:03d}"
            proposal = output / f"proposal-{iteration+1:03d}.json"
            if (directory / "observation.json").exists():
                row = load_document(directory / "observation.json")
                if load_document(proposal) != audit or row["config"] != config or row["proposal_sha"] != fingerprint(audit):
                    raise ValueError("Resume forecast mismatch")
            else:
                if directory.exists():
                    raise RuntimeError("Interrupted trial requires process/cost reconciliation")
                remaining = args.total_seconds-spent
                if remaining < 120:
                    stop = "time_budget"
                    break
                write(proposal, audit)
                selected = next(row for row in audit["ranking"] if row["selected"])
                print(f"START {iteration+1} {json.dumps(config)}", flush=True)
                started = time.monotonic()
                try:
                    result = enrich(adapter.execute(stage, str(directory.relative_to(stage)), config,
                        min(remaining, args.timeout), protocol["code"], allowed_fields=LAUNCH_FIELDS,
                        configuration_validator=lambda resolved: validate_composed(context, config, resolved)), directory)
                except (ValueError, subprocess.SubprocessError) as error:
                    result = {"status": "invalid_config", "error": str(error), "elapsed_seconds": time.monotonic()-started}
                row = {"task_id": task_id(context), "config": config, "result": result,
                       "forecast": selected["prediction"], "proposal_sha": fingerprint(audit)}
                write(directory / "observation.json", row)
                print(f"DONE {iteration+1} {result['status']}", flush=True)
            spent += row["result"]["elapsed_seconds"]
            engine.observe(config, row["result"], row["forecast"])
            completed.append(row)
            write(output / "history.json", {"task_id": task_id(context), "records": engine.observed})
            write(output / "progress.json", {"attempts": len(completed), "seconds_including_failures": spent,
                                             "eligible_best": max([baseline["throughput"]] + [x["result"]["throughput"] for x in completed
                                                 if eligible(x["result"], baseline, context["hardware"]["capacity_gib"])])})
        integrity = {"source_unchanged": adapter.code_snapshot(stage) == protocol["code"],
                     "search_unchanged": adapter.tree_digest(Path(__file__).parent) == protocol["search"],
                     "launcher_unchanged": hashlib.sha256((stage/"run-arm.sh").read_bytes()).hexdigest() == protocol["launcher"]}
        write(output / "complete.json", {"complete": len(completed) == args.trials and all(integrity.values()), "stop": stop,
                                          "attempts": len(completed), "seconds": spent,
                                          "integrity": integrity,
                                          "note": "Single adaptive campaign, not a random-search comparison"})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("profile")
    profile.add_argument("--model", type=Path, required=True)
    profile.add_argument("--resolved", type=Path, required=True)
    profile.add_argument("--template", type=Path, required=True, help="Hardware/runtime context with explicit provenance")
    profile.add_argument("--output", type=Path, required=True)
    for name in ("plan", "replay", "campaign"):
        sub = commands.add_parser(name)
        sub.add_argument("--context", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if name == "replay":
            sub.add_argument("--evidence", type=Path, required=True)
            sub.add_argument("--arm", choices=("random", "high_order"), required=True)
        else:
            sub.add_argument("--history", type=Path)
            sub.add_argument("--seed", type=int, default=20261210)
        if name == "plan":
            sub.add_argument("--baseline", type=Path, required=True)
            sub.add_argument("--space", type=Path, help="Explicit JSON list of candidate overrides; no training")
        if name == "campaign":
            sub.add_argument("--stage", type=Path, required=True)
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
    elif args.command == "campaign":
        campaign(args)
    else:
        context = load_document(args.context)
        if args.command == "plan":
            baseline = enrich(load_document(args.baseline))
            result = plan(context, baseline, read_history(args.history, task_id(context)),
                          load_document(args.space) if args.space else None, args.seed)
            write(args.output, result)
        else:
            replay(context, args.evidence, args.output, args.arm)


if __name__ == "__main__":
    main()
