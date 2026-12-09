"""Build and run the pinned verl MindSpeed training command."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from .ppo_kernel import GENOMES

MODEL = Path("/mnt/weight/Qwen3-30B-A3B")
ESTIMATORS = ("grpo", "grpo_vectorized", "rloo", "rloo_vectorized")


def command(args):
    settings = {
        "model_engine": "megatron",
        "hydra.run.dir": str(args.output.resolve() / "hydra"),
        "hydra.job.chdir": False,
        "algorithm.adv_estimator": args.estimator,
        "algorithm.norm_adv_by_std_in_grpo": args.normalize,
        "data.train_files": str(args.data / "train.parquet"),
        "data.val_files": str(args.data / args.validation),
        "data.train_batch_size": args.batch,
        "data.max_prompt_length": 512,
        "data.max_response_length": args.response,
        "data.filter_overlong_prompts": True,
        "data.truncation": "error",
        "++data.apply_chat_template_kwargs.enable_thinking": False,
        "actor_rollout_ref.model.path": str(args.model),
        "actor_rollout_ref.actor.optim.lr": args.lr,
        "actor_rollout_ref.actor.ppo_mini_batch_size": args.batch,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": args.micro,
        "actor_rollout_ref.actor.clip_ratio": args.clip,
        "actor_rollout_ref.actor.clip_ratio_low": args.clip,
        "actor_rollout_ref.actor.clip_ratio_high": args.clip,
        "actor_rollout_ref.actor.use_kl_loss": True,
        "actor_rollout_ref.actor.kl_loss_coef": args.kl,
        "actor_rollout_ref.actor.megatron.optimizer_offload": True,
        "actor_rollout_ref.actor.megatron.param_offload": args.param_offload,
        "actor_rollout_ref.ref.megatron.param_offload": args.param_offload,
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": args.micro,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": args.micro,
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.n": 2,
        "actor_rollout_ref.rollout.max_model_len": 512 + args.response,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": args.rollout_tp,
        "actor_rollout_ref.rollout.gpu_memory_utilization": args.rollout_memory,
        "actor_rollout_ref.rollout.enforce_eager": True,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": False,
        "trainer.device": "npu",
        "trainer.nnodes": 1,
        "trainer.n_gpus_per_node": len(args.devices) - args.rollout_devices,
        "trainer.logger": "[console,file]",
        "trainer.project_name": "verl-rsi",
        "trainer.experiment_name": args.output.name,
        "trainer.default_local_dir": str(args.output.resolve()),
        "trainer.total_training_steps": args.steps,
        "trainer.val_before_train": False,
        "trainer.test_freq": args.steps,
        "trainer.save_freq": args.steps,
        "trainer.resume_mode": "disable",
        "actor_rollout_ref.actor.checkpoint.save_contents": "[model,optimizer,extra]",
        "++ray_kwargs.ray_init.include_dashboard": False,
        "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH": str(
            args.output.resolve() / "metrics.jsonl"
        ),
    }
    if args.rollout_devices:
        settings.update({
            "trainer.v1.trainer_mode": "separate_async",
            "actor_rollout_ref.hybrid_engine": False,
            "actor_rollout_ref.rollout.nnodes": 1,
            "actor_rollout_ref.rollout.n_gpus_per_node": args.rollout_devices,
            # verl registers its HCCL checkpoint engine under this key on Ascend.
            "actor_rollout_ref.rollout.checkpoint_engine.backend": "nccl",
            "trainer.v1.separate_async.parameter_sync_step": 1,
        })
    else:
        settings["trainer.v1.trainer_mode"] = args.mode
    for role in ("actor", "ref"):
        prefix = f"actor_rollout_ref.{role}.megatron."
        settings.update({
            prefix + "tensor_model_parallel_size": args.tp,
            prefix + "expert_model_parallel_size": args.ep,
            prefix + "expert_tensor_parallel_size": 1,
            prefix + "pipeline_model_parallel_size": args.pp,
            "++" + prefix + "override_transformer_config.use_flash_attn": True,
        })
        if args.vpp:
            settings[prefix + "virtual_pipeline_model_parallel_size"] = args.vpp
            config = "++" + prefix + "override_transformer_config."
            if args.pipeline_group:
                settings[config + "microbatch_group_size_per_vp_stage"] = args.pipeline_group
            if args.pipeline_overlap:
                settings[config + "overlap_p2p_comm"] = args.pipeline_overlap != "off"
                settings[config + "batch_p2p_comm"] = False
                settings[config + "overlap_p2p_comm_warmup_flush"] = args.pipeline_overlap == "all"
        if role == "actor":
            config = "++" + prefix + "override_transformer_config."
            if args.recompute in ("uniform", "block"):
                settings[config + "recompute_method"] = args.recompute
                settings[config + "recompute_granularity"] = "full"
                settings[config + "recompute_num_layers"] = args.recompute_layers
            elif args.recompute == "selective":
                settings[config + "recompute_granularity"] = "selective"
    if args.resume:
        settings["trainer.resume_mode"] = "resume_path"
        settings["trainer.resume_from_path"] = str(args.resume.resolve())
        if args.exploit:
            settings["actor_rollout_ref.actor.checkpoint.load_contents"] = "[model]"
    if args.ratio_clip or args.policy_kernel:
        settings["actor_rollout_ref.model.external_lib"] = "rsi.policy"
        settings["actor_rollout_ref.actor.policy_loss.loss_mode"] = (
            f"rsi_{args.policy_kernel}" if args.policy_kernel else "rsi_ratio_clip"
        )
    if args.optimizer_mode == "cpu":
        prefix = "++actor_rollout_ref.actor.optim.override_optimizer_config."
        settings.update({
            prefix + "optimizer_cpu_offload": True,
            prefix + "optimizer_offload_fraction": args.optimizer_offload_fraction,
            prefix + "use_precision_aware_optimizer": True,
        })
    if args.optimizer_mode == "bf16":
        settings.update({
            "actor_rollout_ref.actor.optim.use_precision_aware_optimizer": True,
            "actor_rollout_ref.actor.optim.exp_avg_dtype": "bf16",
            "actor_rollout_ref.actor.optim.exp_avg_sq_dtype": "bf16",
        })
    if args.evaluate:
        settings.update({"trainer.val_before_train": True, "trainer.val_only": True})
    overrides = [
        f"{key}={str(value).lower() if isinstance(value, bool) else value}"
        for key, value in settings.items()
    ]
    return [sys.executable, "-m", "verl.trainer.main_ppo", *overrides, *args.overrides]


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model", default=MODEL, type=Path)
    cli.add_argument("--validation", default="validation.parquet")
    cli.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    cli.add_argument("--steps", type=int, default=2)
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--response", type=int, default=256)
    cli.add_argument("--tp", type=int, default=4)
    cli.add_argument("--ep", type=int)
    cli.add_argument("--pp", type=int, default=1)
    cli.add_argument("--vpp", type=int, help="Megatron virtual stages per physical pipeline rank")
    cli.add_argument("--pipeline-group", type=int, help="Consecutive microbatches per virtual pipeline stage")
    cli.add_argument("--pipeline-overlap", choices=("off", "steady", "all"),
                     help="Control P2P overlap during steady state, warmup and flush")
    cli.add_argument("--rollout-tp", type=int, default=4)
    cli.add_argument("--rollout-devices", type=int, default=0)
    cli.add_argument("--rollout-memory", type=float, default=0.36)
    cli.add_argument("--mode", choices=("sync", "colocate_async"), default="sync")
    cli.add_argument("--micro", type=int, default=1)
    cli.add_argument("--recompute", choices=("uniform", "block", "selective", "none"), default="uniform")
    cli.add_argument("--recompute-layers", type=int, default=1)
    cli.add_argument("--param-offload", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--lr", type=float, default=1e-6)
    cli.add_argument("--kl", type=float, default=0.001)
    cli.add_argument("--clip", type=float, default=0.2)
    cli.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--estimator", choices=ESTIMATORS, default="grpo")
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--exploit", action="store_true")
    cli.add_argument("--evaluate", action="store_true")
    cli.add_argument("--ratio-clip", action="store_true")
    cli.add_argument("--policy-kernel", choices=GENOMES)
    optimizer = cli.add_mutually_exclusive_group()
    optimizer.add_argument("--cpu-adam", dest="optimizer_mode", action="store_const", const="cpu")
    optimizer.add_argument("--bf16-adam", dest="optimizer_mode", action="store_const", const="bf16")
    optimizer.add_argument("--device-adam", dest="optimizer_mode", action="store_const", const="device")
    cli.set_defaults(optimizer_mode="cpu")
    cli.add_argument("--optimizer-offload-fraction", type=float, default=1.0,
                     help="Fraction of optimizer parameters assigned to CPU in CPU Adam mode")
    cli.add_argument("--compose", action="store_true")
    cli.add_argument("overrides", nargs="*")
    return cli


def execute(args):
    args.devices = [int(device) for device in args.devices.split(",")]
    size = len(args.devices)
    train_size = size - args.rollout_devices
    if args.ep is None:
        args.ep = 1
        if args.pp > 0 and train_size > 0:
            for candidate in (8, 4, 2):
                if train_size % (candidate * args.pp) == 0:
                    args.ep = candidate
                    break
    if (len(set(args.devices)) != size or min(args.devices) < 0
            or not 0 <= args.rollout_devices < size
            or not 0 < args.rollout_memory < 1
            or min(args.tp, args.ep, args.pp, args.rollout_tp, args.steps, args.micro, args.recompute_layers) < 1
            or (args.vpp is not None and (args.pp < 2 or args.vpp < 2))
            or train_size % (args.tp * args.pp) or train_size % (args.ep * args.pp)
            or (args.rollout_devices or size) % args.rollout_tp):
        raise ValueError("device list and model parallel dimensions are incompatible")
    if args.exploit and not args.resume:
        raise ValueError("exploitation requires a donor checkpoint")
    if not 0 < args.optimizer_offload_fraction <= 1 or (
        args.optimizer_mode != "cpu" and args.optimizer_offload_fraction != 1
    ):
        raise ValueError("partial optimizer offload requires CPU Adam and a fraction in (0, 1]")
    if (args.pipeline_group is not None or args.pipeline_overlap) and not args.vpp:
        raise ValueError("pipeline grouping and overlap require virtual pipeline stages")
    if args.pipeline_group is not None and args.pipeline_group < args.pp:
        raise ValueError("a pipeline group must contain at least PP microbatches")
    args.output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(map(str, args.devices))
    # Ray assigns each training actor a physical NPU, which becomes its local NPU 0.
    # verl applies its own visibility override to multi-NPU vLLM server actors.
    env.pop("RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", None)
    env["RAY_ADDRESS"] = "local"
    ray_root = Path(os.environ.get("VERL_RSI_RAY_ROOT", "/data/verl-rsi/ray"))
    run_id = hashlib.sha256(os.fsencode(args.output.resolve())).hexdigest()[:10]
    ray_dir = (ray_root / run_id).resolve()
    if not args.compose:
        ray_dir.mkdir(parents=True, exist_ok=True)
        link = args.output / "ray"
        if not link.exists() and not link.is_symlink():
            link.symlink_to(ray_dir, target_is_directory=True)
    env["RAY_TMPDIR"] = str(ray_dir)
    cmd = command(args)
    if args.compose:
        cmd += ["--cfg", "job"]
    return subprocess.run(cmd, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(execute(parser().parse_intermixed_args()))
