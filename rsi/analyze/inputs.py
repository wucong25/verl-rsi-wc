"""Read model tensor headers and resolved launch configuration, never weight data.

No shell script is executed to parse configuration. Supply Hydra's resolved JSON
or YAML; interpolation and unsupported candidate keys are rejected explicitly.
"""

import hashlib
import json
import math
from pathlib import Path
import re
import struct

from rsi.core.identity import fingerprint

ACTOR = "actor_rollout_ref.actor."
ROLLOUT = "actor_rollout_ref.rollout."
MEGATRON = ACTOR + "megatron."
TRANSFORMER = MEGATRON + "override_transformer_config."
ALIASES = {
    "actor_rollout_ref.ref.megatron.tensor_model_parallel_size": "ref_tp",
    "actor_rollout_ref.ref.megatron.pipeline_model_parallel_size": "ref_pp",
    "actor_rollout_ref.ref.megatron.expert_model_parallel_size": "ref_ep",
    "actor_rollout_ref.ref.megatron.expert_tensor_parallel_size": "ref_etp",
    MEGATRON + "tensor_model_parallel_size": "tp",
    MEGATRON + "pipeline_model_parallel_size": "pp",
    MEGATRON + "expert_model_parallel_size": "ep",
    MEGATRON + "expert_tensor_parallel_size": "etp",
    MEGATRON + "context_parallel_size": "cp",
    MEGATRON + "sequence_parallel": "sequence_parallel",
    MEGATRON + "override_ddp_config.overlap_grad_reduce": "overlap_grad_reduce",
    MEGATRON + "param_offload": "param_offload",
    MEGATRON + "optimizer_offload": "optimizer_offload",
    MEGATRON + "use_distributed_optimizer": "distributed_optimizer",
    TRANSFORMER + "recompute_method": "recompute_method",
    TRANSFORMER + "recompute_num_layers": "recompute_layers",
    TRANSFORMER + "recompute_granularity": "recompute_granularity",
    ACTOR + "optim.override_optimizer_config.optimizer_offload_fraction": "cpu_optimizer_fraction",
    ACTOR + "ppo_micro_batch_size_per_gpu": "micro_batch",
    ACTOR + "use_dynamic_bsz": "dynamic_batch",
    ACTOR + "ppo_max_token_len_per_gpu": "micro_tokens",
    ACTOR + "ppo_mini_batch_size": "mini_batch",
    ACTOR + "ppo_epochs": "epochs",
    ROLLOUT + "tensor_model_parallel_size": "rollout_tp",
    ROLLOUT + "pipeline_model_parallel_size": "rollout_pp",
    ROLLOUT + "expert_parallel_size": "rollout_ep",
    ROLLOUT + "gpu_memory_utilization": "kv_utilization",
    ROLLOUT + "max_num_seqs": "max_seqs",
    ROLLOUT + "max_num_batched_tokens": "prefill_tokens",
    ROLLOUT + "free_cache_engine": "free_cache",
    ROLLOUT + "enforce_eager": "enforce_eager",
}
EXECUTION_FIELDS = {name for name, alias in ALIASES.items()
                    if alias not in ("mini_batch", "epochs", "cp", "rollout_ep")}


def flatten(value, prefix=""):
    result = {}
    for k, v in value.items():
        name = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            result.update(flatten(v, name))
        else:
            result[name] = v
    return result


def load_document(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    if str(path).endswith(".json"):
        value = json.loads(text)
    else:
        import yaml
        value = yaml.safe_load(text)
    if "${" in json.dumps(value):
        raise ValueError("Resolve Hydra interpolations before modeling")
    return value


def tensor_inventory(directory):
    """Safetensors offsets give stored bytes; shapes give parameter counts."""
    tensors, sources = {}, {}
    for path in sorted(Path(directory).glob("*.safetensors")):
        with path.open("rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                raise ValueError(f"Invalid safetensors header: {path.name}")
            size = struct.unpack("<Q", raw)[0]
            if size > 100_000_000:
                raise ValueError("Unreasonably large tensor header")
            header = handle.read(size)
        sources[path.name] = hashlib.sha256(raw + header).hexdigest()
        for name, info in json.loads(header).items():
            if name == "__metadata__":
                continue
            if name in tensors:
                raise ValueError(f"Duplicate tensor: {name}")
            tensors[name] = {"parameters": math.prod(info["shape"]),
                             "bytes": info["data_offsets"][1] - info["data_offsets"][0],
                             "shape": info["shape"], "dtype": info["dtype"]}
    if not tensors:
        raise ValueError("No safetensors files; provide an explicit audited model profile")
    return tensors, sources


def model_profile(config, tensors):
    """Dense/MoE text decoder profile; hybrid linear attention remains explicit.

    Extra tensors (vision/MTP/etc.) are reported separately, never counted as
    text forward FLOPs. Whether they are loaded is a runtime input.
    """
    c = config.get("text_config", config)
    if config.get("quantization_config") or c.get("quantization_config"):
        raise ValueError("Quantized model layout requires a dedicated adapter")
    layers, hidden = c["num_hidden_layers"], c["hidden_size"]
    kinds = c.get("layer_types", ["full_attention"] * layers)
    if len(kinds) != layers or set(kinds) - {"full_attention", "linear_attention"}:
        raise ValueError("Unsupported layer types: implement a model adapter")
    groups = [{"dense_parameters": 0, "expert_parameters": 0} for _ in range(layers)]
    embedding = output = extra = 0
    for name, info in tensors.items():
        count = info["parameters"]
        match = re.search(r"(?:^|\.)(?:language_model\.)?layers\.(\d+)\.", name)
        if any(tag in name for tag in ("visual.", "vision_tower.", "mtp.")):
            extra += count
        elif match and int(match[1]) < layers:
            field = "expert_parameters" if re.search(r"\.experts\.", name) else "dense_parameters"
            groups[int(match[1])][field] += count
        elif "embed_tokens.weight" in name:
            embedding += count
        elif name.endswith("lm_head.weight"):
            output += count
        else:
            extra += count
    if any(not g["dense_parameters"] for g in groups):
        raise ValueError("Could not map decoder layers from tensor names")
    experts = c.get("num_experts", c.get("num_local_experts", 0))
    topk = c.get("num_experts_per_tok", 0)
    if any(g["expert_parameters"] for g in groups) and not (0 < topk <= experts):
        raise ValueError("Expert tensor inventory requires num_experts/top-k")
    if embedding <= 0:
        raise ValueError("Missing token embedding tensor")
    tied = config.get("tie_word_embeddings", c.get("tie_word_embeddings", False))
    if output <= 0 and not tied:
        raise ValueError("Missing untied output head tensor")
    return {"name": c.get("model_type", config.get("model_type", "unknown")),
            "layers": layers, "hidden": hidden, "heads": c["num_attention_heads"],
            "kv_heads": c.get("num_key_value_heads", c["num_attention_heads"]),
            "head_dim": c.get("head_dim", hidden // c["num_attention_heads"]),
            "vocab": c["vocab_size"], "experts": experts, "topk": topk,
            "layer_types": kinds, "layer_parameters": groups,
            "embedding_parameters": embedding, "output_parameters": output or (embedding if tied else 0),
            "tied_embeddings": tied, "extra_parameters": extra,
            "stored_bytes": sum(t["bytes"] for t in tensors.values()),
            "linear_key_heads": c.get("linear_num_key_heads", 0),
            "linear_value_heads": c.get("linear_num_value_heads", 0),
            "linear_key_dim": c.get("linear_key_head_dim", 0),
            "linear_value_dim": c.get("linear_value_head_dim", 0),
            "linear_conv": c.get("linear_conv_kernel_dim", 0)}


def script_profile(resolved):
    flat = flatten(resolved)
    values = {alias: flat[name] for name, alias in ALIASES.items() if name in flat}
    required = ("tp", "pp", "ep", "micro_batch", "dynamic_batch", "micro_tokens", "mini_batch",
                "epochs", "rollout_tp", "rollout_pp", "kv_utilization", "max_seqs", "prefill_tokens",
                "param_offload", "optimizer_offload", "free_cache", "recompute_granularity")
    missing = [k for k in required if k not in values or (values[k] is None and k != "recompute_granularity")]
    if missing:
        raise ValueError(f"Missing resolved script fields: {missing}")
    dtype = flat.get(MEGATRON + "dtype")
    if dtype not in ("bfloat16", "float16", "bf16", "fp16"):
        raise ValueError("Only BF16/FP16 actor weights currently modeled")
    if flat.get(ACTOR + "optim.optimizer", "adam") not in ("adam", "adamw"):
        raise ValueError("Optimizer needs a state/traffic-specific adapter")
    for field in ("main_grads_dtype", "exp_avg_dtype", "exp_avg_sq_dtype"):
        if flat.get(ACTOR + "optim." + field, "fp32") not in ("fp32", "float32"):
            raise ValueError("Non-FP32 gradients/Adam states require a precision-specific adapter")
    values.update(cards=flat["trainer.nnodes"] * flat["trainer.n_gpus_per_node"],
                  batch=flat["data.train_batch_size"], rollout_n=flat[ROLLOUT + "n"],
                  prompt_tokens=flat["data.max_prompt_length"], response_tokens=flat["data.max_response_length"],
                  weight_bytes=2, gradient_bytes=4, optimizer_bytes=12,
                  ref_offload=flat["actor_rollout_ref.ref.megatron.param_offload"])
    cpu_optimizer = flat.get(ACTOR + "optim.override_optimizer_config.optimizer_cpu_offload", False)
    values["cpu_optimizer_fraction"] = values.get("cpu_optimizer_fraction", 1.) if cpu_optimizer else 0.
    for k, alias in (("tensor_model_parallel_size", "ref_tp"), ("pipeline_model_parallel_size", "ref_pp"),
                     ("expert_model_parallel_size", "ref_ep"), ("expert_tensor_parallel_size", "ref_etp")):
        values[alias] = flat.get("actor_rollout_ref.ref.megatron." + k) or 1
    if values.get("cp", 1) != 1 or flat.get(MEGATRON + "virtual_pipeline_model_parallel_size"):
        raise ValueError("Context/virtual pipeline parallelism needs a schedule-specific adapter")
    values.setdefault("etp", 1)
    values["etp"] = values["etp"] or 1
    return values


def apply_candidate(base, candidate):
    unknown = set(candidate) - set(ALIASES) - set(base)
    if unknown:
        raise ValueError(f"Unmodeled candidate fields: {sorted(unknown)}")
    values = dict(base)
    used = set()
    for name, value in candidate.items():
        target = ALIASES.get(name, name)
        if target in used:
            raise ValueError(f"Duplicate candidate alias: {target}")
        used.add(target)
        values[target] = value
    return values


def task_id(context):
    # Full hardware/model/workload/runtime identity prevents accidental transfer
    # of fitted residuals or OOM evidence to a different device/software stack.
    return fingerprint(context)
