"""Inspectable, calibrated-cost-model inputs for colocated synchronous RL.

Estimates are hypotheses, not a simulator or HBM capacity certificates. All
memory figures are bytes internally; measured bandwidth uses decimal GB/s.
Layer placement is contiguous, balanced PP; CP/VPP and speculative decoding
are rejected rather than silently assigned dense-transformer costs.
"""

import math

from rsi.analyze.inputs import apply_candidate

GIB = 2**30
VERSION = "phase-physics-residual-v3"


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def validate(context, config):
    m, h, runtime = (context[k] for k in ("model", "hardware", "runtime"))
    for k in ("cards", "tp", "pp", "ep", "etp", "rollout_tp", "rollout_pp", "micro_batch",
              "mini_batch", "epochs", "max_seqs", "prefill_tokens", "micro_tokens", "batch", "rollout_n",
              "ref_tp", "ref_pp", "ref_ep", "ref_etp"):
        value = positive(config[k], k)
        if int(value) != value:
            raise ValueError(f"{k} must be integral")
    if not isinstance(config.get("overlap_grad_reduce", False), bool):
        raise ValueError("Gradient overlap must be boolean")
    n = config["cards"]
    if n != h["cards"]:
        raise ValueError("Script/hardware card count mismatch")
    if any(n % width for width in (config["tp"] * config["pp"], config["ep"] * config["etp"] * config["pp"],
                                  config["rollout_tp"] * config["rollout_pp"], config["ref_tp"]*config["ref_pp"],
                                  config["ref_ep"]*config["ref_etp"]*config["ref_pp"])):
        raise ValueError("Parallel groups must divide card count")
    if m["layers"] % config["pp"] or m["layers"] % config["rollout_pp"]:
        raise ValueError("Uneven PP requires explicit layer placement")
    if m["experts"] and m["experts"] % config["ep"]:
        raise ValueError("Expert count must divide EP groups")
    if not m["experts"] and config["ep"] != 1:
        raise ValueError("Dense models require EP=1")
    if m["heads"] % config["tp"] or m["hidden"] % config["tp"]:
        raise ValueError("Attention heads and hidden dimension must divide training TP")
    if config["mini_batch"] % (n // (config["tp"]*config["pp"])):
        raise ValueError("Minibatch must divide actor DP")
    for k in ("param_offload", "optimizer_offload", "distributed_optimizer", "free_cache", "dynamic_batch", "enforce_eager"):
        if not isinstance(config[k], bool):
            raise ValueError(f"{k} must be a boolean")
    if config.get("cp", 1) != 1 or config.get("rollout_ep", 1) != 1:
        raise ValueError("CP and rollout EP need dedicated communication/layout adapters")
    if config["recompute_granularity"] not in (None, "full", "selective"):
        raise ValueError("Unknown recompute granularity")
    if config["recompute_granularity"] == "full":
        if config["recompute_method"] not in ("uniform", "block"):
            raise ValueError("Unsupported full recompute method")
        positive(config["recompute_layers"], "recompute_layers")
    if not 0 < config["kv_utilization"] < 1:
        raise ValueError("KV utilization must be between zero and one")
    if not 0 <= config["cpu_optimizer_fraction"] <= 1:
        raise ValueError("CPU optimizer fraction must be between zero and one")
    for k in ("capacity_gib", "compute_tflops", "hbm_gb_s", "h2d_gb_s", "d2h_gb_s"):
        positive(h[k], "hardware." + k)
    if not h.get("provenance"):
        raise ValueError("Hardware rates require provenance (measured or assumed)")
    for k in ("prompt_mean", "response_mean", "activation_multiplier", "decode_tail_factor", "moe_imbalance"):
        positive(runtime[k], "runtime." + k)
    for k in ("workspace_gib", "allocator_reserve_gib", "graph_gib", "load_temporary_fraction", "extra_resident_fraction",
              "forward_buffers", "logits_materialized_fraction", "reshard_buffer_gib", "optimizer_cpu_seconds",
              "other_seconds", "memory_uncertainty_gib", "safety_margin_gib", "startup_seconds"):
        if not isinstance(runtime[k], (int, float)) or not math.isfinite(runtime[k]) or runtime[k] < 0:
            raise ValueError(f"runtime.{k} must be finite and nonnegative")
    positive(runtime["trial_steps"], "trial_steps")
    for k in ("comm_overlap", "transfer_overlap", "rollout_weight_retention", "rollout_cache_retention"):
        if not 0 <= runtime[k] <= 1:
            raise ValueError(f"runtime.{k} outside [0,1]")
    if runtime["prompt_mean"] > config["prompt_tokens"] or runtime["response_mean"] > config["response_tokens"]:
        raise ValueError("Workload means exceed configured length limits")


def communication(hardware, operation, group, payload, calls, warnings):
    if group == 1 or payload == 0 or calls == 0:
        return 0.
    table = hardware.get("collectives", [])
    matches = [r for r in table if r["operation"] == operation and r["group"] == group
               and r.get("placement", "default") == hardware.get("placement", "default")]
    if matches:
        sample = min(matches, key=lambda r: abs(math.log(max(payload, 1) / r["payload_bytes"])))
        if not .5 <= payload / sample["payload_bytes"] <= 2:
            warnings.add(f"{operation}/{group}: message-size extrapolation")
    else:
        sample = hardware.get("collective_fallback")
        if not sample:
            raise ValueError(f"Missing {operation} group={group} bandwidth probe")
        warnings.add(f"{operation}/{group}: unmeasured group/placement, explicit bandwidth proxy")
    rate = positive(sample["algorithm_gb_s"], "collective algorithm_gb_s")
    # Algorithm bandwidth already uses payload/time. Do NOT apply a second ring
    # bus-bandwidth multiplier, and do not call this link utilization.
    return calls * (sample.get("latency_us", 0) * 1e-6 + payload / (rate * 1e9))


def effective_compute(hardware, shape, warnings):
    samples = hardware.get("gemm_samples", [])
    if not samples:
        warnings.add("No shape-specific GEMM measurements: compute efficiency uses explicit scalar prior")
        return hardware["compute_tflops"] * 1e12
    distances = [(sum(math.log(x/y)**2 for x, y in zip(shape, row["shape"])), row) for row in samples]
    distance, sample = min(distances, key=lambda pair: pair[0])
    if distance > 1:
        warnings.add("GEMM efficiency extrapolated from distant measured shape")
    return positive(sample["tflops"], "gemm sample tflops") * 1e12


def predict(context, candidate):
    c = apply_candidate(context["script"], candidate)
    validate(context, c)
    m, h, r = (context[k] for k in ("model", "hardware", "runtime"))
    warnings = {"Analytical estimates require online calibration; uncertainty is not a capacity guarantee"}
    warnings.update(h.get("assumptions", []))
    n, tp, pp, ep, etp = (c[k] for k in ("cards", "tp", "pp", "ep", "etp"))
    dp, edp = n // (tp * pp), n // (ep * etp * pp)
    width = m["layers"] // pp
    b = c["weight_bytes"]
    capacity = h["capacity_gib"] * GIB
    top_fraction = m["topk"] / m["experts"] if m["experts"] else 0
    groups = m["layer_parameters"]
    active = sum(g["dense_parameters"] + g["expert_parameters"] * top_fraction for g in groups)
    active += m["output_parameters"]
    total_dense = sum(g["dense_parameters"] for g in groups)
    total_expert = sum(g["expert_parameters"] for g in groups)
    examples = c["batch"] * c["rollout_n"]
    sequence = r["prompt_mean"] + r["response_mean"]
    tokens = examples * sequence
    micro_tokens = min(c["micro_tokens"], c["mini_batch"] / dp * sequence) if c["dynamic_batch"] else c["micro_batch"] * sequence
    micro_tokens = max(1., micro_tokens)
    microbatches = max(1, math.ceil(c["mini_batch"] * sequence / dp / micro_tokens))
    updates = math.ceil(examples / c["mini_batch"]) * c["epochs"]
    if examples % c["mini_batch"]:
        warnings.add("Final partial minibatch: rounded update count")
    recompute = 0.
    if c["recompute_granularity"] == "full":
        recompute = 1. if c["recompute_method"] == "uniform" else min(c["recompute_layers"], width) / width
    elif c["recompute_granularity"] == "selective":
        recompute = r["selective_recompute_fraction"]
        warnings.add("Selective recompute cost uses explicit profiled/assumed fraction")
    sequence_shard = tp if c.get("sequence_parallel") else 1
    stages = []
    activation = []
    breakdown = []
    ref_weights = []
    if m["layers"] % c["ref_pp"]:
        raise ValueError("Reference layers must divide PP")
    ref_width = m["layers"] // c["ref_pp"]
    for index in range(c["ref_pp"]):
        local = groups[index*ref_width:(index+1)*ref_width]
        params = sum(g["dense_parameters"] for g in local)/c["ref_tp"]
        params += sum(g["expert_parameters"] for g in local)/c["ref_ep"]/c["ref_etp"]
        params += (m["embedding_parameters"] if index == 0 else 0)/c["ref_tp"]
        params += (m["output_parameters"] if index == c["ref_pp"]-1 else 0)/c["ref_tp"]
        if c["ref_pp"] == 1 and m["tied_embeddings"]:
            params -= m["embedding_parameters"]/c["ref_tp"]
        params += m["extra_parameters"] * r["extra_resident_fraction"]/(c["ref_tp"]*c["ref_pp"])
        ref_weights.append(params*b)
    for stage in range(pp):
        local = groups[stage*width:(stage+1)*width]
        dense = sum(g["dense_parameters"] for g in local) / tp
        expert = sum(g["expert_parameters"] for g in local) / ep / etp
        endpoints = (m["embedding_parameters"] / tp if stage == 0 else 0)
        if stage == pp-1:
            endpoints += m["output_parameters"] / tp
            if pp == 1 and m["tied_embeddings"]:
                endpoints -= m["embedding_parameters"] / tp
        weights = (dense + expert + endpoints) * b + m["extra_parameters"] * b * r["extra_resident_fraction"] / (tp*pp)
        optimizer = ((dense + endpoints) / (dp if c["distributed_optimizer"] else 1)
                     + expert / (edp if c["distributed_optimizer"] else 1)) * c["optimizer_bytes"]
        gradients = (dense + expert + endpoints) * c["gradient_bytes"]
        inflight = min(pp-stage, microbatches)
        # Token dispatch duplicates hidden states per selected expert. Expert
        # projections use ETP; dense projections use actor TP. EP redistributes
        # work across equal-sized senders, not a second division of tokens.
        unit = micro_tokens * b
        boundary = unit * m["hidden"] / sequence_shard
        layers = []
        for g in local:
            dense_width = g["dense_parameters"] / m["hidden"] / tp
            expert_width = g["expert_parameters"] * top_fraction / m["hidden"] / etp
            dispatch = m["hidden"] * m["topk"] / etp if expert_width else 0
            layers.append((8*boundary + unit*(dense_width + expert_width + dispatch))
                          * r["activation_multiplier"])
        checkpoints = 0
        kept = sum(layers)
        temporary = max(layers)
        if c["recompute_granularity"] == "full":
            size = min(width, c["recompute_layers"])
            if c["recompute_method"] == "uniform":
                checkpoints = math.ceil(width / size)
                kept = 0
                temporary = max(sum(layers[i:i+size]) for i in range(0, width, size))
            else:
                checkpoints = size
                kept = sum(layers[size:])
        elif c["recompute_granularity"] == "selective":
            kept = sum((1-recompute)*v + recompute*boundary for v in layers)
        parts = dict(checkpoints=boundary*checkpoints*inflight, retained=kept*inflight,
                     temporary=temporary)
        act = sum(parts.values()) * r["moe_imbalance"]
        breakdown.append({k: v*r["moe_imbalance"]/GIB for k, v in parts.items()})
        activation.append(act)
        stages.append({"weights": weights, "gradients": gradients,
                       "optimizer": optimizer*(1-c["cpu_optimizer_fraction"]),
                       "activations": act, "reference": 0 if c["ref_offload"] else max(ref_weights),
                       "workspace": r["workspace_gib"] * GIB,
                       "allocator_reserve": r["allocator_reserve_gib"] * GIB})
    full_layers = m["layer_types"].count("full_attention")
    linear_layers = m["layers"] - full_layers
    rt, rp = c["rollout_tp"], c["rollout_pp"]
    replicas = n // (rt*rp)
    # KV heads replicate when TP exceeds KV heads, unlike hidden activations.
    kv_per_token = 2 * math.ceil(full_layers/rp) * math.ceil(m["kv_heads"]/rt) * m["head_dim"] * b
    state_per_sequence = math.ceil(linear_layers/rp) * (
        math.ceil(m.get("linear_value_heads", 0)/rt) * m.get("linear_key_dim", 0) * m.get("linear_value_dim", 0) * 4
        + m.get("linear_conv", 0) * (2 * math.ceil(m.get("linear_key_heads", 0)/rt) * m.get("linear_key_dim", 0)
                                     + math.ceil(m.get("linear_value_heads", 0)/rt) * m.get("linear_value_dim", 0)) * b)
    rollout_weights = (total_dense + total_expert) * b / (rt*rp)
    rollout_weights += max(m["embedding_parameters"], m["output_parameters"]) * b / rt
    if rp == 1 and not m["tied_embeddings"]:
        rollout_weights += min(m["embedding_parameters"], m["output_parameters"]) * b / rt
    rollout_weights += m["extra_parameters"] * b * r["extra_resident_fraction"] / (rt*rp)
    graph = 0 if c["enforce_eager"] else r["graph_gib"] * GIB
    workspace = r["workspace_gib"] * GIB
    # utilization is the ENGINE budget (weights+workspace+KV), NOT a KV fraction.
    engine_budget = capacity * c["kv_utilization"]
    cache_budget = max(0., engine_budget - rollout_weights - workspace - graph)
    one_sequence = kv_per_token * sequence + state_per_sequence
    concurrency = min(c["max_seqs"], math.ceil(examples/replicas), int(cache_budget/max(one_sequence, 1)))
    if concurrency < 1:
        warnings.add("Engine budget cannot hold one average-length sequence")
    waves = math.ceil(examples / replicas / max(1, concurrency))
    retained_cache = cache_budget * (r["rollout_cache_retention"] if c["free_cache"] else 1)
    memory = {}
    for phase in ("parameter_load", "gen", "update_actor", "old_log_prob", "ref", "weight_sync"):
        rank_rows = []
        for stage, item in enumerate(stages):
            components = {"workspace": item["workspace"], "allocator_reserve": item["allocator_reserve"],
                          "reference_weights": item["reference"]}
            if phase == "gen":
                components.update(actor_weights=0 if c["param_offload"] else item["weights"],
                                  rollout_weights=rollout_weights, kv_and_state_pool=cache_budget, graph=graph,
                                  optimizer=0 if c["optimizer_offload"] else item["optimizer"])
            elif phase == "parameter_load":
                components.update(actor_weights=item["weights"], optimizer=item["optimizer"],
                                  load_temporary=item["weights"] * r["load_temporary_fraction"])
            else:
                components.update(actor_weights=item["weights"], optimizer=item["optimizer"],
                                  rollout_weights=rollout_weights*r["rollout_weight_retention"],
                                  retained_kv=retained_cache, graph=graph*r["rollout_weight_retention"])
                if phase == "update_actor":
                    components.update(gradients=item["gradients"], activations=item["activations"])
                elif phase in ("old_log_prob", "ref"):
                    if c["optimizer_offload"]:
                        components["optimizer"] = 0
                    if phase == "ref" and c["ref_offload"]:
                        components["reference_weights"] = max(ref_weights)
                    components["forward_workspace"] = micro_tokens * m["hidden"] * b * r["forward_buffers"] / tp
                    components["logits"] = micro_tokens * m["vocab"] * b / tp * r["logits_materialized_fraction"]
                else:
                    components["reshard_buffer"] = r["reshard_buffer_gib"] * GIB
            rank_rows.append({"pp_stage": stage, "components_gib": {k: v/GIB for k, v in components.items()},
                              "peak_gib": sum(components.values())/GIB})
        memory[phase] = {"ranks": rank_rows, "peak_gib": max(x["peak_gib"] for x in rank_rows)}
    warnings.add("Memory assumes PP stage maxima colocate; rank-specific placement/fragmentation needs telemetry")
    if linear_layers:
        warnings.add("Hybrid linear-attention activation/workspace costs are calibrated proxies; KV and recurrent state are separate")
    # Representative projection shape; grouped-expert efficiency still needs
    # separate calibration. Never use catalog peak compute as measured capacity.
    compute = effective_compute(h, (micro_tokens, max(1, m["hidden"]//tp), m["hidden"]), warnings)
    bandwidth = h["hbm_gb_s"] * 1e9
    # Attention FLOPs separated from parameter-linear work. Causal triangular
    # factor is an explicit assumption, and hybrid recurrence is accounted for.
    attention = 2 * full_layers * m["heads"] * m["head_dim"] * examples * sequence**2
    recurrent = 4 * linear_layers * m.get("linear_value_heads", 0) * m.get("linear_key_dim", 0) * m.get("linear_value_dim", 0) * tokens
    forward_flops = 2 * active * tokens + attention + recurrent
    forward_rank_flops = forward_flops / n * r["moe_imbalance"]
    actor_flops = forward_rank_flops * (3 + recompute) * c["epochs"]
    tensor_payload = micro_tokens * m["hidden"] * b
    tp_seconds = communication(h, "all_reduce", tp, tensor_payload, width*microbatches*updates*(4+2*recompute), warnings)
    ep_seconds = communication(h, "all_to_all", ep, tensor_payload * max(1, m["topk"]) / etp,
                               width*microbatches*updates*4 if m["experts"] else 0, warnings)
    dp_seconds = communication(h, "reduce_scatter", dp, max(x["gradients"] for x in stages), updates, warnings)
    # Override only DP reduction exposure. The existing generic overlap prior
    # continues to apply to TP, EP, PP and inference.
    dp_hidden = 0.
    if "overlap_grad_reduce" in c:
        dp_hidden = r["comm_overlap"] if c["overlap_grad_reduce"] else 0.
        warnings.add("DDP gradient overlap uses the runtime overlap prior, pending trace calibration")
    pp_seconds = communication(h, "send_recv", pp, tensor_payload, microbatches*updates*2, warnings)
    offload_bytes = max(x["weights"] for x in stages) if c["param_offload"] else 0
    transfer = offload_bytes / (h["h2d_gb_s"]*1e9) + offload_bytes / (h["d2h_gb_s"]*1e9)
    optimizer_transfer = max(x["gradients"] + x["weights"] for x in stages) * updates * c["cpu_optimizer_fraction"]
    if c["optimizer_offload"]:
        optimizer_transfer += max(x["optimizer"] for x in stages)*2
    optimizer_seconds = optimizer_transfer / (min(h["h2d_gb_s"], h["d2h_gb_s"])*1e9)
    pipeline_factor = 1 + (pp-1)/microbatches
    phase = {}

    def roofline(name, flops, traffic, comm=0., host=0., bubble=1., extra=0.):
        comp, mem = flops/compute, traffic/bandwidth
        core = max(comp, mem)
        parts = {"compute_floor_s": comp, "hbm_floor_s": mem,
                 "roofline_s": core, "pipeline_bubble_s": core*(bubble-1),
                 "exposed_communication_s": comm*(1-r["comm_overlap"]),
                 "exposed_host_transfer_s": host*(1-r["transfer_overlap"]), "other_s": extra}
        duration = core*bubble + parts["exposed_communication_s"] + parts["exposed_host_transfer_s"] + extra
        phase[name] = {"seconds": duration, "components": parts, "flops": flops,
                       "hbm_bytes": traffic, "unhidden_comm_seconds": comm, "host_transfer_seconds": host}

    weight_local = max(x["weights"] for x in stages)
    actor_traffic = (weight_local*(3+recompute) + max(activation)*2) * microbatches*updates
    roofline("update_actor", actor_flops, actor_traffic, tp_seconds+ep_seconds+dp_seconds+pp_seconds,
             transfer+optimizer_seconds, pipeline_factor, r["optimizer_cpu_seconds"]*updates*c["cpu_optimizer_fraction"])
    update = phase["update_actor"]
    delta = dp_seconds * (r["comm_overlap"] - dp_hidden)
    update["components"]["exposed_communication_s"] += delta
    update["seconds"] += delta
    update["dp_exposed_seconds"] = dp_seconds * (1-dp_hidden)
    roofline("old_log_prob", forward_rank_flops, weight_local*microbatches*updates,
             (tp_seconds+ep_seconds+pp_seconds)/(4+2*recompute), transfer, pipeline_factor)
    ref_comm = communication(h, "all_reduce", c["ref_tp"], tensor_payload, ref_width*microbatches*updates*2, warnings)
    ref_comm += communication(h, "all_to_all", c["ref_ep"], tensor_payload*max(1,m["topk"])/c["ref_etp"],
                              ref_width*microbatches*updates*2 if m["experts"] else 0, warnings)
    ref_host = max(ref_weights)/(h["h2d_gb_s"]*1e9) if c["ref_offload"] else 0
    roofline("ref", forward_rank_flops, max(ref_weights)*microbatches*updates, ref_comm, ref_host,
             1+(c["ref_pp"]-1)/microbatches)
    prompt = r["prompt_mean"]
    response = r["response_mean"]
    prefill_flops = (2*active*examples*prompt + 2*full_layers*m["heads"]*m["head_dim"]*examples*prompt**2
                     + recurrent * prompt/sequence) / n
    decode_flops = (2*active*examples*response + 4*full_layers*m["heads"]*m["head_dim"]*examples*response*(prompt+response/2)
                    + recurrent * response/sequence) / n
    # Expected distinct experts touched by a decode batch; this captures the
    # MoE bandwidth crossover without treating total parameters as active FLOPs.
    touched = 1 - (1-top_fraction)**max(1, concurrency) if m["experts"] else 0
    decode_weights = (total_dense + total_expert*touched + m["output_parameters"]) * b / (rt*rp)
    decode_traffic = waves*response*(decode_weights + max(1, concurrency)*kv_per_token*(prompt+response/2)
                                   + max(1, concurrency)*state_per_sequence*2)
    prefill_calls = math.ceil(examples*prompt / replicas / c["prefill_tokens"])
    prefill_comm = communication(h, "all_reduce", rt, c["prefill_tokens"]*m["hidden"]*b,
                                 math.ceil(m["layers"]/rp)*2*prefill_calls, warnings)
    decode_comm = communication(h, "all_reduce", rt, max(1, concurrency)*m["hidden"]*b,
                                math.ceil(m["layers"]/rp)*2*waves*response, warnings)
    prefill_comm += communication(h, "send_recv", rp, c["prefill_tokens"]*m["hidden"]*b, prefill_calls, warnings)
    decode_comm += communication(h, "send_recv", rp, max(1,concurrency)*m["hidden"]*b, waves*response, warnings)
    roofline("prefill", prefill_flops, rollout_weights*prefill_calls, prefill_comm, bubble=1+(rp-1)/max(1,prefill_calls))
    roofline("decode", decode_flops, decode_traffic, decode_comm, bubble=1+(rp-1)/max(1,waves))
    gen_seconds = (phase["prefill"]["seconds"] + phase["decode"]["seconds"])*r["decode_tail_factor"]
    phase["gen"] = {"seconds": gen_seconds, "prefill_seconds": phase["prefill"]["seconds"],
                    "decode_seconds": phase["decode"]["seconds"], "tail_factor": r["decode_tail_factor"]}
    sync = communication(h, "all_gather", n, weight_local, 1, warnings)
    roofline("weight_sync", 0, weight_local, sync, transfer)
    phase["other"] = {"seconds": r["other_seconds"]}
    critical = ("gen", "old_log_prob", "ref", "update_actor", "weight_sync", "other")
    total = sum(phase[k]["seconds"] for k in critical)
    bottleneck = max(critical, key=lambda k: phase[k]["seconds"])
    peak_phase = max(memory, key=lambda k: memory[k]["peak_gib"])
    peak = memory[peak_phase]["peak_gib"]
    return {"version": VERSION, "config": c, "phases": phase, "critical_phases": list(critical),
            "step_seconds": total, "tokens_per_step": tokens, "throughput": tokens/total/n,
            "memory": memory, "peak_gib": peak, "peak_phase": peak_phase,
            "headroom_gib": h["capacity_gib"]-peak, "bottleneck": bottleneck,
            "derived": {"activation_gib_by_pp": breakdown, "dp": dp, "expert_dp": edp, "micro_tokens": micro_tokens,
                        "microbatches_per_update": microbatches, "pipeline_factor": pipeline_factor,
                        "recompute_forward_fraction": recompute, "active_parameters": active,
                        "rollout_replicas": replicas, "rollout_concurrency_per_replica": concurrency,
                        "rollout_waves": waves, "kv_bytes_per_token_per_rank": kv_per_token,
                        "recurrent_bytes_per_sequence_per_rank": state_per_sequence,
                        "cache_budget_gib": cache_budget/GIB}, "warnings": sorted(warnings)}
