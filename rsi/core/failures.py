import re

def classify_oom(text):
    """Attribute only a device OOM with local traceback evidence; otherwise unknown.

    Distributed logs may interleave. Multiple inferred stages are ambiguous.
    Host OOM must never establish an HBM boundary.
    """
    device = re.compile(r"NPU out of memory|CUDA out of memory|ACL_ERROR_RT_MEMORY_ALLOCATION|\b207001\b", re.I)
    matches = list(device.finditer(text))
    if not matches:
        return {"oom_kind": "unknown", "oom_stage": "unknown", "oom_evidence": []}
    patterns = {
        "parameter_load": r"\bin (?:load_model|load_weights|load_checkpoint|init_model)\b",
        "rollout": r"\bin (?:generate_sequences|execute_model|initialize_kv_cache|_initialize_kv_caches)\b",
        "actor_update": r"\bin (?:update_actor|update_policy|train_batch|backward_step|optimizer_step)\b",
    }
    evidence = []
    stages = set()
    for match in matches:
        window = text[max(0, match.start() - 6000):match.start()]
        for stage, pattern in patterns.items():
            for hit in re.finditer(pattern, window):
                stages.add(stage)
                evidence.append({"stage": stage, "marker": hit.group(), "oom_offset": match.start()})
    return {"oom_kind": "device", "oom_stage": next(iter(stages)) if len(stages) == 1 else "unknown",
            "oom_evidence": evidence[-12:]}
