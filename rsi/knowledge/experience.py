"""Match experience against its recorded applicability scope."""
from typing import Any

from rsi.core.identity import fingerprint


def scope(protocol: dict[str, Any]) -> dict[str, str]:
    context = protocol["context"]
    return {"task": protocol["task_id"], "model": fingerprint(context["model"]),
            "hardware": fingerprint(context["hardware"]), "execution": fingerprint(protocol["seal"]["target"]),
            "workload": fingerprint(context["runtime"])}


def retrieve(records: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    requested = scope(protocol)
    direct, transfer, excluded = [], [], 0
    for row in records:
        origin = row["scope"]
        if origin == requested:
            direct.append(row)
        elif all(origin[k] == requested[k] for k in ("model", "hardware", "execution")):
            # Compatible hardware/software can inform hypotheses. A different
            # task never contributes a validation row or a safety allowance.
            transfer.append(row)
        else:
            excluded += 1
    return {"scope": requested, "exact_task_experiences": direct,
            "cross_task_hypotheses": transfer, "excluded_incompatible": excluded}
