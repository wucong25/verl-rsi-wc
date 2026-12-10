"""Harvest an untrusted proposal. It cannot provide an evaluation or verdict."""
import copy
from rsi.core.identity import fingerprint


def harvest(config, audit):
    selected = [row for row in audit["ranking"] if row.get("selected")]
    if len(selected) != 1 or selected[0]["config"] != config:
        raise ValueError("Strategy proposal/ranking mismatch")
    if not isinstance(config, dict) or not isinstance(selected[0]["prediction"], dict):
        raise ValueError("Malformed candidate proposal")
    # Validate serializability and detach from mutable strategy-owned objects.
    digest = fingerprint(audit)
    return copy.deepcopy(config), copy.deepcopy(selected[0]["prediction"]), digest
