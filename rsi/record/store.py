"""Versioned records; replay raw observations and recompute verdicts."""
import json
from pathlib import Path
from rsi.core.identity import fingerprint
from .io import write


class RunStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def load(self, name):
        return json.loads((self.root / name).read_text(encoding="utf-8"))

    def put(self, name, value):
        write(self.root / name, value)

    def freeze(self, name, value):
        value = json.loads(json.dumps(value, allow_nan=False))
        path = self.root / name
        if path.exists():
            if self.load(name) != value:
                raise ValueError(f"Immutable record changed: {name}")
        else:
            self.put(name, value)

    def turn(self, number, observation, evaluation, decision):
        row = {"schema": 1, "turn": number, "observation_sha256": fingerprint(observation),
               "evaluation": evaluation, "decision": decision}
        self.freeze(f"turns/{number:04d}/verdict.json", row)
        return row
