"""Scope-filtered measured experience; no predicted scores become observations."""
import copy
import json


def read_history(path, identity):
    if path is None:
        return []
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("task_id") != identity:
        raise ValueError("History context differs")
    rows = document["records"]
    if any(row.get("task_id") != identity or "result" not in row for row in rows):
        raise ValueError("History row lacks compatible measured evidence")
    return copy.deepcopy(rows)
