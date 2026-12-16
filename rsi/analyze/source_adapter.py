"""Verify versioned source bindings without importing a training backend."""
import ast
from hashlib import sha256
from pathlib import Path
from typing import Any


def audit(root: Path, resolved: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("schema") != 1 or not manifest.get("adapter"):
        raise ValueError("Expected a versioned source adapter manifest")
    root = root.resolve()
    files = {}
    bindings = []
    for spec in manifest["bindings"]:
        path = (root / spec["file"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Source binding must be inside the backend checkout")
        symbol = None
        digest = None
        status = "source_missing"
        if path.is_file():
            if path not in files:
                body = path.read_bytes()
                files[path] = (ast.parse(body, filename=str(path)), sha256(body).hexdigest())
            tree, digest = files[path]
            symbol = tree
            for name in spec["symbol"].split("."):
                symbol = next((node for node in getattr(symbol, "body", ())
                               if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                               and node.name == name), None)
            status = "located" if symbol else "symbol_missing"
            if spec.get("sha256") and spec["sha256"] != digest:
                status = "source_changed"
        value = resolved
        present = True
        for field in spec["config"].split("."):
            if not isinstance(value, dict) or field not in value:
                present = False
                value = None
                break
            value = value[field]
        bindings.append({**spec, "source_status": status, "source_sha256": digest,
                         "line": getattr(symbol, "lineno", None), "config_present": present,
                         "resolved_value": value})
    return {"schema": 1, "adapter": manifest["adapter"], "evidence": "static_source",
            "bindings": bindings}
