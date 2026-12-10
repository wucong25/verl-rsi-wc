"""Local integrity checks detect changes, not malicious same-account rewriting."""
import hashlib
from pathlib import Path


def source_digest():
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    paths = []
    for folder in ("rsi", "compat", "scripts"):
        paths.extend(p for p in (root / folder).rglob("*") if p.is_file()
                     and p.suffix in (".py", ".sh", ".toml") and "__pycache__" not in p.parts)
    paths.extend(p for p in (root / "pipeline.py", root / "pyproject.toml") if p.is_file())
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
