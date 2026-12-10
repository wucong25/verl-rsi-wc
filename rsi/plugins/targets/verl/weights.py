"""Stage candidate safetensors with evaluator-owned model and tokenizer files."""

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path

from rsi.record.io import write as write_json

INDEX = "model.safetensors.index.json"
SHARD = re.compile(r"model(?:-\d{5}-of-\d{5})?\.safetensors")
CONFIG_FILES = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "added_tokens.json", "special_tokens_map.json", "merges.txt", "vocab.json", "chat_template.jinja",
)


def files(directory):
    with (directory / INDEX).open(encoding="utf-8") as handle:
        content = handle.read(2 * 1024 * 1024 + 1)
    if len(content) > 2 * 1024 * 1024:
        raise ValueError(f"{directory}: oversized weights index")
    mapping = json.loads(content)["weight_map"]
    if not mapping or any(not SHARD.fullmatch(name) for name in mapping.values()):
        raise ValueError(f"{directory}: invalid shard names")
    return mapping


def describe(directory, mapping):
    from safetensors import safe_open

    layout = {}
    for name in sorted(set(mapping.values())):
        with safe_open(directory / name, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in layout or mapping.get(key) != name:
                    raise ValueError(f"{name}: index mismatch for {key}")
                tensor = handle.get_slice(key)
                layout[key] = (tensor.get_shape(), tensor.get_dtype())
    if layout.keys() != mapping.keys():
        raise ValueError("weights index references missing tensors")
    return layout


def copy_shard(source, destination, budget):
    descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    digest = hashlib.sha256()
    with os.fdopen(descriptor, "rb") as reader, destination.open("xb") as writer:
        info = os.fstat(reader.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= budget:
            raise ValueError(f"{source.name}: not a regular shard within the byte budget")
        remaining = info.st_size
        while remaining:
            chunk = reader.read(min(8 * 1024 * 1024, remaining))
            if not chunk:
                raise ValueError(f"{source.name}: file truncated during snapshot")
            writer.write(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
    return info.st_size, digest.hexdigest()


def stage(base, candidate, output):
    base_mapping = files(base)
    expected = describe(base, base_mapping)
    mapping = files(candidate)
    if mapping.keys() != expected.keys():
        raise ValueError("candidate tensor names differ from the trusted model")
    budget = sum((base / name).stat().st_size for name in set(base_mapping.values()))
    budget += budget // 20
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=output.parent) as scratch:
        snapshot = Path(scratch) / "model"
        snapshot.mkdir()
        hashes = {}
        for name in sorted(set(mapping.values())):
            size, hashes[name] = copy_shard(candidate / name, snapshot / name, budget)
            budget -= size
        if describe(snapshot, mapping) != expected:
            raise ValueError("candidate shapes or dtypes differ from the trusted model")
        for name in CONFIG_FILES:
            if (base / name).is_file():
                shutil.copyfile(base / name, snapshot / name)
        write_json(snapshot / INDEX, {"metadata": {}, "weight_map": mapping})
        write_json(snapshot / "qualification.json", {"weights_sha256": hashes})
        output.mkdir(exist_ok=False)
        snapshot.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=Path("/mnt/weight/Qwen3-30B-A3B"))
    cli.add_argument("--candidate", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    stage(args.base, args.candidate, args.output)
