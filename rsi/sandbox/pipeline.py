"""Qualify local pipeline patches in a restricted CPU container."""

import argparse
import hashlib
import json
import math
import random
import secrets
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from rsi.record.io import write as write_json


def evaluate(snapshot, image, batch, expected, timeout):
    name = f"verl-rsi-candidate-{uuid.uuid4().hex}"
    command = [
        "prlimit", "--fsize=65536:65536", "--",
        "docker", "run", "--rm", "-i", "--name", name, "--runtime=runc", "--network=none",
        "--log-driver=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
        "--user=65534:65534", "--pids-limit=32", "--cpus=1", "--memory=256m",
        "--memory-swap=256m", "--ulimit=fsize=1048576:1048576",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m",
        "--mount", f"type=bind,src={snapshot},dst=/candidate,readonly",
        "--entrypoint=python3", image, "-I", "-B", "/candidate/pipeline.py",
    ]
    start = time.monotonic()
    try:
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            result = subprocess.run(
                command, input=json.dumps(batch).encode(), stdout=output,
                stderr=errors, timeout=timeout, check=False,
            )
            size = output.tell()
            if result.returncode or size > 65536:
                errors.seek(0)
                detail = errors.read(1024).decode(errors="replace").strip()
                raise ValueError(f"sandbox exit={result.returncode}, output_bytes={size}: {detail}")
            output.seek(0)
            actual = json.load(output)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10, check=False)
    if not isinstance(actual, list) or len(actual) != len(expected):
        raise ValueError("invalid candidate response")
    if not all(
        type(value) in (int, float) and math.isclose(value, target, rel_tol=1e-8, abs_tol=1e-10)
        for value, target in zip(actual, expected)
    ):
        raise ValueError("candidate failed the external numerical oracle")
    return time.monotonic() - start


def fixtures():
    rng = random.Random(secrets.randbits(128))
    batch = []
    expected = []
    for length in (4, 17, 64, 256, 511):
        rows = [[rng.uniform(-20, 1), rng.uniform(-20, 1), rng.uniform(-3, 3), rng.random() > 0.25]
                for _ in range(length)]
        rows[0][3] = True
        clip = rng.choice((0.05, 0.2, 0.4))
        batch.append({"rows": rows, "clip": clip})
        values = []
        for logp, old, advantage, mask in rows:
            if mask:
                ratio = math.exp(max(-20, min(logp - old, 20)))
                ratio = min(ratio, 1 + clip) if advantage >= 0 else max(ratio, 1 - clip)
                values.append(-advantage * ratio)
        expected.append(math.fsum(values) / len(values))
    return batch, expected


def run(args):
    deadline = getattr(args, "deadline", None)

    def time_left(limit):
        if deadline is None:
            return limit
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired("candidate qualification budget", limit)
        return min(limit, remaining)

    image = subprocess.check_output(
        ["docker", "image", "inspect", "--format={{.Id}}", args.image], text=True, timeout=time_left(10),
    ).strip()
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as work:
        snapshot = Path(work)
        snapshot.chmod(0o755)
        target = snapshot / "pipeline.py"
        shutil.copyfile(args.parent, target)
        parent = target.read_bytes()
        if args.patch.stat().st_size > 65536:
            raise ValueError("patch exceeds 64 KiB")
        stat = subprocess.check_output(
            ["git", "-c", "core.quotePath=false", "apply", "--numstat", str(args.patch.resolve())],
            cwd=snapshot, text=True, timeout=time_left(10),
        )
        if len(stat.splitlines()) != 1 or stat.split("\t")[-1].strip() != "pipeline.py":
            raise ValueError("patch must edit only pipeline.py")
        subprocess.run(["git", "apply", str(args.patch.resolve())], cwd=snapshot, check=True, timeout=time_left(10))
        if not target.is_file() or target.is_symlink() or set(snapshot.iterdir()) != {target}:
            raise ValueError("unexpected files in candidate snapshot")
        target.chmod(0o644)
        candidate = target.read_bytes()
        report = {"image": image, "parent": hashlib.sha256(parent).hexdigest(),
                  "candidate": hashlib.sha256(candidate).hexdigest()}
        try:
            batch, expected = fixtures()
            report["elapsed_seconds"] = evaluate(snapshot, image, batch, expected, time_left(args.timeout))
        except (ValueError, subprocess.SubprocessError) as error:
            report.update({"status": "rejected", "error": str(error)})
            write_json(args.output / "report.json", report)
            raise
        report["status"] = "passed_cpu_oracle"
        (args.output / "pipeline.py").write_bytes(candidate)
        write_json(args.output / "report.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--patch", type=Path, required=True)
    cli.add_argument("--parent", type=Path, default=Path("pipeline.py"))
    cli.add_argument("--image", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--timeout", type=int, default=30)
    args = cli.parse_args()
    if not 1 <= args.timeout <= 120:
        cli.error("timeout must be in [1, 120] seconds")
    run(args)
