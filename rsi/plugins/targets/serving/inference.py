"""Replay a fixed, open-loop agent workload against a local vLLM server."""

import concurrent.futures
from collections import defaultdict, deque
import hashlib
import heapq
import json
import math
import os
import signal
import socket
from rsi.sandbox import process as subprocess
import time
import urllib.request

LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def load_requests(path):
    requests = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not requests or any(
        not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not row["prompt"]
        or type(row.get("max_tokens")) is not int or row["max_tokens"] < 1
        or type(row.get("arrival_ms")) not in (int, float)
        or not math.isfinite(row["arrival_ms"]) or row["arrival_ms"] < 0
        or ("input_tokens" in row and (type(row["input_tokens"]) is not int or row["input_tokens"] < 1))
        for row in requests
    ):
        raise ValueError(f"{path}: expected prompt, positive max_tokens and nonnegative arrival_ms per request")
    dependency_graph(requests)
    return requests


def dependency_graph(requests):
    ids = {}
    for index, row in enumerate(requests):
        if "id" in row:
            name = row["id"]
            if not isinstance(name, str) or not name or name in ids:
                raise ValueError("request IDs must be unique nonempty strings")
            ids[name] = index
        if "workflow" in row and (not isinstance(row["workflow"], str) or not row["workflow"]):
            raise ValueError("workflow names must be nonempty strings")
    children = defaultdict(list)
    remaining = []
    for index, row in enumerate(requests):
        parents = row.get("after", [])
        if (not isinstance(parents, list) or any(not isinstance(parent, str) or parent not in ids
                                                  for parent in parents) or len(set(parents)) != len(parents)):
            raise ValueError("after must list distinct request IDs from the same trace")
        for parent in parents:
            source = ids[parent]
            if not row.get("workflow") or row["workflow"] != requests[source].get("workflow"):
                raise ValueError("dependencies must belong to the same named workflow")
            children[source].append(index)
        remaining.append(len(parents))
    roots = [index for index, count in enumerate(remaining) if count == 0]
    visit = deque(roots)
    counts = remaining.copy()
    visited = 0
    while visit:
        visited += 1
        for child in children[visit.popleft()]:
            counts[child] -= 1
            if counts[child] == 0:
                visit.append(child)
    if visited != len(requests):
        raise ValueError("request dependencies contain a cycle")
    return roots, children, remaining


def request_cost(row):
    return row.get("input_tokens", math.ceil(len(row["prompt"]) / 4)) + row["max_tokens"]


class AdmissionQueue:
    """Keep FIFO aging semantics across list and heap implementations."""

    def __init__(self, requests, mode, age_ms, implementation):
        self.requests = requests
        self.mode = mode
        self.age_ms = age_ms
        self.implementation = implementation
        self.pending = {}
        self.shortest = []

    def __bool__(self):
        return bool(self.pending)

    def push(self, index, ready_ms=None):
        priority = request_cost(self.requests[index]), index
        self.pending[index] = (priority, self.requests[index]["arrival_ms"] if ready_ms is None else ready_ms)
        if self.implementation == "heap" and self.mode == "aged-short":
            heapq.heappush(self.shortest, priority)

    def pop(self, elapsed_ms):
        oldest = next(iter(self.pending))
        index = oldest
        if self.mode == "aged-short" and elapsed_ms - self.pending[oldest][1] < self.age_ms:
            if self.implementation == "heap":
                while self.shortest[0][1] not in self.pending:
                    heapq.heappop(self.shortest)
                _, index = heapq.heappop(self.shortest)
            else:
                index = min(self.pending, key=lambda item: self.pending[item][0])
        del self.pending[index]
        if len(self.shortest) > 2 * len(self.pending) + 32:
            self.shortest = [priority for priority, _ in self.pending.values()]
            heapq.heapify(self.shortest)
        return index


def streaming_request(url, row, timeout):
    request = urllib.request.Request(
        url + "/v1/completions",
        data=json.dumps({
            "model": "rsi", "prompt": row["prompt"], "max_tokens": row["max_tokens"],
            "temperature": 0, "seed": 42, "stream": True, "stream_options": {"include_usage": True},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    first = None
    usage = None
    chunks = []
    done = False
    with LOCAL_HTTP.open(request, timeout=timeout) as response:
        for line in response:
            now = time.monotonic()
            if now - started > timeout:
                raise TimeoutError("completion exceeded the request deadline")
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            event = json.loads(payload)
            if event.get("error"):
                raise ValueError("completion stream returned an error")
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                content = choice.get("text", "")
                if content:
                    first = now if first is None else first
                    chunks.append(content)
    if not done or usage is None or first is None or usage.get("completion_tokens", 0) < 1:
        raise ValueError("incomplete stream or missing wire token counts")
    return {
        "sent_at": started, "first_at": first, "done_at": time.monotonic(),
        "prompt_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
        "output_sha256": hashlib.sha256("".join(chunks).encode()).hexdigest(),
    }


def percentile(values, percentile_rank):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * percentile_rank) - 1)]


def replay(url, requests, concurrency, mode, age_ms, timeout, implementation="scan", budget=1800,
           dispatch="poll", ttft_ms=0, e2e_ms=0):
    roots, children, unmet_dependencies = dependency_graph(requests)
    releases = [(requests[index]["arrival_ms"], index) for index in roots]
    heapq.heapify(releases)
    ready = {}
    pending = AdmissionQueue(requests, mode, age_ms, implementation)
    running = {}
    records = {}
    start = time.monotonic()
    scheduler_cpu_started = time.thread_time_ns()
    queue_ns = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        while releases or pending or running:
            elapsed_ms = (time.monotonic() - start) * 1000
            if elapsed_ms >= budget * 1000:
                raise TimeoutError("workload exceeded the replay budget")
            for future in list(running):
                if future.done():
                    index = running.pop(future)
                    result = future.result()
                    arrival = start + ready[index] / 1000
                    records[index] = {
                        **result, "ready_ms": ready[index], "queue_ms": 1000 * (result["sent_at"] - arrival),
                        "ttft_ms": 1000 * (result["first_at"] - arrival),
                        "e2e_ms": 1000 * (result["done_at"] - arrival),
                    }
                    for child in children[index]:
                        unmet_dependencies[child] -= 1
                        ready[child] = max(ready.get(child, requests[child]["arrival_ms"]),
                                           1000 * (result["done_at"] - start))
                        if unmet_dependencies[child] == 0:
                            heapq.heappush(releases, (ready[child], child))
            elapsed_ms = (time.monotonic() - start) * 1000
            while releases and releases[0][0] <= elapsed_ms:
                tick = time.perf_counter_ns()
                release, index = heapq.heappop(releases)
                ready[index] = release
                pending.push(index, release)
                queue_ns += time.perf_counter_ns() - tick
            while pending and len(running) < concurrency:
                tick = time.perf_counter_ns()
                elapsed_ms = (time.monotonic() - start) * 1000
                index = pending.pop(elapsed_ms)
                queue_ns += time.perf_counter_ns() - tick
                remaining = budget - elapsed_ms / 1000
                if remaining <= 0:
                    raise TimeoutError("workload exceeded the replay budget")
                running[executor.submit(streaming_request, url, requests[index], min(timeout, remaining))] = index
            if releases or pending or running:
                wait = max(0, budget - (time.monotonic() - start))
                if releases:
                    wait = min(wait, max(0, start + releases[0][0] / 1000 - time.monotonic()))
                if dispatch == "poll":
                    time.sleep(min(wait, .002))
                elif running:
                    concurrent.futures.wait(running, timeout=wait,
                                            return_when=concurrent.futures.FIRST_COMPLETED)
                else:
                    time.sleep(wait)
    scheduler_ns = time.thread_time_ns() - scheduler_cpu_started
    end = max(row["done_at"] for row in records.values())
    workflows = defaultdict(list)
    for index, row in enumerate(requests):
        if "workflow" in row:
            workflows[row["workflow"]].append(index)
    workflow_ms = {
        name: 1000 * (max(records[index]["done_at"] for index in indexes) - start)
        - min(requests[index]["arrival_ms"] for index in indexes)
        for name, indexes in workflows.items()
    }
    start += min(row["arrival_ms"] for row in requests) / 1000
    good_requests = sum((not ttft_ms or row["ttft_ms"] <= ttft_ms)
                        and (not e2e_ms or row["e2e_ms"] <= e2e_ms) for row in records.values())
    tpot_ms = [1000 * (row["done_at"] - row["first_at"]) / (row["output_tokens"] - 1)
               for row in records.values() if row["output_tokens"] > 1]
    return {
        "request_count": len(records),
        "requests_per_second": len(records) / (end - start),
        "slo_requests_per_second": good_requests / (end - start),
        "slo_request_fraction": good_requests / len(records),
        "output_tokens_per_second": sum(row["output_tokens"] for row in records.values()) / (end - start),
        "prompt_tokens": sum(row["prompt_tokens"] for row in records.values()),
        "output_tokens": sum(row["output_tokens"] for row in records.values()),
        "p95_ttft_ms": percentile([row["ttft_ms"] for row in records.values()], .95),
        "p99_e2e_ms": percentile([row["e2e_ms"] for row in records.values()], .99),
        "p99_queue_ms": percentile([row["queue_ms"] for row in records.values()], .99),
        "p95_tpot_ms": percentile(tpot_ms, .95) if tpot_ms else None,
        "scheduler_cpu_ms": scheduler_ns / 1e6,
        "queue_operations_wall_ms": queue_ns / 1e6,
        "p99_workflow_ms": percentile(workflow_ms.values(), .99) if workflow_ms else None,
        "workflow_ms": workflow_ms,
        "outputs": [records[index]["output_sha256"] for index in range(len(requests))],
        "requests": records,
    }


def server_command(model, port, config, context):
    command = [
        "vllm", "serve", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", "rsi", "--tensor-parallel-size", str(config["tp"]),
        "--data-parallel-size", str(config["dp"]), "--max-model-len", str(context),
        "--max-num-seqs", str(config["max_seqs"]), "--gpu-memory-utilization", "0.8",
    ]
    if config["ep"]:
        command += ["--enable-expert-parallel"]
    if config.get("max_batched_tokens"):
        command += ["--max-num-batched-tokens", str(config["max_batched_tokens"])]
    if config.get("chunked_prefill") is not None:
        command += ["--enable-chunked-prefill" if config["chunked_prefill"] else "--no-enable-chunked-prefill"]
    if config["spec"]:
        command += ["--speculative-config", json.dumps({
            "method": "ngram", "num_speculative_tokens": config["spec"],
            "prompt_lookup_min": 2, "prompt_lookup_max": 4,
        })]
    return command


def stop_server(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def measure(args, config, directory, requests):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = server_command(args.model, port, config, args.context)
    url = f"http://127.0.0.1:{port}"
    env = {**os.environ, "ASCEND_RT_VISIBLE_DEVICES": args.devices}
    with (directory / "serve.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + args.timeout
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"vLLM startup exited {process.returncode}; see {directory / 'serve.log'}")
                try:
                    with LOCAL_HTTP.open(url + "/health", timeout=1):
                        break
                except OSError:
                    time.sleep(.5)
            else:
                raise TimeoutError("vLLM did not become ready")
            # Warm the same engine path without pre-populating the measured prompt prefixes.
            streaming_request(url, {"prompt": "Compute two plus two.", "max_tokens": 8}, args.request_timeout)
            return replay(url, requests, config.get("concurrency") or args.concurrency, config["admission"],
                          config["aging_ms"], args.request_timeout, config["queue"], args.timeout,
                          config.get("dispatch", "poll"), args.ttft_ms, args.e2e_ms)
        finally:
            stop_server(process)
