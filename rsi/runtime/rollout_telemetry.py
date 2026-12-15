"""Scheduler observations and training prompt receipts for supported vLLM v1 and verl."""
import atexit
from collections import Counter
import functools
import hashlib
import json
import math
import os
import time

TENSOR_PROMPT_FIELDS = ("input_ids", "attention_mask", "position_ids")
RAW_PROMPT_FIELDS = ("raw_prompt", "raw_prompt_ids", "multi_modal_data", "multi_modal_inputs", "images", "videos")


class SchedulerMetrics:
    def __init__(self, emit):
        self.emit = emit
        self.pending = {}
        self.histogram = Counter()
        self.ticks = self.scheduled = self.running = self.capacity = self.peak = 0
        atexit.register(self.flush)

    def scheduled_batch(self, scheduler, output):
        scheduled = output.num_scheduled_tokens
        capacity = scheduler.max_num_running_reqs
        if not scheduled or capacity <= 0:
            return
        size = len(scheduled)
        self.ticks += 1
        self.scheduled += size
        self.running += len(scheduler.running)
        self.capacity += capacity
        self.peak = max(self.peak, size)
        now = time.monotonic()
        for request_id in scheduled:
            request = scheduler.requests.get(request_id)
            if request is not None and getattr(request, "num_output_tokens", 0) > 0:
                self.pending.setdefault(request_id, now)
        if self.ticks >= 64:
            self.flush()

    def finished(self, request):
        start = self.pending.pop(request.request_id, None)
        if start is not None and getattr(request.status, "name", "") in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"):
            seconds = max(.000001, time.monotonic() - start)
            self.histogram[math.floor(4 * math.log2(seconds))] += 1

    def flush(self):
        if self.ticks or self.histogram:
            self.emit({"event": "rollout_scheduler", "ticks": self.ticks, "scheduled": self.scheduled,
                       "running": self.running, "capacity": self.capacity, "peak": self.peak,
                       "decode_log2_quarter_histogram": dict(self.histogram)})
        self.histogram.clear()
        self.ticks = self.scheduled = self.running = self.capacity = self.peak = 0


def patch_scheduler(module, emit):
    cls = getattr(module, "Scheduler", None)
    if cls is None or getattr(cls, "_rsi_scheduler", False):
        return
    schedule, free = getattr(cls, "schedule", None), getattr(cls, "_free_request", None)
    if not callable(schedule) or not callable(free):
        return

    @functools.wraps(schedule)
    def scheduled(self, *args, **kwargs):
        output = schedule(self, *args, **kwargs)
        if not all(hasattr(self, name) for name in ("max_num_running_reqs", "running", "requests")):
            return output
        if hasattr(output, "num_scheduled_tokens"):
            if not hasattr(self, "_rsi_metrics"):
                self._rsi_metrics = SchedulerMetrics(emit)
            self._rsi_metrics.scheduled_batch(self, output)
        return output

    @functools.wraps(free)
    def freed(self, request, *args, **kwargs):
        if hasattr(self, "_rsi_metrics"):
            self._rsi_metrics.finished(request)
        return free(self, request, *args, **kwargs)

    cls.schedule, cls._free_request, cls._rsi_scheduler = scheduled, freed, True


def patch_trainer(module, emit):
    cls = getattr(module, "RayPPOTrainer", None)
    method = getattr(cls, "_get_gen_batch", None)
    if not callable(method) or getattr(method, "_rsi_prompt_receipt", False):
        return

    @functools.wraps(method)
    def wrapped(self, batch, *args, **kwargs):
        if os.environ.get("RSI_PROMPT_RECEIPTS") == "1":
            # Hash ordered inputs before verl strips the training-only fields.
            parts = {}
            for name in TENSOR_PROMPT_FIELDS:
                field = batch.batch.get(name) if batch.batch is not None else None
                if field is not None:
                    parts[name] = field.tolist()
            for name in RAW_PROMPT_FIELDS:
                if name in batch.non_tensor_batch:
                    parts[name] = batch.non_tensor_batch[name]
            emit_prompt_receipt(parts, self.global_steps, emit)
        return method(self, batch, *args, **kwargs)

    wrapped._rsi_prompt_receipt = True
    cls._get_gen_batch = wrapped


def patch_trainer_v1(module, emit):
    cls = getattr(module, "PPOTrainer", None)
    method = getattr(cls, "_submit_batch_to_rollout", None)
    if not callable(method) or getattr(method, "_rsi_prompt_receipt", False):
        return

    @functools.wraps(method)
    def wrapped(self, batch, *args, **kwargs):
        # In synchronous V1 each submitted training batch belongs to this
        # step. The async trainers may sample a different set from replay.
        if (os.environ.get("RSI_PROMPT_RECEIPTS") == "1"
                and self.trainer_mode == "sync" and self.global_steps in (2, 3)):
            parts = {name: batch[name] for name in TENSOR_PROMPT_FIELDS + RAW_PROMPT_FIELDS if name in batch}
            emit_prompt_receipt(parts, self.global_steps, emit)
        return method(self, batch, *args, **kwargs)

    wrapped._rsi_prompt_receipt = True
    cls._submit_batch_to_rollout = wrapped


def emit_prompt_receipt(parts, step, emit):
    if any(parts.get(name) is not None for name in ("input_ids", "raw_prompt", "raw_prompt_ids")):
        try:
            payload = json.dumps(parts, sort_keys=True, allow_nan=False, default=encode_prompt_value).encode()
        except (TypeError, ValueError):
            # Unsupported multimodal objects produce no receipt.
            return
        emit({"event": "prompt_batch", "step": step, "sha256": hashlib.sha256(payload).hexdigest()})


def encode_prompt_value(value):
    if isinstance(value, bytes):
        return {"bytes_sha256": hashlib.sha256(value).hexdigest()}
    if type(value).__module__.startswith("PIL.") and hasattr(value, "tobytes"):
        return {"image_sha256": hashlib.sha256(value.tobytes()).hexdigest(),
                "mode": value.mode, "size": value.size}
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError("Unsupported prompt input")


PATCHES = {"vllm.v1.core.sched.scheduler": patch_scheduler,
           "verl.trainer.ppo.ray_trainer": patch_trainer,
           "verl.trainer.ppo.v1.trainer_base": patch_trainer_v1}
