"""Opt-in measurement instrumentation. Synchronizes initialized devices at boundaries.

Allocator readings are boundary snapshots, never substituted for physical HBM.
Per-process event files survive worker exceptions; abrupt exits remain incomplete.
"""
import contextlib
from contextvars import ContextVar
import functools
import importlib.abc
import importlib.machinery
import inspect
import json
import os
from pathlib import Path
import sys
import time
import uuid

VERSION = "stage-telemetry-v1"
ACTIVE_STAGE = ContextVar("rsi_active_stage", default=None)
ENGINE_UTILS = "verl.workers.engine.utils"
HOOKS = {
    "verl.workers.engine_workers": {"ActorRolloutRefWorker": {"init_model": "parameter_load", "update_actor": "update_actor"}},
    "verl.workers.megatron_workers": {"ActorRolloutRefWorker": {"init_model": "parameter_load", "update_actor": "update_actor", "generate_sequences": "gen"}},
    "vllm.v1.worker.gpu_worker": {"Worker": {"load_model": "parameter_load", "execute_model": "gen"}},
    "vllm_ascend.worker.worker": {"NPUWorker": {"load_model": "parameter_load", "execute_model": "gen"}},
}


def boundary():
    torch = sys.modules.get("torch")
    if torch is None:
        return {"device": None}
    kind, api = next(((k, getattr(torch, k)) for k in ("npu", "cuda", "xpu")
                      if getattr(torch, k, None) is not None and getattr(torch, k).is_initialized()), (None, None))
    if api is None:
        return {"device": None}
    index = api.current_device()
    if os.environ.get("RSI_TELEMETRY_MODE") != "light":
        api.synchronize(index)
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES" if kind == "npu" else "CUDA_VISIBLE_DEVICES", "")
    devices = visible.split(",") if visible else []
    device = devices[index].strip() if index < len(devices) else str(index)
    result = {"device": device, "allocated_gib": api.memory_allocated(index)/2**30,
            "reserved_gib": api.memory_reserved(index)/2**30,
            "allocator_scope": "process_boundary_snapshot"}
    if hasattr(api, "mem_get_info"):
        result["sample_start_ns"] = time.time_ns()
        free, total = api.mem_get_info(index)
        result["sample_end_ns"] = time.time_ns()
        result.update(physical_hbm_gib=(total-free)/2**30, physical_source="driver_mem_get_info")
    return result


def emit(event):
    directory = os.environ.get("RSI_STAGE_EVENTS")
    if not directory:
        return
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    row = {"schema": VERSION, "pid": os.getpid(), "time_ns": time.time_ns(), **event}
    with (path / f"{os.getpid()}.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()


@contextlib.contextmanager
def stage(name, source=None):
    token = uuid.uuid4().hex
    def record(event, **extra):
        extra = {"source_binding": source, **extra}
        try:
            snapshot = boundary()
        except Exception as error:
            snapshot = {"device": None, "snapshot_error": type(error).__name__}
            if event != "error" and os.environ.get("RSI_TELEMETRY_MODE") != "light":
                # Do not hide an asynchronous device error exposed by synchronize.
                if event == "begin":
                    emit({"event": "begin", "stage": name, "span": token, "source_binding": source, **snapshot})
                emit({"event": "error", "stage": name, "span": token, **snapshot,
                      "source_binding": source,
                      "exception_type": type(error).__name__, "message": str(error)[-2000:]})
                raise
        emit({"event": event, "stage": name, "span": token, **snapshot, **extra})
    record("begin")
    active = ACTIVE_STAGE.set(name)
    try:
        yield
    except BaseException as error:
        # Exception evidence is tied to this worker and span, not a Ray help text.
        record("error", exception_type=type(error).__name__, message=str(error)[-2000:])
        raise
    else:
        record("end")
    finally:
        ACTIVE_STAGE.reset(active)


def wrap(function, name, source=None):
    if getattr(function, "_rsi_stage", False):
        return function
    last_sample = float("-inf")

    def scope():
        nonlocal last_sample
        if name == "gen" and os.environ.get("RSI_TELEMETRY_MODE") == "light":
            now = time.monotonic()
            if now - last_sample < 2:
                return contextlib.nullcontext()
            last_sample = now
        return stage(name, source)

    if inspect.iscoroutinefunction(function):
        @functools.wraps(function)
        async def wrapped(*args, **kwargs):
            with scope():
                return await function(*args, **kwargs)
    else:
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            with scope():
                return function(*args, **kwargs)
    wrapped._rsi_stage = True
    return wrapped


def patch(module):
    for cls_name, methods in HOOKS[module.__name__].items():
        cls = getattr(module, cls_name, None)
        for method, name in methods.items():
            function = getattr(cls, method, None)
            if callable(function):
                target = module.__name__ + "." + cls_name + "." + method
                setattr(cls, method, wrap(function, name, target))
                emit({"event": "hook", "target": target})


def patch_microbatch(module):
    prepare = getattr(module, "prepare_micro_batches", None)
    if not callable(prepare) or getattr(prepare, "_rsi_microbatch", False):
        return

    @functools.wraps(prepare)
    def wrapped(*args, **kwargs):
        if ACTIVE_STAGE.get() != "update_actor":
            return prepare(*args, **kwargs)
        start = time.perf_counter()
        result = prepare(*args, **kwargs)
        elapsed = time.perf_counter() - start
        # Inspect only host-side container sizes. No device sync or tensor copy.
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], (list, tuple)):
            batches = result[0]
            emit({"event": "actor_microbatch_plan", "batches": len(batches),
                  "sequences": sum(len(batch) for batch in batches), "prepare_seconds": elapsed})
        return result

    wrapped._rsi_microbatch = True
    module.prepare_micro_batches = wrapped


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        from .rollout_telemetry import PATCHES
        if fullname not in HOOKS and fullname not in PATCHES and fullname != ENGINE_UTILS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.loader and hasattr(spec.loader, "exec_module"):
            loader = spec.loader
            class Loader(importlib.abc.Loader):
                def create_module(self, spec):
                    return loader.create_module(spec) if hasattr(loader, "create_module") else None
                def exec_module(self, module):
                    loader.exec_module(module)
                    if fullname in HOOKS:
                        patch(module)
                    if fullname in PATCHES:
                        PATCHES[fullname](module, emit)
                    if fullname == ENGINE_UTILS:
                        patch_microbatch(module)
            spec.loader = Loader()
        return spec


def install():
    from .rollout_telemetry import PATCHES
    if not any(isinstance(f, Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, Finder())
        for name in HOOKS:
            if name in sys.modules:
                patch(sys.modules[name])
        for name, patch_rollout in PATCHES.items():
            if name in sys.modules:
                patch_rollout(sys.modules[name], emit)
        if ENGINE_UTILS in sys.modules:
            patch_microbatch(sys.modules[ENGINE_UTILS])
