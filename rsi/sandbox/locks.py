"""Cooperative OS locks, automatically released on exit; not GPU isolation."""
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import tempfile


@contextmanager
def exclusive(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0, 2)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


@contextmanager
def device_lease(backend, devices):
    # Host-local and shared by participating RSI runs. Foreign jobs still need
    # an external scheduler; this is deliberately not called strict isolation.
    root = Path(os.environ.get("RSI_LEASE_ROOT", str(Path(tempfile.gettempdir()) / "verl-rsi-leases")))
    with ExitStack() as stack:
        for device in sorted(set(devices)):
            stack.enter_context(exclusive(root / f"{backend}-{int(device)}.lock"))
        yield
