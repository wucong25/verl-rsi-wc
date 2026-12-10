"""Sample total HBM consumption on the trial's devices."""

from contextlib import contextmanager
from rsi.sandbox import process as subprocess
from threading import Event, Thread

from rsi.plugins.hardware.base import backend


@contextmanager
def sample_hbm(devices, interval, hardware="ascend"):
    state = {"peak_gib_per_device": {}, "samples": 0}
    if not interval:
        yield state
        return
    stopped = Event()
    wanted = devices.split(",")
    sampler = backend(hardware)

    def poll():
        try:
            readings = sampler.read_hbm()
            if any(device not in readings for device in wanted):
                raise ValueError("Hardware backend did not report HBM for all selected devices")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            state["error"] = str(error)
            return
        peaks = state["peak_gib_per_device"]
        for device in wanted:
            peaks[device] = max(peaks.get(device, 0), readings[device])
        state["samples"] += 1

    def collect():
        while not stopped.wait(interval):
            poll()

    poll()
    thread = Thread(target=collect, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        stopped.set()
        thread.join()
