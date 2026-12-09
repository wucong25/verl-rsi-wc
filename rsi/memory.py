"""Sample total HBM consumption on the trial's physical Ascend devices."""

from contextlib import contextmanager
import re
import subprocess
from threading import Event, Thread


HBM_LINE = re.compile(r"^\|\s*\d+\s+(\d+)\s*\|\s*[\da-fA-F]+:[\da-fA-F:.]+\s*\|.*?(\d+)\s*/\s*(\d+)\s*\|$")


def parse_hbm(output):
    readings = {}
    for line in output.splitlines():
        match = HBM_LINE.match(line.rstrip())
        if match:
            device, used_mib, capacity_mib = map(int, match.groups())
            if capacity_mib and used_mib <= capacity_mib:
                readings[str(device)] = used_mib / 1024
    return readings


@contextmanager
def sample_hbm(devices, interval):
    state = {"peak_gib_per_device": {}, "samples": 0}
    if not interval:
        yield state
        return
    stopped = Event()
    wanted = devices.split(",")

    def poll():
        try:
            reply = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, errors="replace",
                                   timeout=5, check=True)
            readings = parse_hbm(reply.stdout)
            if any(device not in readings for device in wanted):
                raise ValueError("npu-smi did not report HBM for all selected devices")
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
