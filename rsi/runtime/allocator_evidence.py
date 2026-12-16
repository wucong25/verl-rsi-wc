"""Import matched allocator windows from rl_memory_estimator verl_trace."""
import math
from collections import defaultdict
from typing import Any


def summarize(windows: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(windows, list):
        raise ValueError("Expected matched allocator windows as a JSON list")
    samples = defaultdict(list)
    for row in windows:
        stage, step, device = (row.get(field) for field in ("name", "step", "device"))
        start, end = (row.get(field) for field in ("start_us", "end_us"))
        allocated, reserved = (row.get(field) for field in ("allocated_bytes", "reserved_bytes"))
        if (not isinstance(stage, str) or not stage or type(step) is not int or step < 0
                or type(device) is not int or device < 0
                or not all(type(v) in (int, float) and math.isfinite(v) for v in (start, end))
                or end <= start or type(allocated) is not int or type(reserved) is not int
                or not 0 <= allocated <= reserved):
            raise ValueError("Invalid matched allocator window")
        samples[(stage, device)].append(dict(step=step, start_us=start, end_us=end, pid=row.get("pid"),
                                              allocated_bytes=allocated, reserved_bytes=reserved))
    return {"schema": 1, "source": "rl_memory_estimator.verl_trace",
            "basis": "torch_allocator_window", "unit": "bytes",
            "stages": [{"stage": stage, "device": device,
                        "allocated_peak_bytes": max(row["allocated_bytes"] for row in rows),
                        "reserved_peak_bytes": max(row["reserved_bytes"] for row in rows),
                        "windows": rows} for (stage, device), rows in sorted(samples.items())]}
