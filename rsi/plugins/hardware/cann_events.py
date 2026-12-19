"""Read a bounded device-task window from an Ascend profiler SQLite export."""
from contextlib import closing
from pathlib import Path
import sqlite3

from rsi.analyze.observed_dag import analyze_trace


COPY_KINDS = {"host to device": "h2d", "host to device ex": "h2d",
              "device to host": "d2h", "device to host ex": "d2h"}


def read_window(path, start_ns, end_ns, limit=50000):
    if type(start_ns) is not int or type(end_ns) is not int or start_ns >= end_ns or limit <= 0:
        raise ValueError("Require a bounded positive CANN task window")
    path = Path(path)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {"TASK", "COMPUTE_TASK_INFO", "COMMUNICATION_TASK_INFO", "MEMCPY_INFO", "ENUM_MEMCPY_OPERATION"}
        if not required <= tables:
            raise ValueError("Unsupported CANN device-task schema")
        rows = db.execute("""
            SELECT globalTaskId, startNs, endNs, deviceId, globalPid, contextId, streamId
            FROM TASK WHERE startNs >= ? AND endNs <= ? AND endNs > startNs
            ORDER BY startNs, endNs, globalTaskId LIMIT ?
        """, (start_ns, end_ns, limit+1)).fetchall()
        if len(rows) > limit:
            raise ValueError("Too many CANN tasks in the window; narrow the interval")
        # TEMP is connection-local. The source database remains read-only.
        db.execute("CREATE TEMP TABLE selected (id INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO selected VALUES (?)", [(i,) for i in sorted({r[0] for r in rows})])
        compute = {r[0] for r in db.execute(
            "SELECT c.globalTaskId FROM COMPUTE_TASK_INFO c JOIN selected s ON c.globalTaskId=s.id")}
        communication = {r[0] for r in db.execute(
            "SELECT c.globalTaskId FROM COMMUNICATION_TASK_INFO c JOIN selected s ON c.globalTaskId=s.id")}
        copies = {}
        for task, name in db.execute("""
            SELECT m.globalTaskId, e.name FROM MEMCPY_INFO m JOIN selected s ON m.globalTaskId=s.id
            JOIN ENUM_MEMCPY_OPERATION e ON e.id=m.memcpyOperation
        """):
            copies.setdefault(task, set()).add(COPY_KINDS.get(name.lower(), "other"))
    events = []
    ambiguous = 0
    for index, (task, left, right, device, pid, context, stream) in enumerate(rows):
        labels = list(copies.get(task, ()))
        if task in compute:
            labels.append("compute")
        if task in communication:
            labels.append("communication")
        if len(labels) != 1:
            ambiguous += len(labels) > 1
        kind = labels[0] if len(labels) == 1 else "other"
        events.append({"id": str(index), "kind": kind, "phase": "unattributed",
                       "source": "cann_sqlite_device_task", "lane": f"{device}:{pid}:{context}:{stream}",
                       "start_ns": left, "end_ns": right})
    # A TASK stream is an execution lane, but no host/device synchronization or
    # cross-stream dependency is asserted by these tables alone.
    result = analyze_trace({"schema": 1, "clock_domain": "single_cann_profiler_database",
                            "window_ns": [start_ns, end_ns], "events": events})
    result["ambiguous_task_classifications"] = ambiguous
    result["scope"] = "bounded_cann_device_task_window"
    return result
