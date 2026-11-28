"""Per-frame timestamps for latency measurements."""

import csv
import json
import time
from pathlib import Path

#: Monotonic clock in nanoseconds (CLOCK_MONOTONIC on Linux, comparable across processes).
now = time.perf_counter_ns


class PerfLog:
    """Collects one row of timestamps per processed frame."""

    def __init__(self):
        self.rows = []

    def record(self, frame_id, **times):
        """``times``: timestamps in ns, e.g. ``t_cap=..., t_seg=...``."""
        self.rows.append({"frame_id": frame_id, **times})

    def save(self, out_base, meta):
        """Write ``<out_base>.csv`` (times in ns) and ``<out_base>.json`` (run metadata)."""
        out_base = Path(out_base)
        out_base.parent.mkdir(parents=True, exist_ok=True)
        with open(out_base.with_suffix(".csv"), "w", newline="") as f:
            if self.rows:
                w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
                w.writeheader()
                w.writerows(self.rows)
        with open(out_base.with_suffix(".json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)
