"""Turn a list of RunResult objects into a JSON report or console table."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import List

from .collector import RunResult


def save_json_report(results: List[RunResult], device_summary: str, output_path: str) -> None:
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python_version": platform.python_version(),
        "device_summary": device_summary,
        "results": [r.to_dict() for r in results],
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))


def print_summary_table(results: List[RunResult]) -> None:
    headers = ["Benchmark", "Device", "Batch", "Mean (ms)", "P95 (ms)", "Throughput/s", "Peak Mem (MB)"]
    rows = [
        [
            r.name,
            r.device_type,
            str(r.batch_size),
            f"{r.mean_latency_ms:.2f}",
            f"{r.p95_latency_ms:.2f}",
            f"{r.throughput_per_sec:.2f}",
            f"{r.peak_memory_mb:.1f}",
        ]
        for r in results
    ]

    widths = [max(len(h), *(len(row[i]) for row in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = "+-" + "-+-".join("-" * w for w in widths) + "-+"

    def fmt_row(cells):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    print(line)
    print(fmt_row(headers))
    print(line)
    for row in rows:
        print(fmt_row(row))
    print(line)
