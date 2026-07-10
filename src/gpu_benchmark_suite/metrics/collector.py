"""
Timing & resource-usage collection.

Uses CUDA events for GPU-accurate timing when running on an accelerator,
and falls back to wall-clock `time.perf_counter` on CPU. Results are
returned as plain dicts so they serialize trivially to JSON for reports.
"""

from __future__ import annotations

import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, List

import torch

from ..device import DeviceInfo


@dataclass
class RunResult:
    name: str
    device_type: str
    iterations: int
    batch_size: int
    latencies_ms: List[float] = field(default_factory=list)
    peak_memory_mb: float = 0.0

    @property
    def mean_latency_ms(self) -> float:
        return statistics.mean(self.latencies_ms)

    @property
    def p50_latency_ms(self) -> float:
        return statistics.median(self.latencies_ms)

    @property
    def p95_latency_ms(self) -> float:
        s = sorted(self.latencies_ms)
        idx = min(int(0.95 * len(s)), len(s) - 1)
        return s[idx]

    @property
    def std_latency_ms(self) -> float:
        return statistics.pstdev(self.latencies_ms) if len(self.latencies_ms) > 1 else 0.0

    @property
    def throughput_per_sec(self) -> float:
        """Samples processed per second, based on mean latency."""
        seconds_per_iter = self.mean_latency_ms / 1000.0
        if seconds_per_iter <= 0:
            return 0.0
        return self.batch_size / seconds_per_iter

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "device_type": self.device_type,
            "iterations": self.iterations,
            "batch_size": self.batch_size,
            "mean_latency_ms": round(self.mean_latency_ms, 4),
            "p50_latency_ms": round(self.p50_latency_ms, 4),
            "p95_latency_ms": round(self.p95_latency_ms, 4),
            "std_latency_ms": round(self.std_latency_ms, 4),
            "throughput_per_sec": round(self.throughput_per_sec, 2),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
        }


class Timer:
    """Collects per-iteration latencies for a named benchmark run."""

    def __init__(self, name: str, device_info: DeviceInfo, batch_size: int):
        self.result = RunResult(
            name=name,
            device_type=device_info.device_type,
            iterations=0,
            batch_size=batch_size,
        )
        self._device_info = device_info

    @contextmanager
    def track(self):
        """Context manager measuring a single iteration."""
        if self._device_info.device_type == "cuda":
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            torch.cuda.synchronize()
            elapsed_ms = start.elapsed_time(end)
        else:
            t0 = time.perf_counter()
            yield
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.result.latencies_ms.append(elapsed_ms)
        self.result.iterations += 1

    def finalize(self) -> RunResult:
        if self._device_info.device_type == "cuda":
            self.result.peak_memory_mb = torch.cuda.max_memory_allocated() / (1024**2)
        return self.result


def run_benchmark(
    name: str,
    fn: Callable[[], None],
    device_info: DeviceInfo,
    batch_size: int,
    warmup_iters: int = 5,
    measured_iters: int = 20,
) -> RunResult:
    """Run `fn` with warmup + measured iterations and return a RunResult."""
    if device_info.device_type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for _ in range(warmup_iters):
        fn()

    timer = Timer(name=name, device_info=device_info, batch_size=batch_size)
    for _ in range(measured_iters):
        with timer.track():
            fn()

    return timer.finalize()
