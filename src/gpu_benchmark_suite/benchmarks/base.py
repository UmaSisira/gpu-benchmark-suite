"""Common interface every benchmark implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..config import BenchmarkConfig
from ..device import DeviceInfo
from ..metrics.collector import RunResult, run_benchmark


class Benchmark(ABC):
    """Subclasses implement `setup()` and `step()`; `run()` is shared."""

    name: str = "unnamed-benchmark"

    def __init__(self, device_info: DeviceInfo, config: BenchmarkConfig):
        self.device_info = device_info
        self.config = config

    @abstractmethod
    def setup(self) -> None:
        """Allocate model/data once, outside the timed region."""

    @abstractmethod
    def step(self) -> None:
        """Run exactly one timed iteration (forward pass, opt step, etc.)."""

    def run(self) -> RunResult:
        self.setup()
        return run_benchmark(
            name=self.name,
            fn=self.step,
            device_info=self.device_info,
            batch_size=self.config.batch_size,
            warmup_iters=self.config.warmup_iters,
            measured_iters=self.config.measured_iters,
        )
