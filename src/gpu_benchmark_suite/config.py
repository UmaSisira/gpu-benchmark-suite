"""Central configuration objects shared across benchmark modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BenchmarkConfig:
    """Common knobs every benchmark respects."""

    warmup_iters: int = 5
    measured_iters: int = 20
    batch_size: int = 64
    precision: str = "fp32"     # "fp32" | "fp16" | "bf16"
    seed: int = 42

    def dtype(self):
        import torch

        return {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[self.precision]
