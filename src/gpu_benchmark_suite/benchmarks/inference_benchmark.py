"""
Inference benchmark.

Measures forward-pass-only latency/throughput under `torch.no_grad()`,
which is the metric that actually matters for serving workloads (as
opposed to training throughput, which includes the backward pass).
"""

from __future__ import annotations

import torch

from .base import Benchmark
from .training_benchmark import SimpleConvNet


class InferenceBenchmark(Benchmark):
    name = "inference-latency"

    def __init__(self, *args, image_size: int = 64, num_classes: int = 10, **kwargs):
        super().__init__(*args, **kwargs)
        self.image_size = image_size
        self.num_classes = num_classes

    def setup(self) -> None:
        torch.manual_seed(self.config.seed)
        device = self.device_info.device

        self.model = SimpleConvNet(self.num_classes).to(device)
        self.model.eval()

        b = self.config.batch_size
        self.inputs = torch.randn(b, 3, self.image_size, self.image_size, device=device)

    def step(self) -> None:
        with torch.no_grad():
            self.model(self.inputs)
