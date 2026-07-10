"""
Training-throughput benchmark.

Runs forward + backward + optimizer-step iterations on a compact CNN
(similar shape to a ResNet stem block) against synthetic image tensors.
This isolates raw compute/optimizer throughput without depending on a
dataset or dataloader, so results are reproducible across machines.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import Benchmark


class SimpleConvNet(nn.Module):
    """Small conv stack — enough to exercise conv/bn/relu/matmul kernels."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class TrainingBenchmark(Benchmark):
    name = "training-throughput"

    def __init__(self, *args, image_size: int = 64, num_classes: int = 10, **kwargs):
        super().__init__(*args, **kwargs)
        self.image_size = image_size
        self.num_classes = num_classes

    def setup(self) -> None:
        torch.manual_seed(self.config.seed)
        device = self.device_info.device

        self.model = SimpleConvNet(self.num_classes).to(device)
        self.model.train()

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.loss_fn = nn.CrossEntropyLoss()

        b = self.config.batch_size
        self.inputs = torch.randn(b, 3, self.image_size, self.image_size, device=device)
        self.targets = torch.randint(0, self.num_classes, (b,), device=device)

    def step(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        outputs = self.model(self.inputs)
        loss = self.loss_fn(outputs, self.targets)
        loss.backward()
        self.optimizer.step()
