"""
Device abstraction layer.

Detects the best available compute backend (CUDA GPU, Apple MPS, or CPU)
and exposes a small, consistent API the rest of the suite builds on.
This keeps every benchmark module free of `if torch.cuda.is_available()`
branching scattered throughout the codebase.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class DeviceInfo:
    """Snapshot of the compute device the suite will run on."""

    device_type: str            # "cuda" | "mps" | "cpu"
    device: torch.device
    name: str
    total_memory_gb: Optional[float] = None
    cuda_version: Optional[str] = None
    driver_version: Optional[str] = None
    compute_capability: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"Device type      : {self.device_type}",
            f"Device name      : {self.name}",
        ]
        if self.total_memory_gb is not None:
            lines.append(f"Total memory     : {self.total_memory_gb:.2f} GB")
        if self.cuda_version:
            lines.append(f"CUDA version     : {self.cuda_version}")
        if self.compute_capability:
            lines.append(f"Compute capability: {self.compute_capability}")
        return "\n".join(lines)


def get_device(prefer: str = "auto") -> DeviceInfo:
    """
    Resolve the compute device to run benchmarks on.

    Parameters
    ----------
    prefer:
        "auto"  -> pick the best available device (cuda > mps > cpu)
        "cuda"  -> force CUDA, raises if unavailable
        "mps"   -> force Apple Metal, raises if unavailable
        "cpu"   -> force CPU (useful for local dev / CI without a GPU)
    """
    prefer = prefer.lower()

    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        return DeviceInfo(
            device_type="cuda",
            device=torch.device(f"cuda:{idx}"),
            name=props.name,
            total_memory_gb=props.total_memory / (1024**3),
            cuda_version=torch.version.cuda,
            compute_capability=f"{props.major}.{props.minor}",
            extra={"multi_processor_count": props.multi_processor_count},
        )

    if prefer == "cuda":
        raise RuntimeError("CUDA was requested but is not available on this machine.")

    if prefer in ("auto", "mps") and getattr(torch.backends, "mps", None) is not None \
            and torch.backends.mps.is_available():
        return DeviceInfo(
            device_type="mps",
            device=torch.device("mps"),
            name="Apple Metal (MPS)",
        )

    if prefer == "mps":
        raise RuntimeError("MPS was requested but is not available on this machine.")

    # CPU fallback — always available.
    return DeviceInfo(
        device_type="cpu",
        device=torch.device("cpu"),
        name=platform.processor() or platform.machine() or "CPU",
    )


def is_accelerated(info: DeviceInfo) -> bool:
    """True if the resolved device is a real accelerator (not plain CPU)."""
    return info.device_type in ("cuda", "mps")
