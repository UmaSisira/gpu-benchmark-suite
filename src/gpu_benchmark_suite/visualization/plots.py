"""Render benchmark results to PNG charts for READMEs / CI artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")  # headless-safe backend for CI / containers
import matplotlib.pyplot as plt

from ..metrics.collector import RunResult

_NAVY = "#1B2A4A"
_ACCENT = "#3E7CB1"


def plot_throughput_and_latency(results: List[RunResult], output_path: str) -> None:
    """Two-panel chart: throughput bar chart + mean/P95 latency bar chart."""
    names = [r.name for r in results]
    throughput = [r.throughput_per_sec for r in results]
    mean_lat = [r.mean_latency_ms for r in results]
    p95_lat = [r.p95_latency_ms for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].bar(names, throughput, color=_NAVY)
    axes[0].set_title("Throughput by Benchmark")
    axes[0].set_ylabel("samples / sec")
    axes[0].tick_params(axis="x", rotation=30)

    x = range(len(names))
    width = 0.35
    axes[1].bar([i - width / 2 for i in x], mean_lat, width=width, label="mean", color=_NAVY)
    axes[1].bar([i + width / 2 for i in x], p95_lat, width=width, label="p95", color=_ACCENT)
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(names, rotation=30, ha="right")
    axes[1].set_title("Latency by Benchmark")
    axes[1].set_ylabel("milliseconds")
    axes[1].legend()

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_latency_distribution(result: RunResult, output_path: str) -> None:
    """Histogram of per-iteration latencies for a single benchmark run."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(result.latencies_ms, bins=15, color=_NAVY, edgecolor="white")
    ax.axvline(result.mean_latency_ms, color=_ACCENT, linestyle="--", label="mean")
    ax.set_title(f"Latency distribution — {result.name}")
    ax.set_xlabel("milliseconds")
    ax.set_ylabel("iterations")
    ax.legend()

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
