"""
Command-line interface.

Examples
--------
    gpu-benchmark run --benchmarks training inference --batch-size 128
    gpu-benchmark run --benchmarks portfolio-optimization backtesting --device cpu
    gpu-benchmark run --all --output results/latest
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .benchmarks import BENCHMARK_REGISTRY
from .config import BenchmarkConfig
from .device import get_device
from .metrics import print_summary_table, save_json_report
from .visualization import plot_throughput_and_latency


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-benchmark",
        description="GPU-accelerated deep learning & financial workload benchmarking suite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run one or more benchmarks.")
    run.add_argument(
        "--benchmarks",
        nargs="+",
        choices=sorted(BENCHMARK_REGISTRY.keys()),
        help="Specific benchmarks to run.",
    )
    run.add_argument("--all", action="store_true", help="Run every registered benchmark.")
    run.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--warmup-iters", type=int, default=5)
    run.add_argument("--measured-iters", type=int, default=20)
    run.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
    run.add_argument("--seed", type=int, default=42)
    run.add_argument(
        "--output",
        default="results/latest",
        help="Directory (without extension) to write benchmark_results.json and a chart PNG into.",
    )
    run.add_argument("--no-chart", action="store_true", help="Skip PNG chart generation.")

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        return _run(args)

    parser.print_help()
    return 1


def _run(args) -> int:
    if not args.all and not args.benchmarks:
        print("Specify --benchmarks <names> or --all", file=sys.stderr)
        return 2

    names = list(BENCHMARK_REGISTRY.keys()) if args.all else args.benchmarks

    device_info = get_device(prefer=args.device)
    print(device_info.summary())
    print()

    config = BenchmarkConfig(
        warmup_iters=args.warmup_iters,
        measured_iters=args.measured_iters,
        batch_size=args.batch_size,
        precision=args.precision,
        seed=args.seed,
    )

    results = []
    for bench_name in names:
        bench_cls = BENCHMARK_REGISTRY[bench_name]
        bench = bench_cls(device_info=device_info, config=config)
        print(f"Running: {bench_name} ...")
        result = bench.run()
        results.append(result)

    print()
    print_summary_table(results)

    output_dir = Path(args.output)
    json_path = output_dir / "benchmark_results.json" if output_dir.suffix == "" else output_dir
    save_json_report(results, device_info.summary(), str(json_path))
    print(f"\nSaved JSON report to {json_path}")

    if not args.no_chart:
        chart_path = output_dir / "benchmark_report.png"
        plot_throughput_and_latency(results, str(chart_path))
        print(f"Saved chart to {chart_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
