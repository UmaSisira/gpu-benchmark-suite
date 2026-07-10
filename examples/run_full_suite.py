"""
Example: run the full suite programmatically (instead of via the CLI) and
print a short human-readable summary. Useful as a starting point for
wiring the suite into a larger CI/CD or MLOps pipeline.

Run with:
    python examples/run_full_suite.py
"""

from gpu_benchmark_suite.benchmarks import BENCHMARK_REGISTRY
from gpu_benchmark_suite.config import BenchmarkConfig
from gpu_benchmark_suite.device import get_device
from gpu_benchmark_suite.metrics import print_summary_table, save_json_report
from gpu_benchmark_suite.visualization import plot_throughput_and_latency


def main():
    device_info = get_device(prefer="auto")
    print(device_info.summary())
    print()

    config = BenchmarkConfig(batch_size=64, warmup_iters=5, measured_iters=20)

    results = []
    for name, bench_cls in BENCHMARK_REGISTRY.items():
        bench = bench_cls(device_info=device_info, config=config)
        print(f"Running {name} ...")
        results.append(bench.run())

    print()
    print_summary_table(results)

    save_json_report(results, device_info.summary(), "results/example_run/benchmark_results.json")
    plot_throughput_and_latency(results, "results/example_run/benchmark_report.png")
    print("\nWrote results/example_run/benchmark_results.json and benchmark_report.png")


if __name__ == "__main__":
    main()
