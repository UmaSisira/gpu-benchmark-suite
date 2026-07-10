# gpu-benchmark-suite

**GPU-accelerated benchmarking suite for deep learning and financial workloads** — training/inference throughput, batched portfolio optimization, and vectorized strategy backtesting, with Docker + Slurm support for running at scale on HPC clusters.

![CI](https://github.com/umasisira/gpu-benchmark-suite/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Why this exists

Benchmarking GPU workloads usually means gluing together one-off timing scripts per project. This suite standardizes that: a common `Benchmark` interface, CUDA-event-accurate timing, JSON reports, and chart generation — so a training run, an inference run, and a financial-modeling run all produce directly comparable results.

It ships four benchmarks out of the box:

| Benchmark | What it measures | Mirrors |
|---|---|---|
| `training` | Forward + backward + optimizer-step throughput on a small CNN | Deep learning training pipelines |
| `inference` | Forward-pass-only latency/throughput (`torch.no_grad`) | Model-serving workloads |
| `portfolio-optimization` | Batched mean-variance (Markowitz) optimization across many portfolios in parallel | Financial services portfolio construction |
| `backtesting` | Vectorized moving-average crossover strategy backtest across many synthetic price series | Financial services strategy research |

## Example output

Running `gpu-benchmark run --all --device cpu --output results/sample_run` on this machine produces:

```
+------------------------+--------+-------+-----------+----------+--------------+---------------+
| Benchmark              | Device | Batch | Mean (ms) | P95 (ms) | Throughput/s | Peak Mem (MB) |
+------------------------+--------+-------+-----------+----------+--------------+---------------+
| training-throughput    | cpu    | 32    | 480.32    | 533.04   | 66.62        | 0.0           |
| inference-latency      | cpu    | 32    | 154.37    | 167.78   | 207.30       | 0.0           |
| portfolio-optimization | cpu    | 32    | 12.99     | 13.82    | 2464.13      | 0.0           |
| strategy-backtesting   | cpu    | 32    | 0.94      | 1.00     | 33872.92     | 0.0           |
+------------------------+--------+-------+-----------+----------+--------------+---------------+
```

![Sample benchmark report](results/sample_run/benchmark_report.png)

On a CUDA GPU, the same command reports `Device type: cuda` plus real GPU memory usage, and throughput increases substantially for the `training` and `inference` benchmarks in particular.

## Installation

```bash
git clone https://github.com/umasisira/gpu-benchmark-suite.git
cd gpu-benchmark-suite
pip install -e ".[dev]"
```

Requires Python 3.9+. `torch` is the only heavy dependency — install a CUDA-enabled build from [pytorch.org](https://pytorch.org/get-started/locally/) if you want GPU acceleration; the suite runs on CPU automatically otherwise.

## Usage

```bash
# Run everything, auto-detect the best device (CUDA > MPS > CPU)
gpu-benchmark run --all --output results/latest

# Run specific benchmarks with custom batch size / iteration counts
gpu-benchmark run --benchmarks training inference --batch-size 128 --measured-iters 50

# Force CPU (useful for local dev without a GPU, or CI)
gpu-benchmark run --all --device cpu
```

Each run writes:
- `benchmark_results.json` — machine-readable results (latency percentiles, throughput, peak memory)
- `benchmark_report.png` — throughput + latency bar charts

### Programmatic usage

```python
from gpu_benchmark_suite.benchmarks import TrainingBenchmark
from gpu_benchmark_suite.config import BenchmarkConfig
from gpu_benchmark_suite.device import get_device

device_info = get_device(prefer="auto")
config = BenchmarkConfig(batch_size=64, measured_iters=20)

result = TrainingBenchmark(device_info=device_info, config=config).run()
print(result.to_dict())
```

See [`examples/run_full_suite.py`](examples/run_full_suite.py) for a complete script.

## Docker

```bash
docker build -t gpu-benchmark-suite -f docker/Dockerfile .

# On a CUDA host (requires the NVIDIA Container Toolkit)
docker run --rm --gpus all -v $(pwd)/results:/app/results gpu-benchmark-suite \
    run --all --device cuda --output results/latest

# CPU only
docker run --rm -v $(pwd)/results:/app/results gpu-benchmark-suite \
    run --all --device cpu --output results/latest
```

## Running on a Slurm-managed HPC cluster

[`slurm/submit_benchmark.sbatch`](slurm/submit_benchmark.sbatch) submits each benchmark as a separate array task, so a 4-benchmark sweep finishes in roughly the wall-clock time of a single benchmark instead of running serially:

```bash
sbatch slurm/submit_benchmark.sbatch
squeue -u $USER
sacct -j <jobid> --format=JobID,JobName,Elapsed,MaxRSS,State
```

## Architecture

```
src/gpu_benchmark_suite/
├── device.py                          # CUDA / MPS / CPU detection & abstraction
├── config.py                          # BenchmarkConfig dataclass
├── cli.py                             # `gpu-benchmark` command-line entry point
├── benchmarks/
│   ├── base.py                        # Shared Benchmark interface (setup/step/run)
│   ├── training_benchmark.py          # Training throughput (small CNN)
│   ├── inference_benchmark.py         # Inference latency
│   └── portfolio_optimization_benchmark.py   # Batched Markowitz optimization + backtesting
├── metrics/
│   ├── collector.py                   # CUDA-event / wall-clock timing, RunResult
│   └── report.py                      # JSON export + console summary table
└── visualization/
    └── plots.py                       # matplotlib throughput/latency charts
```

Adding a new benchmark means subclassing `Benchmark`, implementing `setup()` and `step()`, and registering it in `benchmarks/__init__.py::BENCHMARK_REGISTRY` — the CLI, timing, JSON export, and charting all work automatically.

## Testing

```bash
pytest tests/ -v --cov=gpu_benchmark_suite
```

All 16 tests run on CPU (no GPU required) so they pass in any CI environment; CUDA-specific code paths (event timing, peak memory tracking) are exercised automatically when a GPU is present.

## License

MIT — see [LICENSE](LICENSE).
