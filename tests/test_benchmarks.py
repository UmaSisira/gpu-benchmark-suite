from gpu_benchmark_suite.benchmarks import TrainingBenchmark, InferenceBenchmark
from gpu_benchmark_suite.config import BenchmarkConfig
from gpu_benchmark_suite.device import get_device

# Keep these fast: tiny batch, tiny image, few iterations. They run on CPU
# in CI, so the point is correctness of the pipeline, not raw speed.
_FAST_CONFIG = BenchmarkConfig(warmup_iters=1, measured_iters=2, batch_size=2)


def test_training_benchmark_runs_on_cpu():
    device_info = get_device(prefer="cpu")
    bench = TrainingBenchmark(device_info=device_info, config=_FAST_CONFIG, image_size=16)
    result = bench.run()

    assert result.iterations == 2
    assert result.name == "training-throughput"
    assert result.mean_latency_ms >= 0


def test_inference_benchmark_runs_on_cpu():
    device_info = get_device(prefer="cpu")
    bench = InferenceBenchmark(device_info=device_info, config=_FAST_CONFIG, image_size=16)
    result = bench.run()

    assert result.iterations == 2
    assert result.name == "inference-latency"


def test_inference_is_not_slower_than_training_on_average():
    """Sanity check: inference (no backward pass) should not be dramatically
    slower than training on the same tiny model/input size."""
    device_info = get_device(prefer="cpu")
    train_result = TrainingBenchmark(device_info=device_info, config=_FAST_CONFIG, image_size=16).run()
    infer_result = InferenceBenchmark(device_info=device_info, config=_FAST_CONFIG, image_size=16).run()

    # Not a strict assertion (CPU timing is noisy at this scale) — just
    # guards against a wiring bug that would make inference absurdly slow.
    assert infer_result.mean_latency_ms < train_result.mean_latency_ms * 10 + 50
