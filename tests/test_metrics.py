import json

from gpu_benchmark_suite.device import get_device
from gpu_benchmark_suite.metrics.collector import run_benchmark
from gpu_benchmark_suite.metrics.report import save_json_report


def test_run_benchmark_collects_expected_iterations():
    device_info = get_device(prefer="cpu")
    calls = {"n": 0}

    def fn():
        calls["n"] += 1

    result = run_benchmark(
        name="dummy",
        fn=fn,
        device_info=device_info,
        batch_size=8,
        warmup_iters=2,
        measured_iters=5,
    )

    assert result.iterations == 5
    assert len(result.latencies_ms) == 5
    assert calls["n"] == 7  # warmup + measured
    assert result.mean_latency_ms >= 0
    assert result.throughput_per_sec > 0


def test_run_result_to_dict_has_expected_keys():
    device_info = get_device(prefer="cpu")
    result = run_benchmark(
        name="dummy",
        fn=lambda: None,
        device_info=device_info,
        batch_size=4,
        warmup_iters=1,
        measured_iters=3,
    )
    d = result.to_dict()
    for key in (
        "name",
        "device_type",
        "iterations",
        "batch_size",
        "mean_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "std_latency_ms",
        "throughput_per_sec",
        "peak_memory_mb",
    ):
        assert key in d


def test_save_json_report_writes_valid_json(tmp_path):
    device_info = get_device(prefer="cpu")
    result = run_benchmark(
        name="dummy",
        fn=lambda: None,
        device_info=device_info,
        batch_size=4,
        warmup_iters=1,
        measured_iters=3,
    )
    out_file = tmp_path / "nested" / "results.json"
    save_json_report([result], device_info.summary(), str(out_file))

    assert out_file.exists()
    payload = json.loads(out_file.read_text())
    assert payload["results"][0]["name"] == "dummy"
    assert "generated_at" in payload
