import torch

from gpu_benchmark_suite.benchmarks import PortfolioOptimizationBenchmark, BacktestingBenchmark
from gpu_benchmark_suite.config import BenchmarkConfig
from gpu_benchmark_suite.device import get_device

_FAST_CONFIG = BenchmarkConfig(warmup_iters=1, measured_iters=2, batch_size=4)


def test_portfolio_weights_sum_to_one_after_optimization():
    device_info = get_device(prefer="cpu")
    bench = PortfolioOptimizationBenchmark(
        device_info=device_info, config=_FAST_CONFIG, num_assets=8, opt_steps=5
    )
    bench.setup()
    bench.step()

    sums = bench.weights.sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-3)


def test_portfolio_weights_are_non_negative():
    device_info = get_device(prefer="cpu")
    bench = PortfolioOptimizationBenchmark(
        device_info=device_info, config=_FAST_CONFIG, num_assets=8, opt_steps=5
    )
    bench.setup()
    bench.step()

    assert (bench.weights >= -1e-6).all()


def test_portfolio_optimization_benchmark_runs_end_to_end():
    device_info = get_device(prefer="cpu")
    bench = PortfolioOptimizationBenchmark(
        device_info=device_info, config=_FAST_CONFIG, num_assets=8, opt_steps=5
    )
    result = bench.run()
    assert result.name == "portfolio-optimization"
    assert result.iterations == 2


def test_backtesting_benchmark_produces_equity_curve():
    device_info = get_device(prefer="cpu")
    bench = BacktestingBenchmark(
        device_info=device_info, config=_FAST_CONFIG, num_days=64, fast_window=3, slow_window=10
    )
    bench.setup()
    bench.step()

    assert bench.equity_curve.shape[0] == _FAST_CONFIG.batch_size
    # Equity curve should never go non-positive for this strategy definition.
    assert (bench.equity_curve > 0).all()


def test_backtesting_benchmark_runs_end_to_end():
    device_info = get_device(prefer="cpu")
    bench = BacktestingBenchmark(
        device_info=device_info, config=_FAST_CONFIG, num_days=64, fast_window=3, slow_window=10
    )
    result = bench.run()
    assert result.name == "strategy-backtesting"
    assert result.iterations == 2
