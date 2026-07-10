from .base import Benchmark
from .training_benchmark import TrainingBenchmark, SimpleConvNet
from .inference_benchmark import InferenceBenchmark
from .portfolio_optimization_benchmark import (
    PortfolioOptimizationBenchmark,
    BacktestingBenchmark,
)

BENCHMARK_REGISTRY = {
    "training": TrainingBenchmark,
    "inference": InferenceBenchmark,
    "portfolio-optimization": PortfolioOptimizationBenchmark,
    "backtesting": BacktestingBenchmark,
}

__all__ = [
    "Benchmark",
    "TrainingBenchmark",
    "InferenceBenchmark",
    "SimpleConvNet",
    "PortfolioOptimizationBenchmark",
    "BacktestingBenchmark",
    "BENCHMARK_REGISTRY",
]
