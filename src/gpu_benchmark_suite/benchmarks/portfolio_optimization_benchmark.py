"""
Financial workload benchmarks: batched portfolio optimization and
vectorized strategy backtesting.

These mirror the kind of workload described for GPU-accelerated financial
services pipelines — many independent portfolios/strategies evaluated in
parallel as batched tensor ops, rather than one-at-a-time in a Python loop.
All data is synthetic (no real market data dependency), which keeps the
benchmark reproducible and free of any data-licensing concerns.
"""

from __future__ import annotations

import torch

from .base import Benchmark


class PortfolioOptimizationBenchmark(Benchmark):
    """
    Batched mean-variance (Markowitz) portfolio optimization.

    Each item in the batch is an independent portfolio of `num_assets`
    assets. Weights are optimized with projected gradient descent to
    maximize `expected_return - risk_aversion * variance`, subject to
    weights summing to 1 and being non-negative (simplex projection).
    """

    name = "portfolio-optimization"

    def __init__(
        self,
        *args,
        num_assets: int = 50,
        opt_steps: int = 25,
        risk_aversion: float = 2.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.num_assets = num_assets
        self.opt_steps = opt_steps
        self.risk_aversion = risk_aversion

    def setup(self) -> None:
        torch.manual_seed(self.config.seed)
        device = self.device_info.device
        b, n = self.config.batch_size, self.num_assets

        # Synthetic expected returns and covariance matrices, one per
        # portfolio in the batch. Covariance built as A @ A^T + eps*I to
        # guarantee positive semi-definiteness.
        self.mu = torch.randn(b, n, device=device) * 0.02 + 0.08
        a = torch.randn(b, n, n, device=device) * 0.05
        self.cov = torch.bmm(a, a.transpose(1, 2)) + 1e-3 * torch.eye(n, device=device)

        # Start from an equal-weight portfolio.
        self.weights = torch.full((b, n), 1.0 / n, device=device, requires_grad=True)

    @staticmethod
    def _project_to_simplex(w: torch.Tensor) -> torch.Tensor:
        """Project each row of `w` onto the probability simplex (sum=1, >=0)."""
        w_sorted, _ = torch.sort(w, dim=1, descending=True)
        cssv = torch.cumsum(w_sorted, dim=1) - 1.0
        ind = torch.arange(1, w.shape[1] + 1, device=w.device, dtype=w.dtype)
        cond = w_sorted - cssv / ind > 0
        rho = cond.float().sum(dim=1, keepdim=True).clamp(min=1)
        theta = torch.gather(cssv, 1, (rho.long() - 1)) / rho
        return torch.clamp(w - theta, min=0)

    def step(self) -> None:
        w = self.weights
        for _ in range(self.opt_steps):
            port_return = torch.einsum("bn,bn->b", w, self.mu)
            port_var = torch.einsum("bn,bnm,bm->b", w, self.cov, w)
            utility = port_return - self.risk_aversion * port_var
            grad = torch.autograd.grad(utility.sum(), w, retain_graph=False)[0]
            with torch.no_grad():
                w = self._project_to_simplex(w + 0.05 * grad)
            w.requires_grad_(True)
        self.weights = w


class BacktestingBenchmark(Benchmark):
    """
    Vectorized moving-average crossover backtest.

    Runs `batch_size` independent synthetic price series through a
    fast/slow moving-average crossover strategy simultaneously, using
    1D convolution for the rolling means so the whole batch executes as
    a handful of tensor ops instead of per-series Python loops.
    """

    name = "strategy-backtesting"

    def __init__(
        self,
        *args,
        num_days: int = 512,
        fast_window: int = 10,
        slow_window: int = 50,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.num_days = num_days
        self.fast_window = fast_window
        self.slow_window = slow_window

    def setup(self) -> None:
        torch.manual_seed(self.config.seed)
        device = self.device_info.device
        b, t = self.config.batch_size, self.num_days

        # Synthetic geometric-Brownian-motion-style price paths.
        daily_returns = torch.randn(b, 1, t, device=device) * 0.01
        log_prices = torch.cumsum(daily_returns, dim=2)
        self.prices = 100.0 * torch.exp(log_prices)  # (batch, 1, time)

        self._fast_kernel = torch.full(
            (1, 1, self.fast_window), 1.0 / self.fast_window, device=device
        )
        self._slow_kernel = torch.full(
            (1, 1, self.slow_window), 1.0 / self.slow_window, device=device
        )

    def step(self) -> None:
        prices = self.prices
        fast_ma = torch.nn.functional.conv1d(prices, self._fast_kernel, padding=self.fast_window - 1)
        slow_ma = torch.nn.functional.conv1d(prices, self._slow_kernel, padding=self.slow_window - 1)

        n = prices.shape[-1]
        fast_ma = fast_ma[..., :n]
        slow_ma = slow_ma[..., :n]

        # Long when fast MA > slow MA, flat otherwise; shift signal by 1 day
        # so today's decision only uses information available yesterday.
        signal = (fast_ma > slow_ma).float()
        signal = torch.roll(signal, shifts=1, dims=2)
        signal[..., 0] = 0.0

        daily_return = torch.diff(prices, dim=2) / prices[..., :-1]
        strategy_return = signal[..., 1:] * daily_return
        # Cumulative equity curve per series in the batch.
        self.equity_curve = torch.cumprod(1.0 + strategy_return, dim=2)
