"""Statistical significance tooling for backtest results.

Three things every honest backtest needs:
  • A confidence interval on Sharpe (it's a noisy point estimate).
  • A deflation that accounts for how many strategies you tried before
    landing on this one (multiple comparisons inflate the headline Sharpe).
  • A formal test that the alpha is real vs noise (bootstrap-based,
    no normality assumption).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def _annualize(periods_per_year: float) -> float:
    return float(np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, periods_per_year: float = 252.0, rf: float = 0.0) -> float:
    r = returns.dropna()
    sd = float(r.std(ddof=0))
    if len(r) < 2 or sd < 1e-12:
        return 0.0
    excess = r - rf / periods_per_year
    return float(excess.mean() / sd * _annualize(periods_per_year))


@dataclass
class SharpeCI:
    point: float
    lo: float
    hi: float
    confidence: float


def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    periods_per_year: float = 252.0,
    seed: int = 42,
) -> SharpeCI:
    """Stationary block-bootstrap Sharpe CI.

    For serially-correlated return streams, naive iid resampling underestimates
    variance. We use a simple block resample (block_len ≈ sqrt(T)) which is
    robust to mild autocorrelation without needing a fitted model.
    """
    r = returns.dropna().to_numpy()
    n = len(r)
    if n < 30:
        return SharpeCI(point=0.0, lo=0.0, hi=0.0, confidence=confidence)

    block_len = max(2, int(np.sqrt(n)))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        starts = rng.integers(0, n - block_len + 1, size=int(np.ceil(n / block_len)))
        sample = np.concatenate([r[s:s + block_len] for s in starts])[:n]
        sd = sample.std(ddof=0)
        boots[i] = (sample.mean() / sd) * _annualize(periods_per_year) if sd > 0 else 0.0

    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    return SharpeCI(point=sharpe(returns, periods_per_year), lo=float(lo), hi=float(hi), confidence=confidence)


def deflated_sharpe(
    observed_sharpe: float,
    n_trials: int,
    n_observations: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """Probabilistic Sharpe Ratio adjusted for selection bias.

    Implements Bailey & López de Prado's Deflated Sharpe Ratio (2014). Given
    that you searched `n_trials` strategies and picked the best one with
    observed Sharpe `observed_sharpe`, this returns the probability that the
    strategy's *true* Sharpe is positive.

    A DSR ≥ 0.95 is the usual bar for "this is unlikely to be backtest luck."
    """
    if n_observations < 30 or n_trials < 1:
        return 0.0

    # Expected max Sharpe under H0 (zero true SR for all trials)
    emc = 0.5772156649  # Euler-Mascheroni
    e_max_sr = (
        (1 - emc) * stats.norm.ppf(1 - 1 / n_trials)
        + emc * stats.norm.ppf(1 - 1 / (n_trials * np.e))
    )

    # Variance of the SR estimator (Mertens 2002 adjustment for skew/kurt)
    sr_std = np.sqrt(
        (1 - skew * observed_sharpe + (kurt - 1) / 4 * observed_sharpe**2)
        / (n_observations - 1)
    )

    z = (observed_sharpe - e_max_sr) / sr_std if sr_std > 0 else 0.0
    return float(stats.norm.cdf(z))


@dataclass
class WhitesRCResult:
    statistic: float
    p_value: float
    n_bootstrap: int


def whites_reality_check(
    strategy_returns: pd.Series | np.ndarray,
    benchmark_returns: pd.Series | np.ndarray | float = 0.0,
    n_bootstrap: int = 2000,
    block_len: int | None = None,
    seed: int = 42,
) -> WhitesRCResult:
    """White's Reality Check (2000) for "is alpha > benchmark statistically?"

    H0: mean(strategy - benchmark) ≤ 0.
    Stationary block-bootstrap of the difference series produces an empirical
    null distribution. The returned `p_value` is one-sided: small p → reject
    H0, alpha is real.

    Compared to a paired t-test: makes no normality assumption and handles
    serial correlation. Compared to SPA (Hansen 2005): single-strategy only;
    use SPA when comparing K strategies simultaneously.
    """
    s = np.asarray(strategy_returns, dtype=float)
    if isinstance(benchmark_returns, (int, float)):
        b = np.full_like(s, float(benchmark_returns))
    else:
        b = np.asarray(benchmark_returns, dtype=float)
    if len(s) != len(b):
        raise ValueError("strategy and benchmark returns must align")
    d = s - b
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 20:
        return WhitesRCResult(statistic=0.0, p_value=1.0, n_bootstrap=n_bootstrap)

    block_len = block_len or max(2, int(np.sqrt(n)))
    rng = np.random.default_rng(seed)

    observed = float(np.sqrt(n) * d.mean())
    centered = d - d.mean()  # impose H0
    null_stats = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        starts = rng.integers(0, n - block_len + 1, size=int(np.ceil(n / block_len)))
        sample = np.concatenate([centered[s:s + block_len] for s in starts])[:n]
        null_stats[i] = np.sqrt(n) * sample.mean()
    p_value = float((null_stats >= observed).mean())
    return WhitesRCResult(statistic=observed, p_value=p_value, n_bootstrap=n_bootstrap)
