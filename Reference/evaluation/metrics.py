"""Metrics for scoring every strategy, the agent and the baselines alike. Owner: Eval.

Follows the Metrics section of the Reporting Protocol. All calculations use
daily values; yearly figures are for display only.

Conventions
-----------
- The environment produces daily *log* returns net of costs (``net_return``).
  Only simple returns can be averaged across assets, so every sleeve is first
  converted with R = exp(r) - 1.
- On flat days a sleeve earns the risk-free rate: R = exp(r) - 1 + (1 - pos) * rf.
  The environment's r contains no interest, so this is added here, not there.
- ``rf`` is a *daily* simple rate (see ``tbill_daily_rate``). The rate quoted at
  the close of day t applies to cash held from t to t+1, so it must be aligned
  with the return of day t+1 by the caller before it is passed in.
- Sharpe ratios are daily and use the sample standard deviation (ddof=1).
  Multiply by sqrt(252) only for display (``annualise_sharpe``).

Typical use
-----------
    sleeves = [sleeve_simple_returns(h["net_return"], h["position"], rf) for h in histories]
    port = portfolio_returns(sleeves)            # equal weight, rebalanced daily
    report = summary(port, rf, positions=..., costs=...,
                     sleeves=sleeves, sleeve_benchmarks=bh_sleeves)

``bh_sleeves`` lists, for each sleeve, buy and hold's simple returns on that
sleeve's own ETF (so with ETF x seed sleeves, each ETF's buy and hold appears
once per seed). Alpha is measured sleeve by sleeve and then averaged, as the
protocol's main claim requires (see ``portfolio_alpha``).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import stats

TRADING_DAYS = 252


def _arr(x, name="series"):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return a


def _rf_like(rf, n):
    """Broadcast a scalar risk-free rate, or check a series has the right length."""
    r = np.asarray(rf, dtype=float)
    if r.ndim == 0:
        return np.full(n, float(r))
    r = _arr(r, "rf")
    if r.size != n:
        raise ValueError(f"rf has {r.size} values but the returns have {n}")
    return r


# ---------------------------------------------------------------- conversions

def log_to_simple(log_returns):
    """R = exp(r) - 1, element by element."""
    return np.expm1(_arr(log_returns, "log_returns"))


def tbill_daily_rate(irx_percent):
    """Daily simple risk-free rate from the quoted 3-month T-bill yield.

    ^IRX is quoted in percent, so y = irx / 100, and the daily rate is
    (1 + y) ** (1 / 252) - 1.
    """
    y = np.asarray(irx_percent, dtype=float) / 100.0
    return (1.0 + y) ** (1.0 / TRADING_DAYS) - 1.0


def sleeve_simple_returns(net_log_returns, positions, rf=0.0):
    """One ETF's daily simple return, with interest on flat days.

    R = exp(r) - 1 + (1 - pos) * rf, where r is the environment's net log
    return and pos the position (0, 0.5 or 1) held over that day. With a half
    position, half the sleeve is in cash and earns half the risk-free rate;
    the environment's r already scales the market move by the position.
    """
    r = _arr(net_log_returns, "net_log_returns")
    pos = _arr(positions, "positions")
    if pos.size != r.size:
        raise ValueError(f"{pos.size} positions for {r.size} returns")
    if not np.all((pos == 0) | (pos == 0.5) | (pos == 1)):
        raise ValueError("positions must be 0 (flat), 0.5 (half) or 1 (long)")
    return np.expm1(r) + (1.0 - pos) * _rf_like(rf, r.size)


def portfolio_returns(sleeves):
    """Equal-weight portfolio of simple-return series, rebalanced daily.

    ``sleeves`` is a list of equal-length series (one per ETF, or per ETF and
    seed) or a 2-D array with one column per sleeve. Rebalancing is free, as
    the protocol assumes.
    """
    m = np.asarray(sleeves, dtype=float)
    if m.ndim == 1:
        return _arr(m, "sleeve")
    if isinstance(sleeves, (list, tuple)):
        m = m.T  # list of series -> one column each
    if not np.all(np.isfinite(m)):
        raise ValueError("sleeves contain NaN or infinite values")
    return m.mean(axis=1)


# ---------------------------------------------------------------- Sharpe ratio

def excess_returns(returns, rf=0.0):
    r = _arr(returns, "returns")
    return r - _rf_like(rf, r.size)


def sharpe_ratio(returns, rf=0.0):
    """Daily Sharpe ratio: mean(R - rf) / std(R - rf), sample std (ddof=1).

    Returns NaN when the excess returns do not vary (e.g. always flat earning
    exactly rf), since the ratio is undefined there.
    """
    ex = excess_returns(returns, rf)
    if ex.size < 2:
        raise ValueError("need at least two returns for a Sharpe ratio")
    sd = ex.std(ddof=1)
    if sd == 0 or not np.isfinite(sd) or sd < 1e-15 * max(1.0, abs(ex.mean())):
        return float("nan")
    return float(ex.mean() / sd)


def annualise_sharpe(daily_sharpe):
    """Display only: daily Sharpe x sqrt(252)."""
    return daily_sharpe * math.sqrt(TRADING_DAYS)


def skewness(returns):
    return float(stats.skew(_arr(returns), bias=False))


def kurtosis(returns):
    """Kurtosis, not excess (a normal distribution gives 3)."""
    return float(stats.kurtosis(_arr(returns), fisher=False, bias=False))


def sharpe_standard_error(sharpe, n, skew, kurt):
    """Standard error of a daily Sharpe ratio allowing for skew and fat tails.

    The same formula the Deflated Sharpe Ratio uses (Bailey and Lopez de Prado):
    sqrt((1 - skew * SR + (kurt - 1) / 4 * SR**2) / (n - 1)), kurt not excess.
    """
    if n < 2:
        raise ValueError("need at least two observations")
    v = (1.0 - skew * sharpe + (kurt - 1.0) / 4.0 * sharpe**2) / (n - 1)
    return math.sqrt(max(v, 0.0))


def sharpe_interval(returns, rf=0.0, level=0.95):
    """(low, high) interval on the daily Sharpe ratio, normal approximation."""
    ex = excess_returns(returns, rf)
    sr = sharpe_ratio(ex)
    se = sharpe_standard_error(sr, ex.size, skewness(ex), kurtosis(ex))
    z = stats.norm.ppf(0.5 + level / 2.0)
    return sr - z * se, sr + z * se


def lag1_autocorrelation(returns):
    """Correlation between each day's return and the next day's."""
    r = _arr(returns)
    if r.size < 3:
        raise ValueError("need at least three returns")
    a, b = r[:-1] - r[:-1].mean(), r[1:] - r[1:].mean()
    den = math.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


# ---------------------------------------------------------------- other measures

def annual_return(returns):
    """Geometric yearly return: prod(1 + R) ** (252 / n) - 1."""
    r = _arr(returns)
    return float(np.exp(np.log1p(r).sum() * TRADING_DAYS / r.size) - 1.0)


def annual_volatility(returns):
    """Sample std of daily simple returns x sqrt(252)."""
    r = _arr(returns)
    if r.size < 2:
        raise ValueError("need at least two returns")
    return float(r.std(ddof=1) * math.sqrt(TRADING_DAYS))


def wealth_path(returns):
    """Wealth after each day, starting from 1 (the start itself not included)."""
    return np.cumprod(1.0 + _arr(returns))


def max_drawdown(returns):
    """Largest fall in wealth from a previous peak, as a positive fraction.

    The starting wealth of 1 counts as a peak, so a loss on day one is a drawdown.
    """
    w = np.concatenate([[1.0], wealth_path(returns)])
    peaks = np.maximum.accumulate(w)
    return float(np.max(1.0 - w / peaks))


def position_changes(positions, start_position=0):
    """Total size of position changes; entering from the start position counts.

    Each change counts by its size, so 0 -> 1 is one trade, 0 -> 0.5 or
    0.5 -> 1 half a trade, and 1 -> 0 one trade. Returned as a float, since
    with half positions the total can be a half-integer.
    """
    pos = _arr(positions, "positions")
    return float(np.abs(np.diff(np.concatenate([[start_position], pos]))).sum())


def turnover(positions, start_position=0):
    """Position changes per year for one sleeve, each weighted by its size.

    The first entry counts (one for 0 -> 1, a half for 0 -> 0.5).
    """
    pos = _arr(positions, "positions")
    return position_changes(pos, start_position) * TRADING_DAYS / pos.size


def mean_turnover(position_sets, start_position=0):
    """Turnover averaged over sleeves (ETFs and seeds), as the protocol asks."""
    return float(np.mean([turnover(p, start_position) for p in position_sets]))


def exposure(positions):
    """Average position: the share of capital invested, averaged over days.

    With positions in {0, 1} this is the share of days invested; a half
    position counts as half a day invested.
    """
    return float(_arr(positions, "positions").mean())


def annual_costs(costs):
    """Costs paid per year, from the environment's per-day ``cost`` record.

    Costs are in log units, as the environment charges them; at the sizes
    involved (bps) this equals the simple-return cost to many decimals.
    """
    c = _arr(costs, "costs")
    return float(c.sum() * TRADING_DAYS / c.size)


# ---------------------------------------------------------------- versus buy and hold

def alpha_beta(returns, benchmark, rf=0.0):
    """OLS of one series' excess returns on the benchmark's excess returns.

    Returns (alpha, beta), alpha daily. For the protocol this is applied to one
    sleeve against buy and hold on its own ETF, over the whole out-of-sample
    record; ``portfolio_alpha`` then averages the sleeves.
    """
    y = excess_returns(returns, rf)
    x = excess_returns(benchmark, rf)
    if x.size != y.size:
        raise ValueError("strategy and benchmark must have the same length")
    xc = x - x.mean()
    sxx = (xc * xc).sum()
    if sxx == 0:
        raise ValueError("benchmark excess returns do not vary")
    beta = float((xc * (y - y.mean())).sum() / sxx)
    alpha = float(y.mean() - beta * x.mean())
    return alpha, beta


def alpha_series(returns, benchmark, rf=0.0):
    """Daily alpha series of one sleeve: excess return - beta x benchmark excess return.

    Its mean is the regression alpha.
    """
    _, beta = alpha_beta(returns, benchmark, rf)
    return excess_returns(returns, rf) - beta * excess_returns(benchmark, rf)


def alpha_sharpe(returns, benchmark, rf=0.0):
    """Daily Sharpe ratio of one sleeve's alpha series."""
    return sharpe_ratio(alpha_series(returns, benchmark, rf))


def _series_list(sleeves, name):
    """A list of sleeves, or a 2-D array with one column per sleeve, as a list of 1-D arrays."""
    if isinstance(sleeves, (list, tuple)):
        out = [_arr(s, name) for s in sleeves]
    else:
        m = np.asarray(sleeves, dtype=float)
        if m.ndim != 2:
            raise ValueError(f"{name} must be a list of series or a 2-D array with one column per sleeve")
        out = [_arr(m[:, j], name) for j in range(m.shape[1])]
    if not out:
        raise ValueError(f"{name} is empty")
    return out


def portfolio_alpha(sleeves, sleeve_benchmarks, rf=0.0):
    """Alpha over buy and hold, measured sleeve by sleeve (the protocol's main claim).

    ``sleeves`` are the strategy's per-sleeve simple returns (one per ETF, or per
    ETF and seed) and ``sleeve_benchmarks`` buy and hold's simple returns on each
    sleeve's own ETF, in the same order. Each sleeve gets its own beta; the
    configuration's alpha series is the equal-weight average of the sleeves'
    alpha series. A single beta against the equal-weight buy-and-hold portfolio
    is not used: it would count a lasting tilt between ETFs (say, always long
    one and flat another) as alpha.

    Returns (alpha, beta, series): alpha is the daily mean of the averaged
    series, beta the average of the sleeve betas, series the averaged series.
    """
    ys = _series_list(sleeves, "sleeves")
    xs = _series_list(sleeve_benchmarks, "sleeve_benchmarks")
    if len(ys) != len(xs):
        raise ValueError(f"{len(ys)} sleeves but {len(xs)} sleeve benchmarks")
    n = ys[0].size
    if any(y.size != n for y in ys) or any(x.size != n for x in xs):
        raise ValueError("every sleeve and sleeve benchmark must have the same length")
    betas, series = [], []
    for y, x in zip(ys, xs):
        _, beta = alpha_beta(y, x, rf)
        betas.append(beta)
        series.append(excess_returns(y, rf) - beta * excess_returns(x, rf))
    averaged = np.mean(series, axis=0)
    return float(averaged.mean()), float(np.mean(betas)), averaged


def portfolio_alpha_series(sleeves, sleeve_benchmarks, rf=0.0):
    """The averaged per-sleeve alpha series (see ``portfolio_alpha``). The main claim tests it."""
    return portfolio_alpha(sleeves, sleeve_benchmarks, rf)[2]


def portfolio_alpha_sharpe(sleeves, sleeve_benchmarks, rf=0.0):
    """Daily Sharpe ratio of the averaged per-sleeve alpha series (the main-claim measure)."""
    return sharpe_ratio(portfolio_alpha_series(sleeves, sleeve_benchmarks, rf))


# ---------------------------------------------------------------- one-stop summary

def summary(returns, rf=0.0, *, positions=None, costs=None, benchmark=None,
            sleeves=None, sleeve_benchmarks=None):
    """All protocol measures for one daily simple-return series, as a dict.

    ``positions`` is one position series or a list of them (one per sleeve);
    ``costs`` the per-day costs, summed over sleeves and divided by their
    number if given as a list. Sharpe ratios are daily. Fields that need
    missing inputs are left out.

    Alpha and beta: pass ``sleeves`` (the per-sleeve simple returns behind
    ``returns``) and ``sleeve_benchmarks`` (buy and hold on each sleeve's own
    ETF) to measure them sleeve by sleeve, as the protocol requires
    (``alpha_method`` = "per_sleeve"). ``benchmark`` alone, buy and hold's
    portfolio returns, still gives the old single-beta alpha, with a warning
    and ``alpha_method`` = "portfolio_beta": it is not the main-claim measure.
    """
    r = _arr(returns)
    ex = excess_returns(r, rf)
    sr = sharpe_ratio(ex)
    out = {
        "n_days": int(r.size),
        "sharpe_daily": sr,
        "sharpe_annualised_display": annualise_sharpe(sr),
        "annual_return": annual_return(r),
        "annual_volatility": annual_volatility(r),
        "max_drawdown": max_drawdown(r),
        "skewness": skewness(ex),
        "kurtosis": kurtosis(ex),
        "lag1_autocorrelation": lag1_autocorrelation(r),
    }
    if np.isfinite(sr):
        out["sharpe_ci95_low"], out["sharpe_ci95_high"] = sharpe_interval(ex)
    if positions is not None:
        sets = positions if np.ndim(positions) == 2 or isinstance(positions[0], (list, tuple, np.ndarray)) else [positions]
        out["turnover"] = mean_turnover(sets)
        out["exposure"] = float(np.mean([exposure(p) for p in sets]))
    if costs is not None:
        sets = costs if np.ndim(costs) == 2 or isinstance(costs[0], (list, tuple, np.ndarray)) else [costs]
        out["annual_costs"] = float(np.mean([annual_costs(c) for c in sets]))
    if (sleeves is None) != (sleeve_benchmarks is None):
        raise ValueError("pass sleeves and sleeve_benchmarks together")
    if sleeves is not None:
        if not np.allclose(portfolio_returns(_series_list(sleeves, "sleeves")), r, rtol=0, atol=1e-12):
            raise ValueError("returns must be the equal-weight average of sleeves")
        alpha, beta, series = portfolio_alpha(sleeves, sleeve_benchmarks, rf)
        out["alpha_daily"], out["beta"] = alpha, beta
        out["alpha_sharpe_daily"] = sharpe_ratio(series)
        out["alpha_method"] = "per_sleeve"
    elif benchmark is not None:
        warnings.warn(
            "alpha against the buy-and-hold portfolio uses one beta and is not the protocol's "
            "main-claim measure; pass sleeves and sleeve_benchmarks",
            stacklevel=2,
        )
        out["alpha_daily"], out["beta"] = alpha_beta(r, benchmark, rf)
        out["alpha_sharpe_daily"] = alpha_sharpe(r, benchmark, rf)
        out["alpha_method"] = "portfolio_beta"
    return out
