"""Deflated Sharpe Ratio (Bailey and Lopez de Prado, 2014), as fixed in the reporting protocol.

Every Sharpe ratio here is daily, never annualised. Kurtosis is not excess (normal = 3).

Protocol rules built in (Reporting Protocol, "Computing the Deflated Sharpe Ratio"):
  - N-hat = rho + (1 - rho) x M, with a negative rho set to 0, so N-hat never exceeds M.
  - Luck threshold SR0 = max(0, formula): it is never below zero.
  - V[SR] = max(variance across configurations, 1 / (T - 1)).
  - A series that does not vary gets Sharpe 0 for V[SR] and is left out of rho.
"""

import math

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(variance, n_trials):
    """Expected highest Sharpe ratio among ``n_trials`` independent tries with true Sharpe 0.

    sqrt(V) x ((1 - g) x Z^-1(1 - 1/N) + g x Z^-1(1 - 1/(N e))), g = Euler-Mascheroni.
    Not floored: it is negative for N below about 1.28. Use ``luck_threshold`` for SR0.
    """
    if variance < 0:
        raise ValueError("variance cannot be negative")
    if n_trials < 1:
        raise ValueError("the number of trials must be at least 1")
    if n_trials == 1:
        return -math.inf
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(variance) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def luck_threshold(variance, n_trials):
    """SR0 = max(0, expected_max_sharpe): never below zero (protocol rule)."""
    return max(0.0, expected_max_sharpe(variance, n_trials))


def probabilistic_sharpe(sharpe, threshold, n_obs, skew, kurt):
    """P(true Sharpe > threshold): Z((SR - SR0) sqrt(T - 1) / sqrt(1 - skew SR + (kurt - 1)/4 SR^2))."""
    if n_obs < 2:
        raise ValueError("need at least two observations")
    denom = 1.0 - skew * sharpe + (kurt - 1.0) / 4.0 * sharpe**2
    if denom <= 0:
        raise ValueError("the variance term is not positive; check skewness and kurtosis")
    return float(stats.norm.cdf((sharpe - threshold) * math.sqrt(n_obs - 1) / math.sqrt(denom)))


def deflated_sharpe(sharpe, n_obs, skew, kurt, variance, n_trials):
    """DSR = PSR at the luck threshold SR0 = max(0, expected_max_sharpe(variance, n_trials))."""
    return probabilistic_sharpe(sharpe, luck_threshold(variance, n_trials), n_obs, skew, kurt)


def effective_trials(rho, m):
    """N-hat = rho + (1 - rho) x M, with a negative rho set to 0 (so N-hat <= M)."""
    if m < 1:
        raise ValueError("M must be at least 1")
    rho = min(1.0, max(0.0, float(rho)))  # rounding can push a correlation a hair above 1
    return rho + (1.0 - rho) * m


def variance_with_floor(sharpes, n_obs):
    """V[SR] = max(variance of the Sharpe ratios (ddof=1), 1 / (T - 1)).

    With fewer than two Sharpe ratios there is no spread, so the floor is used.
    """
    floor = 1.0 / (n_obs - 1)
    s = np.asarray(sharpes, dtype=float)
    if s.size < 2:
        return floor
    return max(float(s.var(ddof=1)), floor)


def _varies(x):
    sd = np.std(x, ddof=1)
    return np.isfinite(sd) and sd > 1e-15 * max(1.0, abs(float(np.mean(x))))


def average_correlation(series):
    """Average pairwise correlation of the configurations' series, each pair on the dates it shares.

    ``series`` is {name: pandas Series indexed by date}. Series that do not vary are left
    out. Returns (rho, names used); rho is 0 with fewer than two usable series. The
    negative-rho rule is applied in ``effective_trials``, not here.
    """
    usable = {k: v.dropna() for k, v in series.items() if _varies(v.dropna().to_numpy())}
    names = sorted(usable)
    if len(names) < 2:
        return 0.0, names
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = usable[a].align(usable[b], join="inner")
            if len(x) < 3:
                raise ValueError(f"{a} and {b} share fewer than three dates")
            pairs.append(float(np.corrcoef(x.to_numpy(), y.to_numpy())[0, 1]))
    return float(np.mean(pairs)), names


def sharpe_for_spread(x):
    """Daily Sharpe for V[SR]: 0 for a series that does not vary (protocol rule)."""
    x = np.asarray(x, dtype=float)
    if not _varies(x):
        return 0.0
    return float(x.mean() / x.std(ddof=1))
