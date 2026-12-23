"""Risk figures of a return series (step 5.6; architecture §4.3).

* Losses are positive numbers: a VaR of 2% means a loss of 2%.
* Sharpe and Sortino use the return above EUR cash (EONIA to 2019-09-30, then EUR STR).
* VaR and expected shortfall (CVaR) in three ways: ``historical`` (empirical quantile; mean of the
  returns at or below it), ``normal`` (mean and standard deviation), and ``cornish_fisher`` (normal
  corrected for skewness and excess kurtosis; its shortfall is the average of the corrected
  quantiles over the tail). Cornish-Fisher is not a valid quantile when skewness or kurtosis are
  too large: it is then reported as missing instead of a wrong number.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from rpp.analytics.performance import cagr, drawdowns, years

_N = NormalDist()
METHODS = ("historical", "normal", "cornish_fisher")


def periods_per_year(returns: pd.Series) -> float:
    return (len(returns) - 1) / years(returns.index)


def cash_returns(cash_index: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Cash return between consecutive ``days`` (0 on the first)."""
    c = cash_index.reindex(cash_index.index.union(days)).ffill().reindex(days)
    if c.isna().any():
        raise ValueError(f"no cash rate on or before {days[0].date()}")
    return c.pct_change().fillna(0.0)


def volatility(returns: pd.Series, ppy: float) -> float:
    return float(returns.std() * np.sqrt(ppy))


def downside_deviation(excess: pd.Series, ppy: float) -> float:
    return float(np.sqrt((np.minimum(excess, 0.0) ** 2).mean() * ppy))


def sharpe(excess: pd.Series, ppy: float) -> float:
    s = float(excess.std())
    return float(excess.mean() / s * np.sqrt(ppy)) if s > 0 else float("nan")


def sortino(excess: pd.Series, ppy: float) -> float:
    d = downside_deviation(excess, ppy)
    return float(excess.mean() * ppy / d) if d > 0 else float("nan")


def calmar(returns: pd.Series) -> float:
    dd = drawdowns(returns)
    return float(cagr(returns) / -dd[0].depth) if dd else float("nan")


def _cf_z(z: NDArray[np.float64] | float, skew: float, kurt: float) -> NDArray[np.float64]:
    z = np.asarray(z, dtype=float)
    return np.asarray(
        z + (z**2 - 1) * skew / 6 + (z**3 - 3 * z) * kurt / 24 - (2 * z**3 - 5 * z) * skew**2 / 36
    )


def _cf_valid(skew: float, kurt: float) -> bool:
    """The corrected quantile rises with probability everywhere (Maillard's domain)."""
    z = np.linspace(-6.0, 6.0, 2401)
    return bool((np.diff(_cf_z(z, skew, kurt)) > 0).all())


def var_cvar(returns: pd.Series, level: float, method: str) -> tuple[float, float]:
    """(VaR, CVaR) at ``level`` (0.95 or 0.99) as positive losses."""
    r = returns.dropna().to_numpy(dtype=float)
    a = 1.0 - level
    if method == "historical":
        q = float(np.quantile(r, a))
        return -q, -float(r[r <= q].mean())
    mu, sd = float(r.mean()), float(r.std(ddof=1))
    z = _N.inv_cdf(a)
    if method == "normal":
        return -(mu + sd * z), -(mu - sd * _N.pdf(z) / a)
    if method != "cornish_fisher":
        raise ValueError(f"method must be one of {METHODS}")
    x = (r - mu) / r.std()
    skew, kurt = float((x**3).mean()), float((x**4).mean() - 3.0)
    if not _cf_valid(skew, kurt):
        return float("nan"), float("nan")
    n = 4000  # midpoints of the tail's probabilities
    zs = np.array([_N.inv_cdf(a * (i + 0.5) / n) for i in range(n)])
    tail = float(_cf_z(zs, skew, kurt).mean())
    return -(mu + sd * float(_cf_z(z, skew, kurt))), -(mu + sd * tail)
