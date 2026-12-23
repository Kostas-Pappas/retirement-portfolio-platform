"""Performance of a NAV series: time- and money-weighted, rolling, drawdowns, real (step 5.6).

Conventions:

* Flows arrive at the end of the day (the backtest invests them at that day's close), so the day's
  return is ``(nav - flow) / previous nav - 1``. The first day's return is the cost of investing.
* Yearly figures use calendar time (days / 365.25); volatility uses the number of returns per year
  actually in the sample.
* Real value: divided by the euro-area HICP of the last month-end on or before the day, relative to
  that of the first day. The latest index is carried forward until the next one is published.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

YEAR_DAYS = 365.25


def twr_returns(nav: pd.Series, flows: pd.Series | None = None) -> pd.Series:
    """Daily time-weighted returns, the first one against the money first put in."""
    f = flows.reindex(nav.index).fillna(0.0) if flows is not None else pd.Series(0.0, nav.index)
    prev = nav.shift()
    r = (nav - f) / prev - 1.0
    r.iloc[0] = nav.iloc[0] / f.iloc[0] - 1.0 if f.iloc[0] > 0 else 0.0
    return r


def wealth_index(returns: pd.Series) -> pd.Series:
    return (1.0 + returns).cumprod()


def years(index: pd.Index) -> float:
    return float((index[-1] - index[0]).days / YEAR_DAYS)


def cagr(returns: pd.Series) -> float:
    return float((1.0 + returns).prod() ** (1.0 / years(returns.index)) - 1.0)


def money_weighted(nav_end: float, flows: pd.Series) -> float:
    """Yearly internal rate of return of the flows and the final value (bisection)."""
    f = flows[flows != 0]
    end = flows.index[-1]
    t = np.array([(end - d).days / YEAR_DAYS for d in f.index])
    a = f.to_numpy(dtype=float)

    def value(rate: float) -> float:
        return float((a * (1.0 + rate) ** t).sum() - nav_end)

    lo, hi = -0.99, 10.0
    if value(lo) * value(hi) > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        if value(lo) * value(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


@dataclass(frozen=True)
class Drawdown:
    depth: float  # negative
    peak: pd.Timestamp
    trough: pd.Timestamp
    recovered: pd.Timestamp | None  # None: still below the peak at the end
    days: int  # calendar days from the peak to the recovery (or the end)


def _curve(returns: pd.Series) -> pd.Series:
    """Wealth from a starting point of 1.0, placed the day before the first return."""
    w = wealth_index(returns)
    start = pd.Series([1.0], index=[returns.index[0] - pd.Timedelta(days=1)])
    return pd.concat([start, w])


def drawdown_series(returns: pd.Series) -> pd.Series:
    w = _curve(returns)
    return (w / w.cummax() - 1.0).iloc[1:]


def drawdowns(returns: pd.Series) -> list[Drawdown]:
    """Every drawdown, deepest first."""
    w = _curve(returns)
    top = w.cummax()
    under = w < top
    out = []
    for _, seg in w[under].groupby((~under).cumsum()[under]):
        before = w.index[w.index < seg.index[0]][-1]
        after = w.index[w.index > seg.index[-1]]
        back = pd.Timestamp(after[0]) if len(after) else None
        end = back if back is not None else w.index[-1]
        out.append(
            Drawdown(
                float(seg.min() / top[before] - 1.0), pd.Timestamp(before),
                pd.Timestamp(seg.idxmin()), back, int((end - before).days),
            )
        )  # fmt: skip
    return sorted(out, key=lambda d: d.depth)


def month_end(series: pd.Series) -> pd.Series:
    """Last value of each month, on its own last day. The last month may be incomplete."""
    s = series.dropna()
    last = pd.Series(s.index, index=s.index).groupby([s.index.year, s.index.month]).last()
    return s.loc[pd.DatetimeIndex(last.to_numpy())]


def monthly_returns(returns: pd.Series) -> pd.Series:
    """Returns between month-ends, from the starting value on."""
    w = _curve(returns)
    m = month_end(w.iloc[1:])
    return m / m.shift().fillna(1.0) - 1.0


def rolling(returns: pd.Series, window_years: int) -> pd.Series:
    """Yearly return over each window of ``window_years`` ending at a month-end."""
    m = month_end(_curve(returns))
    r = (m / m.shift(12 * window_years)) ** (1.0 / window_years) - 1.0
    return r.dropna()


def deflator(hicp: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Price level on each day relative to the first one, from a month-end HICP series."""
    h = hicp.dropna().sort_index()
    if h.empty or h.index[0] > days[0]:
        raise ValueError(f"no HICP on or before {days[0].date()}")
    p = h.reindex(h.index.union(days)).ffill().reindex(days)
    return p / float(p.iloc[0])


def real_returns(returns: pd.Series, hicp: pd.Series) -> pd.Series:
    d = deflator(hicp, pd.DatetimeIndex(returns.index))
    return (1.0 + returns) / (d / d.shift().fillna(1.0)) - 1.0


def window_return(returns: pd.Series, start: str, end: str) -> tuple[float, float] | None:
    """Return and worst drawdown between the closes of two days; None if not fully covered."""
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    if returns.index[0] > lo or returns.index[-1] < hi or hi <= lo:
        return None
    r = returns[(returns.index > lo) & (returns.index <= hi)]
    return float((1.0 + r).prod() - 1.0), float(drawdown_series(r).min())
