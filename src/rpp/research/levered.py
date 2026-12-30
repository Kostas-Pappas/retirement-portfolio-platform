"""Three levered strategies of PK (30 Dec 2026), held through rolled futures, a third each.

1. Volatility and moving average: long the Nasdaq-100 at 3x while short volatility is below long
   volatility and the short average is above the long one; otherwise flat.
2. QS RSI: buys the Nasdaq-100 at 3x after a weak close, sells on strength or after ten days.
3. Volatility edge (Zarattini, Mele and Aziz, 2025): short or long short-term VIX futures.

Every signal is known at the close of its day. ``lag=1`` trades at that same close and earns from
the next day on; ``lag=2`` trades a day later. The futures' settlement price stands for that close.
Since late October 2020 they settle at 16:00 New York, when the share market closes and before the
VIX does, so that exact price can no longer be had once the signal is final: trading minutes later,
or on an estimate made minutes before, is an approximation of ``lag=1``.
``lag=0`` would earn the day the signal was made from, and is refused.

The account holds euros. Gains and losses of the futures arrive in dollars and are converted at the
day's rate; the whole account earns the euro overnight rate, because margin is only a deposit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)
from pandas.tseries.offsets import CustomBusinessDay

TRADING_DAYS = 252
Variant = Literal["passive", "evrp", "dual", "dynamic"]


def _no_gaps(*series: pd.Series) -> None:
    """A series may start late, but a missing day inside it would quietly mean "flat" for as long
    as the longest average lasts."""
    for x in series:
        if x.loc[x.first_valid_index() :].isna().any() or x.isna().all():
            raise ValueError(f"{x.name or 'series'}: empty, or a day without a value inside it")


# ---- 1. volatility and moving average -------------------------------------------------------
@dataclass(frozen=True)
class VolMa:
    vol_short: int = 40
    vol_long: int = 252
    sma_short: int = 21
    sma_long: int = 180

    def __post_init__(self) -> None:
        if not 1 < self.vol_short < self.vol_long or not 0 < self.sma_short < self.sma_long:
            raise ValueError("each pair must be ordered short < long")


def realised_vol(close: pd.Series, days: int) -> pd.Series:
    """Yearly volatility of daily returns."""
    return close.pct_change(fill_method=None).rolling(days).std() * np.sqrt(TRADING_DAYS)


def vol_ma_signal(close: pd.Series, rule: VolMa | None = None) -> pd.Series:
    r = rule or VolMa()
    _no_gaps(close)
    calm = realised_vol(close, r.vol_short) < realised_vol(close, r.vol_long)
    rising = close.rolling(r.sma_short).mean() > close.rolling(r.sma_long).mean()
    return (calm & rising).astype(float)


# ---- 2. QS RSI ------------------------------------------------------------------------------
@dataclass(frozen=True)
class QsRsi:
    entry: float = 20.0
    exit: float = 60.0
    max_hold: int = 10
    trend_filter: int = 0  # days of the average the close must be above; 0: no filter

    def __post_init__(self) -> None:
        if not 0 <= self.entry < self.exit <= 100 or self.max_hold < 1 or self.trend_filter < 0:
            raise ValueError("entry must be below exit, both 0 to 100, and max_hold at least 1")


def _position(close: pd.Series, low: pd.Series, high: pd.Series) -> pd.Series:
    """Where the close lies between low and high, 0 to 100; the middle when they are equal."""
    span = high - low
    return ((close - low) / span.where(span > 0) * 100).where(span != 0, 50.0)


def rsi(close: pd.Series, days: int) -> pd.Series:
    """Wilder's relative strength index."""
    change = close.diff()
    up = change.clip(lower=0).ewm(alpha=1 / days, min_periods=days, adjust=False).mean()
    down = (-change.clip(upper=0)).ewm(alpha=1 / days, min_periods=days, adjust=False).mean()
    total = up + down
    return (100 * up / total.where(total > 0)).where(total != 0, 50.0)


def qs_rsi(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Mean of the 3-day RSI and the close's place in the day's and in the five days' range."""
    five = _position(close, low.rolling(5).min(), high.rolling(5).max())
    return (rsi(close, 3) + _position(close, low, high) + five) / 3


def qs_rsi_signal(
    high: pd.Series, low: pd.Series, close: pd.Series, rule: QsRsi | None = None
) -> pd.Series:
    r = rule or QsRsi()
    _no_gaps(high, low, close)
    score = qs_rsi(high, low, close).to_numpy()
    allowed = np.ones(len(close), dtype=bool)
    if r.trend_filter:
        allowed = (close > close.rolling(r.trend_filter).mean()).to_numpy()
    out = np.zeros(len(close))
    entered = -1
    for i, s in enumerate(score):
        if entered >= 0:
            if s > r.exit or i - entered >= r.max_hold:
                entered = -1
            else:
                out[i] = 1.0
        elif s < r.entry and allowed[i]:
            entered, out[i] = i, 1.0
    return pd.Series(out, close.index)


# ---- 3. volatility edge ---------------------------------------------------------------------
def vol_edge_target(
    vix: pd.Series, vix3m: pd.Series, spy: pd.Series, variant: Variant = "dynamic"
) -> pd.Series:
    """Part of the capital in short-term VIX futures: below zero is short, above zero long.

    The paper's cells for equality (VIX equal to VIX3M) are not given: they count as contango.
    """
    _no_gaps(vix, vix3m, spy)
    premium = vix - realised_vol(spy, 10) * 100 > 0
    backwardation = vix > vix3m
    size = vix / 100
    table: dict[str, tuple[Any, Any, Any, Any]] = {
        # contango and premium, contango without, backwardation without, backwardation and premium
        "passive": (-0.2, -0.2, -0.2, -0.2),
        "evrp": (-0.2, 0.0, 0.0, -0.2),
        "dual": (-0.2, -0.1, 0.2, 0.0),
        "dynamic": (-size, -0.5 * size, size, 0.0),
    }
    if variant not in table:
        raise ValueError(f"unknown variant {variant!r}")
    cells = [
        premium & ~backwardation,
        ~premium & ~backwardation,
        ~premium & backwardation,
        premium & backwardation,
    ]
    known = vix.notna() & vix3m.notna() & realised_vol(spy, 10).notna()
    picked = np.select([c.to_numpy() for c in cells], list(table[variant]), 0.0)
    return pd.Series(picked, vix.index, dtype=float).where(known, 0.0)


class _CboeCalendar(AbstractHolidayCalendar):  # type: ignore[misc]
    """Full-day holidays of the US share and VIX futures markets, without one-off closures."""

    rules: ClassVar[list[Holiday]] = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


CBOE_DAY = CustomBusinessDay(calendar=_CboeCalendar())


def vix_expiry(year: int, month: int) -> pd.Timestamp:
    """30 days before the third Friday of the next month; a day earlier when either is a holiday."""
    first = pd.Timestamp(year, month, 1) + pd.offsets.MonthBegin(1)
    friday = (
        first + pd.offsets.WeekOfMonth(week=2, weekday=4)
        if first.weekday() != 4
        else (first + pd.Timedelta(days=14))
    )
    if not CBOE_DAY.is_on_offset(friday):
        friday = friday - CBOE_DAY
    day = friday - pd.Timedelta(days=30)
    return day if CBOE_DAY.is_on_offset(day) else day - CBOE_DAY


def short_term_weights(
    days: pd.DatetimeIndex, expiries: Mapping[str, pd.Timestamp]
) -> pd.DataFrame:
    """Split between the first two contracts at each close, as in the S&P 500 VIX Short-Term
    Futures index: a little moves from the first to the second every day."""
    names = sorted(expiries, key=lambda n: expiries[n])
    ends = [expiries[n] for n in names]
    out = pd.DataFrame(0.0, index=days, columns=names)
    for t in days:
        following = t + CBOE_DAY
        k = next((i for i, e in enumerate(ends) if e > following), None)
        if k is None or k == 0 or k + 1 >= len(names):
            raise ValueError(f"{t.date()}: contracts before and after this day are needed")
        period = len(pd.date_range(ends[k - 1], ends[k], freq=CBOE_DAY, inclusive="left"))
        left = len(pd.date_range(following, ends[k], freq=CBOE_DAY, inclusive="left"))
        out.loc[t, names[k]] = left / period
        out.loc[t, names[k + 1]] = 1 - left / period
    return out


# ---- the account ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Future:
    multiplier: float
    cost_rate: float  # of the traded value, one way: half the spread and slippage
    fee: float = 0.0  # per contract, one way, in the future's currency


@dataclass(frozen=True)
class Run:
    nav: pd.Series
    exposure: pd.Series  # signed value of the futures as a part of the account, after the close
    costs: float  # sum of the yearly costs is ``costs / years``: part of the account
    changes: int  # days on which the target, not the price, moved the position

    @property
    def returns(self) -> pd.Series:
        """Daily returns; nothing more is earned or lost after the account is wiped out."""
        before = self.nav.shift().iloc[1:]
        return (self.nav.iloc[1:] / before.where(before > 0) - 1).fillna(0.0)


def _whole_contracts(wanted: NDArray[np.float64]) -> NDArray[np.float64]:
    """The nearest whole number in all, shared by the contracts as closely as possible."""
    total, sign = round(abs(wanted.sum())), np.sign(wanted.sum())
    size = np.abs(wanted)
    if total == 0:
        return np.zeros_like(wanted)
    share = size / size.sum() * total
    out = np.floor(share + 1e-9)
    missing = round(total - out.sum())
    out[np.argsort(out - share, kind="stable")[:missing]] += 1
    return np.asarray(out * sign)


def run_futures(
    target: pd.Series,
    prices: pd.DataFrame,
    split: pd.DataFrame,
    future: Future,
    cash: pd.Series,
    fx: pd.Series,
    *,
    capital: float = 1.0,
    lag: int = 1,
    band: float = 0.0,
    whole: bool = False,
    stop_ratio: pd.Series | None = None,
) -> Run:
    """Hold ``target`` times the account in the contracts named by ``split``.

    ``prices``: one column per contract, so a roll sells one contract and buys another at its own
    price. ``split``: each contract's part of the NUMBER of contracts held after the close
    (rows sum to one), as the S&P 500 VIX futures indices count it.
    ``cash``: the account's return on each day. ``fx``: euros per unit of the futures' currency.
    ``band``: the size changes only when it is off by more than this part of the account; rolls
    always happen. ``stop_ratio``: on a day with a value, the position is closed during the day at
    that ratio to the previous close.
    """
    if lag < 1:
        raise ValueError("lag 0 would earn the day the signal was made from")
    if stop_ratio is not None and lag != 1:
        raise ValueError("stops are worked out for lag 1 only")
    days = target.index
    want = target.shift(lag - 1).fillna(0.0).to_numpy()
    p = prices.reindex(days)[split.columns].to_numpy(dtype=float)
    parts = split.reindex(days).to_numpy(dtype=float)
    rate = cash.reindex(days).to_numpy(dtype=float)
    euro = fx.reindex(days).to_numpy(dtype=float)
    stops = None if stop_ratio is None else stop_ratio.reindex(days).to_numpy(dtype=float)
    if not all(np.isfinite(x).all() for x in (euro, parts, rate)):
        raise ValueError("a day without an exchange rate, an interest rate or a contract")
    nav = np.empty(len(days))
    exposure = np.zeros(len(days))
    held = np.zeros(p.shape[1])
    account, costs, changes, last_want = float(capital), 0.0, 0, 0.0

    def charge(amount: NDArray[np.float64], at: NDArray[np.float64], rate_: float) -> float:
        traded = np.abs(amount)
        value = np.where(traded > 0, traded * at * future.multiplier, 0.0).sum()
        return float((value * future.cost_rate + traded.sum() * future.fee) * rate_)

    for i in range(len(days)):
        if i:
            move = p[i] - p[i - 1]
            out = stops is not None and np.isfinite(stops[i]) and held.any()
            if out and stops is not None:
                move = p[i - 1] * (stops[i] - 1)
            live = held != 0
            if not np.isfinite(move[live]).all():
                raise ValueError(f"{days[i].date()}: no price for a contract that is held")
            gain = float((held[live] * move[live]).sum()) * future.multiplier * euro[i]
            before = account
            account += gain + before * rate[i]
            if out:
                cost = charge(held, p[i - 1], euro[i])
                account, costs, held = account - cost, costs + cost / before, held * 0.0
        if account <= 0:
            nav[i:] = 0.0
            break
        unit = np.where(np.isfinite(p[i]), p[i], 0.0) * future.multiplier * euro[i]
        now = float((held * unit).sum()) / account
        size = want[i]
        same = np.sign(size) == np.sign(now)
        if same and abs(size - now) <= band:
            size = now
        if (unit[parts[i] != 0] <= 0).any() and size != 0:
            raise ValueError(f"{days[i].date()}: no price for a contract to buy")
        basket = float((parts[i] * unit).sum())
        new = parts[i] * (size * account / basket) if size != 0 else np.zeros_like(held)
        if whole:
            new = _whole_contracts(new)
        cost = charge(new - held, np.nan_to_num(p[i]), euro[i])
        costs += cost / account
        account -= cost
        changes += int(np.sign(want[i]) != np.sign(last_want))
        held, last_want = new, want[i]
        nav[i] = account
        exposure[i] = float((held * unit).sum()) / account
    return Run(pd.Series(nav, days), pd.Series(exposure, days), costs, changes)


def stop_exits(
    signal: pd.Series,
    open_: pd.Series,
    low: pd.Series,
    close: pd.Series,
    *,
    threshold: float,
    leverage: float,
    since: Literal["entry", "previous close"] = "entry",
    reentry: Literal["fresh signal", "next bar"] = "fresh signal",
) -> tuple[pd.Series, pd.Series]:
    """Long signals with an intraday stop, traded at the close of the signal's day (``lag=1``).

    ``threshold`` is a loss of the levered position: at 3x, 5% is a fall of 1.67% in the index.
    Returns the signal after stops and, on days a stop fires, the exit as a ratio to the previous
    close. A day that opens below the stop is left at the open.
    """
    s, o, lo, c = (x.to_numpy(dtype=float) for x in (signal, open_, low, close))
    if not np.isfinite(np.column_stack([o, lo, c])[s > 0]).all():
        raise ValueError("a day without an open, low or close while the signal is long")
    out, exits = np.zeros(len(s)), np.full(len(s), np.nan)
    entry, waiting = np.nan, False
    for i in range(len(s)):
        if i and out[i - 1] > 0:
            level = (entry if since == "entry" else c[i - 1]) * (1 - threshold / leverage)
            if lo[i] <= level:
                exits[i] = min(o[i], level) / c[i - 1]
                waiting = reentry == "fresh signal"
                entry = np.nan
        if s[i] <= 0:
            waiting, entry = False, np.nan
        elif not waiting:
            out[i] = s[i]
            if np.isnan(entry):
                entry = c[i]
    return pd.Series(out, signal.index), pd.Series(exits, signal.index)


def equal_weight(returns: pd.DataFrame, reset: str = "QE") -> pd.Series:
    """Daily return of the strategies in equal parts, put back to equal at each period's end."""
    if returns.isna().any().any():
        raise ValueError("every strategy needs a return on every day")
    period = returns.index.to_period(reset.removesuffix("E"))
    paths = (1 + returns).groupby(period).cumprod()
    level = paths.mean(axis=1)
    return level / level.groupby(period).shift().fillna(1.0) - 1


def trades(
    signal: pd.Series, close: pd.Series, stop_ratio: pd.Series | None = None
) -> pd.DataFrame:
    """Finished long trades: entry and exit at the closes of the days the signal changed, or at the
    stop (``stop_ratio`` of :func:`stop_exits`). A trade still open at the end is left out."""
    c = close.reindex(signal.index).to_numpy(dtype=float)
    on = signal.to_numpy() > 0
    stop = np.full(len(on), np.nan)
    if stop_ratio is not None:
        stop = stop_ratio.reindex(signal.index).to_numpy(dtype=float)
    rows, start = [], -1
    for i in range(len(on)):
        if start >= 0 and (np.isfinite(stop[i]) or not on[i]):
            left = stop[i] * c[i - 1] if np.isfinite(stop[i]) else c[i]
            rows.append((signal.index[start], signal.index[i], left / c[start] - 1))
            start = -1
        if start < 0 and on[i]:
            start = i
    return pd.DataFrame(rows, columns=["entered", "left", "return"])
