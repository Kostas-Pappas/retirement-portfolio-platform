"""Many stock sleeves at once, week by week (step 5.8).

The daily ledger follows one portfolio exactly; this program follows thousands of them with the same
policy: an ETF book and a sleeve of N shares, brought back to target each quarter. Simplifications,
checked against the ledger for a portfolio of ETFs only:

* Prices are Friday closes. Orders are placed and filled at the close of the week of a list date.
* Fees come from the same schedule but are not rounded to the cent.
* All costs of a quarter are taken out of the ETF book.

Everything known at a list date is known at its orders; returns start in the week after.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from rpp.costs.ibkr import CostSchedule
from rpp.tax.model import TaxConfig

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
Ints = NDArray[np.int64]
Picks = NDArray[np.int32]  # (list dates, portfolios, companies held) -> column of the stock

MAX_REDRAWS = 1000


@dataclass(frozen=True)
class StockPanel:
    """Weekly returns of the companies and what is known about them at each list date."""

    ids: list[str]
    weeks: pd.DatetimeIndex  # Fridays
    ret: Floats  # (weeks, companies), after dividend tax; the overnight rate once a share has ended
    list_week: Ints  # position in ``weeks`` of each list date's orders
    ok: Bools  # (list dates, companies): may be bought
    keep: Bools  # still an index member with a price
    trades: Bools  # has a price
    size: Floats  # market value, EUR, the last one known
    unit_eur: Floats  # price of one share, EUR
    us: Bools  # (companies)
    foreign: Bools  # not in EUR
    tax_buy: Floats
    tax_sell: Floats
    live: Bools  # (weeks, companies): a real return, not cash after the end and not a total loss
    traded: Floats  # (list dates, companies): traded value of an average day, EUR


def build_panel(
    ret: pd.DataFrame, payouts: pd.DataFrame, listed: pd.DataFrame, tables: dict[str, pd.DataFrame],
    cash: pd.Series, usd_per_eur: pd.Series, costs: CostSchedule, tax: TaxConfig, greek_rate: float,
) -> StockPanel:  # fmt: skip
    """``ret`` and ``payouts``: weekly EUR returns and the part of them paid out; ``listed``: the
    output of ``eligible``; ``cash``: growth index of the overnight rate."""
    ids = sorted(set(listed.loc[listed["status"].eq("ok"), "id"]) & set(ret.columns))
    ret, payouts = ret[ids], payouts.reindex(index=ret.index, columns=ids).fillna(0.0)
    weeks = pd.DatetimeIndex(ret.index)
    ref = tables["reference"].set_index("id").reindex(ids)
    country = ref["cntry_of_risk"].fillna("").astype(str)
    # Withheld abroad; a Greek resident pays the rest up to the Greek rate.
    rate = np.array([max(tax.withholding_rate(c)[0], greek_rate) for c in country])

    r = ret.to_numpy(float)
    has = ~np.isnan(r)
    lost = r == -1.0
    when = np.arange(len(weeks))[:, None]
    first = np.where(has.any(0), has.argmax(0) - 1, len(weeks))  # the first price
    last = np.where(has & ~lost, when, -1).max(0)  # the last price
    priced = (when >= first) & (when <= last)
    net = r - payouts.to_numpy(float) * rate
    growth = cash.reindex(cash.index.union(weeks)).ffill().reindex(weeks)
    idle = (growth / growth.shift() - 1).fillna(0.0).to_numpy(float)
    net = np.where(lost, -1.0, np.where(has, net, idle[:, None]))

    dates = pd.DatetimeIndex(sorted(listed["list_date"].unique()))
    friday = dates + pd.to_timedelta((4 - dates.weekday) % 7, unit="D")
    inside = friday <= weeks[-1]
    dates, friday = dates[inside], friday[inside]
    at = weeks.get_indexer(friday)
    if (at < 0).any():
        raise ValueError("a list date is before the first return")

    def wide(rows: pd.DataFrame, value: pd.Series) -> pd.DataFrame:
        t = pd.DataFrame({"d": rows["list_date"], "id": rows["id"], "v": value})
        return t.pivot(index="d", columns="id", values="v").reindex(index=dates, columns=ids)

    member = wide(listed, pd.Series(1.0, index=listed.index)).notna().to_numpy()
    fine = wide(listed, listed["status"].eq("ok").astype(float)).fillna(0.0).to_numpy() > 0
    size = wide(listed, listed["market_cap_eur"]).ffill().to_numpy(float)

    ccy = ref["crncy"].fillna("EUR").str.upper()
    us = ccy.eq("USD").to_numpy()
    unit = np.ones((len(dates), len(ids)))
    w = tables["weekly"]
    w = w[w["id"].isin([i for i, u in zip(ids, us, strict=True) if u])]
    if len(w):  # fees are per share in the US only
        px = w.pivot(index="date", columns="id", values="px").sort_index()
        px = px.reindex(px.index.union(friday)).ffill().reindex(friday).reindex(columns=ids)
        fx = usd_per_eur.reindex(usd_per_eur.index.union(friday)).ffill().reindex(friday)
        unit = np.where(us, px.div(fx, axis=0).to_numpy(float), 1.0)

    def duty(side: str) -> Floats:
        return np.array([costs.transaction_taxes.get(c, {}).get(side, 0.0) for c in country])

    return StockPanel(
        ids, weeks, net, at, fine & priced[at], member & priced[at], priced[at], size, unit, us,
        ccy.ne("EUR").to_numpy(), duty("buy"), duty("sell"), has & ~lost,
        wide(listed, listed["traded_value_eur"]).to_numpy(float),
    )  # fmt: skip


def draw(
    p: StockPanel, first: int, sleeves: int, count: int, replaced_per_year: float,
    seed: list[int], by_size: bool = False,
) -> Picks:  # fmt: skip
    """The companies held from each list date on, from list date ``first``. No company twice."""
    rng = np.random.Generator(np.random.PCG64(seed))
    chance = 1.0 - np.exp(-replaced_per_year / 4.0)
    out = np.full((len(p.list_week) - first, sleeves, count), -1, dtype=np.int32)
    held = out[0].copy()
    for k in range(len(out)):
        q = first + k
        pool = np.flatnonzero(p.ok[q] & (p.size[q] > 0))
        if len(pool) < 2 * count:
            raise ValueError(f"only {len(pool)} companies to draw from at list date {q}")
        cum = np.cumsum(p.size[q, pool]) if by_size else np.arange(1.0, len(pool) + 1)
        go = (held < 0) | ~p.keep[q, held] | (rng.random(held.shape) < chance)
        for j in range(count):
            rows = np.flatnonzero(go[:, j])
            for _ in range(MAX_REDRAWS):
                if not len(rows):
                    break
                spot = np.searchsorted(cum, rng.random(len(rows)) * cum[-1], side="right")
                new = pool[np.minimum(spot, len(pool) - 1)]
                again = (held[rows] == new[:, None]).any(1)
                held[rows[~again], j] = new[~again]
                rows = rows[again]
            else:
                raise RuntimeError("no company left to draw")
        out[k] = held
    return out


def largest(p: StockPanel, first: int, count: int) -> Picks:
    """The largest companies at each list date, as one sleeve. A company keeps its place."""
    out = np.full((len(p.list_week) - first, 1, count), -1, dtype=np.int32)
    held = [-1] * count
    for k in range(len(out)):
        q = first + k
        size = np.where(p.ok[q], np.nan_to_num(p.size[q]), -1.0)
        top = [int(i) for i in np.argsort(-size, kind="stable")[:count]]
        new = [i for i in top if i not in held]
        held = [i if i in top else new.pop(0) for i in held]
        out[k, 0] = held
    return out


@dataclass(frozen=True)
class Costs:
    schedule: CostSchedule
    usd_per_eur: Floats  # per list date
    etf_half_spread: Floats  # per ETF, a fraction
    half_spread: float = 0.0
    conversion: float = 0.0
    multiplier: float = 1.0

    def _eu(self, value: Floats) -> Floats:
        f = self.schedule.stock_eu
        fee = np.clip(value * f.rate, f.min_per_order, f.max_per_order)
        fee = fee + np.maximum(value * f.exchange_fee_rate, f.exchange_fee_min)
        clearing = np.minimum(f.clearing_fixed + value * f.clearing_rate, f.clearing_max)
        return np.asarray(fee + clearing + f.regulatory_fixed)

    def _us(self, value: Floats, unit: Floats, fx: float, sell: bool) -> Floats:
        f = self.schedule.stock_us
        units, usd = value / unit, value * fx
        most = usd * f.max_pct_of_value
        fee = np.minimum(np.maximum(units * f.per_share, f.min_per_order), most)
        fee = fee + units * (f.clearing_per_share + f.cat_per_share + f.exchange_fee_per_share)
        if sell:
            fee = fee + usd * f.sec_fee_rate_on_sales + units * f.finra_taf_per_share_sold
        return np.asarray(fee / fx)

    def shares(self, p: StockPanel, q: int, at: Picks, value: Floats, sell: bool) -> Floats:
        """Cost in EUR of one order per entry (none where ``value`` is 0)."""
        us = self._us(value, p.unit_eur[q, at], float(self.usd_per_eur[q]), sell)
        fee = np.where(p.us[at], us, self._eu(value))
        rate = self.half_spread + self.conversion * p.foreign[at]
        rate = rate + (p.tax_sell if sell else p.tax_buy)[at]
        return np.where(value > 0, fee + value * rate, 0.0) * self.multiplier

    def etfs(self, value: Floats) -> Floats:
        fee = self._eu(value) + value * self.etf_half_spread
        return np.where(value > 0.01, fee, 0.0) * self.multiplier


@dataclass(frozen=True)
class Policy:
    sleeve: float  # share of the portfolio
    by_size: bool = False  # weights inside the sleeve: equal, or by market value
    drift: bool = False  # companies keep their drifted weights; only the sleeve is brought back
    min_trade_eur: float = 0.0


@dataclass
class Paths:
    """One column per portfolio."""

    weeks: pd.DatetimeIndex  # the first is the day of purchase
    wealth: Floats  # (weeks, portfolios), after costs
    sleeve_ret: Floats  # (weeks - 1, portfolios), the sleeve's weekly return before trading costs
    bought_eur: Floats  # shares bought after the start
    sleeve_cost_eur: Floats  # costs of trading shares, start included
    sleeve_mean_eur: Floats
    orders: Floats  # orders in shares after the start
    share_mean: Floats  # actual share of the sleeve in the portfolio, average over the weeks
    share_max: Floats
    # (periods, portfolios, ETFs + 3): EUR gained in each ETF, in the sleeve had it earned
    # ``market``, by the sleeve beyond that, and costs (negative). They add up to the change in
    # wealth over the period.
    gains: Floats


def simulate(
    p: StockPanel, first: int, picks: Picks | None, etf_ret: Floats, etf_weights: Floats,
    policy: Policy, costs: Costs, capital: float, shift: Floats | None = None,
    periods: Sequence[tuple[int, int]] = (), market: int = 0,
) -> Paths:  # fmt: skip
    """``etf_ret``: (weeks, ETFs) on the panel's weeks; ``etf_weights`` sum to 1 within the book.
    ``shift``: added to every company's return, one number per week from the start on.
    Without ``picks`` the portfolio is the ETF book alone. ``periods``: first and last week
    (positions in the panel) between which gains are split; ``market``: the ETF the sleeve is
    compared with."""
    start = int(p.list_week[first])
    end = len(p.weeks)
    n = 0 if picks is None else picks.shape[2]
    size = 1 if picks is None else picks.shape[1]
    weight = policy.sleeve if n else 0.0
    etf = np.zeros((size, len(etf_weights)))
    held = np.zeros((size, n))
    wealth = np.empty((end - start, size))
    sleeve_ret = np.zeros((end - start - 1, size))
    bought, spent, mean = np.zeros(size), np.zeros(size), np.zeros(size)
    orders, share_mean, share_max = np.zeros(size), np.zeros(size), np.zeros(size)
    gains = np.zeros((len(periods), size, len(etf_weights) + 3))
    quarter = {int(w): k for k, w in enumerate(p.list_week[first:])}
    at = np.zeros((size, n), dtype=np.int32)
    for t in range(start, end):
        i = t - start
        inside = [k for k, (a, b) in enumerate(periods) if a < t <= b]
        if t > start:
            for k in inside:
                gains[k, :, :-3] += etf * etf_ret[t]
            etf *= 1 + etf_ret[t]
            if n:
                r = p.ret[t][at]
                if shift is not None:
                    r = r + shift[i - 1]
                before = held.sum(1)
                held *= np.maximum(1 + r, 0.0)
                sleeve_ret[i - 1] = held.sum(1) / before - 1
                for k in inside:
                    gains[k, :, -3] += before * etf_ret[t, market]
                    gains[k, :, -2] += before * (sleeve_ret[i - 1] - etf_ret[t, market])
        total = capital if t == start else held.sum(1) + etf.sum(1)
        if t in quarter:
            q = first + quarter[t]
            cost = np.zeros(size)
            if picks is not None:
                now = picks[quarter[t]]
                fresh = np.ones_like(now, dtype=bool) if t == start else now != at
                goal = _goal(p, q, now, fresh, held, weight * total, policy)
                gone = np.where(fresh, held, np.maximum(held - goal, 0.0))
                come = np.where(fresh, goal, np.maximum(goal - held, 0.0))
                small = ~fresh & (gone + come < policy.min_trade_eur)
                gone, come = np.where(small, 0.0, gone), np.where(small, 0.0, come)
                if t > start:  # money from an ended share is cash already
                    selling = np.where(p.trades[q, at], gone, 0.0)
                    cost += costs.shares(p, q, at, selling, True).sum(1)
                    bought += come.sum(1)
                    orders += (selling > 0).sum(1) + (come > 0).sum(1)
                cost += costs.shares(p, q, now, come, False).sum(1)
                spent += cost
                held = held - gone + come
                at = now
            left = np.asarray(total - held.sum(1))
            aim = left[:, None] * etf_weights
            cost = cost + costs.etfs(np.abs(aim - etf)).sum(1)
            etf = (left - cost)[:, None] * etf_weights
            for k in inside:
                gains[k, :, -1] -= cost
        wealth[i] = held.sum(1) + etf.sum(1)
        mean += held.sum(1)
        share = held.sum(1) / wealth[i]
        share_mean += share / (end - start)
        share_max = np.maximum(share_max, share)
    return Paths(p.weeks[start:], wealth, sleeve_ret, bought, spent, mean / (end - start), orders,
                 share_mean, share_max, gains)  # fmt: skip


def _goal(
    p: StockPanel, q: int, now: Picks, fresh: Bools, held: Floats, sleeve: Any, policy: Policy
) -> Floats:
    """Target amount per company; ``sleeve`` is the EUR amount for all of them."""
    n = now.shape[1]
    amount = np.broadcast_to(np.asarray(sleeve, dtype=float), (len(now),))[:, None]
    if policy.by_size:
        size = p.size[q, now]
        return np.asarray(amount * size / size.sum(1, keepdims=True))
    even = np.broadcast_to(amount / n, now.shape)
    if not policy.drift or fresh.all():
        return even
    kept = np.where(fresh, 0.0, held)
    whole = kept.sum(1, keepdims=True)
    rest = amount - even[:, :1] * fresh.sum(1, keepdims=True)
    scale = np.divide(rest, whole, out=np.zeros_like(whole), where=whole > 0)
    return np.where(fresh, even, kept * scale)


def expected_quarters(p: StockPanel, first: int, replaced_per_year: float) -> Floats:
    """Expected return per quarter of an equally weighted random sleeve, without drawing one.

    Each place in a sleeve holds company i with a chance that only depends on the lists. (The rule
    that no company is held twice is left out; it matters little with over a thousand companies.)"""
    stay = np.exp(-replaced_per_year / 4.0)
    chance = np.zeros(len(p.ids))
    out = []
    ends = [*p.list_week[first + 1 :], len(p.weeks) - 1]
    for k, stop in enumerate(ends):
        q = first + k
        chance = chance * p.keep[q] * stay
        pool = p.ok[q] & (p.size[q] > 0)
        chance = chance + (1 - chance.sum()) * pool / pool.sum()
        block = p.ret[p.list_week[q] + 1 : stop + 1]
        out.append(float(chance @ np.prod(1 + block, axis=0)) - 1)
    return np.array(out)
