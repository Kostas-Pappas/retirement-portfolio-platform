"""Hypothetical paths (E7, step 5.9): the history with one thing changed.

Each case changes weekly returns or prices from the start of a period on. The size of a change is an
assumption and has no probability; everything not named stays as it happened.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from rpp.backtest.sleeves import Floats, StockPanel
from rpp.research.sleeves import Market

YEAR = 365.25 / 7  # weeks


@dataclass(frozen=True)
class PathCase:
    """One change to the history; fields left at None are not changed."""

    id: str
    years: float | None = None  # the whole period without it
    last: bool = False  # the last ``years``, not the first
    as_happened: bool = False  # change the history itself, not the zero-alpha reading of it
    real_share_growth: float | None = None
    inflation: float | None = None
    bonds: float | None = None
    crisis: str | None = None
    times: float = 1.0
    dollar: float | None = None
    emerging_part: float = 0.0
    giants: int | None = None
    lag: float = 0.0
    bond_correlation: float | None = None
    shared_own_risk: float | None = None
    own_risk_min_weeks: int = 26  # with fewer weeks on an index list: the median company's spread
    seed: int = 0
    draws: int = 1  # random paths, each with its own part of the portfolios


@dataclass(frozen=True)
class World:
    """Weekly returns of companies and ETFs and the price level, on the panel's weeks."""

    ret: Floats
    etf: Floats
    prices: Floats


def _standard(x: Floats) -> Floats:
    return np.asarray((x - x.mean(0)) / x.std(0, ddof=1))


def own_spread(
    p: StockPanel, ret: Floats, index: Floats, start: int, min_weeks: int
) -> tuple[Floats, Floats]:
    """Average and spread a week of each company against the index after week ``start``, over the
    weeks it was on an index list. Before joining and after leaving, prices can jump by a factor of
    100 (new shares after an insolvency), and nobody could hold the company. With fewer than
    ``min_weeks`` such weeks: no average, and the spread of the median company."""
    listed = np.zeros(ret.shape, dtype=bool)
    for q, (a, b) in enumerate(pairwise([*p.list_week, len(ret) - 1])):
        listed[a + 1 : b + 1] = p.keep[q]
    listed &= p.live
    own = np.where(listed, ret - index[:, None], np.nan)[start + 1 :]
    many = (~np.isnan(own)).sum(0) >= max(min_weeks, 2)
    if not many.any():
        raise ValueError(f"no company has {min_weeks} weeks on an index list")
    avg = np.zeros(own.shape[1])
    avg[many] = np.nanmean(own[:, many], axis=0)
    sd = np.empty(own.shape[1])
    sd[many] = np.nanstd(own[:, many], axis=0, ddof=1)
    sd[~many] = np.median(sd[many])
    return avg, sd


def change(
    case: PathCase, w: World, m: Market, start: int, stand_in: str, dollars: Floats,
    crises: Mapping[str, tuple[int, int]], emerging: str | None,
) -> World:  # fmt: skip
    """``w`` with the change of ``case`` applied from week ``start`` on. ``dollars``: dollar part of
    the world fund per week."""
    p = m.panel
    ret, etf, prices = w.ret.copy(), w.etf.copy(), w.prices.copy()
    n = len(ret)
    length = n - 1 - start
    if case.years is not None:
        length = min(length, round(case.years * YEAR))
    begin = n - 1 - length if case.last else start  # the week before the first changed one
    stop = begin + 1 + length
    on = slice(begin + 1, stop)
    world = m.blocks.index(stand_in)
    equity = [m.blocks.index(b) for b in m.equity]
    others = [i for i in range(len(m.blocks)) if i not in equity]
    live = p.live

    if case.real_share_growth is not None:
        t = n - 1 - start
        aim = np.log1p(case.real_share_growth) * t / YEAR + np.log(prices[-1] / prices[start])
        for i in equity:
            cut = np.exp((aim - np.log1p(etf[start + 1 :, i]).sum()) / t)
            etf[start + 1 :, i] = (1 + etf[start + 1 :, i]) * cut - 1
            if i == world:
                keep = live[start + 1 :]
                moved = (1 + ret[start + 1 :]) * cut - 1
                ret[start + 1 :] = np.where(keep, moved, ret[start + 1 :])
    if case.inflation is not None:
        steps = np.clip(np.arange(n) - begin, 0, length)
        prices = prices * (1 + case.inflation) ** (steps / YEAR)
    if case.bonds is not None:
        step = (1 + case.bonds) ** (1 / YEAR)
        for i in others:
            etf[on, i] = (1 + etf[on, i]) * step - 1
    if case.crisis is not None:
        a, b = crises[case.crisis]
        deep = slice(a + 1, b + 1)
        ret[deep] = np.where(live[deep], np.maximum(case.times * ret[deep], -1), ret[deep])
        etf[deep, equity] = np.maximum(case.times * etf[deep, equity], -1)
    if case.dollar is not None:
        f = (1 + case.dollar) ** (1 / YEAR) - 1
        hit = live[on] & p.us[None, :]
        ret[on] = np.where(hit, (1 + ret[on]) * (1 + f) - 1, ret[on])
        etf[on, world] = (1 + etf[on, world]) * (1 + f * dollars[on]) - 1
        if emerging is not None:
            i = m.blocks.index(emerging)
            etf[on, i] = (1 + etf[on, i]) * (1 + f * case.emerging_part) - 1
    if case.giants is not None:
        step = (1 + case.lag) ** (1 / YEAR) - 1.0
        ends = [*p.list_week, n - 1]
        for q, (a, b) in enumerate(pairwise(ends)):
            lo, hi = max(a, begin) + 1, min(b + 1, stop)
            if lo >= hi:
                continue
            size = np.where(p.ok[q], np.nan_to_num(p.size[q]), 0.0)
            top = np.argsort(-size, kind="stable")[: case.giants]
            lagging = (1 + ret[lo:hi, top]) * (1 + step) - 1
            ret[lo:hi, top] = np.where(live[lo:hi, top], lagging, ret[lo:hi, top])
            weight = float(size[top].sum()) / float(size.sum())
            etf[lo:hi, world] = (1 + etf[lo:hi, world]) * (1 + step * weight) - 1
    if case.bond_correlation is not None:
        rho = case.bond_correlation
        z = _standard(etf[start + 1 :, world])
        for i in others:
            old = etf[start + 1 :, i].copy()
            off = old - old.mean()
            rest = _standard(np.asarray(off - z * (z @ off) / (z @ z)))
            etf[start + 1 :, i] = old.mean() + old.std(ddof=1) * (
                rho * z + np.sqrt(1 - rho * rho) * rest
            )
    if case.shared_own_risk is not None:
        rho = case.shared_own_risk
        rng = np.random.Generator(np.random.PCG64(case.seed))
        z = np.sqrt(-2 * np.log1p(-rng.random(n - 1 - start)))
        z = z * np.cos(2 * np.pi * rng.random(n - 1 - start))  # standard normal
        idx = m.index[start + 1 :, None]
        own = np.where(live[start + 1 :], ret[start + 1 :] - idx, np.nan)
        avg, sd = own_spread(p, ret, m.index, start, case.own_risk_min_weeks)
        new = idx + avg + np.sqrt(1 - rho) * (own - avg) + np.sqrt(rho) * sd * z[:, None]
        ret[start + 1 :] = np.where(live[start + 1 :], np.maximum(new, -1), ret[start + 1 :])
    return World(ret, etf, prices)
