"""Monthly paths of the markets, 20 years ahead (step 5.10; E8).

One dynamic, several kinds of surprises. Regional shares, gold and EUR/USD move by their expected
log return plus a surprise. Cash rates, bond yields and inflation are drawn back to a level, and
bond funds are repriced from their yields. The surprises come from

* ``gaussian``: normal, with the assumed correlations;
* ``fat``: a multivariate t with a capped scale, so that all markets have extreme months together
  and every moment of wealth is finite;
* ``regimes``: calm, recession and inflation shock, with their own volatility and correlations. On
  average they give the assumed ones. Expected returns are NOT lowered in a crisis;
* ``bootstrap``: blocks of our own months, all markets together, scaled to the assumed volatility.

One seed gives the same surprises for every case, so that cases and portfolios are compared on the
same paths.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from rpp.simulation.assumptions import (
    BONDS,
    FX,
    INFLATION,
    SHARES,
    Assumptions,
    Case,
    Floats,
    check_correlation,
    log_volatility,
)

Ints = NDArray[np.int64]
GAUSSIAN, FAT, REGIMES, BOOTSTRAP = "gaussian", "fat", "regimes", "bootstrap"
GRID = 200_001  # points for the scale of the t distribution


@dataclass(frozen=True)
class State:
    """A stressed state of the ``regimes`` method."""

    id: str
    share_of_time: float
    months: float  # average length
    volatility: float  # against the calm state
    shares: float  # correlation between regions
    stock_bond: float


@dataclass(frozen=True)
class Method:
    id: str
    label: str
    kind: str
    degrees: float = 5.0
    cap: float = 3.0  # largest scale, in multiples of the usual one
    block_months: float = 12.0
    states: tuple[State, ...] = ()


@dataclass(frozen=True)
class Surprises:
    """Unit-variance surprises: (paths, months, factors), and one more series for the cash rate."""

    factors: Floats
    cash: Floats
    averages: Floats  # (paths, 10): one draw a path for the uncertainty of the averages


@dataclass(frozen=True)
class Markets:
    """Growth of one euro over each month, (paths, months). ``prices``: of the price level."""

    growth: Mapping[str, Floats]
    prices: Floats
    rates: Mapping[str, Floats] = field(default_factory=dict)  # yearly, at the end of each month
    scale: Floats = field(default_factory=lambda: np.ones(1))  # of volatility, for each path


def for_case(m: Method, case: Case) -> Method:
    """A case with its own correlation of shares and bonds keeps it in the stressed states."""
    if case.stock_bond is None:
        return m
    return replace(m, states=tuple(replace(s, stock_bond=case.stock_bond) for s in m.states))


def _t_scale(rng: np.random.Generator, shape: tuple[int, ...], m: Method) -> Floats:
    """Random scale with mean square 1; capped, so all moments are finite."""
    raw = np.sqrt(m.degrees / rng.chisquare(m.degrees, shape))
    fixed = np.random.default_rng(0)
    big = np.minimum(np.sqrt(m.degrees / fixed.chisquare(m.degrees, GRID * 10)), m.cap)
    out: Floats = np.minimum(raw, m.cap) / np.sqrt(np.mean(big**2))
    return out


def state_correlations(
    corr: Floats, order: tuple[str, ...], states: tuple[State, ...]
) -> tuple[list[Floats], Floats]:
    """Correlation of the calm state and of each stressed one, and the volatility of all of them.

    The calm state is whatever makes the average covariance the assumed one.
    """
    at = {k: order.index(k) for k in (*SHARES, *BONDS)}
    pi = np.array([1 - sum(s.share_of_time for s in states), *(s.share_of_time for s in states)])
    mult = np.array([1.0, *(s.volatility for s in states)])
    calm = 1 / np.sqrt(pi @ mult**2)
    var = pi * (calm * mult) ** 2
    own = []
    for s in states:
        c = corr.copy()
        for i, a in enumerate(SHARES):
            for b in SHARES[i + 1 :]:
                c[at[a], at[b]] = c[at[b], at[a]] = s.shares
            for b in BONDS:
                c[at[a], at[b]] = c[at[b], at[a]] = s.stock_bond
        own.append(c)
    first = (corr - sum(v * c for v, c in zip(var[1:], own, strict=True))) / var[0]
    for c in (first, *own):
        check_correlation(c)
    return [first, *own], calm * mult


def _states(rng: np.random.Generator, paths: int, months: int, states: tuple[State, ...]) -> Ints:
    """State of each month: 0 is calm. Stressed states follow calm ones and return to it."""
    calm = 1 - sum(s.share_of_time for s in states)
    enter = np.array([s.share_of_time / s.months / calm for s in states])
    leave = np.array([0.0, *(1 / s.months for s in states)])
    pi = np.cumsum([calm, *(s.share_of_time for s in states)])
    now = np.searchsorted(pi, rng.random(paths) * pi[-1], side="right")
    u = rng.random((paths, months))
    out = np.empty((paths, months), dtype=np.int64)
    ladder = np.cumsum(enter)
    for t in range(months):
        out[:, t] = now
        go = np.searchsorted(ladder, u[:, t], side="right") + 1
        go[go > len(states)] = 0
        now = np.where(now == 0, go, np.where(u[:, t] < leave[now], 0, now))
    return out


def blocks(rng: np.random.Generator, n: int, paths: int, months: int, mean: float) -> Ints:
    """Stationary bootstrap: months in a row, a new start with probability 1 / mean."""
    out = np.empty((paths, months), dtype=np.int64)
    fresh = rng.random((paths, months)) < 1 / mean
    start = rng.integers(0, n, (paths, months))
    now = start[:, 0]
    for t in range(months):
        now = np.where(fresh[:, t] | (t == 0), start[:, t], (now + 1) % n)
        out[:, t] = now
    return out


def draw(
    m: Method, corr: Floats, order: tuple[str, ...], paths: int, months: int, seed: int,
    history: Floats | None = None,
) -> Surprises:  # fmt: skip
    """``history``: (months, factors), centred, volatility 1; needed by the bootstrap only."""
    streams = np.random.SeedSequence(seed).spawn(4)
    normal, kind, cash, once = (np.random.default_rng(s) for s in streams)
    k = len(order)
    if m.kind == BOOTSTRAP:
        if history is None or history.shape[1] != k:
            raise ValueError("the bootstrap needs a history with one column per factor")
        x = history[blocks(kind, len(history), paths, months, m.block_months)]
    else:
        z = normal.standard_normal((paths, months, k))
        if m.kind == REGIMES:
            corrs, vols = state_correlations(corr, order, m.states)
            at = _states(kind, paths, months, m.states)
            x = np.empty_like(z)
            for i, c in enumerate(corrs):
                x[at == i] = z[at == i] @ (np.linalg.cholesky(c).T * vols[i])
        else:
            x = z @ np.linalg.cholesky(corr).T
            if m.kind == FAT:
                x *= _t_scale(kind, (paths, months, 1), m)
            elif m.kind != GAUSSIAN:
                raise ValueError(f"unknown method {m.kind!r}")
    return Surprises(x, cash.standard_normal((paths, months)), once.standard_normal((paths, 10)))


def inflation_step(a: Assumptions, vol: float) -> tuple[float, float]:
    """Monthly persistence, and the surprise that gives 12-month rates the volatility ``vol``."""
    phi = 0.5 ** (1 / a.inflation_half_life)
    lag = np.abs(np.subtract.outer(np.arange(12), np.arange(12)))
    level = vol / np.sqrt(np.mean(phi**lag))
    return phi, float(level * np.sqrt(1 - phi**2))


def _level_for_average(target: float, now: float, years: float, half_life: float) -> float:
    """Level to be drawn to, so that the average over ``years`` is ``target``."""
    k = np.log(2) / half_life
    w = (1 - np.exp(-k * years)) / (k * years)
    return float((target - w * now) / (1 - w))


def simulate(
    a: Assumptions, case: Case, s: Surprises, *, uncertain: bool, lift: Mapping[str, Floats]
) -> Markets:
    """``lift``: yearly correction of each bond fund's return per month, from ``bond_lift``."""
    paths, months, _ = s.factors.shape
    at = {k: a.order.index(k) for k in a.order}
    sd = a.factor_volatility()
    u = a.uncertainty
    off: dict[str, Floats | float] = dict.fromkeys((*a.order, "cash"), 0.0)
    wide: Floats | float = 1.0
    if uncertain:
        z = s.averages
        for i, k in enumerate(SHARES):
            off[k] = (u["shares_common"] * z[:, 0] + u["shares_regional"] * z[:, 1 + i]) / 100
        off["emerging"] = off["emerging"] + u["emerging_extra"] * z[:, 8] / 100
        off |= dict.fromkeys(BONDS, u["bonds"] * z[:, 4] / 100)
        off["cash"] = u["cash"] * z[:, 4] / 100
        off["gold"] = u["gold"] * z[:, 5] / 100
        off[FX] = u["eurusd"] * z[:, 6] / 100
        off[INFLATION] = u["inflation"] * z[:, 7] / 100
        wide = np.exp(u["volatility"] * z[:, 9] - u["volatility"] ** 2 / 2)

    def column(x: Floats | float) -> Floats | float:
        return x[:, None] if isinstance(x, np.ndarray) else x

    def path(k: str, first: float, last: float) -> Floats:
        drift = np.log1p(a.schedule(first, last, months)) / 12
        vol = log_volatility(0.0, sd[k] * case.volatility) / np.sqrt(12)
        out: Floats = drift + column(off[k]) / 12 + column(wide) * vol * s.factors[:, :, at[k]]
        return out

    fx = path(FX, case.eurusd, a.long_run_eurusd)
    growth: dict[str, Floats] = {}
    for k in (*SHARES, "gold"):
        if k in a.in_dollars:
            first = (1 + case.first[k]) * (1 + case.eurusd) - 1
            last = (1 + case.long_run[k]) * (1 + a.long_run_eurusd) - 1
            growth[k] = np.exp(path(k, first, last) - fx)
        else:
            growth[k] = np.exp(path(k, case.first[k], case.long_run[k]))
    growth[FX] = np.exp(fx)

    # inflation: expected path plus a persistent surprise
    phi, step = inflation_step(a, sd[INFLATION] * case.volatility)
    shock = step * column(wide) * s.factors[:, :, at[INFLATION]]
    surprise = np.empty((paths, months))
    now: Floats = np.zeros(paths)
    for t in range(months):
        now = phi * now + shock[:, t]
        surprise[:, t] = now
    surprise += column(off[INFLATION])
    inflation = a.inflation_path(case, months) + surprise
    prices = np.exp(np.log1p(np.maximum(inflation, -0.5)) / 12)

    r = a.rates
    # cash: drawn to a level that gives the assumed average
    pull = 1 - 0.5 ** (1 / (12 * r.cash_half_life))
    first = _level_for_average(case.first["cash"], r.cash_now, a.first_years, r.cash_half_life)
    level = a.schedule(first, case.long_run["cash"], months)
    mix = r.cash_with_yields
    noise = -mix * s.factors[:, :, at["bonds_eur"]] + np.sqrt(1 - mix**2) * s.cash
    noise = noise * column(wide) * r.cash_volatility * case.volatility / np.sqrt(12)
    cash = np.empty((paths, months))
    rate: Floats = np.full(paths, r.cash_now)
    paid = np.empty((paths, months))
    for t in range(months):
        paid[:, t] = rate
        goal = level[t] + off["cash"] + r.cash_pass_through * surprise[:, t]
        rate = np.maximum(rate + pull * (goal - rate) + noise[:, t], r.cash_floor)
        cash[:, t] = rate
    growth["cash"] = 1 + paid / 12

    # bonds: yields are drawn to a level; the fund earns its yield and is repriced
    pull = 1 - 0.5 ** (1 / (12 * r.yield_half_life))
    rates = {"cash": cash, INFLATION: inflation}
    for k in BONDS:
        d, c = float(r.duration[k]), float(r.convexity[k])
        level = a.schedule(case.yield_level, case.long_run[k], months)
        move = -sd[k] * case.volatility / d / np.sqrt(12) * column(wide) * s.factors[:, :, at[k]]
        y: Floats = np.full(paths, float(r.start_yield[k]))
        ret, seen = np.empty((paths, months)), np.empty((paths, months))
        for t in range(months):
            goal = level[t] + off[k] + r.yield_pass_through * surprise[:, t]
            up = pull * (goal - y) + move[:, t]
            ret[:, t] = (y + lift[k][t]) / 12 - d * up + c / 2 * up**2
            y = y + up
            seen[:, t] = y
        growth[k] = np.maximum(1 + ret, 0.5)
        rates[k] = seen
    return Markets(growth, prices, rates, np.broadcast_to(case.volatility * wide, (paths,)))


def bond_lift(a: Assumptions, middle: Case, s: Surprises) -> dict[str, Floats]:
    """Yearly correction with which the bond funds earn the decided return in the middle case.

    Yields give roughly the right return by themselves. What is missing (convexity, roll-down, the
    difference between average and compound) is one constant for the first years and one for the
    end. The same correction is used in every case: there the return follows from the yields.
    """
    months = s.factors.shape[1]
    m = simulate(a, middle, s, uncertain=False, lift=dict.fromkeys(BONDS, np.zeros(months)))
    out = {}
    for k in BONDS:
        earned = np.log(m.growth[k]).mean(0) * 12
        first = float(np.log1p(middle.first[k]) - earned[: 12 * a.first_years].mean())
        last = float(np.log1p(middle.long_run[k]) - earned[12 * a.long_run_from :].mean())
        out[k] = a.schedule(first, last, months)
    return out


def basket(us: Floats, developed: Floats, share: float) -> Floats:
    """A world fund: bought at today's weights and left alone, like an index by size."""
    v = share * np.cumprod(us, 1) + (1 - share) * np.cumprod(developed, 1)
    out: Floats = v / np.concatenate([np.ones((len(v), 1)), v[:, :-1]], axis=1)
    return out
