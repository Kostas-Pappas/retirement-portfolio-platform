"""Spending from a portfolio on the simulated paths (step 5.11; E-09).

Money is paid out at the start of each month. Once a year the rule sets the spending of the year, in
euros of today; within the year it follows prices. The NEED is the part that must be paid. It is
never cut without saying so: what cannot be paid is counted as missed.

Simplifications: the price level of the month is known on the day; taxes and costs as in
``policies``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from rpp.simulation.assumptions import Floats
from rpp.simulation.policies import (
    QUARTER,
    Charges,
    NDArrayInt,
    Plan,
    expected_shortfall,
    follow,
    quantile_draws,
)

FIXED, PERCENT, GUARDRAILS = "fixed", "percent", "guardrails"
CUT = 0.99  # a year counts as cut below this part of the starting amount


@dataclass(frozen=True)
class Rule:
    """``fixed``: the starting amount in euros of today. ``percent``: the same part of the balance
    at each yearly review. ``guardrails``: the amount of last year, cut or raised by ``step`` when
    it is more than ``upper`` or less than ``lower`` times the starting part of the balance."""

    id: str
    label: str
    kind: str
    keeps_need: bool = False  # percent: never below the need while there is money
    average_years: int = 1  # percent: of the average balance of so many reviews
    upper: float = 1.2
    lower: float = 0.8
    step: float = 0.1

    def __post_init__(self) -> None:
        if self.kind not in (FIXED, PERCENT, GUARDRAILS):
            raise ValueError(f"{self.id}: unknown rule {self.kind!r}")


@dataclass(frozen=True)
class Budget:
    """A year, in euros of today. ``income``: other income (a pension) from a given year on."""

    start: float
    need: float
    income: float = 0.0
    income_from: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.need <= self.start:
            raise ValueError("the need must be a part of the starting amount")


@dataclass(frozen=True)
class Outcome:
    """In euros of today. ``wealth``: (paths, years + 1); the others (paths, years)."""

    wealth: Floats
    spent: Floats
    missed: Floats  # of the need


class Account(Protocol):
    def open(self, capital: float) -> None: ...
    def balance(self) -> Floats: ...
    def pay(self, t: int, amount: Floats) -> Floats: ...
    def step(self, t: int) -> None: ...


class Series:
    """Without gains tax, payments in proportion leave the mix alone: one growth series will do."""

    def __init__(self, plan: Plan, growth: Mapping[str, Floats], c: Charges) -> None:
        v = follow(plan, growth, c)
        self.growth: Floats = np.asfortranarray(v[:, 1:] / v[:, :-1])  # read month by month
        self.fee = selling_cost(plan, c, self.growth.shape[1])
        self.money: Floats = np.zeros(len(v))

    def open(self, capital: float) -> None:
        self.money = np.full(len(self.growth), capital)

    def balance(self) -> Floats:
        return self.money

    def pay(self, t: int, amount: Floats) -> Floats:
        got: Floats = np.minimum(amount, self.money * (1 - self.fee[t]))
        self.money = np.maximum(self.money - got / (1 - self.fee[t]), 0)
        return got

    def step(self, t: int) -> None:
        self.money = self.money * self.growth[:, t]


class Holdings:
    """Every holding on its own: for gains tax, and for a cash reserve that is used first.

    With ``reserve`` payments come from cash. Cash is filled up to its target only while the rest
    of the portfolio, payments aside, is no more than ``reserve`` below its highest value.
    """

    def __init__(self, plan: Plan, growth: Mapping[str, Floats], c: Charges) -> None:
        self.plan, self.c = plan, c
        names = plan.names
        self.g = np.stack([growth[k].T * (1 - c.drag[k]) ** (1 / 12) for k in names], axis=2)
        self.trade = np.array([c.trade[k] for k in names])
        self.months, self.paths, _ = self.g.shape
        self.weights = plan.weights(self.months // QUARTER)
        self.cash = np.array([k == "cash" for k in names])
        if plan.reserve is not None and not self.cash.any():
            raise ValueError(f"{plan.id}: a reserve needs cash")
        self.open(1.0)

    def open(self, capital: float) -> None:
        n = self.paths
        w = self.weights[0]
        self.tax = np.array([self.c.gains_tax.get(k, 0.0) for k in self.plan.names])
        self.held: Floats = np.tile(capital * w, (n, 1))
        self.paid_for: Floats = np.tile(capital * w, (n, 1))
        self.line: Floats = np.ones(n)  # growth of all but cash
        self.high: Floats = np.ones(n)

    def _gain(self) -> Floats:
        """Taxable part of each euro held."""
        gain = np.maximum(self.held - self.paid_for, 0)
        out: Floats = np.divide(gain, self.held, out=np.zeros_like(gain), where=self.held > 0)
        return out

    def balance(self) -> Floats:
        out: Floats = (self.held * (1 - self._gain() * self.tax)).sum(1)
        return out

    def pay(self, t: int, amount: Floats) -> Floats:
        worth = self.held * (1 - self.trade - self._gain() * self.tax)
        part = np.zeros_like(worth)
        left = amount
        groups = [self.cash, ~self.cash] if self.plan.reserve is not None else [self.cash >= 0]
        for g in groups:
            have = worth[:, g].sum(1)
            f = np.divide(left, have, out=np.ones_like(have), where=have > left)
            part[:, g] = f[:, None]
            left = left - f * have
            left = np.maximum(left, 0)
        self.held = self.held * (1 - part)
        self.paid_for = self.paid_for * (1 - part)
        out: Floats = amount - left
        return out

    def step(self, t: int) -> None:
        if self.c.later and t == self.c.later[0]:
            self.tax = np.array([self.c.later[1].get(k, 0.0) for k in self.plan.names])
        # Bought after the first payment
        before = self.held * (1 - self.trade) if t == 0 else self.held
        self.held = before * self.g[t]
        if self.plan.reserve is not None:
            rest = before[:, ~self.cash].sum(1)
            up = np.divide(self.held[:, ~self.cash].sum(1), rest, out=np.ones_like(rest),
                           where=rest > 0)  # fmt: skip
            self.line = self.line * up
            self.high = np.maximum(self.high, self.line)
        if (t + 1) % QUARTER == 0 and t + 1 < self.months:
            self._rebalance(self.weights[(t + 1) // QUARTER])

    def _rebalance(self, w: Floats) -> None:
        total = self.held.sum(1)
        want = w * total[:, None]
        if self.plan.reserve is not None:
            wait = self.line < (1 - self.plan.reserve) * self.high
            rest = self.held[:, ~self.cash].sum(1)
            alone = np.where(self.cash, self.held, w / w[~self.cash].sum() * rest[:, None])
            want = np.where(wait[:, None], alone, want)
        order = want - self.held
        sold = np.maximum(-order, 0)
        part = np.divide(sold, self.held, out=np.zeros_like(sold), where=self.held > 0)
        taxable = np.maximum(sold - part * self.paid_for, 0)
        cost = np.abs(order) @ self.trade + taxable @ self.tax
        self.paid_for = self.paid_for * (1 - part) + np.maximum(order, 0)
        share = np.divide(cost, total, out=np.zeros_like(total), where=total > 0)
        self.held = np.maximum(self.held + order, 0) * (1 - share)[:, None]


def selling_cost(plan: Plan, c: Charges, months: int) -> Floats:
    """Cost of selling one euro of the whole mix, for each month."""
    w = plan.weights(months // QUARTER) @ np.array([c.trade[k] for k in plan.names])
    out: Floats = w[np.arange(months) // QUARTER]
    return out


def account(plan: Plan, growth: Mapping[str, Floats], c: Charges) -> Account:
    rates = [c.gains_tax, *([c.later[1]] if c.later else [])]
    taxed = any(r.get(k, 0.0) for r in rates for k in plan.names)
    return (
        Holdings(plan, growth, c) if taxed or plan.reserve is not None else Series(plan, growth, c)
    )


def price_level(prices: Floats) -> Floats:
    """(paths, months + 1), 1 at the start. Months are next to each other in memory."""
    return np.asfortranarray(np.concatenate([np.ones((len(prices), 1)), np.cumprod(prices, 1)], 1))


def spend(
    acc: Account, level: Floats, rule: Rule, b: Budget, capital: float, years: int
) -> Outcome:
    acc.open(capital)
    paths = len(level)
    wealth, spent, missed = (np.zeros((paths, years + k)) for k in (1, 0, 0))
    amount: Floats = np.full(paths, b.start)
    part = b.start / capital
    for t in range(12 * years):
        y, prices = t // 12, level[:, t]
        other = b.income if y >= b.income_from else 0.0
        if t % 12 == 0:
            wealth[:, y] = acc.balance() / prices
            amount = _review(rule, b, part, wealth[:, : y + 1], amount, other)
        ask = np.maximum(amount - other, 0) / 12
        got = acc.pay(t, ask * prices) / prices
        spent[:, y] += got + other / 12
        short = b.need / 12 - got - other / 12
        missed[:, y] += np.where(short > 1e-9 * b.start, short, 0)
        acc.step(t)
    wealth[:, years] = acc.balance() / level[:, 12 * years]
    return Outcome(wealth, spent, missed)


def _review(
    r: Rule, b: Budget, part: float, wealth: Floats, amount: Floats, other: float
) -> Floats:
    """Spending of the coming year, other income included."""
    now = wealth[:, -1]
    out: Floats
    if r.kind == FIXED:
        return amount
    if r.kind == PERCENT:
        out = part * wealth[:, -r.average_years :].mean(1) + other
        return np.maximum(out, b.need) if r.keeps_need else out
    if wealth.shape[1] == 1:
        return amount
    drawn = np.maximum(amount - other, 0)
    out = np.where(drawn > r.upper * part * now, np.maximum(amount * (1 - r.step), b.need), amount)
    out = np.where(drawn < r.lower * part * now, amount * (1 + r.step), out)
    return out


# ---- figures --------------------------------------------------------------------------------
def longest_run(x: Floats) -> Floats:
    """Longest run of true values in each row."""
    run = np.zeros(len(x))
    most = np.zeros(len(x))
    for k in range(x.shape[1]):
        run = np.where(x[:, k] > 0, run + 1, 0)
        most = np.maximum(most, run)
    return most


def outcome_summary(o: Outcome, years: int, b: Budget, capital: float) -> dict[str, float]:
    missed, spent, end = o.missed[:, :years], o.spent[:, :years], o.wealth[:, years]
    lost = missed.sum(1)
    bad = lost > 0
    first = (missed[bad] > 0).argmax(1) + 1  # year
    cut = spent < CUT * b.start
    runs = longest_run(cut.astype(float))
    lowest = spent.min(1)
    cut_only = cut & (missed == 0)  # less than at the start, but the need is paid
    out = {
        "miss": float(bad.mean()),
        "missed_eur": float(lost.mean()),
        "missed_eur_if_missed": float(lost[bad].mean()) if bad.any() else 0.0,
        "missed_eur_worst5": -expected_shortfall(-lost),
        "first_miss_p50": float(np.median(first)) if bad.any() else np.nan,
        "below_start": float(cut.any(1).mean()),
        "years_below_start": float(cut.mean()),
        "cut_need_paid": float(cut_only.any(1).mean()),
        "years_cut_need_paid": float(cut_only.mean()),
        "years_missed": float((missed > 0).mean()),
        "longest_below_start_p50": float(np.median(runs)),
        "longest_below_start_p90": float(np.percentile(runs, 90)),
        "spent_p50": float(np.median(spent.mean(1))),
        "spent_p5": float(np.percentile(spent.mean(1), 5)),
        "lowest_year_p50": float(np.median(lowest)),
        "lowest_year_p5": float(np.percentile(lowest, 5)),
        "end_p50": float(np.median(end)),
        "end_p5": float(np.percentile(end, 5)),
        "end_worst5": expected_shortfall(end),
        "kept_all": float((end >= capital).mean()),
        "kept_half": float((end >= capital / 2).mean()),
    }
    return out


def paired_outcomes(a: Outcome, p0: Outcome, years: int, picks: NDArrayInt) -> dict[str, float]:
    """``a`` against ``p0`` on the same paths, with 90% intervals over whole paths. More is better
    in all three: fewer paths with a miss, fewer euros missed, more left at the 5th percentile."""
    la, lb = a.missed[:, :years].sum(1), p0.missed[:, :years].sum(1)
    out: dict[str, float] = {}
    for name, x in (("miss_gain", (lb > 0) * 1.0 - (la > 0)), ("missed_gain", lb - la)):
        out[name] = float(x.mean())
        low, high = np.percentile(x[picks].mean(1), (5, 95))
        out[f"{name}_low"], out[f"{name}_high"] = float(low), float(high)
    ea, eb = a.wealth[:, years], p0.wealth[:, years]
    gap = (quantile_draws(ea, picks) - quantile_draws(eb, picks))[:, 1]
    out["end_p5_gain"] = float(np.percentile(ea, 5) - np.percentile(eb, 5))
    low, high = np.percentile(gap, (5, 95))
    out["end_p5_gain_low"], out["end_p5_gain_high"] = float(low), float(high)
    return out


# ---- the target calculator, exact for a fixed real amount without gains tax ------------------
@dataclass(frozen=True)
class Prices:
    """What a path charges. ``of_euro``: capital needed today for one euro of today, paid at the
    start of each month; ``of_keeping``: for one euro of today at the end of each year."""

    of_euro: Floats  # (paths, months)
    of_keeping: Floats  # (paths, years + 1)

    def spending(self, after: int, years: int) -> Floats:
        """Capital for one euro a year, paid monthly for ``years`` years from year ``after`` on."""
        out: Floats = self.of_euro[:, 12 * after : 12 * (after + years)].sum(1) / 12
        return out


def path_prices(plan: Plan, growth: Mapping[str, Floats], c: Charges, level: Floats) -> Prices:
    v = follow(plan, growth, c)
    fee = selling_cost(plan, c, v.shape[1] - 1)
    return Prices(level[:, :-1] / v[:, :-1] / (1 - fee), level[:, ::12] / v[:, ::12])


def largest_spending(
    p: Prices, capital: float, after: int, years: int, keep: float = 0.0
) -> Floats:
    """Largest fixed real amount a year on each path that leaves ``keep`` of the capital, in euros
    of today, at the end. The amount that holds with 90% probability is its 10th percentile."""
    left = capital * (1 - keep * p.of_keeping[:, after + years])
    out: Floats = np.maximum(left, 0) / p.spending(after, years)
    return out


def payment_in(p: Prices, capital: float, amount: float, after: int, years: int) -> Floats:
    """Fixed real amount a year to pay in for the first ``after`` years, on each path."""
    # one euro paid in buys 1 / of_euro; the cost of buying is taken as the cost of selling
    out: Floats = np.maximum(amount * p.spending(after, years) - capital, 0) / p.spending(0, after)
    return out


def break_even(rate: float, years: int) -> float:
    """Constant real return a year at which the capital lasts exactly ``years`` years when ``rate``
    of it is paid out each year, monthly in advance. Arithmetic, not a forecast."""
    t = np.arange(12 * years) / 12
    low, high = -0.5, 1.0
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if rate / 12 * ((1 + mid) ** -t).sum() > 1 else (low, mid)
    return (low + high) / 2
