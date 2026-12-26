"""Portfolios on the simulated paths: rebalancing, costs, taxes and the figures to judge them by.

Holdings are followed month by month and brought back to target each quarter. Simplifications
against the ledger, fit for comparing policies over 20 years and not for a single account:

* costs are a share of the amount traded, not the IBKR schedule order by order;
* taxable gains use the average cost, in the year of the sale, and losses are not set off;
* the shares part is one line: the world index plus a gap of its own with the tracking error of step
  5.8, and the extra return under test.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rpp.simulation.assumptions import Floats

NDArrayInt = NDArray[np.int64]

QUARTER = 3
STOCKS = "stocks"


@dataclass(frozen=True)
class Plan:
    """Target weights at the start and at the end; in between a straight line over ``years``, or
    over the whole horizon. ``reserve``: cash is spent first; see ``spending.Holdings``."""

    id: str
    label: str
    group: str
    start: Mapping[str, float]
    end: Mapping[str, float] | None = None
    years: int | None = None
    reserve: float | None = None

    def __post_init__(self) -> None:
        for w in (self.start, self.end or self.start):
            if abs(sum(w.values()) - 1) > 1e-9 or min(w.values()) < 0:
                raise ValueError(f"{self.id}: weights must not be negative and must add up to 1")

    @property
    def names(self) -> list[str]:
        both = {**self.start, **(self.end or {})}
        return [k for k in both if self.start.get(k, 0) > 0 or (self.end or {}).get(k, 0) > 0]

    def weights(self, quarters: int) -> Floats:
        """(quarters + 1, assets), in the order of ``names``"""
        a = np.array([self.start.get(k, 0.0) for k in self.names])
        b = np.array([(self.end or self.start).get(k, 0.0) for k in self.names])
        way = np.linspace(0, 1, quarters + 1)
        if self.years is not None:
            way = np.minimum(np.arange(quarters + 1) / (4 * self.years), 1)
        out: Floats = a + (b - a) * way[:, None]
        return out


@dataclass(frozen=True)
class Charges:
    drag: Mapping[str, float]  # a year: dividend tax inside the fund or on the shares, fund cost
    trade: Mapping[str, float]  # share of the amount traded
    gains_tax: Mapping[str, float]
    later: tuple[int, Mapping[str, float]] | None = None  # other tax rates after so many months


def follow(plan: Plan, growth: Mapping[str, Floats], c: Charges) -> Floats:
    """Value at the end of each month of one euro invested: (paths, months + 1).

    Tax on gains not yet realised is taken off the value shown, as if all were sold that day.
    """
    names = plan.names
    g = np.stack([growth[k].T * (1 - c.drag[k]) ** (1 / 12) for k in names], axis=2)
    months, paths, n = g.shape
    trade = np.array([c.trade[k] for k in names])
    tax = np.array([c.gains_tax.get(k, 0.0) for k in names])
    taxed = tax.any() or (c.later is not None and any(c.later[1].values()))
    weights = plan.weights(months // QUARTER)
    out = np.empty((paths, months + 1), order="F")
    out[:, 0] = 1.0
    held: Floats = np.broadcast_to(weights[0] * (1 - trade), (paths, n)).copy()
    paid_for: Floats = np.broadcast_to(weights[0], (paths, n)).copy()
    for t in range(months):
        if c.later and t == c.later[0]:
            tax = np.array([c.later[1].get(k, 0.0) for k in names])
        held = held * g[t]
        total = held.sum(1)
        out[:, t + 1] = total
        if tax.any():
            out[:, t + 1] -= np.maximum(held - paid_for, 0) @ tax
        if (t + 1) % QUARTER or t + 1 == months:
            continue
        order = weights[(t + 1) // QUARTER] * total[:, None] - held
        cost = np.abs(order) @ trade
        if taxed:
            sold = np.maximum(-order, 0)
            part = np.divide(sold, held, out=np.zeros_like(sold), where=held > 0)
            cost = cost + np.maximum(sold - part * paid_for, 0) @ tax
            paid_for = paid_for * (1 - part) + np.maximum(order, 0)
        held = (held + order) * (1 - cost / total)[:, None]
    return out


def stock_growth(
    world: Floats, noise: Floats, alpha: float, tracking_error: float | Floats
) -> Floats:
    """The world index plus a gap of its own: no extra return on average except ``alpha``.

    ``tracking_error``: one figure, or one for each path as a column.
    """
    gap = np.maximum(tracking_error / np.sqrt(12) * noise, -0.9)
    out: Floats = world * (1 + gap) * (1 + alpha) ** (1 / 12)
    return out


def longest_below_peak(v: Floats) -> Floats:
    """Longest time in months below an earlier high, the end of the path included."""
    peak = np.maximum.accumulate(v, axis=1)
    run = np.zeros(len(v))
    most = np.zeros(len(v))
    for t in range(v.shape[1]):
        run = np.where(v[:, t] >= peak[:, t] * (1 - 1e-12), 0, run + 1)
        most = np.maximum(most, run)
    return most


def figures(
    value: Floats, prices: Floats, capital: float, years: Sequence[int]
) -> dict[str, Floats]:
    """One figure per path. Real: in euros of today."""
    level = np.concatenate([np.ones((len(prices), 1)), np.cumprod(prices, 1)], axis=1)
    real = capital * value / level
    out: dict[str, Floats] = {}
    for y in years:
        out[f"real_{y}"] = real[:, 12 * y]
    out["fall"] = (value / np.maximum.accumulate(value, axis=1) - 1).min(1)
    out["real_fall"] = (real / np.maximum.accumulate(real, axis=1) - 1).min(1)
    out["years_below_real_peak"] = longest_below_peak(real) / 12
    out["worst_real_year"] = (real[:, 12:] / real[:, :-12] - 1).min(1)
    if real.shape[1] > 120:
        out["worst_real_decade"] = ((real[:, 120:] / real[:, :-120]) ** 0.1 - 1).min(1)
    out["volatility"] = (value[:, 1:] / value[:, :-1] - 1).std(1, ddof=1) * np.sqrt(12)
    return out


def expected_shortfall(x: Floats, level: float = 0.05) -> float:
    """Average of the worst ``level`` of outcomes."""
    n = max(1, round(level * len(x)))
    return float(np.sort(x)[:n].mean())


def summary(f: Mapping[str, Floats], capital: float, years: Sequence[int]) -> dict[str, float]:
    out: dict[str, float] = {}
    for y in years:
        w = f[f"real_{y}"]
        for q in (5, 10, 50, 90):
            out[f"real_{y}_p{q}"] = float(np.percentile(w, q))
        out[f"real_{y}_worst5"] = expected_shortfall(w)
        out[f"real_{y}_loss"] = float((w < capital).mean())
    for k in ("fall", "real_fall", "worst_real_year", "worst_real_decade"):
        if k in f:
            out[f"{k}_p50"] = float(np.median(f[k]))
            out[f"{k}_p5"] = float(np.percentile(f[k], 5))
    out["years_below_real_peak_p50"] = float(np.median(f["years_below_real_peak"]))
    out["years_below_real_peak_p90"] = float(np.percentile(f["years_below_real_peak"], 90))
    out["volatility"] = float(np.median(f["volatility"]))
    return out


def quantile_draws(x: Floats, picks: NDArrayInt) -> Floats:
    """(draws, 2): median and 5th percentile of each redraw of the paths."""
    out: Floats = np.stack([np.percentile(x[p], (50, 5)) for p in picks])
    return out


def paired(a: Floats, b: Floats, picks: NDArrayInt, drawn: Floats) -> dict[str, float]:
    """Median and 5th percentile of ``a`` less those of ``b``, with 90% intervals over whole paths.

    ``picks``: (draws, paths) positions; the same path is taken for both, so common luck cancels.
    ``drawn``: ``quantile_draws`` of ``b``.
    """
    out = {}
    gap = quantile_draws(a, picks) - drawn
    for i, (name, q) in enumerate((("median", 50), ("p5", 5))):
        x = gap[:, i]
        out[f"{name}_gain"] = float(np.percentile(a, q) - np.percentile(b, q))
        out[f"{name}_gain_low"], out[f"{name}_gain_high"] = map(float, np.percentile(x, (5, 95)))
    return out
