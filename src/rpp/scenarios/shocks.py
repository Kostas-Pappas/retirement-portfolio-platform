"""Hypothetical shocks to today's portfolio (E7, step 5.9): an end-point test.

Every position is revalued in full under the shock, and once more with one effect at a time (its
sensitivities). The two differ by the reported remainder. Bonds are revalued with duration and
convexity, which is approximate. A shock says nothing about the way there.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Floats = NDArray[np.float64]
SHARES = ("us", "europe", "japan", "other", "emerging")
CURRENCIES = ("USD", "JPY", "GBP", "emerging", "other")
CURVES = ("EUR", "USD")
EFFECTS = ("shares", "currencies", "rates")


@dataclass(frozen=True)
class Shock:
    id: str
    shares: Mapping[str, float] = field(default_factory=dict)  # local currency, by region
    currencies: Mapping[str, float] = field(default_factory=dict)  # value in EUR
    rates: Mapping[str, float] = field(default_factory=dict)  # points, all maturities alike
    inflation: float = 0.0
    giants: float = 0.0  # the largest companies, on top of ``shares``

    def __post_init__(self) -> None:
        for given, known in (
            (self.shares, SHARES),
            (self.currencies, CURRENCIES),
            (self.rates, CURVES),
        ):
            if set(given) - set(known):
                raise ValueError(f"{self.id}: unknown {sorted(set(given) - set(known))}")

    def inputs(self) -> pd.DataFrame:
        """Every factor with where its value comes from."""
        rows = [
            (kind, k, given.get(k, 0.0), k in given)
            for kind, given, known in (
                ("shares", self.shares, SHARES),
                ("currencies", self.currencies, CURRENCIES),
                ("rates", self.rates, CURVES),
            )
            for k in known
        ]
        rows.append(("inflation", "euro area", self.inflation, self.inflation != 0))
        rows.append(("shares", "largest companies", self.giants, self.giants != 0))
        df = pd.DataFrame(rows, columns=["factor", "name", "value", "set"])
        df["source"] = np.where(df.pop("set"), "set in the study file", "unchanged")
        df.insert(0, "shock", self.id)
        return df


@dataclass(frozen=True)
class Shares:
    """Holdings of shares. ``beta``: to the region's shock, INFERRED for single companies."""

    region: Sequence[str]
    currency: Sequence[str]  # EUR or one of CURRENCIES
    giant: NDArray[np.bool_]
    beta: Floats

    def _local(self, s: Shock) -> Floats:
        move = np.array([s.shares.get(r, 0.0) for r in self.region]) * self.beta
        return np.asarray(np.maximum(move + s.giants * self.giant, -1.0), dtype=np.float64)

    def _currency(self, s: Shock) -> Floats:
        return np.array([s.currencies.get(c, 0.0) for c in self.currency])

    def value(self, s: Shock) -> Floats:
        """Return in EUR of each holding."""
        return np.asarray((1 + self._local(s)) * (1 + self._currency(s)) - 1, dtype=np.float64)

    def effects(self, s: Shock) -> Floats:
        """(holdings, effects): each effect alone."""
        local, currency = self._local(s), self._currency(s)
        return np.column_stack([local, currency, np.zeros(len(local))])


@dataclass(frozen=True)
class Bond:
    curve: str
    duration: float
    convexity: float

    def value(self, s: Shock) -> float:
        dy = s.rates.get(self.curve, 0.0)
        return -self.duration * dy + 0.5 * self.convexity * dy * dy

    def effects(self, s: Shock) -> Floats:
        return np.array([0.0, 0.0, -self.duration * s.rates.get(self.curve, 0.0)])


def betas(ret: pd.DataFrame, market: pd.Series, min_weeks: int, to_one: float) -> pd.Series:
    """Weekly beta of each company to ``market``, moved ``to_one`` of the way to 1; 1 with fewer
    than ``min_weeks`` weeks."""
    m = market - market.mean()
    out = {}
    for c in ret.columns:
        r = ret[c].dropna()
        if len(r) < min_weeks:
            out[c] = 1.0
            continue
        x = m.reindex(r.index)
        x = x - x.mean()
        raw = float((r - r.mean()) @ x / (x @ x))
        out[c] = raw + to_one * (1 - raw)
    return pd.Series(out, dtype=float)
