"""Capital-market assumptions and what follows from them (step 5.10; Phase 2 §5.1, M2-06).

The YAML file holds what was decided: compound returns, volatilities in EUR, correlations. This
module derives the rest in one place, so that no other module converts returns again:

* log drift ``ln(1 + g)`` and the average simple return that belongs to it;
* the dollar volatility of dollar assets, solved so that the stated EUR volatility comes out;
* the correlation matrix in EUR, and its validity (symmetric, positive definite);
* the volatility and compound return of a mix that is rebalanced to fixed weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

Floats = NDArray[np.float64]
FX, INFLATION = "eurusd", "inflation"
SHARES = ("us", "developed", "emerging")
BONDS = ("bonds_eur", "bonds_us_hedged")
SMALLEST_EIGENVALUE = 1e-4
PARTS_TOLERANCE = 0.05  # points a year, for the rounded parts of a regional return


def log_volatility(growth: float, vol: float) -> float:
    """Yearly volatility of the log return, for a volatility ``vol`` of simple MONTHLY returns times
    the square root of 12 (lognormal months).

    A month has mean 1 + a and spread v = vol / sqrt(12); s² = ln(1 + v² / (1 + a)²), and
    1 + a = (1 + g) exp(s²/2) with g the compound return of a month.
    """
    month, v, s2 = (1 + growth) ** (1 / 12), vol / np.sqrt(12), 0.0
    for _ in range(100):
        new = float(np.log1p(v**2 / (month**2 * np.exp(s2))))
        if abs(new - s2) < 1e-16:
            break
        s2 = new
    return float(np.sqrt(12 * s2))


def average_return(growth: float, vol: float) -> float:
    """Average simple yearly return of an asset that compounds at ``growth`` in the middle case."""
    return float((1 + growth) * np.exp(log_volatility(growth, vol) ** 2 / 2) - 1)


def dollar_volatility(vol_eur: float, vol_fx: float, corr: float) -> float:
    """Dollar volatility at which the EUR return has ``vol_eur``; it is the dollar return less the
    rise of the euro.

    Solves s² - 2 corr s f + f² = v² for s; the larger root is the one of a risky asset.
    """
    inside = (corr * vol_fx) ** 2 + vol_eur**2 - vol_fx**2
    if inside < 0:
        raise ValueError("no dollar volatility fits these figures")
    return float(corr * vol_fx + np.sqrt(inside))


def to_eur(dollar_return: float, eurusd_change: float) -> float:
    return (1 + dollar_return) / (1 + eurusd_change) - 1


def to_dollars(eur_return: float, eurusd_change: float) -> float:
    return (1 + eur_return) * (1 + eurusd_change) - 1


def real(nominal: float, inflation: float) -> float:
    return (1 + nominal) / (1 + inflation) - 1


@dataclass(frozen=True)
class Case:
    """One set of central values: a regional scenario, or a scenario for the whole portfolio."""

    id: str
    label: str
    regional: bool
    first: Mapping[str, float]  # compound EUR return a year in the first years; includes cash
    long_run: Mapping[str, float]  # for bonds the level of yields, not a return
    eurusd: float
    inflation: float  # level inflation is drawn to in the first years
    yield_level: float  # the same for bond yields
    correlation: Floats
    volatility: float = 1.0  # multiple of all volatilities
    stock_bond: float | None = None  # its own correlation, if it has one


@dataclass(frozen=True)
class Rates:
    duration: Mapping[str, float]
    convexity: Mapping[str, float]
    start_yield: Mapping[str, float]
    yield_half_life: float  # years
    yield_pass_through: float
    cash_now: float
    cash_volatility: float
    cash_half_life: float  # years
    cash_with_yields: float
    cash_pass_through: float
    cash_floor: float


@dataclass(frozen=True)
class Assumptions:
    version: int
    status: str
    first_years: int
    long_run_from: int
    long_run_eurusd: float
    us_weight: float
    volatility: Mapping[str, float]
    in_dollars: tuple[str, ...]
    order: tuple[str, ...]
    correlation: Floats  # of the simulated factors: dollar assets in dollars
    inflation_now: float
    inflation_anchor: float
    inflation_half_life: float  # months
    rates: Rates
    uncertainty: Mapping[str, float]
    cases: Mapping[str, Case]

    def __post_init__(self) -> None:
        for c in (self.correlation, *(x.correlation for x in self.cases.values())):
            check_correlation(c)

    @property
    def assets(self) -> tuple[str, ...]:
        return tuple(x for x in self.order if x not in (FX, INFLATION))

    def corr(self, a: str, b: str) -> float:
        return float(self.correlation[self.order.index(a), self.order.index(b)])

    def factor_volatility(self) -> dict[str, float]:
        """Volatility of each simulated factor: dollar assets in dollars, inflation 12-month."""
        v = {k: float(x) for k, x in self.volatility.items() if k != "inflation_12m"}
        for k in self.in_dollars:
            v[k] = dollar_volatility(v[k], v[FX], self.corr(k, FX))
        return v | {INFLATION: float(self.volatility["inflation_12m"])}

    def _eur_map(self) -> Floats:
        """Turns the factors into EUR returns: a dollar asset loses what the euro gains."""
        t = np.eye(len(self.order))
        for k in self.in_dollars:
            t[self.order.index(k), self.order.index(FX)] = -1.0
        return t

    def covariance_eur(self) -> Floats:
        v = self.factor_volatility()
        s = np.array([v[k] for k in self.order])
        t = self._eur_map()
        out: Floats = t @ (self.correlation * np.outer(s, s)) @ t.T
        return out

    def correlation_eur(self) -> Floats:
        c = self.covariance_eur()
        s = np.sqrt(np.diag(c))
        out: Floats = c / np.outer(s, s)
        return out

    def world(self) -> dict[str, float]:
        return {"us": self.us_weight, "developed": 1 - self.us_weight}

    def mix_volatility(self, weights: Mapping[str, float]) -> float:
        """Cash counts as riskless."""
        if unknown := {*weights} - {*self.order, "cash"}:
            raise ValueError(f"unknown assets {sorted(unknown)}")
        w = np.array([weights.get(k, 0.0) for k in self.order], dtype=float)
        return float(np.sqrt(w @ self.covariance_eur() @ w))

    def mix_return(self, weights: Mapping[str, float], returns: Mapping[str, float]) -> float:
        """Compound return of a mix brought back to fixed weights each month: average monthly
        returns add up, compound ones do not."""
        vol = dict(zip(self.order, np.sqrt(np.diag(self.covariance_eur())), strict=True))
        mean = sum(
            w * ((1 + average_return(returns[k], float(vol.get(k, 0.0)))) ** (1 / 12) - 1)
            for k, w in weights.items()
        )
        sd = self.mix_volatility(weights)
        return float(((1 + mean) / np.sqrt(1 + sd**2 / 12 / (1 + mean) ** 2)) ** 12 - 1)

    def schedule(self, first: float, long_run: float, months: int) -> Floats:
        """A yearly figure for each month: the first years, a straight line, the long run."""
        years = (np.arange(months) + 0.5) / 12
        out: Floats = np.interp(years, [self.first_years, self.long_run_from], [first, long_run])
        return out

    def inflation_path(self, case: Case, months: int) -> Floats:
        """Expected yearly rate in each month: the gap to the anchor halves every half-life."""
        t = np.arange(1, months + 1)
        gap = self.inflation_now - case.inflation
        anchor = self.schedule(case.inflation, self.inflation_anchor, months)
        out: Floats = anchor + gap * 0.5 ** (t / self.inflation_half_life)
        return out


def check_correlation(c: Floats) -> None:
    if not np.allclose(c, c.T) or not np.allclose(np.diag(c), 1) or np.any(np.abs(c) > 1 + 1e-9):
        raise ValueError("not a correlation matrix")
    if (low := float(np.min(np.linalg.eigvalsh(c)))) < SMALLEST_EIGENVALUE:
        raise ValueError(f"correlations contradict each other: smallest eigenvalue {low:.4f}")


def _symmetric(rows: list[list[float]], n: int) -> Floats:
    if [len(r) for r in rows] != list(range(n - 1, 0, -1)):
        raise ValueError("correlations: one row per item, each one shorter than the row above")
    c = np.eye(n)
    for i, r in enumerate(rows):
        c[i, i + 1 :] = c[i + 1 :, i] = r
    return c


def _region(name: str, k: str, p: Mapping[str, float]) -> float:
    parts = sum(float(p[x]) for x in ("income", "profits", "valuation", "currency"))
    if abs(parts - 100 * float(p["return"])) > PARTS_TOLERANCE:
        raise ValueError(f"{name}, {k}: the parts add up to {parts:.2f}, not {p['return']:.2%}")
    return float(p["return"])


def with_stock_bond(corr: Floats, order: Sequence[str], value: float) -> Floats:
    out = corr.copy()
    for s in SHARES:
        for b in BONDS:
            i, j = order.index(s), order.index(b)
            out[i, j] = out[j, i] = value
    return out


def load_assumptions(path: Path) -> Assumptions:
    d: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    order = tuple(d["order"])
    corr = _symmetric(d["correlations"], len(order))
    first = {k: float(v[0]) for k, v in d["returns"].items()}
    last = {k: float(v[1]) for k, v in d["returns"].items()}
    last |= dict.fromkeys(SHARES, float(d["long_run_shares"]))
    b, c, i = d["bonds"], d["cash_rate"], d["inflation"]
    cases = {}
    for k, r in d["regimes"].items():
        returns = first | {x: _region(k, x, r[x]) for x in ("us", "developed")}
        returns["emerging"] = float(r["emerging"])
        cases[k] = Case(
            k, str(r["label"]), True, returns, last, float(r["eurusd"]),
            float(i["anchor"]), float(b["yield_level"]), corr,
        )  # fmt: skip
    bonds = {x: first[x] for x in BONDS}  # follows from the yields in every case; checked, not set
    for k, r in d["scenarios"].items():
        long_run = dict(last)
        for x, v in r.get("long_run", {}).items():
            long_run |= dict.fromkeys(SHARES if x == "shares" else (x,), float(v))
        link = float(r["stock_bond"]) if "stock_bond" in r else None
        own = corr if link is None else with_stock_bond(corr, order, link)
        cases[k] = Case(
            k, str(r["label"]), False, bonds | {x: float(v) for x, v in r["returns"].items()},
            long_run,
            float(r["eurusd"]), float(r["inflation"]), float(r["yield_level"]), own,
            float(r.get("volatility", 1.0)), link,
        )  # fmt: skip
    rates = Rates(
        b["duration"], b["convexity"], b["start_yield"], float(b["half_life_years"]),
        float(b["inflation_pass_through"]), float(c["now"]), float(c["volatility"]),
        float(c["half_life_years"]), float(c["correlation_with_yields"]),
        float(c["inflation_pass_through"]), float(c["floor"]),
    )  # fmt: skip
    return Assumptions(
        version=int(d["version"]), status=str(d["status"]),
        first_years=int(d["horizon"]["first_years"]),
        long_run_from=int(d["horizon"]["long_run_from_year"]),
        long_run_eurusd=float(d["long_run_eurusd"]), us_weight=float(d["us_weight_in_world"]),
        volatility=d["volatility"], in_dollars=tuple(d["in_dollars"]), order=order,
        correlation=corr, inflation_now=float(i["now"]), inflation_anchor=float(i["anchor"]),
        inflation_half_life=float(i["half_life_months"]), rates=rates,
        uncertainty=d["uncertainty"], cases=cases,
    )  # fmt: skip
