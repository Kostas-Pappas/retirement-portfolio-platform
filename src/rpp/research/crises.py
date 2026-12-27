"""Step 5.9: past crises and what-if shocks for a stock part of 0 to 20% (``rpp study``, kind
``crises``).

The study file says what is run and how it is read. Draws, costs and taxes are those of step 5.8.
Observed results and hypothetical ones are kept in separate tables. Nothing is selected.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from rpp.analytics import performance as perf
from rpp.backtest.report import HICP_ID, Inputs, table
from rpp.backtest.sleeves import Floats, Paths, Picks, Policy, draw, simulate
from rpp.research.overlays import dollar_share
from rpp.research.sleeves import (
    ACTUAL,
    WEEKS,
    ZERO,
    Market,
    SleeveStudy,
    build_market,
    first_list,
    load_sleeves,
    sleeve_figures,
)
from rpp.scenarios.paths import YEAR, PathCase, World, change, own_spread
from rpp.scenarios.shocks import EFFECTS, Bond, Shares, Shock, betas
from rpp.storage.runs import StagedRun
from rpp.universe.etf.withholding import EXCHANGE_COUNTRY
from rpp.universe.stocks.eligible import StockRules

EUROPE = frozenset({"EUR", "GBP", "CHF", "SEK", "NOK", "DKK", "PLN", "ISK", "CZK"})
EUROPE_COUNTRY = frozenset(
    {"AT", "BE", "CH", "CZ", "DE", "DK", "ES", "FI", "FR", "GB", "GR", "IE", "IT", "LU", "NL",
     "NO", "PL", "PT", "SE"}
)  # fmt: skip


@dataclass(frozen=True)
class Crisis:
    id: str
    start: date
    end: date | None


@dataclass(frozen=True)
class CrisisStudy:
    id: str
    base: SleeveStudy
    base_file: Path
    shares: Sequence[float]
    rolling_years: Sequence[int]
    subperiods: Sequence[Crisis]
    crises: Sequence[Crisis]
    etf_only: Crisis
    matched: Mapping[str, int]
    path_sleeves: int
    path_window: str
    paths: Sequence[PathCase]
    extra_return: Sequence[float]
    hurdle_eur: float
    beta: Mapping[str, float]
    giants: int
    bonds: Mapping[str, Bond]
    shocks: Sequence[Shock]
    companies_lost: Sequence[int]
    liquidity: Mapping[str, float]
    limits: Mapping[str, float]
    known: Mapping[str, Mapping[int, float]]
    note: str = ""  # what the reader must know about the plan

    def __post_init__(self) -> None:
        most = self.base.control[self.base.stand_in]
        if not self.shares or min(self.shares) <= 0 or max(self.shares) >= most:
            raise ValueError("stock shares must be above 0 and below the fund they come from")
        names = {c.id for c in self.crises}
        if {p.crisis for p in self.paths if p.crisis} - names:
            raise ValueError("a path names an unknown crisis")
        if self.path_window not in {w.id for w in self.base.windows}:
            raise ValueError(f"unknown window {self.path_window}")
        if any(self.path_sleeves % p.draws for p in self.paths):
            raise ValueError("the portfolios cannot be shared out evenly over the random paths")
        if 0.0 in self.extra_return:
            raise ValueError("an extra return of 0 is the zero-alpha run itself")

    @property
    def blocks(self) -> set[str]:
        return self.base.blocks

    @property
    def control(self) -> dict[str, float]:
        return self.base.control

    def at(self, share: float) -> SleeveStudy:
        """Step 5.8 with another stock share, taken out of the world fund."""
        book = dict(self.control)
        book[self.base.stand_in] -= share
        return replace(self.base, sleeve=share, etf_book=book)


def _crisis(d: Mapping[str, Any]) -> Crisis:
    return Crisis(str(d["id"]), d["start"], d.get("end"))


def load_crises(path: Path) -> CrisisStudy:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = path.parent / str(raw["base"])
    p, s = raw["paths"], raw["shocks"]
    return CrisisStudy(
        id=str(raw["id"]), base=load_sleeves(base), base_file=base,
        shares=[float(x) for x in raw["shares"]],
        rolling_years=[int(x) for x in raw["rolling_years"]],
        subperiods=[_crisis(d) for d in raw["subperiods"]],
        crises=[_crisis(d) for d in raw["crises"]], etf_only=_crisis(raw["etf_only_crisis"]),
        matched={k: int(v) for k, v in raw["matched"].items()},
        path_sleeves=int(p["sleeves"]), path_window=str(p["window"]),
        paths=[PathCase(**c) for c in p["cases"]],
        extra_return=[float(x) for x in raw["extra_return"]],
        hurdle_eur=float(raw["hurdle_eur"]), beta=s["beta"], giants=int(s["giants"]),
        bonds={b: Bond(**d) for b, d in s["bonds"].items()},
        shocks=[Shock(**d) for d in s["cases"]],
        companies_lost=[int(n) for n in s["companies_lost"]], liquidity=raw["liquidity"],
        limits=raw["limits"], known=raw["known_from_step_5_8"],
        note=str(raw.get("note", "")),
    )  # fmt: skip


# ---- measures -------------------------------------------------------------------------------
def longest_below_peak(v: Floats) -> tuple[Floats, Floats]:
    """Longest time below an earlier peak, in weeks, per column, and whether the last value is
    still below it (1 or 0)."""
    peak = v[0].copy()
    since = np.zeros(v.shape[1])
    longest = np.zeros(v.shape[1])
    for row in v[1:]:
        up = row >= peak
        peak = np.where(up, row, peak)
        since = np.where(up, 0.0, since + 1)
        longest = np.maximum(longest, since)
    return longest, (since > 0).astype(float)


def _months(weeks: pd.DatetimeIndex) -> Any:
    """Positions of the last Fridays of complete months, and the first week."""
    after = (weeks + pd.Timedelta(days=7)).to_period("M")
    ends = np.flatnonzero(np.asarray(weeks.to_period("M") != after))
    return np.unique(np.r_[0, ends])


def _shortfall(r: Floats, level: float) -> Floats:
    cut = np.quantile(r, 1 - level, axis=0)
    tail = r <= cut
    return np.asarray(-np.where(tail, r, 0.0).sum(0) / tail.sum(0))


def absolute(
    v: Floats, prices: Floats, weeks: pd.DatetimeIndex, capital: float, rolling: Sequence[int]
) -> dict[str, Floats]:
    """``v``: wealth, one column per portfolio; ``prices``: price level on the same weeks."""
    level = (prices / prices[0])[:, None]
    real = v / level
    yrs = (len(v) - 1) / YEAR
    r = v[_months(weeks)]
    r = r[1:] / r[:-1] - 1
    out: dict[str, Any] = {
        "end_real_eur": real[-1],
        "growth_real": (real[-1] / capital) ** (1 / yrs) - 1,
        "volatility": r.std(axis=0, ddof=1) * np.sqrt(12),
        "es95_month": _shortfall(r, 0.95),
        "es99_month": _shortfall(r, 0.99),
        "max_fall": (v / np.maximum.accumulate(v, axis=0) - 1).min(axis=0),
        "max_fall_real": (real / np.maximum.accumulate(real, axis=0) - 1).min(axis=0),
    }
    below, still = longest_below_peak(real)
    out["recovery_years_real"] = below / YEAR
    out["not_recovered_at_end"] = still
    for y in rolling:
        n = round(y * YEAR)
        if n < len(real):
            out[f"worst_{y}y_real"] = ((real[n:] / real[:-n]) ** (1 / y) - 1).min(axis=0)
    year = round(YEAR)
    if len(real) > 2 * year:
        out["es95_year_real"] = _shortfall(real[year:] / real[:-year] - 1, 0.95)
    return out


def relative(
    v: Floats, control: Floats, weeks: pd.DatetimeIndex, prices: Floats, rolling: Sequence[int]
) -> dict[str, Floats]:
    """The same portfolios against the benchmark's wealth ``control`` (one number per week)."""
    ratio = v / control[:, None]
    at = _months(weeks)
    a, b = v[at], control[at][:, None]
    d = (a[1:] / a[:-1]) - (b[1:] / b[:-1])
    level = prices[-1] / prices[0]
    out: dict[str, Floats] = {
        "ahead_eur": (v[-1] - control[-1]) / level,
        "tracking_error": d.std(axis=0, ddof=1) * np.sqrt(12),
        "es95_month_vs": _shortfall(d, 0.95),
        "max_fall_vs": (ratio / np.maximum.accumulate(ratio, axis=0) - 1).min(axis=0),
    }
    for y in rolling:
        n = round(y * YEAR)
        if n < len(ratio):
            g = (ratio[n:] / ratio[:-n]) ** (1 / y) - 1
            out[f"worst_{y}y_vs"] = g.min(axis=0)
            if y == max(rolling):
                out[f"starts_behind_{y}y"] = (g < 0).mean(axis=0)
    return out


def _risk_shares(study: SleeveStudy, m: Market, p: Paths) -> dict[str, Floats]:
    """The stock part's share of the portfolio's volatility and of its expected shortfall (weekly,
    95%), at target weights, and the E-10 figure within the shares."""
    s, w = p.sleeve_ret, study.sleeve
    r = p.wealth[1:] / p.wealth[:-1] - 1
    ds, dr = s - s.mean(0), r - r.mean(0)
    vol = w * (ds * dr).sum(0) / (dr * dr).sum(0)
    tail = r <= np.quantile(r, 0.05, axis=0)
    es = w * np.where(tail, s, 0.0).sum(0) / np.where(tail, r, 0.0).sum(0)
    own = sleeve_figures(study, m, p)
    return {"share_of_volatility": vol, "share_of_shortfall": es,
            "share_of_equity_risk": own["equity_risk_share"].to_numpy(float),
            "sleeve_cost": own["sleeve_cost"].to_numpy(float),
            "actual_share": p.share_mean, "largest_share": p.share_max,
            "orders_a_year": p.orders / ((len(s)) / YEAR)}  # fmt: skip


def _quantiles(v: Floats) -> dict[str, float]:
    q = np.quantile(v, [0.1, 0.5, 0.9])
    return {"p10": float(q[0]), "p50": float(q[1]), "p90": float(q[2]), "mean": float(np.mean(v))}


def bands(x: Mapping[str, Floats]) -> dict[str, float]:
    return {f"{k}_{q}": b for k, v in x.items() for q, b in _quantiles(v).items()}


# ---- P0-RM ----------------------------------------------------------------------------------
def matched_share(
    study: CrisisStudy, monthly: pd.DataFrame, equity: Sequence[str], added_variance: float
) -> float:
    """The share of equity at which P0 has its own expected variance plus ``added_variance`` (a
    year). ``monthly``: returns of the blocks known at the start."""
    cov = monthly.cov() * 12
    c = pd.Series(study.control)
    base = float(c @ cov.loc[c.index, c.index] @ c)
    grid = np.linspace(0.0, 1.0, 10_001)
    mixes = np.array([[_mix(study.control, equity, e)[b] for b in c.index] for e in (0.0, 1.0)])
    w = mixes[0] + grid[:, None] * (mixes[1] - mixes[0])
    var = np.einsum("ij,jk,ik->i", w, cov.loc[c.index, c.index].to_numpy(float), w)
    ok = np.flatnonzero((var >= base + added_variance) & (grid >= sum(c[b] for b in equity)))
    return float(grid[ok[0]]) if len(ok) else 1.0


def _mix(control: Mapping[str, float], equity: Sequence[str], e: float) -> dict[str, float]:
    whole = sum(control[b] for b in equity)
    return {b: x * (e / whole if b in equity else (1 - e) / (1 - whole))
            for b, x in control.items()}  # fmt: skip


def own_variance(m: Market, first: int, weeks: int) -> float:
    """Average variance a year of a company's weekly return beyond the index, over the companies on
    the first list and at most ``weeks`` weeks up to it."""
    stop = int(m.panel.list_week[first]) + 1
    lo = max(stop - weeks, 1)
    ids = np.flatnonzero(m.panel.ok[first])
    r = np.where(m.panel.live[lo:stop, ids], m.panel.ret[lo:stop, ids], np.nan)
    own = r - m.index[lo:stop, None]
    enough = (~np.isnan(own)).sum(0) >= 8
    return float(np.nanvar(own[:, enough], axis=0, ddof=1).mean() * WEEKS)


# ---- the runs -------------------------------------------------------------------------------
@dataclass
class CrisisReport:
    study: CrisisStudy
    starts: dict[str, date]
    end: date
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(self.tables["checks"]["result"].all())


def _span(weeks: pd.DatetimeIndex, c: Crisis) -> tuple[int, int] | None:
    """The last Friday on or before each end of the crisis; None if not covered."""
    lo = int(weeks.searchsorted(pd.Timestamp(c.start), side="right")) - 1
    end = weeks[-1] if c.end is None else pd.Timestamp(c.end)
    hi = int(weeks.searchsorted(end, side="right")) - 1
    return (lo, hi) if lo >= 0 and hi > lo and end <= weeks[-1] + pd.Timedelta(days=6) else None


def _threads() -> int:
    return max(1, min(4, os.cpu_count() or 1))


class _Window:
    """One period: the draws, P0, P0-RM and the shared settings."""

    def __init__(self, study: CrisisStudy, m: Market, number: int, capital: float) -> None:
        self.study, self.m, self.capital = study, m, capital
        win = study.base.windows[number]
        self.id = win.id
        self.first = first_list(m.panel, win.start)
        self.start = int(m.panel.list_week[self.first])
        self.weeks = m.panel.weeks[self.start :]
        b = study.base
        self.picks: Picks = draw(m.panel, self.first, b.sleeves, max(b.counts),
                                 b.replaced_per_year, [b.seed, number, 0])  # fmt: skip
        spans = {c.id: _span(m.panel.weeks, c) for c in study.crises}
        self.spans = {k: s for k, s in spans.items() if s is not None and s[0] >= self.start}
        self.market = m.blocks.index(b.stand_in)

    def etfs(self, weights: Mapping[str, float], w: World, multiplier: float = 1.0) -> Paths:
        m = replace(self.m.panel, ret=w.ret)
        return simulate(m, self.first, None, w.etf, np.array([weights[b] for b in self.m.blocks]),
                        Policy(0.0), replace(self.m.costs, multiplier=multiplier), self.capital,
                        None, list(self.spans.values()), self.market)  # fmt: skip

    def run(
        self, share: float, count: int, w: World, shift: Floats | None, sleeves: Any = None,
        by_size: bool = False, multiplier: float = 1.0,
    ) -> Paths:  # fmt: skip
        """``sleeves``: how many of the drawn portfolios, or a slice of them."""
        st = self.study.at(share)
        some = sleeves if isinstance(sleeves, slice) else slice(sleeves)
        book = np.array([st.etf_book[b] for b in self.m.blocks])
        policy = Policy(share, by_size, False, st.min_trade_eur)
        return simulate(replace(self.m.panel, ret=w.ret), self.first,
                        self.picks[:, some, :count], w.etf, book / book.sum(), policy,
                        replace(self.m.costs, multiplier=multiplier), self.capital, shift,
                        list(self.spans.values()), self.market)  # fmt: skip

    def zero(self, raw: Paths) -> Floats:
        """The weekly shift after which the average sleeve earns the index (step 5.8)."""
        out: Floats = self.m.index[self.start + 1 :] - raw.sleeve_ret.mean(axis=1)
        return out


def _figures(win: _Window, share: float, p: Paths, control: Floats, w: World) -> dict[str, Floats]:
    prices = w.prices[win.start :]
    v, years = p.wealth, win.study.rolling_years
    a = absolute(v, prices, p.weeks, win.capital, years)
    a |= relative(v, control, p.weeks, prices, years)
    if share > 0:
        a |= _risk_shares(win.study.at(share), replace(win.m, etf=w.etf), p)
    return a


def _crisis_rows(
    win: _Window, p: Paths, control: Paths, prices: Floats, key: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Loss in each crisis, against P0, where it came from, and the time until the real value
    before the crisis was back."""
    rows = []
    for k, (name, (a, b)) in enumerate(win.spans.items()):
        i, j = a - win.start, b - win.start
        v, c = p.wealth, control.wealth[:, 0]
        loss = v[j] / v[i] - 1
        parts = p.gains[k] / v[i][:, None]
        real = v / (prices / prices[0])[:, None]
        back = real[j:] >= real[i]
        weeks = np.where(back.any(0), back.argmax(0) + j - i, np.nan)
        x: dict[str, Floats] = {
            "loss": loss, "vs_p0": loss - (c[j] / c[i] - 1),
            "from_market_in_stock_part": parts[:, -3], "from_picks": parts[:, -2],
            "from_costs": parts[:, -1],
        }  # fmt: skip
        x |= {f"from_{b_}": parts[:, n] for n, b_ in enumerate(win.m.blocks)}
        back_years = np.where(np.isnan(weeks), np.inf, weeks / YEAR)
        q = np.quantile(back_years, [0.1, 0.5, 0.9], method="nearest")
        rows.append({**key, "crisis": name, "from": win.m.panel.weeks[a].date(),
                     "to": win.m.panel.weeks[b].date(), **bands(x),
                     "years_to_real_recovery_p10": q[0], "years_to_real_recovery_p50": q[1],
                     "years_to_real_recovery_p90": q[2]})  # fmt: skip
    return rows


def run_crises(
    study: CrisisStudy, x: Inputs, tables: dict[str, pd.DataFrame], rules: StockRules,
    say: Callable[[str], None] = lambda _: None,
) -> CrisisReport:  # fmt: skip
    m = build_market(study.base, x, tables, rules)
    say(f"{len(m.panel.ids)} companies, {len(m.panel.list_week)} lists")
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in (
        "checks", "observed", "crises", "subperiods", "matched", "paths", "extra_return",
        "robustness", "bond_correlation")}  # fmt: skip
    starts: dict[str, date] = {}
    base = World(m.panel.ret, m.etf, m.real)

    def check(where: str, name: str, value: float, most: float) -> None:
        out["checks"].append({"where": where, "check": name, "value": value, "at_most": most,
                              "result": bool(value <= most)})  # fmt: skip

    cases = [(s, n) for s in study.shares for n in study.base.counts]
    windows = [_Window(study, m, i, x.capital_eur) for i in range(len(study.base.windows))]
    shifts: dict[tuple[str, float, int], Floats] = {}
    with ThreadPoolExecutor(_threads()) as pool:
        for win in windows:
            starts[win.id] = win.weeks[0].date()
            prices = m.real[win.start :]
            p0 = win.etfs(study.control, base)
            c0 = p0.wealth[:, 0]
            key0 = {"window": win.id, "reading": "", "stock_share": 0.0, "companies": 0}
            out["observed"].append({**key0, **bands(_figures(win, 0.0, p0, c0, base))})
            out["crises"] += _crisis_rows(win, p0, p0, prices, key0)
            rm = _matched(win, x, base)

            def one(case: tuple[float, int], win: _Window = win, prices: Floats = prices,
                    p0: Paths = p0, c0: Floats = c0, rm: dict[tuple[float, int], Any] = rm,
                    ) -> dict[str, Any]:  # fmt: skip
                share, n = case
                raw = win.run(share, n, base, None)
                shift = win.zero(raw)
                got: dict[str, Any] = {"shift": shift, "observed": [], "crises": [],
                                       "subperiods": [], "gap": 0.0}  # fmt: skip
                for reading, p in ((ZERO, win.run(share, n, base, shift)), (ACTUAL, raw)):
                    key = {"window": win.id, "reading": reading, "stock_share": share,
                           "companies": n}  # fmt: skip
                    f = _figures(win, share, p, c0, base)
                    e = rm[case]
                    r = relative(p.wealth, e["wealth"], p.weeks, prices, study.rolling_years)
                    f |= {f"{k}_rm": v for k, v in r.items()}
                    row = {**key, "behind_p0": float((f["ahead_eur"] < 0).mean()),
                           "behind_p0_rm": float((r["ahead_eur"] < 0).mean())}  # fmt: skip
                    got["observed"].append({**row, **bands(f)})
                    got["crises"] += _crisis_rows(win, p, p0, prices, key)
                    got["subperiods"] += _subperiods(win, p, c0, prices, key)
                    for k, (a, b) in enumerate(win.spans.values()):
                        before = p.wealth[a - win.start]
                        left = (p.wealth[b - win.start] - before - p.gains[k].sum(1)) / before
                        got["gap"] = max(got["gap"], float(np.abs(left).max()))
                return got

            for case, got in zip(cases, pool.map(one, cases), strict=True):
                shifts[win.id, *case] = got["shift"]
                for k in ("observed", "crises", "subperiods"):
                    out[k] += got[k]
                check(win.id, f"2 the parts add up to each loss: {case[0]:.0%}, {case[1]}",
                      got["gap"], study.limits["parts_of_loss"])  # fmt: skip
            for case in cases:
                out["matched"].append({"window": win.id, "stock_share": case[0],
                                       "companies": case[1], **{k: v for k, v in rm[case].items()
                                                                if k != "wealth"}})  # fmt: skip
            for n, want in study.known.get(win.id, {}).items():
                row = next(r for r in out["observed"] if r["window"] == win.id
                           and r["reading"] == ZERO and r["companies"] == n
                           and abs(r["stock_share"] - study.base.sleeve) < 1e-9)  # fmt: skip
                off = abs(row["end_real_eur_p50"] - want)
                check(win.id, f"1 same middle result as step 5.8: {n} companies", off,
                      study.limits["same_as_step_5_8_eur"])  # fmt: skip
            say(f"{win.id}: observed done")

        win = next(w for w in windows if w.id == study.path_window)
        _hypothetical(study, x, m, win, shifts, cases, base, pool, out, check, say)
    shock_tables = _shocks(study, x, m, windows[-1], tables, check)
    say("shocks to today's portfolio done")
    tables_out = {k: pd.DataFrame(v) for k, v in out.items()} | shock_tables
    tables_out["needed_return"] = _needed(study, tables_out, windows)
    tables_out["etf_only"] = _etf_only(study, x, m)
    tables_out["liquidity"], tables_out["complexity"] = _liquidity(study, m, windows, base, tables)
    return CrisisReport(study, starts, m.panel.weeks[-1].date(), tables_out)


def _subperiods(
    win: _Window, p: Paths, control: Floats, prices: Floats, key: Mapping[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for s in win.study.subperiods:
        span = _span(win.m.panel.weeks, s)
        if span is None or span[0] < win.start:
            continue
        i, j = span[0] - win.start, span[1] - win.start
        n = (j - i) / YEAR
        g = (p.wealth[j] / p.wealth[i]) ** (1 / n) - 1
        c = (control[j] / control[i]) ** (1 / n) - 1
        rows.append({**key, "period": s.id, "p0_growth": float(c), **bands({"growth_vs_p0": g - c}),
                     "behind_p0": float((g < c).mean())})  # fmt: skip
    return rows


def matched_shares(
    study: CrisisStudy, x: Inputs, m: Market, number: int
) -> dict[tuple[float, int], dict[str, float]]:
    """P0-RM per stock share and number of companies, from what was known at list ``number``."""
    day = m.panel.weeks[m.panel.list_week[number]]
    levels = pd.DataFrame({b: x.histories[b].series["level"] for b in m.blocks}).ffill()
    monthly = levels[levels.index <= day].resample("ME").last()
    monthly = monthly[monthly.index <= day + pd.Timedelta(days=3)].pct_change().dropna()
    monthly = monthly.tail(study.matched["months"])
    if len(monthly) < study.matched["min_months"]:
        raise ValueError(f"only {len(monthly)} months of ETF returns before {day.date()}")
    own = own_variance(m, number, study.matched["own_risk_weeks"])
    return {
        (s, n): {"equity_share": matched_share(study, monthly, m.equity, s * s * own / n),
                 "own_risk_of_a_company": float(np.sqrt(own)), "months": len(monthly),
                 "own_risk_weeks": min(study.matched["own_risk_weeks"],
                                       int(m.panel.list_week[number]))}
        for s in study.shares for n in study.base.counts
    }  # fmt: skip


def _matched(win: _Window, x: Inputs, w: World) -> dict[tuple[float, int], dict[str, Any]]:
    """P0-RM fixed at the start, and what became of it in ``w``."""
    study, m = win.study, win.m
    out: dict[tuple[float, int], dict[str, Any]] = {}
    for case, got in matched_shares(study, x, m, win.first).items():
        p = win.etfs(_mix(study.control, m.equity, got["equity_share"]), w)
        a = absolute(p.wealth, w.prices[win.start :], p.weeks, win.capital, study.rolling_years)
        out[case] = {**got, **{k: float(v[0]) for k, v in a.items()}, "wealth": p.wealth[:, 0]}
    return out


def _join(runs: Sequence[Paths]) -> Paths:
    """Portfolios of several runs side by side."""
    if len(runs) == 1:
        return runs[0]
    parts = {f.name: np.concatenate([getattr(r, f.name) for r in runs], axis=-1)
             for f in fields(Paths) if f.name not in ("weeks", "gains")}  # fmt: skip
    gains = np.concatenate([r.gains for r in runs], axis=1)
    return Paths(weeks=runs[0].weeks, gains=gains, **parts)


def _hypothetical(
    study: CrisisStudy, x: Inputs, m: Market, win: _Window,
    shifts: Mapping[tuple[str, float, int], Floats], cases: Sequence[tuple[float, int]],
    base: World, pool: ThreadPoolExecutor, out: dict[str, list[dict[str, Any]]],
    check: Callable[[str, str, float, float], None], say: Callable[[str], None],
) -> None:  # fmt: skip
    fund = x.histories[study.base.stand_in].listing
    weeks = m.panel.weeks
    if any(c.dollar is not None for c in study.paths):
        if fund is None:
            raise ValueError("the world fund has no listing")
        dollars = dollar_share(x.data.holdings, fund, weeks, 0.5).to_numpy(float)
    else:
        dollars = np.zeros(len(weeks))
    emerging = "EQ_EMERGING" if "EQ_EMERGING" in m.blocks else None
    n = study.path_sleeves

    def shifted(case: tuple[float, int], extra: float = 0.0) -> World:
        """The zero-alpha world of one case, so that a change applies to the shifted returns."""
        ret = base.ret.copy()
        ret[win.start + 1 :] += shifts[win.id, *case][:, None]
        if extra:
            step = (1 + extra) ** (1 / YEAR) - 1
            live = m.panel.live[win.start + 1 :]
            ret[win.start + 1 :] += np.where(live, step, 0.0)
        return replace(base, ret=ret)

    def row(kind: str, name: Any, case: tuple[float, int], p: Paths, c: Floats, w: World,
            ) -> dict[str, Any]:  # fmt: skip
        f = _figures(win, case[0], p, c, w)
        return {kind: name, "stock_share": case[0], "companies": case[1],
                "behind_p0": float((f["ahead_eur"] < 0).mean()), **bands(f)}  # fmt: skip

    for pc in (PathCase("Unchanged (zero alpha)"), *study.paths):
        # P0 needs no companies: the world of any case gives its path.
        w0 = change(pc, base, m, win.start, study.base.stand_in, dollars, win.spans, emerging)
        c = win.etfs(study.control, w0)
        a = absolute(c.wealth, w0.prices[win.start :], c.weeks, win.capital, study.rolling_years)
        out["paths"].append({"case": pc.id, "stock_share": 0.0, "companies": 0, **bands(a)})
        if pc.bond_correlation is not None:
            out["bond_correlation"] += _bond_checks(study, m, win, pc, w0, check)
        if pc.shared_own_risk is not None:
            _, sd = own_spread(m.panel, base.ret, m.index, win.start, pc.own_risk_min_weeks)
            check(win.id, "7 largest own spread of a company, a week", float(np.max(sd)),
                  study.limits["largest_own_spread"])  # fmt: skip

        rm = _matched(win, x, w0)

        def one(
            case: tuple[float, int], pc: PathCase = pc, c: Paths = c,
            rm: dict[tuple[float, int], dict[str, Any]] = rm,
        ) -> dict[str, Any]:  # fmt: skip
            of = base if pc.as_happened else shifted(case)
            size, runs = n // pc.draws, []
            for k in range(pc.draws):
                w = change(replace(pc, seed=pc.seed + k), of, m, win.start, study.base.stand_in,
                           dollars, win.spans, emerging)  # fmt: skip
                runs.append(win.run(*case, w, None, slice(k * size, (k + 1) * size)))
            p = _join(runs)
            got = row("case", pc.id, case, p, c.wealth[:, 0], w)
            prices = w.prices[win.start :]
            vs = relative(p.wealth, rm[case]["wealth"], p.weeks, prices, study.rolling_years)
            got["behind_p0_rm"] = float((vs["ahead_eur"] < 0).mean())
            return got | {f"{k}_rm_{q}": v for k in ("ahead_eur", "max_fall_vs")
                          for q, v in _quantiles(vs[k]).items()}  # fmt: skip

        out["paths"] += list(pool.map(one, cases))
        say(f"path: {pc.id} done")

    c0 = win.etfs(study.control, base).wealth[:, 0]

    def extra(args: tuple[tuple[float, int], float]) -> dict[str, Any]:
        case, e = args
        p = win.run(*case, shifted(case, e), None, n)
        return row("extra_return", e, case, p, c0, base)

    out["extra_return"] += list(pool.map(extra, [(case, e) for case in cases for e in
                                                 sorted({*study.extra_return, 0.0})]))  # fmt: skip
    by = pd.DataFrame(out["extra_return"]).sort_values("extra_return")
    steps = by.groupby(["stock_share", "companies"])["end_real_eur_p50"].diff().dropna()
    check(win.id, "5 more extra return never lowers the middle result",
          float((steps < 0).sum()), 0.0)  # fmt: skip
    say("extra returns done")

    def robust(args: tuple[tuple[float, int], str]) -> dict[str, Any]:
        case, how = args
        by_size, times = how == "weights by size", 2.0 if how == "double costs" else 1.0
        c = win.etfs(study.control, base, times).wealth[:, 0]
        shift = win.zero(win.run(*case, base, None, n, by_size, times))
        p = win.run(*case, base, shift, n, by_size, times)
        return row("case", how, case, p, c, base)

    todo_ = [(case, how) for how in ("weights by size", "double costs") for case in cases]
    out["robustness"] += list(pool.map(robust, todo_))
    say("robustness done")


def _bond_checks(
    study: CrisisStudy, m: Market, win: _Window, pc: PathCase, w: World,
    check: Callable[[str, str, float, float], None],
) -> list[dict[str, Any]]:  # fmt: skip
    """Checks 4; returns the correlations with the world fund, weekly and monthly."""
    assert pc.bond_correlation is not None
    lo = win.start + 1
    at = _months(m.panel.weeks[win.start :])
    world = m.etf[lo:, win.market]

    def monthly(r: Floats) -> Floats:
        level = np.r_[1.0, np.cumprod(1 + r)][at]
        return np.asarray(level[1:] / level[:-1] - 1)

    rows = []
    for i, b in enumerate(m.blocks):
        if b in m.equity:
            continue
        old, new = m.etf[lo:, i], w.etf[lo:, i]
        got = float(np.corrcoef(new, world)[0, 1])
        check(win.id, f"4 {b}: correlation with shares", abs(got - pc.bond_correlation),
              study.limits["correlation"])  # fmt: skip
        gap = max(abs(new.mean() - old.mean()) * WEEKS,
                  abs(new.std(ddof=1) - old.std(ddof=1)) * np.sqrt(WEEKS))  # fmt: skip
        check(win.id, f"4 {b}: same return and volatility", float(gap),
              study.limits["bond_return_and_volatility"])  # fmt: skip
        rows.append({
            "block": b, "weekly_before": float(np.corrcoef(old, world)[0, 1]), "weekly": got,
            "monthly_before": float(np.corrcoef(monthly(old), monthly(world))[0, 1]),
            "monthly": float(np.corrcoef(monthly(new), monthly(world))[0, 1]),
        })  # fmt: skip
    return rows


def _needed(
    study: CrisisStudy, t: Mapping[str, pd.DataFrame], windows: Sequence[_Window]
) -> pd.DataFrame:
    """The extra return at which the middle portfolio, or 9 in 10, reach the benchmark."""
    rows = []
    for (s, n), g in t["extra_return"].groupby(["stock_share", "companies"]):
        g = g.sort_values("extra_return")
        e = g["extra_return"].to_numpy(float)

        def solve(y: pd.Series, aim: float, e: Floats = e) -> float:
            v = y.to_numpy(float)
            if not v.min() <= aim <= v.max():
                return float("nan")
            return float(np.interp(aim, v, e))

        rows.append({"stock_share": s, "companies": n,
                     "level_with_p0": solve(g["ahead_eur_p50"], 0.0),
                     "ahead_by_hurdle": solve(g["ahead_eur_p50"], study.hurdle_eur),
                     "nine_in_ten_level": solve(g["ahead_eur_p10"], 0.0)})  # fmt: skip
    return pd.DataFrame(rows)


def _etf_only(study: CrisisStudy, x: Inputs, m: Market) -> pd.DataFrame:
    """P0 in a crisis before the first stock list: monthly, back to target each quarter, without
    costs."""
    c = study.etf_only
    levels = pd.DataFrame({b: x.histories[b].series["level"] for b in m.blocks}).ffill()
    me = levels.resample("ME").last()
    me = me[(me.index >= pd.Timestamp(c.start)) & (me.index <= pd.Timestamp(c.end))]
    if len(me) < 2 or me.isna().any().any():
        return pd.DataFrame()
    r = me.pct_change().iloc[1:]
    hicp = x.data.series(HICP_ID, "px_last")
    price = perf.deflator(hicp, pd.DatetimeIndex(me.index)).to_numpy(float)
    weights = pd.Series(study.control).reindex(r.columns).to_numpy(float)
    held, path = weights.copy(), [1.0]
    for k, row in enumerate(r.to_numpy(float)):
        held = held * (1 + row)
        path.append(float(held.sum()))
        if (k + 1) % 3 == 0:
            held = held.sum() * weights
    v = np.array(path)
    fall = np.min(v / np.maximum.accumulate(v) - 1)
    return pd.DataFrame([{"crisis": c.id, "portfolio": "P0", "from": me.index[0].date(),
                          "to": me.index[-1].date(), "loss": v[-1] - 1,
                          "loss_real": v[-1] / price[-1] - 1,
                          "max_fall": float(fall)}])  # fmt: skip


# ---- shocks to today's portfolio ------------------------------------------------------------
def _region(currency: str) -> str:
    c = currency.upper()
    return {"USD": "us", "JPY": "japan"}.get(c, "europe" if c in EUROPE else "other")


def _money(currency: str) -> str:
    c = currency.upper()
    return c if c in ("EUR", "USD", "JPY", "GBP") else "other"


def _fund_shares(h: pd.DataFrame, giants: set[str], emerging: bool) -> tuple[Shares, Floats]:
    """A share fund's last known holdings, summed up by region, currency and size."""
    from rpp.analytics.exposure import currency_of

    code = h["security"].str.split().str
    country = code[-2].map(EXCHANGE_COUNTRY).fillna("other")
    if emerging:
        region = pd.Series("emerging", index=h.index)
        money = pd.Series("emerging", index=h.index)
    else:
        by = {"US": "us", "JP": "japan"}
        region = country.map(lambda c: by.get(c, "europe" if c in EUROPE_COUNTRY else "other"))
        money = country.map(currency_of).map(_money)
    big = (code[0] + " " + code[-2]).isin(giants)
    g = pd.DataFrame({"r": region, "c": money, "g": big, "w": h["weight"]})
    g = g.groupby(["r", "c", "g"], as_index=False)["w"].sum()
    held = Shares(list(g["r"]), list(g["c"]), g["g"].to_numpy(bool), np.ones(len(g)))
    return held, (g["w"] / g["w"].sum()).to_numpy(float)


def names_in_funds(reference: pd.DataFrame, companies: set[str]) -> set[str]:
    """All share classes of ``companies`` (fundamental tickers) as funds list them: the ticker of
    the class and the country code of the company's main listing."""
    mine = reference[reference["fundamental_ticker"].isin(companies)]
    return {" ".join([str(i).split()[0], *str(main).split()[1:2]])
            for i, main in zip(mine["id"], mine["fundamental_ticker"], strict=True)}  # fmt: skip


def _shocks(
    study: CrisisStudy, x: Inputs, m: Market, win: _Window, tables: Mapping[str, pd.DataFrame],
    check: Callable[[str, str, float, float], None],
) -> dict[str, pd.DataFrame]:  # fmt: skip
    p = m.panel
    ref = tables["reference"].set_index("id").reindex(p.ids)
    names = ref["fundamental_ticker"].fillna(pd.Series(p.ids, index=p.ids))
    last = len(p.list_week) - 1
    size = np.where(p.ok[last], np.nan_to_num(p.size[last]), 0.0)
    top = np.argsort(-size, kind="stable")[: study.giants]
    keys = names_in_funds(tables["reference"], {str(names.iloc[i]) for i in top})

    weeks = int(study.beta["weeks"])
    window = slice(max(1, len(p.weeks) - weeks), None)
    ret = pd.DataFrame(np.where(p.live[window], p.ret[window], np.nan), p.weeks[window], p.ids)
    held_now = np.unique(win.picks[-1])
    b = betas(ret.iloc[:, held_now], pd.Series(m.index[window], p.weeks[window]),
              int(study.beta["min_weeks"]), float(study.beta["to_one"]))  # fmt: skip
    beta = np.ones(len(p.ids))
    beta[held_now] = b.to_numpy(float)
    ccy = ref["crncy"].fillna("EUR").astype(str)
    big = np.zeros(len(p.ids), dtype=bool)
    big[top] = True
    companies = Shares([_region(c) for c in ccy], [_money(c) for c in ccy], big, beta)

    funds: dict[str, tuple[Shares, Floats]] = {}
    for f in m.equity:
        listing = x.histories[f].listing
        h = x.data.holdings
        h = h[h["fund"] == listing]
        if h.empty:
            raise ValueError(f"no holdings of {listing}")
        h = h[h["report_date"] == h["report_date"].max()]
        funds[f] = _fund_shares(h, keys, f == "EQ_EMERGING")

    picks = win.picks[-1]
    matched = matched_shares(study, x, m, last)
    rows, single, spread = [], [], []
    worst = 0.0
    for s in study.shocks:
        block_value, block_effects = {}, {}
        for f, (held, w) in funds.items():
            block_value[f] = float(held.value(s) @ w)
            block_effects[f] = held.effects(s).T @ w
        for f, bond in study.bonds.items():
            if f in study.control:
                block_value[f], block_effects[f] = bond.value(s), bond.effects(s)
        value, effects = companies.value(s), companies.effects(s)
        for share, n in [(0.0, 0), *((a, c) for a in study.shares for c in study.base.counts)]:
            etf = study.at(share).etf_book if share else study.control
            fixed = sum(etf[f] * block_value[f] for f in etf)
            lines = np.asarray(sum(etf[f] * block_effects[f] for f in etf))
            if share:
                own = value[picks[:, :n]].mean(1)
                each = effects[picks[:, :n]].mean(1)
            else:
                own, each = np.zeros(1), np.zeros((1, len(EFFECTS)))
            full = fixed + share * own
            single_ = lines + share * each
            rest = full - single_.sum(1)
            control = sum(study.control[f] * block_value[f] for f in study.control)
            e = matched[share, n]["equity_share"] if share else None
            rm = _mix(study.control, m.equity, e) if e is not None else study.control
            control_rm = sum(rm[f] * block_value[f] for f in rm)
            # Independent sum: every holding of the portfolio on its own.
            again = share * own + sum(etf[f] * float(np.dot(funds[f][0].value(s), funds[f][1]))
                                      if f in funds else etf[f] * study.bonds[f].value(s)
                                      for f in etf)  # fmt: skip
            worst = max(worst, float(np.abs(single_.sum(1) + rest - again).max()))
            real = (1 + full) / (1 + s.inflation) - 1
            rows.append({"shock": s.id, "stock_share": share, "companies": n,
                         **bands({"loss": full, "loss_real": real, "vs_p0": full - control,
                                  "vs_p0_rm": full - control_rm}),
                         **{f"effect_{e}": float(single_[:, i].mean())
                            for i, e in enumerate(EFFECTS)},
                         "remainder": float(rest.mean())})  # fmt: skip
        spread.append(s.inputs())
        parts = {f: v for f, v in block_value.items()}
        single.append({"shock": s.id, **parts, "average company": float(value[held_now].mean())})
    check("today", "3 identity: single effects plus remainder are the full result", worst,
          study.limits["shock_sum"])  # fmt: skip
    lost = [{"companies_lost": k, "stock_share": share, "companies": n, "loss": -share * k / n}
            for k in study.companies_lost for share in study.shares
            for n in study.base.counts]  # fmt: skip
    inferred = pd.DataFrame({"id": [p.ids[i] for i in held_now], "beta": b.to_numpy(float)})
    where = [{"fund": f, "region": r, "currency": c, "giant": bool(g), "weight": float(w)}
             for f, (h_, ws) in funds.items()
             for r, c, g, w in zip(h_.region, h_.currency, h_.giant, ws, strict=True)]  # fmt: skip
    return {"shocks": pd.DataFrame(rows), "shock_inputs": pd.concat(spread, ignore_index=True),
            "shock_blocks": pd.DataFrame(single), "companies_lost": pd.DataFrame(lost),
            "betas": inferred, "fund_shares": pd.DataFrame(where),
            "giants": pd.DataFrame({"company": [p.ids[i] for i in top],
                                    "part_of_the_list": size[top] / size.sum()})}  # fmt: skip


# ---- liquidity and complexity ---------------------------------------------------------------
def _liquidity(
    study: CrisisStudy,
    m: Market,
    windows: Sequence[_Window],
    base: World,
    tables: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    p, q_ = m.panel, study.liquidity
    win = windows[-1]
    rows, work = [], []
    prices = m.real[win.start :]
    c0 = win.etfs(study.control, base).wealth[:, 0]
    bond_part = sum(w for b, w in study.control.items() if b not in m.equity)
    # The list at the bottom of each crisis: the last one before its end.
    for name, (_, b) in win.spans.items():
        q = int(np.flatnonzero(p.list_week <= b)[-1])
        held = win.picks[q - win.first]
        wealth = float(c0[b - win.start])
        need = q_["need_eur_a_year"] * prices[b - win.start] / prices[0]
        for share in study.shares:
            for n in study.base.counts:
                at = held[:, :n]
                amount = share * wealth / n
                traded = p.traded[q][at]
                known = np.where(traded > 0, traded, np.nan)
                day = amount / known
                value = np.full(at.shape, amount)
                cost = m.costs.shares(p, q, at, value, True).sum(1)
                hard = replace(m.costs, half_spread=m.costs.half_spread * q_["crisis_spread_times"])
                cost_hard = hard.shares(p, q, at, value, True).sum(1)
                rows.append({
                    "crisis": name, "list": p.weeks[p.list_week[q]].date(), "stock_share": share,
                    "companies": n, "position_eur": amount,
                    "largest_part_of_a_day": float(np.nanmax(day)),
                    "days_to_sell_all": float(np.ceil(np.nanmax(day) / q_["volume_share"])),
                    "trading_unknown": float(np.isnan(known).mean()),
                    "cost_of_selling_all": float(np.median(cost) / (share * wealth)),
                    "cost_in_a_crisis": float(np.median(cost_hard) / (share * wealth)),
                    "years_of_need_in_bonds": bond_part * wealth / need,
                })  # fmt: skip
    ref = tables["reference"].set_index("id").reindex(p.ids)
    money = ref["crncy"].fillna("EUR").to_numpy(str)
    country = ref["cntry_of_risk"].fillna("").to_numpy(str)
    lists = range(win.first, len(p.list_week))
    dead = p.ret == -1.0
    for n in study.base.counts:
        some = [row for q in list(lists)[::4] for row in win.picks[q - win.first][:200, :n]]
        hits = np.zeros(win.picks.shape[1])
        for q, stop in zip(lists, [*p.list_week[win.first + 1 :], len(p.weeks) - 1], strict=True):
            gone = dead[p.list_week[q] + 1 : stop + 1].any(0)
            hits += gone[win.picks[q - win.first][:, :n]].sum(1)
        work.append({"companies": n,
                     "currencies": float(np.mean([len(set(money[r])) for r in some])),
                     "dividend_tax_countries": float(np.mean([len(set(country[r])) for r in some])),
                     "total_losses_per_portfolio": float(hits.mean()),
                     "portfolios_with_a_total_loss": float((hits > 0).mean())})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(work)


# ---- report ---------------------------------------------------------------------------------
def write_crises(rep: CrisisReport, run: StagedRun, source: str) -> str:
    for k, df in rep.tables.items():
        df.to_csv(run.file(f"tables/{k}.csv"), index=False)
    md = _markdown(rep, source)
    run.write_text("study_report.md", md)
    return md


def _band(df: pd.DataFrame, cols: Mapping[str, str]) -> pd.DataFrame:
    def one(v: float, f: str) -> str:
        return "not yet" if np.isinf(v) else f"{v:{f}}"

    out = pd.DataFrame(index=df.index)
    for k, f in cols.items():
        if f"{k}_p50" not in df:
            continue
        lo, mid, hi = (df[f"{k}_p{q}"] for q in (10, 50, 90))
        out[k] = ["" if np.isnan(b) else one(b, f) if a == c
                  else f"{one(b, f)} ({one(a, f)} to {one(c, f)})"
                  for a, b, c in zip(lo, mid, hi, strict=True)]  # fmt: skip
    return out


def _show(df: pd.DataFrame, keys: Mapping[str, str], cols: Mapping[str, str]) -> str:
    df = df.reset_index(drop=True)
    b = _band(df, cols)
    return table(pd.concat([df[list(keys)], b], axis=1), {**keys, **dict.fromkeys(b, "")})


def _markdown(rep: CrisisReport, source: str) -> str:
    s, t = rep.study, rep.tables
    case = {"stock_share": ".0%", "companies": ""}
    own = {"end_real_eur": ",.0f", "growth_real": ".2%", "volatility": ".1%", "max_fall": ".1%",
           "max_fall_real": ".1%", "recovery_years_real": ".1f", "es95_month": ".1%",
           "es99_month": ".1%", "es95_year_real": ".1%",
           **{f"worst_{y}y_real": ".1%" for y in s.rolling_years}}  # fmt: skip
    vs = {"ahead_eur": ",.0f", "tracking_error": ".2%", "max_fall_vs": ".1%",
          "es95_month_vs": ".2%", **{f"worst_{y}y_vs": ".2%" for y in s.rolling_years},
          f"starts_behind_{max(s.rolling_years)}y": ".0%"}  # fmt: skip
    rm = {"ahead_eur_rm": ",.0f", "max_fall_vs_rm": ".1%"}
    risk = {"share_of_volatility": ".1%", "share_of_shortfall": ".1%",
            "share_of_equity_risk": ".1%", "actual_share": ".1%", "largest_share": ".1%",
            "sleeve_cost": ".2%",
            "orders_a_year": ".0f"}  # fmt: skip
    c = t["checks"]
    failed = c[~c["result"]]
    out = [
        f"# Crises and individual shares ({s.id})", "",
        f"- Source: {source}.",
        "- **Nothing is selected here.** No stock share and no number of companies is recommended; "
        "steps 5.10 and 5.11 are still to come.",
        *([f"- {s.note}"] if s.note else []),
        f"- Bands: middle result (10th to 90th percentile) of {s.base.sleeves:,} random portfolios "
        f"(hypothetical paths: {s.path_sleeves:,}). They count draws, they are not chances for the "
        "future. After costs, dividend tax and fund fees; real = euro-area HICP.",
        "- 0% is P0. The stock part comes out of the MSCI World fund; "
        "the part in shares of any kind stays the same.",
        f"- **Checks: {'all pass' if rep.passed else 'FAILED, do not use the results'}** "
        f"({len(c)} checks).", "",
    ]  # fmt: skip
    if len(failed):
        out += [table(failed, {"where": "", "check": "", "value": ".6f", "at_most": ".6f"}), ""]
    out += ["# Part 1: observed history"]
    for w in s.base.windows:
        for reading in (ZERO, ACTUAL):
            o = t["observed"]
            o = o[(o["window"] == w.id) & o["reading"].isin([reading, ""])]
            out += ["", f"## {w.label}: {rep.starts[w.id]} to {rep.end}, {reading}", "",
                    "On its own:", "", _show(o, case, own), "", "Against P0:", "",
                    _show(o[o["stock_share"] > 0], {**case, "behind_p0": ".0%"}, vs), "",
                    "Against P0-RM, and where the risk comes from:", "",
                    _show(o[o["stock_share"] > 0], {**case, "behind_p0_rm": ".0%"},
                          rm | risk)]  # fmt: skip
        q = t["matched"]
        out += ["", f"## P0-RM, {w.label}", "",
                table(q[q["window"] == w.id],
                      {**case, "equity_share": ".2%", "own_risk_of_a_company": ".0%",
                       "own_risk_weeks": "",
                       "end_real_eur": ",.0f", "volatility": ".1%",
                       "max_fall": ".1%"})]  # fmt: skip
    k = t["crises"]
    last = s.base.windows[-1].id
    out += ["", "The figures to quote are those as happened. At zero alpha the average stock part "
            "earns the index every week, so its middle loss equals that of P0 by construction; "
            "only the spread between portfolios says something."]  # fmt: skip
    for reading in (ACTUAL, ZERO):
        part = k[(k["window"] == last) & k["reading"].isin([reading, ""])]
        out += ["", f"## Past crises, {reading}", "",
                _show(part, {"crisis": "", "from": "", "to": "", **case},
                      {"loss": ".1%", "vs_p0": ".1%", "from_market_in_stock_part": ".1%",
                       "from_picks": ".1%", "years_to_real_recovery": ".1f"})]  # fmt: skip
    out += ["", "## Before the first stock list: the ETF portfolio only", "",
            table(t["etf_only"], {"crisis": "", "portfolio": "", "from": "", "to": "",
                                  "loss": ".1%", "loss_real": ".1%", "max_fall": ".1%"}),
            "", "## Sub-periods, growth a year against P0", "",
            _show(t["subperiods"][t["subperiods"]["window"] == last],
                  {"reading": "", "period": "", **case, "behind_p0": ".0%"},
                  {"growth_vs_p0": ".2%"}),
            "", "# Part 2: hypothetical paths", "",
            "Lost decades, high inflation and bonds that stop protecting change funds and "
            "companies alike, or only the bonds: they test the portfolio, not the stock part. "
            "Random picks hold few of the largest companies and fewer dollars than the world fund; "
            "so what hurts those flatters the stock part, and the opposite case stands beside it. "
            "The weight of the largest companies is their part of all companies on the list, which "
            "is approximate for the fund.", "",
            _show(t["paths"], {"case": "", **case, "behind_p0": ".0%"},
                  {"end_real_eur": ",.0f", "ahead_eur": ",.0f", "max_fall_real": ".1%",
                   "recovery_years_real": ".1f", "es95_month": ".1%", "worst_10y_real": ".1%",
                   "max_fall_vs": ".1%", "ahead_eur_rm": ",.0f"}),
            "", "Correlation of bonds with the world fund in \"bonds stop protecting\":", "",
            table(t["bond_correlation"], {"block": "", "weekly_before": ".2f", "weekly": ".2f",
                                          "monthly_before": ".2f", "monthly": ".2f"}),
            "", "# Part 3: hypothetical shocks to today's portfolio", "",
            _show(t["shocks"], {"shock": "", **case, "effect_shares": ".1%",
                                "effect_currencies": ".1%", "effect_rates": ".1%",
                                "remainder": ".1%"},
                  {"loss": ".1%", "loss_real": ".1%", "vs_p0": ".1%", "vs_p0_rm": ".1%"}),
            "", "Companies that go to zero, loss of the whole portfolio:", "",
            table(t["companies_lost"], {"companies_lost": "", **case, "loss": ".1%"}),
            "", "# Part 4: companies that earn more or less than the market", "",
            "Extra return a year before costs, for the whole period from 2005:", "",
            _show(t["extra_return"], {"extra_return": ".0%", **case, "behind_p0": ".0%"},
                  {"end_real_eur": ",.0f", "ahead_eur": ",.0f", "worst_10y_vs": ".2%",
                   "max_fall_vs": ".1%"}),
            "", "Extra return at which the middle portfolio is level with P0, ahead by "
            f"EUR {s.hurdle_eur:,.0f} (real), and at which 9 in 10 are level. "
            "Empty: outside the range that was run.", "",
            table(t["needed_return"], {**case, "level_with_p0": ".2%", "ahead_by_hurdle": ".2%",
                                       "nine_in_ten_level": ".2%"}),
            "", "# Liquidity and complexity", "",
            table(t["liquidity"], {"crisis": "", **case, "position_eur": ",.0f",
                                   "largest_part_of_a_day": ".3%", "days_to_sell_all": ".0f",
                                   "trading_unknown": ".2%",
                                   "cost_of_selling_all": ".2%", "cost_in_a_crisis": ".2%",
                                   "years_of_need_in_bonds": ".1f"}), "",
            table(t["complexity"], {"companies": "", "currencies": ".1f",
                                    "dividend_tax_countries": ".1f",
                                    "total_losses_per_portfolio": ".2f",
                                    "portfolios_with_a_total_loss": ".0%"}),
            "", "# Robustness (zero alpha, from 2005)", "",
            _show(t["robustness"], {"case": "", **case, "behind_p0": ".0%"},
                  {"end_real_eur": ",.0f", "ahead_eur": ",.0f", "tracking_error": ".2%",
                   "max_fall_vs": ".1%"})]  # fmt: skip
    return "\n".join(out) + "\n"
