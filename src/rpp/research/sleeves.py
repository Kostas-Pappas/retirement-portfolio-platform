"""Step 5.8: random stock sleeves (``rpp study``, kind ``sleeves``).

How much risk do 10, 15, 20 or 30 shares add when the picks have no skill? The study file says what
is run and how it is read; :mod:`rpp.backtest.sleeves` has the weekly program.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from rpp.backtest.report import HICP_ID, Inputs, Window, table
from rpp.backtest.sleeves import (
    Costs,
    Floats,
    Paths,
    Picks,
    Policy,
    StockPanel,
    build_panel,
    draw,
    expected_quarters,
    largest,
    simulate,
)
from rpp.portfolio.definitions import Check, Portfolio, RebalanceRule
from rpp.research.study import MAIN, Outcome, Runner, read_windows
from rpp.storage.runs import StagedRun
from rpp.tax.model import TaxClass
from rpp.universe.etf.build import FX_ID
from rpp.universe.stocks.eligible import StockRules, eligible
from rpp.universe.stocks.returns import weekly_payouts, weekly_returns_eur

ZERO, ACTUAL = "zero alpha", "as happened"
WEEKS = 52
RM_SHARES = np.round(np.arange(0.30, 1.0001, 0.05), 2)  # equity shares of P0-RM that are run


@dataclass(frozen=True)
class Sensitivity:
    id: str
    replaced_per_year: float | None = None
    draw: str = "equal"
    drift: bool = False
    cost_multiplier: float = 1.0


@dataclass(frozen=True)
class SleeveStudy:
    id: str
    etf_book: Mapping[str, float]
    stand_in: str
    sleeve: float
    rule: RebalanceRule
    min_trade_eur: float
    windows: Sequence[Window]
    sleeves: int
    seed: int
    counts: Sequence[int]
    weightings: Sequence[str]
    replaced_per_year: float
    half_spread_bps: float
    conversion_bps: float
    behind_by_eur: Sequence[float]
    sensitivities: Sequence[Sensitivity]
    largest: bool
    limits: Mapping[str, Any]

    def __post_init__(self) -> None:
        if abs(sum(self.etf_book.values()) + self.sleeve - 1) > 1e-9:
            raise ValueError("the ETF book and the sleeve must sum to 1")
        if self.stand_in not in self.etf_book:
            raise ValueError("the stand-in must be a block of the ETF book")
        if set(self.weightings) - {"equal", "size"} or self.rule.check is not Check.QUARTERLY:
            raise ValueError("weightings are equal or size, and the check is quarterly")
        if {s.draw for s in self.sensitivities} - {"equal", "size"}:
            raise ValueError("draw is equal or size")

    @property
    def blocks(self) -> set[str]:
        return set(self.etf_book)

    @property
    def control(self) -> dict[str, float]:
        """P0: the stand-in instead of the shares."""
        return {b: w + self.sleeve * (b == self.stand_in) for b, w in self.etf_book.items()}


def load_sleeves(path: Path) -> SleeveStudy:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SleeveStudy(
        id=str(raw["id"]), etf_book=raw["etf_book"], stand_in=str(raw["stand_in"]),
        sleeve=float(raw["sleeve"]), rule=RebalanceRule(Check(raw["check"])),
        min_trade_eur=float(raw["min_trade_eur"]), windows=read_windows(raw["windows"]),
        sleeves=int(raw["sleeves"]), seed=int(raw["seed"]),
        counts=[int(n) for n in raw["counts"]], weightings=[str(x) for x in raw["weightings"]],
        replaced_per_year=float(raw["replaced_per_year"]),
        half_spread_bps=float(raw["half_spread_bps"]), conversion_bps=float(raw["conversion_bps"]),
        behind_by_eur=[float(x) for x in raw["behind_by_eur"]],
        sensitivities=[Sensitivity(**s) for s in raw["sensitivities"]],
        largest=bool(raw["largest"]), limits=raw["limits"],
    )  # fmt: skip


@dataclass(frozen=True)
class Market:
    """What every run of a period shares. Returns are weekly, on the panel's weeks."""

    panel: StockPanel
    blocks: list[str]
    etf: Floats
    index: Floats  # the zero-alpha index in EUR
    cash: Floats
    real: Floats  # price level
    costs: Costs
    equity: list[str]  # blocks that hold shares


def _on(s: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    return s.reindex(s.index.union(days)).ffill().reindex(days)


def build_market(
    study: SleeveStudy, x: Inputs, tables: dict[str, pd.DataFrame], rules: StockRules
) -> Market:
    stocks = weekly_returns_eur(tables, rules.paid_after_collapse, rules.total_loss)
    cash, fx = x.data.cash_index(), x.data.series(FX_ID, "px_last")
    greek = x.tax.scenarios[MAIN].rules[TaxClass.FOREIGN_STOCK].distributions
    last = min(stocks.ret.index[-1], pd.Timestamp(x.end))
    ret = stocks.ret[stocks.ret.index <= last]
    panel = build_panel(ret, weekly_payouts(tables, stocks.log), eligible(tables, rules), tables,
                        cash, fx, x.costs, x.tax, greek)  # fmt: skip
    weeks = panel.weeks
    blocks = sorted(study.blocks)
    levels = pd.DataFrame({b: _on(x.histories[b].series["level"], weeks) for b in blocks})
    of = {b.id: b for b in x.blocks}
    layer = of[study.stand_in].index
    if layer is None:
        raise ValueError(f"{study.stand_in} has no index")
    usd = _on(fx, weeks)
    index = _on(x.data.series(layer.id, "px_last"), weeks) / usd
    run = Runner(set(blocks), [], x, "")
    half = np.array([run.spreads.bps(run.fund[b].listing) / 2e4 for b in blocks])
    costs = Costs(x.costs, usd.to_numpy(float)[panel.list_week], half,
                  study.half_spread_bps / 1e4, study.conversion_bps / 1e4)  # fmt: skip

    def change(s: Any) -> Floats:
        return np.asarray((s / s.shift() - 1).to_numpy(float))

    return Market(panel, blocks, change(levels), change(index), change(_on(cash, weeks)),
                  _on(x.data.series(HICP_ID, "px_last"), weeks).to_numpy(float), costs,
                  [b for b in blocks if of[b].group == "equity"])  # fmt: skip


def first_list(p: StockPanel, start: date) -> int:
    """The first list bought at the start of the period (at most a week before it)."""
    buy = p.weeks[p.list_week]
    return int(np.flatnonzero(buy >= pd.Timestamp(start) - pd.Timedelta(days=7))[0])


def measure(m: Market, paths: Paths, capital: float) -> pd.DataFrame:
    """One row per portfolio."""
    w0 = len(m.panel.weeks) - len(paths.weeks)
    yrs = (len(paths.weeks) - 1) * 7 / 365.25
    level = m.real[w0:] / m.real[w0]
    v = paths.wealth
    out = {"end_eur": v[-1], "end_real_eur": v[-1] / level[-1],
           "cagr": (v[-1] / capital) ** (1 / yrs) - 1,
           "cagr_real": (v[-1] / level[-1] / capital) ** (1 / yrs) - 1}  # fmt: skip
    # Months: from the last Friday of one to the last Friday of the next, complete ones only.
    month = paths.weeks.to_period("M")
    after = (paths.weeks + pd.Timedelta(days=7)).to_period("M")
    ends = np.flatnonzero(np.asarray(month != after))
    mv = v[np.unique(np.r_[0, ends])]
    r = mv[1:] / mv[:-1] - 1
    out["volatility"] = r.std(axis=0, ddof=1) * np.sqrt(12)
    cut = np.quantile(r, 0.05, axis=0)
    out["es95_monthly"] = -np.where(r <= cut, r, 0.0).sum(0) / (r <= cut).sum(0)
    out["max_drawdown"] = (v / np.maximum.accumulate(v, axis=0) - 1).min(axis=0)
    return pd.DataFrame(out)


def sleeve_figures(study: SleeveStudy, m: Market, paths: Paths) -> pd.DataFrame:
    """The sleeve's own risk, its share of the equity book's risk (E-10), turnover and costs."""
    s = paths.sleeve_ret
    lo = len(m.panel.weeks) - len(s)
    yrs = len(s) * 7 / 365.25
    te = (s - m.index[lo:, None]).std(axis=0, ddof=1) * np.sqrt(WEEKS)
    etf = m.etf[lo:]
    at = [m.blocks.index(b) for b in m.equity]
    w = np.array([study.etf_book[b] for b in m.equity])
    capital_share = study.sleeve / (study.sleeve + w.sum())
    book = etf[:, at] @ (w / w.sum())
    a = capital_share
    ds, db = s - s.mean(0), book - book.mean()
    cov = ds.T @ db / (len(s) - 1)
    vs, vb = ds.var(axis=0, ddof=1), float(db.var(ddof=1))
    whole = a * a * vs + 2 * a * (1 - a) * cov + (1 - a) ** 2 * vb
    return pd.DataFrame({
        "tracking_error": te, "sleeve_volatility": np.sqrt(vs * WEEKS),
        "equity_capital_share": a, "equity_risk_share": (a * a * vs + a * (1 - a) * cov) / whole,
        "turnover": paths.bought_eur / paths.sleeve_mean_eur / yrs,
        "sleeve_cost": paths.sleeve_cost_eur / paths.sleeve_mean_eur / yrs,
    })  # fmt: skip


@dataclass
class SleeveReport:
    study: SleeveStudy
    starts: dict[str, date]
    end: date
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    paths: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def passed(self) -> bool:
        return bool(self.tables["checks"]["result"].all())


SHOWN = ("cagr_real", "end_real_eur", "volatility", "max_drawdown", "es95_monthly",
         "equity_capital_share", "equity_risk_share", "tracking_error", "sleeve_volatility",
         "turnover", "sleeve_cost")  # fmt: skip


def _growth(r: Floats) -> float:
    """Growth per year of weekly returns."""
    return float(np.exp(np.log1p(r).mean() * 365.25 / 7) - 1)


class _Period:
    """All runs of one period."""

    def __init__(
        self, study: SleeveStudy, m: Market, w: Window, number: int, capital: float
    ) -> None:
        self.study, self.m, self.id, self.number, self.capital = study, m, w.id, number, capital
        self.first = first_list(m.panel, w.start)
        self.start = int(m.panel.list_week[self.first])
        book = np.array([study.etf_book[b] for b in m.blocks])
        self.book = book / book.sum()
        self.control = measure(m, self.etfs(study.control), capital).iloc[0]
        self._matched()

    def etfs(self, weights: Mapping[str, float]) -> Paths:
        w = np.array([weights[b] for b in self.m.blocks])
        return simulate(self.m.panel, self.first, None, self.m.etf, w, Policy(0.0), self.m.costs,
                        self.capital)  # fmt: skip

    def _matched(self) -> None:
        """P0 with other shares of equity, for the comparison at the same volatility."""
        c = self.study.control
        whole = sum(c[b] for b in self.m.equity)
        rows = []
        for e in RM_SHARES:
            w = {b: x * (e / whole if b in self.m.equity else (1 - e) / (1 - whole))
                 for b, x in c.items()}  # fmt: skip
            rows.append(measure(self.m, self.etfs(w), self.capital).iloc[0])
        self.matched = pd.DataFrame(rows).assign(equity=RM_SHARES).sort_values("volatility")

    def picks(self, replaced: float, by_size: bool, number: int) -> Picks:
        s = self.study
        return draw(self.m.panel, self.first, s.sleeves, max(s.counts), replaced,
                    [s.seed, self.number, number], by_size)  # fmt: skip

    def run(
        self, picks: Picks, policy: Policy, costs: Costs, zero: bool
    ) -> tuple[Paths, Paths | None]:
        """As happened, and at zero alpha: the average sleeve then earns the index."""
        args = (self.m.panel, self.first, picks, self.m.etf, self.book, policy, costs)
        raw = simulate(*args, self.capital)
        if not zero:
            return raw, None
        shift = self.m.index[self.start + 1 :] - raw.sleeve_ret.mean(axis=1)
        return raw, simulate(*args, self.capital, shift)

    def rows(self, paths: Paths) -> pd.DataFrame:
        own = sleeve_figures(self.study, self.m, paths)
        a = pd.concat([measure(self.m, paths, self.capital), own], axis=1)
        a["behind_eur"] = self.control["end_real_eur"] - a["end_real_eur"]
        vol = self.matched["volatility"].to_numpy(float)
        for k in ("cagr_real", "max_drawdown"):
            got = np.interp(a["volatility"], vol, self.matched[k].to_numpy(float),
                            left=np.nan, right=np.nan)  # fmt: skip
            a[f"rm_{k}"] = got
        return a


def summarise(study: SleeveStudy, a: pd.DataFrame, control: pd.Series) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in SHOWN:
        p10, p50, p90 = np.quantile(a[k], [0.10, 0.50, 0.90])
        out |= {f"{k}_p10": p10, f"{k}_p50": p50, f"{k}_p90": p90}
    out["behind_p0"] = float((a["behind_eur"] > 0).mean())
    for x in study.behind_by_eur:
        out[f"behind_p0_by_{x:.0f}"] = float((a["behind_eur"] > x).mean())
    can = a["rm_cagr_real"].notna()
    out["matched"] = float(can.mean())
    out["behind_p0_rm"] = float((a["cagr_real"] < a["rm_cagr_real"])[can].mean())
    out["median_gap_growth"] = out["cagr_real_p50"] - float(control["cagr_real"])
    out["median_gap_eur"] = out["end_real_eur_p50"] - float(control["end_real_eur"])
    return out


def _equity_book(study: SleeveStudy, m: Market, start: int) -> tuple[float, float, float]:
    """Sharpe ratio and volatility of P0's shares, and the sleeve's part of them."""
    c = study.control
    w = np.array([c[b] for b in m.equity])
    r = m.etf[start + 1 :][:, [m.blocks.index(b) for b in m.equity]] @ (w / w.sum())
    vol = float(r.std(ddof=1) * np.sqrt(WEEKS))
    over = r - m.cash[start + 1 :]
    return float(over.mean() * WEEKS) / vol, vol, study.sleeve / float(w.sum())


def _ledger_check(
    study: SleeveStudy, m: Market, per: _Period, o: Outcome
) -> list[tuple[str, float, str]]:
    """P0 over the same weeks in the daily ledger and in the weekly program."""
    nav = o.result.nav()
    weeks = m.panel.weeks[per.start :]
    weeks = weeks[weeks >= nav.index[0]]
    a = _on(nav, weeks).pct_change().to_numpy(float)[1:]
    v = per.etfs(study.control).wealth[:, 0]
    b = np.asarray(v[1:] / v[:-1] - 1, dtype=np.float64)[-len(a) :]
    gap = abs(_growth(a) - _growth(b))
    vol = abs(float(a.std(ddof=1) - b.std(ddof=1))) * np.sqrt(WEEKS)
    return [
        ("1 P0, weekly program against ledger: growth", gap, "control_growth_gap"),
        ("1 P0, weekly program against ledger: volatility", vol, "control_volatility_gap"),
    ]  # fmt: skip


def run_sleeves(
    study: SleeveStudy, x: Inputs, tables: dict[str, pd.DataFrame], rules: StockRules,
    context: str, say: Callable[[str], None] = lambda _: None,
) -> SleeveReport:  # fmt: skip
    m = build_market(study, x, tables, rules)
    say(f"{len(m.panel.ids)} companies, {len(m.panel.list_week)} lists")
    cap = x.capital_eur
    ledger = Runner(study.blocks, study.windows, x, context)
    p0 = Portfolio("P0", "P0", {"etf": study.control}, True, study.rule, study.min_trade_eur)
    main: list[dict[str, Any]] = []
    other: list[dict[str, Any]] = []
    top: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    hurdle: list[dict[str, Any]] = []
    small_now: list[dict[str, Any]] = []
    every: list[pd.DataFrame] = []
    starts = {}

    def check(w: str, name: str, value: float, low: float, high: float) -> None:
        checks.append({"window": w, "check": name, "value": value, "at_least": low,
                       "at_most": high, "result": bool(low <= value <= high)})  # fmt: skip

    for number, win in enumerate(study.windows):
        per = _Period(study, m, win, number, cap)
        starts[win.id] = m.panel.weeks[per.start].date()
        controls.append({"window": win.id, "portfolio": "P0", **per.control.to_dict()})
        for name, value, limit in _ledger_check(study, m, per, ledger.run("P0", win.id, p0)):
            check(win.id, name, value, 0.0, float(study.limits[limit]))
        picks = per.picks(study.replaced_per_year, False, 0)

        # Check 2: no costs and no skipped orders, so that every quarter starts at equal weights.
        n = max(study.counts)
        free = simulate(m.panel, per.first, picks, m.etf, per.book, Policy(study.sleeve),
                        replace(m.costs, multiplier=0.0), cap)  # fmt: skip
        want = expected_quarters(m.panel, per.first, study.replaced_per_year)
        at = [*(m.panel.list_week[per.first :] - per.start), len(free.sleeve_ret)]
        got = np.array([np.prod(1 + free.sleeve_ret[a:b], axis=0).mean() - 1
                        for a, b in pairwise(at)])  # fmt: skip
        years = len(free.sleeve_ret) * 7 / 365.25
        gap = float(np.log1p(got).sum() - np.log1p(want).sum()) / years
        check(win.id, "2 average drawn sleeve against its expected return", abs(gap), 0.0,
              float(study.limits["expected_growth_gap"]))  # fmt: skip
        say(f"{win.id}: checks done")

        te: dict[tuple[str, int], float] = {}
        sharpe, vol, part = _equity_book(study, m, per.start)
        for how in study.weightings:
            policy = Policy(study.sleeve, how == "size", False, study.min_trade_eur)
            for n in study.counts:
                raw, zero = per.run(picks[:, :, :n], policy, m.costs, True)
                assert zero is not None
                key = {"window": win.id, "weights": how, "companies": n}
                gap = _growth(zero.sleeve_ret.mean(axis=1)) - _growth(m.index[per.start + 1 :])
                check(win.id, f"3 average zero-alpha sleeve against the index: {n}, {how}",
                      abs(gap), 0.0, float(study.limits["zero_alpha_gap"]))  # fmt: skip
                for reading, p in ((ZERO, zero), (ACTUAL, raw)):
                    a = per.rows(p)
                    got_ = summarise(study, a, per.control)
                    main.append({**key, "reading": reading, **got_})
                    every.append(a.assign(**key, reading=reading, sleeve=np.arange(len(a))))
                    off, extra = got_["tracking_error_p50"], got_["sleeve_cost_p50"]
                    if reading == ZERO:
                        te[how, n] = off
                    alpha = sharpe * part * off**2 / (2 * vol)
                    hurdle.append({**key, "reading": reading, "quoted": reading == ACTUAL,
                                   "sharpe": sharpe, "equity_volatility": vol,
                                   "share_of_equity": part, "tracking_error": off,
                                   "alpha_risk": alpha, "alpha_cost": extra,
                                   "alpha": alpha + extra})  # fmt: skip
                say(f"{win.id}: {n} companies, {how} done")
        q = np.arange(per.first, len(m.panel.list_week))[:, None, None]
        under = m.panel.size[q, picks] < rules.min_market_cap_eur
        for n in study.counts:
            by_list = [float(u[:, :n].mean()) for u in under]
            small_now.append({"window": win.id, "companies": n,
                              "below_size_floor": sum(by_list) / len(by_list),
                              "below_size_floor_at_worst": max(by_list)})  # fmt: skip
        lo, hi = study.limits["tracking_ratio"]
        small, big = min(study.counts), max(study.counts)
        check(win.id, f"4 tracking error, {small} against {big} companies (equal weights)",
              te["equal", small] / te["equal", big], float(lo), float(hi))  # fmt: skip

        for i, s in enumerate(study.sensitivities):
            same = s.replaced_per_year is None and s.draw == "equal"
            rate = study.replaced_per_year if s.replaced_per_year is None else s.replaced_per_year
            drawn = picks if same else per.picks(rate, s.draw == "size", i + 1)
            policy = Policy(study.sleeve, False, s.drift, study.min_trade_eur)
            costs = replace(m.costs, multiplier=s.cost_multiplier)
            for n in study.counts:
                _, zero = per.run(drawn[:, :, :n], policy, costs, True)
                assert zero is not None
                other.append({"window": win.id, "case": s.id, "companies": n,
                              **summarise(study, per.rows(zero), per.control)})  # fmt: skip
            say(f"{win.id}: {s.id} done")
        for n in study.counts if study.largest else ():
            biggest = largest(m.panel, per.first, n)
            for how in study.weightings:
                policy = Policy(study.sleeve, how == "size", False, study.min_trade_eur)
                raw, _ = per.run(biggest, policy, m.costs, False)
                top.append({"window": win.id, "weights": how, "companies": n,
                            **per.rows(raw).iloc[0].to_dict()})  # fmt: skip
        rm = per.matched
        for _, r in rm.iterrows():
            same_columns = {k: r[k] for k in per.control.index}
            controls.append({"window": win.id, "portfolio": f"P0 with {r['equity']:.0%} shares",
                             **same_columns})  # fmt: skip

    out = {"checks": checks, "controls": controls, "sleeves": main, "hurdle_alpha": hurdle,
           "below_size_floor": small_now, "sensitivities": other, "largest": top}  # fmt: skip
    return SleeveReport(study, starts, m.panel.weeks[-1].date(),
                        {k: pd.DataFrame(v) for k, v in out.items()},
                        pd.concat(every, ignore_index=True))  # fmt: skip


def write_sleeves(rep: SleeveReport, run: StagedRun, source: str) -> str:
    for k, df in rep.tables.items():
        df.to_csv(run.file(f"tables/{k}.csv"), index=False)
    small = rep.paths.astype({c: "float32" for c in rep.paths.select_dtypes("float64").columns})
    small.to_parquet(run.file("data/sleeves.parquet"), index=False)
    md = _markdown(rep, source)
    run.write_text("study_report.md", md)
    return md


def _band(df: pd.DataFrame, cols: Mapping[str, str]) -> pd.DataFrame:
    """Columns ``x_p10``, ``x_p50``, ``x_p90`` as one text: median (10th to 90th percentile)."""
    out = pd.DataFrame(index=df.index)
    for k, f in cols.items():
        out[k] = [f"{b:{f}} ({a:{f}} to {c:{f}})" for a, b, c in
                  zip(df[f"{k}_p10"], df[f"{k}_p50"], df[f"{k}_p90"], strict=True)]  # fmt: skip
    return out


def _markdown(rep: SleeveReport, source: str) -> str:
    s, t = rep.study, rep.tables
    bands = {"cagr_real": ".1%", "end_real_eur": ",.0f", "volatility": ".1%",
             "max_drawdown": ".0%", "es95_monthly": ".1%", "equity_risk_share": ".0%",
             "tracking_error": ".1%", "turnover": ".0%", "sleeve_cost": ".2%"}  # fmt: skip
    odds = {"behind_p0": ".0%", **{f"behind_p0_by_{x:.0f}": ".0%" for x in s.behind_by_eur},
            "behind_p0_rm": ".0%", "median_gap_growth": ".2%",
            "median_gap_eur": ",.0f"}  # fmt: skip
    out = [
        f"# Random stock portfolios ({s.id})", "",
        f"- Source: {source}.",
        f"- {s.sleeves:,} random sleeves per case; {s.sleeve:.0%} of the portfolio. Research "
        "output on past data, not a forecast. It says nothing about the client's own picks.",
        "- Bands: median (10th to 90th percentile). After trading costs, dividend tax and fund "
        "fees; real = euro-area HICP; volatility and shortfall from monthly returns, worst fall "
        "from weekly ones.",
        "- P0-RM: P0 with another share of bonds, so that its volatility equals the sleeve "
        "portfolio's.",
        "- Percentages count draws over one past; they are not chances for the future. At zero "
        "alpha the gap to P0 holds trading costs, the loss from volatility, and what the fund "
        "earned above the net index.",
        "- Fractions of shares are assumed; Tokyo's lots of 100 would rule out some companies.",
        f"- **Checks: {'all pass' if rep.passed else 'FAILED, do not use the results'}.**", "",
        table(t["checks"], {"window": "", "check": "", "value": ".4f", "at_least": ".4f",
                            "at_most": ".4f", "result": ""}),
    ]  # fmt: skip
    for w in s.windows:
        c = t["controls"]
        p0 = c[(c["window"] == w.id) & (c["portfolio"] == "P0")].iloc[0]
        out += ["", f"## {w.label}: {rep.starts[w.id]} to {rep.end}", "",
                f"P0: {p0['cagr_real']:.2%} a year real, EUR {p0['end_real_eur']:,.0f} at the end "
                f"(real), volatility {p0['volatility']:.1%}, worst fall {p0['max_drawdown']:.0%}, "
                f"monthly shortfall {p0['es95_monthly']:.1%}."]  # fmt: skip
        for reading in (ZERO, ACTUAL):
            a = t["sleeves"]
            a = a[(a["window"] == w.id) & (a["reading"] == reading)].reset_index(drop=True)
            keys = a[["companies", "weights"]]
            out += ["", f"### {reading.capitalize()}", "",
                    table(pd.concat([keys, _band(a, bands)], axis=1),
                          {"companies": "", "weights": "", **dict.fromkeys(bands, "")}), "",
                    table(a, {"companies": "", "weights": "", **odds})]  # fmt: skip
        h = t["hurdle_alpha"]
        out += ["", "### Hurdle alpha a year, for intuition only", "",
                "Quoted: the rows with the tracking error as happened.", "",
                table(h[h["window"] == w.id],
                      {"companies": "", "weights": "", "reading": "", "tracking_error": ".1%",
                       "alpha_risk": ".2%", "alpha_cost": ".2%", "alpha": ".2%"})]  # fmt: skip
        f = t["below_size_floor"]
        out += ["", "### Share of the sleeve's companies below the size floor", "",
                table(f[f["window"] == w.id],
                      {"companies": "", "below_size_floor": ".1%",
                       "below_size_floor_at_worst": ".1%"})]  # fmt: skip
        o = t["sensitivities"]
        o = o[o["window"] == w.id].reset_index(drop=True)
        some = {k: bands[k] for k in ("cagr_real", "volatility", "equity_risk_share",
                                      "tracking_error", "turnover", "sleeve_cost")}  # fmt: skip
        out += ["", "### Sensitivities (zero alpha, equal weights)", "",
                table(pd.concat([o[["case", "companies"]], _band(o, some)], axis=1),
                      {"case": "", "companies": "", **dict.fromkeys(some, "")}), "",
                table(o, {"case": "", "companies": "", **odds})]  # fmt: skip
        if len(t["largest"]):
            g = t["largest"]
            cols = {k: f for k, f in bands.items() if k in g}
            out += ["", "### The largest companies, as happened (yardstick only)", "",
                    table(g[g["window"] == w.id], {"companies": "", "weights": "", **cols,
                                                   "behind_eur": ",.0f"})]  # fmt: skip
    return "\n".join(out) + "\n"
