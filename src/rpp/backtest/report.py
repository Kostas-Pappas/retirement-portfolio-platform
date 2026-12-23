"""Step 5.6 backtest report: every portfolio in every period under every tax scenario
(``rpp backtest``), published as one immutable run of the workspace.

* Volatility, Sharpe and Sortino use complete monthly returns: funds, indices and US ETFs close
  hours apart, which makes daily returns of a mix look less correlated than they are. Drawdowns use
  daily values. VaR and expected shortfall are given for both.
* Figures are after Greek tax owed, costs and fund fees, in EUR. ``after_sale_eur`` also takes off
  the tax due if everything were sold on the last day.
* Results on proxies, provisional weights or unconfirmed tax rules say so in their row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from rpp.analytics import attribution as attr
from rpp.analytics import exposure, risk
from rpp.analytics import performance as perf
from rpp.backtest.engine import (
    BacktestResult,
    Fund,
    common_start,
    eurusd_rows,
    funds,
    model_market,
    run_backtest,
)
from rpp.backtest.ledger import MarketData
from rpp.config.models import TaxScenarioId
from rpp.costs.ibkr import CostSchedule
from rpp.costs.spread import SpreadModel
from rpp.portfolio.definitions import Portfolio, load_portfolios
from rpp.storage.runs import StagedRun
from rpp.tax import TaxConfig
from rpp.universe.etf.build import BlockHistory, UniverseData, _weekly
from rpp.universe.etf.registry import Block

HICP_ID = "CPALEMU Index"  # euro-area HICP, all items (decision D5-02)
MAIN = TaxScenarioId.BASE
ROLLING_YEARS = (1, 3, 5, 10)
RISK_WEEKS = "W-FRI"
# Gate: model against the funds' real closes over the years they all trade. The closes are struck
# hours from the NAV, so only the yearly return is held tight; the tracking error is shown.
MAX_LISTING_GAP = 0.0025
EXACT = 1e-8
# Spreads are today's for every year. These multiples of them, over the whole history, are an upper
# bound for the wide spreads of a crisis such as 2008, which lasted months.
SPREAD_MULTIPLES = (1, 5, 10)
_AT_TARGET = (
    "At the target weights, with one covariance of weekly returns over the whole period: not the "
    "drifting weights or changing risk of each day."
)
NOTES: dict[str, list[str]] = {
    "risk_contributions": [_AT_TARGET, ""],
    "equity_risk_budget": [_AT_TARGET, ""],
    "spread_sensitivity": [
        "Today's bid-ask spreads are used for every year; here they are 5 and 10 times wider in "
        "every year, more than a crisis of a few months would cost.", ""],
}  # fmt: skip


@dataclass(frozen=True)
class Window:
    id: str
    label: str
    start: date
    end: date | None = None


@dataclass(frozen=True)
class Plan:
    """The portfolio file: what to run and which periods to show."""

    portfolios: list[Portfolio]
    windows: list[Window]
    subperiods: list[Window]
    stress: list[Window]


def load_plan(path: Path) -> Plan:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    def read(key: str) -> list[Window]:
        return [Window(str(w["id"]), str(w.get("label", w["id"])), w["start"], w.get("end"))
                for w in raw.get(key) or []]  # fmt: skip

    return Plan(load_portfolios(path), read("windows"), read("subperiods"), read("stress"))


@dataclass
class Inputs:
    data: UniverseData
    blocks: Sequence[Block]
    histories: Mapping[str, BlockHistory]
    scores: pd.DataFrame
    tax: TaxConfig
    costs: CostSchedule
    capital_eur: float
    end: date
    splits: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class BacktestReport:
    results: dict[tuple[str, str, str], BacktestResult]  # (window, portfolio, tax scenario)
    tables: dict[str, pd.DataFrame]
    gate: pd.DataFrame
    end: date

    @property
    def passed(self) -> bool:
        return bool(self.gate["result"].all())


def complete_months(returns: pd.Series) -> pd.Series:
    """Monthly returns without a last month that is still running."""
    m = perf.monthly_returns(returns)
    last = m.index[-1]
    rest = pd.bdate_range(last + pd.Timedelta(days=1), last + pd.offsets.MonthEnd(0))
    return m.iloc[:-1] if len(rest) > 2 else m  # up to two holidays may end a month


def metrics(res: BacktestResult, cash: pd.Series, hicp: pd.Series) -> dict[str, Any]:
    """One row of the summary table."""
    nav, flows = res.nav(), res.flows()
    r = perf.twr_returns(nav, flows)
    days = pd.DatetimeIndex(r.index)
    real = perf.real_returns(r, hicp)
    m = complete_months(r)
    mx = m - risk.cash_returns(cash, pd.DatetimeIndex(m.index))
    # The first month's cash return runs from the first day of the backtest.
    first = pd.DatetimeIndex([days[0], m.index[0]])
    mx.iloc[0] = m.iloc[0] - risk.cash_returns(cash, first).iloc[-1]
    dd = perf.drawdowns(r)
    longest = max(dd, key=lambda d: d.days)
    last = res.daily.iloc[-1]
    j = res.ledger.journal
    trades = j[j["kind"].isin(["buy", "sell"])]
    later = trades[pd.to_datetime(trades["date"]) > days[0]]
    bought = float((later["units"] * later["price"]).abs().sum())
    yrs = perf.years(days)
    level = float(perf.deflator(hicp, days).iloc[-1])
    cal = m.groupby(pd.DatetimeIndex(m.index).year)
    whole = {int(y): float((1 + g).prod() - 1) for y, g in cal if len(g) == 12}
    worst = min(whole, key=lambda y: whole[y]) if whole else None
    row: dict[str, Any] = {
        "start": days[0].date(), "end": days[-1].date(), "years": yrs,
        "end_eur": float(nav.iloc[-1]), "end_real_eur": float(nav.iloc[-1]) / level,
        "after_sale_eur": float(nav.iloc[-1] - last["latent_tax_eur"]),
        "cagr": perf.cagr(r), "cagr_real": perf.cagr(real),
        "irr": perf.money_weighted(float(nav.iloc[-1]), flows),
        "cash_cagr": perf.cagr(risk.cash_returns(cash, days)),
        "vol_monthly": risk.volatility(m, 12), "vol_daily": risk.volatility(
            r.iloc[1:], risk.periods_per_year(r)),
        "downside_dev": risk.downside_deviation(mx, 12),
        "sharpe": risk.sharpe(mx, 12), "sortino": risk.sortino(mx, 12), "calmar": risk.calmar(r),
        "max_drawdown": dd[0].depth, "max_drawdown_eur": float((nav - nav.cummax()).min()),
        "dd_peak": dd[0].peak.date(), "dd_trough": dd[0].trough.date(),
        "dd_recovered": dd[0].recovered.date() if dd[0].recovered is not None else None,
        "longest_underwater_days": longest.days,
        "worst_year": worst, "worst_year_return": whole[worst] if worst else np.nan,
        "turnover_per_year": bought / 2 / float(nav.mean()) / yrs,
        "rebalances": len(res.rebalances),
        "fees_eur": float(trades["fees"].sum()), "spread_eur": float(trades["spread_cost"].sum()),
        "greek_tax_paid_eur": float(last["tax_paid_eur"]),
        "greek_tax_owed_eur": float(last["tax_owed_eur"]),
        "latent_tax_eur": float(last["latent_tax_eur"]),
        "proxy_share": float(res.proxy_share.mean()) if len(res.proxy_share) else np.nan,
    }  # fmt: skip
    for name, x in (("daily", r.iloc[1:]), ("monthly", m)):
        for level_ in (0.95, 0.99):
            for method in risk.METHODS:
                v, es = risk.var_cvar(x, level_, method)
                row[f"var{level_ * 100:.0f}_{name}_{method}"] = v
                row[f"es{level_ * 100:.0f}_{name}_{method}"] = es
    return row


def _keys(window: Window, res: BacktestResult) -> dict[str, Any]:
    return {"window": window.id, "portfolio": res.portfolio.id, "scenario": res.scenario.value}


def _risk_rows(
    keys: dict[str, Any], res: BacktestResult, histories: Mapping[str, BlockHistory]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Risk contributions at target weights from weekly returns over the run, and E-10."""
    p = res.portfolio
    days = res.daily.index
    lv = pd.DataFrame({b: histories[b].series["level"] for b in p.weights}).ffill()
    lv = lv[(lv.index >= days[0]) & (lv.index <= days[-1])]
    wk = lv.resample(RISK_WEEKS).last().pct_change().dropna()
    cov = wk.cov() * 52
    w = pd.Series(p.weights)
    vol = attr.volatility_contributions(w, cov)
    es = attr.shortfall_contributions(w, wk, 0.95)
    rows = [
        {**keys, "block": b, "weight": w[b], "vol_contribution": vol[b],
         "vol_share": vol[b] / vol.sum(), "es95_weekly_contribution": es[b],
         "es95_share": es[b] / es.sum()}
        for b in w.index
    ]  # fmt: skip
    groups = {b: f.group for b, f in res.funds.items()}
    return rows, {**keys, **attr.equity_budget(p, groups, cov)}


def _listing_check(
    p: Portfolio, x: Inputs, fund: Mapping[str, Fund], model: MarketData, spreads: SpreadModel
) -> dict[str, Any]:
    """The same portfolio on the funds' real closes and on the model, over the same days."""
    px = x.data.prices
    ids = [fund[b].listing for b in p.weights]
    px = px[px["id"].isin(ids) & (px["field"] == "px_last")]
    # From the day every fund's own prices are what the model uses.
    own = [s.index[s["layer"].isin(("ucits", "ucits_close"))][0]
           for s in (x.histories[b].series for b in p.weights)]  # fmt: skip
    start = max(own).date()
    div, spl = (d[d["id"].isin(ids)] if len(d) else d for d in (x.data.dividends, x.splits))
    real = MarketData(pd.concat([px, eurusd_rows(x.data.prices)]), div, spl)
    common = {"histories": x.histories, "fund": fund, "costs": x.costs, "spreads": spreads,
              "tax": x.tax, "scenario": MAIN, "start": start, "end": x.end,
              "capital_eur": x.capital_eur}  # fmt: skip
    a = run_backtest(p, market=real, source="listing", **common)
    b = run_backtest(p, market=model, **common)
    both = pd.concat([a.nav(), b.nav()], axis=1, join="inner", keys=["listing", "model"]).dropna()
    yrs = perf.years(both.index)
    g = (both.iloc[-1] / both.iloc[0]) ** (1 / yrs) - 1
    wk = _weekly(both["listing"], both["model"])
    return {
        "portfolio": p.id, "start": both.index[0].date(), "end": both.index[-1].date(),
        "cagr_listing": float(g["listing"]), "cagr_model": float(g["model"]),
        "gap_per_year": float(g["listing"] - g["model"]),
        "tracking_error": float((wk.iloc[:, 0] - wk.iloc[:, 1]).std() * np.sqrt(52)),
        "weekly_corr": float(wk.iloc[:, 0].corr(wk.iloc[:, 1])),
    }  # fmt: skip


def build_backtest(plan: Plan, x: Inputs) -> BacktestReport:
    fund = funds(x.blocks, x.histories, x.tax)
    needed = {b for p in plan.portfolios for b in p.weights}
    missing = sorted(needed - set(fund))
    if missing:
        raise ValueError(f"no history or fund for blocks {missing}")
    market = model_market({b: x.histories[b] for b in needed}, eurusd_rows(x.data.prices))
    spreads = SpreadModel.from_scores(x.scores)
    cash = x.data.cash_index()
    hicp = x.data.series(HICP_ID, "px_last")
    results: dict[tuple[str, str, str], BacktestResult] = {}
    t: dict[str, list[Any]] = {k: [] for k in (
        "summary", "return_attribution", "risk_contributions", "equity_risk_budget",
        "rolling", "subperiods", "stress", "spread_sensitivity", "listing_check", "exposure",
        "concentration")}  # fmt: skip
    navs: dict[str, pd.Series] = {}
    checks: list[tuple[str, bool, str]] = []
    longest = min(plan.windows, key=lambda w: w.start).id
    for w in plan.windows:
        # One start for all portfolios of a period, so that they are compared over the same days.
        begin = max(common_start(p, x.histories, pd.Timestamp(w.start)) for p in plan.portfolios)
        for p in plan.portfolios:
            for sc in TaxScenarioId:
                res = run_backtest(
                    p, x.histories, fund, market, x.costs, spreads, x.tax, sc,
                    begin.date(), w.end or x.end, x.capital_eur,
                )  # fmt: skip
                results[w.id, p.id, sc.value] = res
                keys = _keys(w, res)
                name = " ".join(keys.values())
                r = perf.twr_returns(res.nav(), res.flows())
                profiles = [f.profile for f in res.funds.values()]
                flags = x.tax.flags(sc, profiles)
                t["summary"].append(
                    {**keys, "provisional_weights": p.provisional, **metrics(res, cash, hicp),
                     "tax_to_confirm": "; ".join(sorted(set(flags.loc[flags["confirm"], "item"])))}
                )  # fmt: skip
                parts = attr.return_attribution(res)
                total = float((1 + r).prod() - 1)
                t["return_attribution"] += [
                    {**keys, "part": k, "contribution": v, "share": v / total}
                    for k, v in parts.items()
                ]
                blocks = pd.Series({b: parts[b] for b in p.weights})
                t["return_attribution"] += [
                    {**keys, "part": f"sleeve {k}", "contribution": v, "share": v / total}
                    for k, v in attr.by_sleeve(p, blocks).items()
                ]
                gap = float(parts.sum()) - total
                checks.append((f"{name}: return parts add up", abs(gap) < EXACT, f"{gap:.1e}"))
                rest = float(attr.daily_pnl(res)["other"].abs().max())
                checks.append((f"{name}: no unexplained gain", rest < 0.01, f"{rest:.4f} EUR"))
                low = float(res.daily["cash_EUR"].min())
                checks.append((f"{name}: cash never negative", low >= -0.005, f"{low:.2f} EUR"))
                if sc is not MAIN:
                    continue
                navs[f"{w.id}:{p.id}"] = perf.wealth_index(r)
                rows, budget = _risk_rows(keys, res, x.histories)
                t["risk_contributions"] += rows
                t["equity_risk_budget"].append(budget)
                for n in ROLLING_YEARS:
                    roll = perf.rolling(r, n)
                    if len(roll):
                        t["rolling"].append(
                            {**keys, "years": n, "windows": len(roll), "worst": roll.min(),
                             "median": roll.median(), "best": roll.max(),
                             "share_negative": float((roll < 0).mean())}
                        )  # fmt: skip
                if w.id != longest:
                    continue
                for m in SPREAD_MULTIPLES:
                    wide = res if m == 1 else run_backtest(
                        p, x.histories, fund, market, x.costs, replace(spreads, multiplier=m),
                        x.tax, sc, begin.date(), w.end or x.end, x.capital_eur)  # fmt: skip
                    t["spread_sensitivity"].append(
                        {**keys, "spread_multiple": m, "end_eur": wide.nav().iloc[-1],
                         "cagr": perf.cagr(perf.twr_returns(wide.nav(), wide.flows())),
                         "spread_eur": float(wide.ledger.journal["spread_cost"].sum())}
                    )  # fmt: skip
                for kind, spans in (("subperiods", plan.subperiods), ("stress", plan.stress)):
                    for s in spans:
                        lo = pd.Timestamp(s.start)
                        if kind == "subperiods":  # the first one starts with the run
                            lo = max(lo, pd.Timestamp(r.index[0]))
                        hi = pd.Timestamp(s.end or r.index[-1])
                        got = perf.window_return(r, str(lo), str(hi))
                        if got is None:
                            continue
                        yrs = (hi - lo).days / perf.YEAR_DAYS
                        t[kind].append(
                            {**keys, "period": s.id, "from": lo.date(), "to": hi.date(),
                             "return": got[0], "per_year": (1 + got[0]) ** (1 / yrs) - 1
                             if yrs >= 1 else np.nan, "max_drawdown": got[1]}
                        )  # fmt: skip
    by_id = {b.id: b for b in x.blocks}
    listings = {b: f.listing for b, f in fund.items()}
    for p in plan.portfolios:
        ex = exposure.look_through(p, by_id, listings, x.data.holdings, pd.Timestamp(x.end))
        for what in ("currency", "country"):
            t["exposure"] += [
                {"portfolio": p.id, "kind": what, "name": k or "(not shares)", "weight": v}
                for k, v in ex.groupby(what)["weight"].sum().sort_values(ascending=False).items()
            ]
        t["exposure"] += [
            {"portfolio": p.id, "kind": "largest share", "name": r.name_, "weight": r.weight}
            for r in ex[ex["equity"]].head(10).rename(columns={"name": "name_"}).itertuples()
        ]
        t["concentration"].append({"portfolio": p.id, **exposure.concentration(ex)})
        c = _listing_check(p, x, fund, market, spreads)
        t["listing_check"].append(c)
        checks.append(
            (f"{p.id}: model within {MAX_LISTING_GAP:.2%}/y of the funds' real closes",
             abs(c["gap_per_year"]) <= MAX_LISTING_GAP,
             f"{c['gap_per_year']:+.2%}/y from {c['start']}, tracking error "
             f"{c['tracking_error']:.1%}")
        )  # fmt: skip
    tables = {k: pd.DataFrame(v) for k, v in t.items()}
    tables["wealth_index"] = pd.DataFrame(navs).rename_axis("date").reset_index()
    gate = pd.DataFrame(checks, columns=["check", "result", "detail"])
    return BacktestReport(results, tables, gate, x.end)


def write_backtest(rep: BacktestReport, plan: Plan, run: StagedRun, source: str) -> str:
    """Write the tables, the daily ledgers and the Markdown summary into a staged run."""
    for k, df in rep.tables.items():
        df.to_csv(run.file(f"tables/{k}.csv"), index=False)
    rep.gate.to_csv(run.file("tables/gate_checks.csv"), index=False)
    for key, res in rep.results.items():
        folder = "ledgers/" + "_".join(key)
        for k, df in res.ledger.tables().items():
            if len(df):
                df.to_parquet(run.file(f"{folder}/{k}.parquet"), index=False)
    md = markdown(rep, plan, source)
    run.write_text("backtest_report.md", md)
    return md


def markdown(rep: BacktestReport, plan: Plan, source: str) -> str:
    t = rep.tables
    bad = rep.gate[~rep.gate["result"]]
    out = [
        "# Backtest report (step 5.6)", "",
        f"**Checks: {'PASS' if rep.passed else 'FAIL'}** "
        f"({len(rep.gate) - len(bad)}/{len(rep.gate)})", "",
        f"- Source: {source}",
        "- Research output on past data, not a forecast and not tax advice. Tax rules marked "
        "CONFIRM await the tax adviser.",
        "- EUR, after fund fees, trading costs and Greek tax owed. Real = euro-area HICP.",
        *(f"- {p.id}: {p.label}. " + ", ".join(f"{b} {w:.0%}" for b, w in p.weights.items())
          + (" **Provisional weights.**" if p.provisional else "") for p in plan.portfolios),
    ]  # fmt: skip
    s = t["summary"]
    cols = {
        "portfolio": "", "start": "", "end_eur": ",.0f", "end_real_eur": ",.0f", "cagr": ".1%",
        "cagr_real": ".1%", "vol_monthly": ".1%", "sharpe": ".2f", "sortino": ".2f",
        "max_drawdown": ".0%", "longest_underwater_days": ",.0f", "worst_year_return": ".0%",
        "turnover_per_year": ".1%", "proxy_share": ".0%",
    }  # fmt: skip
    for w in plan.windows:
        part = s[(s["window"] == w.id) & (s["scenario"] == MAIN.value)]
        out += ["", f"## {w.label}, {MAIN.value}", "", table(part, cols)]
    out += ["", "## Greek tax scenarios", "", table(s, {
        "window": "", "portfolio": "", "scenario": "", "end_eur": ",.0f",
        "after_sale_eur": ",.0f", "cagr": ".2%", "greek_tax_paid_eur": ",.0f",
        "greek_tax_owed_eur": ",.0f", "latent_tax_eur": ",.0f"})]  # fmt: skip
    sections: list[tuple[str, str, dict[str, str]]] = [
        ("Sub-periods", "subperiods", {"portfolio": "", "period": "", "per_year": ".1%",
                                       "max_drawdown": ".0%"}),
        ("Stress periods", "stress", {"portfolio": "", "period": "", "return": ".0%",
                                      "max_drawdown": ".0%"}),
        ("Rolling returns per year", "rolling", {
            "window": "", "portfolio": "", "years": "", "worst": ".1%", "median": ".1%",
            "best": ".1%", "share_negative": ".0%"}),
        ("Wider spreads over the whole history", "spread_sensitivity", {
            "window": "", "portfolio": "", "spread_multiple": ".0f", "end_eur": ",.0f",
            "cagr": ".2%", "spread_eur": ",.0f"}),
        ("Risk contributions at target weights (weekly)", "risk_contributions", {
            "window": "", "portfolio": "", "block": "", "weight": ".0%", "vol_share": ".0%",
            "es95_share": ".0%"}),
        ("Equity risk budget (E-10)", "equity_risk_budget", {
            "window": "", "portfolio": "", "equity_weight": ".0%",
            "sleeve_share_of_equity_capital": ".1%", "sleeve_share_of_equity_risk": ".1%",
            "sleeve_share_of_portfolio_risk": ".1%"}),
        ("Currency exposure, latest holdings, from 1%", "currency", {
            "portfolio": "", "name": "", "weight": ".0%"}),
        ("Concentration of the shares, latest holdings", "concentration", {
            "portfolio": "", "largest": ".1%", "top10": ".1%", "effective_names": ".0f"}),
        ("Model against the funds' real closes", "listing_check", {
            "portfolio": "", "start": "", "cagr_listing": ".2%", "cagr_model": ".2%",
            "gap_per_year": "+.2%", "tracking_error": ".1%"}),
    ]  # fmt: skip
    e = t["exposure"]
    t = {**t, "currency": e[(e["kind"] == "currency") & (e["weight"] >= 0.01)]}
    for title, key, c in sections:
        out += ["", f"## {title}", "", *NOTES.get(key, []), table(t[key], c)]
    if len(bad):
        out += ["", "## Failed checks", ""]
        out += [f"- {r.check}: {r.detail}" for r in bad.itertuples()]
    return "\n".join(out) + "\n"


def table(df: pd.DataFrame, cols: Mapping[str, str]) -> str:
    if df.empty:
        return "(none)"

    def cell(v: Any, spec: str) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        return format(v, spec) if spec else str(v)

    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[list(cols)].itertuples(index=False):
        cells = (cell(v, s) for v, s in zip(r, cols.values(), strict=True))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)
