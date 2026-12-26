"""Step 5.7a: how the results change with the bond share, the bond mix and the rebalancing rule
(``rpp study``), published as one immutable run of the workspace.

The study file fixes the candidates and how they are judged before anything is run. Every backtest
is logged as a trial with its settings and results (M2-08). All portfolios of a period start on the
same day and are compared over the same months.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import yaml

from rpp.analytics import performance as perf
from rpp.backtest.engine import (
    BacktestResult,
    CashFlow,
    common_start,
    eurusd_rows,
    funds,
    model_market,
    run_backtest,
)
from rpp.backtest.report import HICP_ID, Inputs, Window, complete_months, metrics, table
from rpp.config.models import TaxScenarioId
from rpp.costs.spread import SpreadModel
from rpp.portfolio.definitions import MONTHS, Check, Portfolio, RebalanceRule
from rpp.research.bootstrap import Paired, Verdict, compare
from rpp.storage.runs import StagedRun

MAIN = TaxScenarioId.BASE
ROLLING_YEARS = 10
CRISES = (
    ("2008 crisis", "2007-10-31", "2009-03-09"),
    ("Covid 2020", "2020-02-19", "2020-03-23"),
    ("Inflation 2022", "2021-12-31", "2022-12-30"),
)


@dataclass(frozen=True)
class Mix:
    id: str
    question: str
    bonds: Mapping[str, float]  # block -> share of the total portfolio


@dataclass(frozen=True)
class Bootstrap:
    draws: int
    block_months: float
    other_blocks: tuple[float, ...]
    level: float
    seed: int


class Judging(Protocol):
    """What :func:`pair` and :func:`judge` need from a study file."""

    @property
    def bootstrap(self) -> Bootstrap: ...
    @property
    def horizon_years(self) -> int: ...
    @property
    def hurdle_eur(self) -> float: ...


@dataclass(frozen=True)
class Study:
    id: str
    equity: Mapping[str, float]  # proportions inside the share part
    control_bonds: Mapping[str, float]
    control_rule: str
    min_trade_eur: float
    hurdle_eur: float
    horizon_years: int
    bootstrap: Bootstrap
    windows: Sequence[Window]
    bond_shares: Sequence[float]
    bond_mixes: Sequence[Mix]
    rules: Mapping[str, RebalanceRule]
    cash_flows: Mapping[str, CashFlow]
    cash_flow_rules: Sequence[str]

    def __post_init__(self) -> None:
        unknown = {self.control_rule, *self.cash_flow_rules} - set(self.rules)
        if unknown:
            raise ValueError(f"unknown rebalancing rules {sorted(unknown)}")
        share = sum(self.control_bonds.values())
        for m in self.bond_mixes:
            if abs(sum(m.bonds.values()) - share) > 1e-9:
                raise ValueError(f"{m.id}: a bond mix must keep the bond share of {share:.0%}")
        if len({m.id for m in self.bond_mixes}) != len(self.bond_mixes):
            raise ValueError("duplicate bond mix ids")

    @property
    def blocks(self) -> set[str]:
        return {*self.equity, *self.control_bonds, *(b for m in self.bond_mixes for b in m.bonds)}

    def portfolio(self, pid: str, bonds: Mapping[str, float], rule: str) -> Portfolio:
        """The share part keeps its proportions and fills what the bonds leave."""
        left = 1.0 - sum(bonds.values())
        whole = sum(self.equity.values())
        etf = {b: left * w / whole for b, w in self.equity.items()}
        etf |= {b: w for b, w in bonds.items() if w > 0}
        return Portfolio(pid, pid, {"etf": etf}, True, self.rules[rule], self.min_trade_eur)

    def share_bonds(self, share: float) -> dict[str, float]:
        whole = sum(self.control_bonds.values())
        return {b: share * w / whole for b, w in self.control_bonds.items()}


def read_bootstrap(b: Mapping[str, Any]) -> Bootstrap:
    return Bootstrap(int(b["draws"]), float(b["block_months"]), tuple(b["other_blocks"]),
                     float(b["level"]), int(b["seed"]))  # fmt: skip


def read_windows(raw: Sequence[Mapping[str, Any]]) -> list[Window]:
    return [Window(w["id"], w["label"], w["start"], w.get("end")) for w in raw]


def study_kind(path: Path) -> str:
    """``mixes``, ``methods``, ``overlays``, ``sleeves``, ``crises``, ``simulation`` or
    ``spending``: the field ``kind``. The files of step 5.7 were fixed before it existed: there,
    the section only this kind has."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    sections = {"bond_mixes": "mixes", "methods": "methods", "volatility_target": "overlays"}
    kind = raw.get("kind") or next((k for s, k in sections.items() if s in raw), None)
    if kind not in {*sections.values(), "sleeves", "crises", "simulation", "spending"}:
        raise ValueError(f"{path.name}: unknown kind of study {kind!r}")
    return str(kind)


def load_study(path: Path) -> Study:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    rules = {}
    for r in raw["rebalancing"]:
        if str(r["id"]) in rules:
            raise ValueError(f"duplicate rebalancing rule {r['id']}")
        rules[str(r["id"])] = RebalanceRule(
            Check(r["check"]), r.get("threshold_abs"), r.get("threshold_rel")
        )
    return Study(
        id=str(raw["id"]), equity=raw["equity"], control_bonds=raw["control_bonds"],
        control_rule=str(raw["control_rule"]), min_trade_eur=float(raw["min_trade_eur"]),
        hurdle_eur=float(raw["hurdle_eur"]), horizon_years=int(raw["horizon_years"]),
        bootstrap=read_bootstrap(raw["bootstrap"]), windows=read_windows(raw["windows"]),
        bond_shares=[float(x) for x in raw["bond_shares"]],
        bond_mixes=[Mix(str(m["id"]), str(m["question"]), m["bonds"]) for m in raw["bond_mixes"]],
        rules=rules,
        cash_flows={str(c["id"]): CashFlow(float(c["monthly_eur"])) for c in raw["cash_flows"]},
        cash_flow_rules=[str(x) for x in raw["cash_flow_rules"]],
    )  # fmt: skip


@dataclass(frozen=True)
class Trial:
    window: str
    weights: tuple[tuple[str, float], ...]
    rule: RebalanceRule
    scenario: TaxScenarioId = MAIN
    monthly_eur: float = 0.0
    method: str = ""  # settings of a method that sets the weights itself; ``weights`` is then empty

    def settings(self) -> dict[str, Any]:
        method = {"method": self.method} if self.method else {}
        return method | {
            "window": self.window, "weights": dict(self.weights),
            "check": self.rule.check.value, "threshold_abs": self.rule.threshold_abs,
            "threshold_rel": self.rule.threshold_rel, "offset_months": self.rule.offset_months,
            "scenario": self.scenario.value, "monthly_eur": self.monthly_eur,
        }  # fmt: skip

    def id(self, context: str) -> str:
        text = json.dumps([context, self.settings()], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:12]


def _weights(p: Portfolio) -> tuple[tuple[str, float], ...]:
    """Rounded, so that the same mix reached by other arithmetic is the same trial."""
    return tuple(sorted((b, round(w, 10)) for b, w in p.weights.items()))


@dataclass
class Outcome:
    result: BacktestResult
    row: dict[str, Any]  # the metrics of the backtest report, plus drift and crises
    real_months: pd.Series
    months: pd.Series


def drift(res: BacktestResult) -> pd.Series:
    """Share of the portfolio that would have to be traded to be on target, per day."""
    d = res.daily
    values = pd.DataFrame({b: d[f"value_{f.listing}"].astype(float) for b, f in res.funds.items()})
    targets = res.targets.reindex(d.index, method="ffill")
    return (values.div(d["nav_eur"].astype(float), axis=0) - targets).abs().sum(axis=1) / 2


class Runner:
    """Runs each distinct setting once and logs it."""

    def __init__(
        self, blocks: set[str], windows: Sequence[Window], x: Inputs, context: str
    ) -> None:
        self.x, self.context = x, context
        self.fund = funds(x.blocks, x.histories, x.tax)
        missing = sorted(blocks - set(self.fund))
        if missing:
            raise ValueError(f"no history or fund for blocks {missing}")
        self.market = model_market({b: x.histories[b] for b in blocks}, eurusd_rows(x.data.prices))
        self.spreads = SpreadModel.from_scores(x.scores)
        self.cash = x.data.cash_index()
        self.hicp = x.data.series(HICP_ID, "px_last")
        every = Portfolio("ALL", "", {"etf": {b: 1 / len(blocks) for b in sorted(blocks)}})
        self.start = {
            w.id: common_start(every, x.histories, pd.Timestamp(w.start)).date() for w in windows
        }
        self.end = {w.id: w.end or x.end for w in windows}
        self.done: dict[Trial, Outcome] = {}
        self.used_in: dict[Trial, list[str]] = {}

    def run(self, part: str, window: str, p: Portfolio, scenario: TaxScenarioId = MAIN,
            flow: CashFlow | None = None, method: str = "",
            schedule: Mapping[date, Mapping[str, float]] | None = None) -> Outcome:  # fmt: skip
        t = Trial(window, () if method else _weights(p), p.rebalance, scenario,
                  flow.monthly_eur if flow else 0.0, method)  # fmt: skip
        self.used_in.setdefault(t, []).append(f"{part}: {p.id}")
        if t in self.done:
            return self.done[t]
        x = self.x
        res = run_backtest(
            p, x.histories, self.fund, self.market, x.costs, self.spreads, x.tax, scenario,
            self.start[window], self.end[window], x.capital_eur, flow, schedule=schedule,
        )  # fmt: skip
        r = perf.twr_returns(res.nav(), res.flows())
        off = drift(res)
        row = metrics(res, self.cash, self.hicp) | {
            "drift_mean": float(off.mean()), "drift_max": float(off.max()),
        }  # fmt: skip
        for name, lo, hi in CRISES:
            got = perf.window_return(r, lo, hi)
            row[name] = got[0] if got else float("nan")
        # Funds differ in their last trading day of a month, so months are matched by name.
        real, nominal = (complete_months(q) for q in (perf.real_returns(r, self.hicp), r))
        for m in (real, nominal):
            m.index = pd.DatetimeIndex(m.index).to_period("M")
        out = Outcome(res, row, real, nominal)
        self.done[t] = out
        return out

    def trials(self) -> pd.DataFrame:
        rows = []
        for t, o in self.done.items():
            s = t.settings()
            rows.append({"trial": t.id(self.context), "used_in": "; ".join(self.used_in[t]), **s,
                         "weights": json.dumps(s["weights"]), **o.row})  # fmt: skip
        return pd.DataFrame(rows)


def pair(study: Judging, capital: float, a: Outcome, b: Outcome, block: float) -> Paired:
    k = study.bootstrap
    return compare(a.real_months, b.real_months, capital=capital, years=study.horizon_years,
                   draws=k.draws, block=block, level=k.level, seed=k.seed)  # fmt: skip


def judge(study: Judging, capital: float, a: Outcome, b: Outcome) -> dict[str, Any]:
    """The comparison columns: candidate ``a`` against control ``b``."""
    main = pair(study, capital, a, b, study.bootstrap.block_months)
    others = [pair(study, capital, a, b, n) for n in study.bootstrap.other_blocks]
    row: dict[str, Any] = {}
    for name in ("growth", "volatility", "median_eur", "p5_eur"):
        i = getattr(main, name)
        row |= {f"d_{name}": i.point, f"d_{name}_low": i.low, f"d_{name}_high": i.high}
    verdict = main.verdict(study.hurdle_eur)
    lead = np.log1p(a.real_months) - np.log1p(b.real_months)
    starts = lead.rolling(12 * ROLLING_YEARS).sum().dropna()
    return row | {
        "verdict": verdict.value,
        # Information only: no rule uses it.
        "verdict_other_blocks": all(o.verdict(study.hurdle_eur) is verdict for o in others),
        "better_10y_starts": float((starts > 0).mean()) if len(starts) else float("nan"),
        "d_max_drawdown": a.row["max_drawdown"] - b.row["max_drawdown"],
    }


CANDIDATE = "candidate for step 5.10 in place of the control"


def decide(rows: pd.DataFrame, first: str, second: str) -> str:
    """Fixed before the results: replace the control only on a pass in the first period that the
    second one does not contradict."""
    a, b = (rows[rows["window"] == w].iloc[0] for w in (first, second))
    if (a["d_median_eur"] > 0) != (b["d_median_eur"] > 0):
        return "period-dependent: control stays"
    if a["verdict"] == Verdict.PASS.value:
        return CANDIDATE
    return "control stays"


def less_risk(rows: pd.DataFrame) -> bool:
    """Lower volatility beyond the noise and a smaller worst fall, in every period."""
    return bool(((rows["d_volatility_high"] < 0) & (rows["d_max_drawdown"] > 0)).all())


@dataclass
class StudyReport:
    study: Study
    starts: Mapping[str, Any]
    end: Any
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)


KEEP = [
    "end_eur", "end_real_eur", "after_sale_eur", "cagr", "cagr_real", "vol_monthly", "sharpe",
    "sortino", "max_drawdown", "longest_underwater_days", "worst_year_return",
    "turnover_per_year", "rebalances", "fees_eur", "spread_eur", "proxy_share", "drift_mean",
    "drift_max", *(c[0] for c in CRISES),
]  # fmt: skip


def run_study(
    study: Study, x: Inputs, context: str, say: Callable[[str], None] = lambda _: None
) -> StudyReport:
    run = Runner(study.blocks, study.windows, x, context)
    first, second = study.windows[0].id, study.windows[1].id
    cap = x.capital_eur

    def kept(o: Outcome) -> dict[str, Any]:
        return {k: o.row[k] for k in KEEP}

    shares: list[dict[str, Any]] = []
    mixes: list[dict[str, Any]] = []
    rules: list[dict[str, Any]] = []
    taxes: list[dict[str, Any]] = []
    flows: list[dict[str, Any]] = []
    months: list[dict[str, Any]] = []
    for w in (w.id for w in study.windows):
        base = run.run("control", w, study.portfolio("CONTROL", study.control_bonds,
                                                     study.control_rule))  # fmt: skip
        for s in study.bond_shares:
            p = study.portfolio(f"bonds {s:.0%}", study.share_bonds(s), study.control_rule)
            shares.append({"window": w, "bond_share": s, **kept(run.run("bond share", w, p))})
        say(f"{w}: bond shares done")

        mixes.append({"window": w, "mix": "CONTROL", **kept(base)})
        for m in study.bond_mixes:
            o = run.run("bond mix", w, study.portfolio(m.id, m.bonds, study.control_rule))
            mixes.append({"window": w, "mix": m.id, **kept(o), **judge(study, cap, o, base)})
        say(f"{w}: bond mixes done")

        for name, rule in study.rules.items():
            p = study.portfolio(name, study.control_bonds, name)
            o = run.run("rebalancing", w, p)
            row: dict[str, Any] = {"window": w, "rule": name, **kept(o)}
            if name != study.control_rule:
                row |= judge(study, cap, o, base)
            rules.append(row)
            for sc in TaxScenarioId:
                t = run.run("rebalancing", w, p, sc)
                taxes.append({"window": w, "rule": name, "scenario": sc.value, **{
                    k: t.row[k] for k in ("end_eur", "after_sale_eur", "cagr",
                                          "greek_tax_paid_eur", "latent_tax_eur")}})  # fmt: skip
            # The same rule looked at in other months: how much is luck?
            if rule.threshold_abs is None and rule.threshold_rel is None:
                for k in range(MONTHS.get(rule.check, 0)):
                    moved = RebalanceRule(rule.check, offset_months=k)
                    q = Portfolio(f"{name} +{k}", "", p.sleeves, True, moved, p.min_trade_eur)
                    o = run.run("month offset", w, q)
                    months.append({"window": w, "rule": name, "offset_months": k, **kept(o)})
        say(f"{w}: rebalancing rules done")

        for fid, flow in study.cash_flows.items():
            for name in study.cash_flow_rules:
                p = study.portfolio(name, study.control_bonds, name)
                o = run.run(f"cash flow {fid}", w, p, flow=flow)
                flows.append({"window": w, "cash_flow": fid, "rule": name, "irr": o.row["irr"],
                              **kept(o)})  # fmt: skip
        say(f"{w}: cash flows done")

    out = {k: pd.DataFrame(v) for k, v in (
        ("bond_shares", shares), ("bond_mixes", mixes), ("rebalancing", rules),
        ("rebalancing_tax", taxes), ("month_offsets", months), ("cash_flows", flows))}  # fmt: skip
    out["rebalancing"]["month_luck_eur"] = _luck(study, cap, run, out["rebalancing"])
    decisions = []
    for kind, key in (("bond_mixes", "mix"), ("rebalancing", "rule")):
        judged = out[kind].dropna(subset=["verdict"])
        for name, rows in judged.groupby(key, sort=False):
            d = decide(rows, first, second)
            if kind == "rebalancing" and d == CANDIDATE:
                a = rows[rows["window"] == first].iloc[0]
                if a["d_median_eur"] <= a["month_luck_eur"]:
                    d = "control stays: within the choice of month"
            decisions.append({"kind": kind, "candidate": name, "decision": d,
                              "less_risk": less_risk(rows)})  # fmt: skip
    out["decisions"] = pd.DataFrame(decisions)
    out["trials"] = run.trials()
    return StudyReport(study, run.start, x.end, out)


def _luck(study: Study, capital: float, run: Runner, rules: pd.DataFrame) -> pd.Series:
    """Year-20 median real wealth: best minus worst month for the control's check frequency."""
    out = {}
    rule = study.rules[study.control_rule]
    weights = _weights(study.portfolio("c", study.control_bonds, study.control_rule))
    for w in run.start:
        got = []
        for k in range(MONTHS.get(rule.check, 1)):
            o = run.done[Trial(w, weights, RebalanceRule(rule.check, offset_months=k))]
            base = run.done[Trial(w, weights, rule)]
            got.append(pair(study, capital, o, base, study.bootstrap.block_months)
                       .median_eur.point)  # fmt: skip
        out[w] = max(got) - min(got)
    return rules["window"].map(out)


def write_study(rep: StudyReport, run: StagedRun, source: str) -> str:
    for k, df in rep.tables.items():
        df.to_csv(run.file(f"tables/{k}.csv"), index=False)
    md = markdown(rep, source)
    run.write_text("study_report.md", md)
    return md


def markdown(rep: StudyReport, source: str) -> str:
    t, study = rep.tables, rep.study
    out = [
        f"# Bond share, bond mix and rebalancing ({study.id})", "",
        f"- Source: {source}. {len(t['trials'])} different backtests, all in `tables/trials.csv`.",
        "- Research output on past data, not a forecast. After fund fees, trading costs and the "
        "base tax case; real = euro-area HICP.",
        f"- Control: {_mix(study.control_bonds)} bonds, rebalanced {study.control_rule}.",
        f"- Median and 5th percentile: real wealth after {study.horizon_years} years against the "
        "control, read from the period's growth and volatility, with a "
        f"{study.bootstrap.level:.0%} interval.",
    ]  # fmt: skip
    risk = {"cagr": ".2%", "cagr_real": ".2%", "vol_monthly": ".1%", "sharpe": ".2f",
            "max_drawdown": ".1%", **{c[0]: ".1%" for c in CRISES}}  # fmt: skip
    against = {"d_median_eur": ",.0f", "d_median_eur_low": ",.0f", "d_median_eur_high": ",.0f",
               "d_p5_eur": ",.0f", "d_p5_eur_low": ",.0f", "d_p5_eur_high": ",.0f",
               "d_volatility": ".2%", "d_volatility_low": ".2%", "d_volatility_high": ".2%",
               "better_10y_starts": ".0%", "verdict": ""}  # fmt: skip
    trade = {"cagr": ".2%", "vol_monthly": ".2%", "max_drawdown": ".1%",
             "turnover_per_year": ".1%", "rebalances": ".0f", "fees_eur": ",.0f",
             "spread_eur": ",.0f", "drift_mean": ".1%", "drift_max": ".1%"}  # fmt: skip
    for w in study.windows:

        def part(k: str, w: str = w.id) -> pd.DataFrame:
            return t[k][t[k]["window"] == w]

        out += ["", f"## {w.label}, from {rep.starts[w.id]}", "",
                "### Bond share", "", table(part("bond_shares"), {"bond_share": ".0%", **risk}),
                "", "### Bond mix", "", table(part("bond_mixes"), {"mix": "", **risk}), "",
                table(part("bond_mixes").iloc[1:], {"mix": "", **against}),
                "", "### Rebalancing rule", "", table(part("rebalancing"), {"rule": "", **trade}),
                "", table(part("rebalancing").dropna(subset=["verdict"]),
                          {"rule": "", **against}),
                "", "### Rebalancing with cash flows", "",
                "No verdict: how often withdrawals fall short of the floor needs the simulated "
                "paths of step 5.10.", "",
                table(part("cash_flows"), {"cash_flow": "", "rule": "", "end_real_eur": ",.0f",
                                           "irr": ".2%", "max_drawdown": ".1%",
                                           "drift_mean": ".1%", "drift_max": ".1%"})]  # fmt: skip
    m = t["month_offsets"].groupby(["window", "rule"], sort=False)["cagr"].agg(["min", "max"])
    tax = t["rebalancing_tax"].pivot(index=["window", "rule"], columns="scenario",
                                     values="after_sale_eur").reset_index()  # fmt: skip
    scenarios = {s.value: ",.0f" for s in TaxScenarioId}
    out += ["", "## Return per year by month of the check", "",
            table(m.reset_index(), {"window": "", "rule": "", "min": ".2%", "max": ".2%"}),
            "", "## Value after selling everything, per tax case", "",
            table(tax, {"window": "", "rule": "", **scenarios}),
            "", "## Outcome under the rules fixed beforehand", "",
            table(t["decisions"], {"kind": "", "candidate": "", "decision": "",
                                   "less_risk": ""})]  # fmt: skip
    return "\n".join(out) + "\n"


def _mix(bonds: Mapping[str, float]) -> str:
    return " + ".join(f"{w:.0%} {b}" for b, w in bonds.items())
