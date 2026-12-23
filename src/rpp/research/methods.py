"""Steps 5.7b and 5.7c: weights chosen by risk against fixed weights (``rpp study``).

At the start and at every quarter the methods get new weights from the weeks before that quarter,
and the ledger trades to them at the quarter's first common trading day. Shares and bonds keep their
share of the portfolio. The study file fixes the methods and how they are judged.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from rpp.analytics import risk
from rpp.backtest.report import RISK_WEEKS, Inputs, Window, table
from rpp.construction.methods.optimise import (
    Book,
    Limits,
    Solution,
    blocks_of,
    equal_weights,
    optimise,
)
from rpp.construction.methods.spread import MOVED, spread
from rpp.construction.risk_models.estimates import Settings, estimate, scenarios, window
from rpp.portfolio.definitions import Check, Portfolio, RebalanceRule
from rpp.research.bootstrap import block_indices
from rpp.research.overfit import deflated_sharpe, overfit_probability
from rpp.research.study import (
    CRISES,
    KEEP,
    Bootstrap,
    Outcome,
    Runner,
    decide,
    judge,
    read_bootstrap,
    read_windows,
)
from rpp.storage.runs import StagedRun
from rpp.universe.etf.build import MAX_GAP_DAYS, BlockHistory


@dataclass(frozen=True)
class Method:
    id: str
    rule: str
    risk: str = ""


@dataclass(frozen=True)
class Variant:
    """The optimised methods with one thing changed."""

    id: str
    settings: Settings
    add_bonds: tuple[str, ...] = ()
    windows: tuple[str, ...] = ()  # empty: all
    methods: tuple[str, ...] = ()  # empty: all
    risk: str = ""  # another risk estimate for every method


@dataclass(frozen=True)
class Instability:
    dates: tuple[date, ...]
    draws: int
    block_weeks: float
    seed: int


@dataclass(frozen=True)
class MethodStudy:
    id: str
    control: Mapping[str, float]
    books: Mapping[str, Book]
    limits: Limits
    rule: RebalanceRule
    min_trade_eur: float
    hurdle_eur: float
    horizon_years: int
    bootstrap: Bootstrap
    windows: Sequence[Window]
    settings: Settings
    methods: Sequence[Method]
    baseline: str
    variants: Sequence[Variant]
    instability: Instability
    two_by_two: bool = True  # static or conditional estimate x variance or shortfall

    def __post_init__(self) -> None:
        ids = [m.id for m in self.methods]
        if len(set(ids)) != len(ids) or self.baseline not in ids:
            raise ValueError("method ids must differ and include the baseline")
        for v in self.variants:
            if v.methods and not set(v.methods) <= {*ids} - {self.baseline}:
                raise ValueError(f"{v.id}: unknown methods {v.methods}")
        cells = {(m.risk, m.rule) for m in self.methods}
        need = {(r, g) for r in ("static", "conditional") for g in ("variance", "es")}
        if self.two_by_two and not need <= cells:
            raise ValueError(f"the 2 x 2 test misses {sorted(need - cells)}")

    @property
    def blocks(self) -> set[str]:
        extra = {b for v in self.variants for b in v.add_bonds}
        return {*self.control, *blocks_of(self.books), *extra}

    def books_with(self, extra: Sequence[str]) -> dict[str, Book]:
        bonds = self.books["bonds"]
        return {**self.books, "bonds": replace(bonds, blocks=(*bonds.blocks, *extra))}


def load_methods(path: Path) -> MethodStudy:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = Settings(**raw["estimate"])
    variants = []
    for v in raw["sensitivities"]:
        own = {k: tuple(v[k]) for k in ("add_bonds", "windows", "methods") if k in v}
        change = {k: x for k, x in v.items() if k not in ("id", "risk", *own)}
        variants.append(
            Variant(str(v["id"]), replace(base, **change), risk=str(v.get("risk", "")), **own)
        )
    i = raw["instability"]
    return MethodStudy(
        id=str(raw["id"]), control=raw["control"],
        books={k: Book(float(b["share"]), tuple(b["blocks"])) for k, b in raw["books"].items()},
        limits=Limits(**raw["limits"]), rule=RebalanceRule(Check(raw["check"])),
        min_trade_eur=float(raw["min_trade_eur"]), hurdle_eur=float(raw["hurdle_eur"]),
        horizon_years=int(raw["horizon_years"]), bootstrap=read_bootstrap(raw["bootstrap"]),
        windows=read_windows(raw["windows"]), settings=base,
        methods=[Method(**m) for m in raw["methods"]], baseline=str(raw["baseline"]),
        variants=variants,
        instability=Instability(tuple(i["dates"]), int(i["draws"]), float(i["block_weeks"]),
                                int(i["seed"])),
        two_by_two=bool(raw.get("two_by_two", True)),
    )  # fmt: skip


def weekly_returns(
    histories: Mapping[str, BlockHistory], blocks: Sequence[str], start: date
) -> pd.DataFrame:
    """Friday to Friday, from the first day on which every block has frequent prices. Index levels
    that only repeat a month-end are not prices. Only gaps before ``start``, the first day of the
    backtests, count: a later one must not change what was known earlier."""
    first = []
    levels = {}
    for b in blocks:
        s = histories[b].series
        real = s.index[~((s["layer"] == "index") & s.index.isin(histories[b].repeated))]
        gaps = real.to_series().diff().dt.days
        late = gaps.index[(gaps > MAX_GAP_DAYS) & (gaps.index <= pd.Timestamp(start))]
        first.append(late[-1] if len(late) else real[0])
        levels[b] = s["level"]
    lv = pd.DataFrame(levels).ffill()
    lv = lv[lv.index >= max(first)]
    return lv.resample(RISK_WEEKS).last().pct_change().iloc[1:]


def solve(study: MethodStudy, m: Method, s: Settings, books: Mapping[str, Book],
          x: np.ndarray[tuple[int, ...], np.dtype[np.float64]]) -> Solution:  # fmt: skip
    if m.rule == "equal":
        return optimise("equal", books, study.limits)
    cov = estimate(x, m.risk, s)
    if m.rule in ("risk_parity", "max_diversification", "hrp"):
        return spread(m.rule, books, study.limits, cov, s.linkage)
    scen = scenarios(x, cov) if m.rule in ("es", "semivariance") else None
    return optimise(m.rule, books, study.limits, cov=cov, scen=scen, level=s.es_level,
                    hurdle=(1 + s.semivar_hurdle) ** (1 / 52) - 1)  # fmt: skip


def quarter_starts(start: date, end: date) -> list[date]:
    return [d.date() for d in pd.date_range(pd.Timestamp(start).to_period("Q").start_time,
                                            pd.Timestamp(end), freq="QS")]  # fmt: skip


def run_methods(
    study: MethodStudy, x: Inputs, context: str, say: Callable[[str], None] = lambda _: None
) -> tuple[dict[str, pd.DataFrame], dict[str, date]]:
    run = Runner(study.blocks, study.windows, x, context)
    first, second = study.windows[0].id, study.windows[1].id
    days = {w.id: quarter_starts(run.start[w.id], run.end[w.id]) for w in study.windows}
    log: list[dict[str, Any]] = []
    weekly: dict[tuple[str, ...], pd.DataFrame] = {}
    known: dict[tuple[str, str, date], dict[str, float]] = {}

    def weights(v: Variant, m: Method, books: Mapping[str, Book], day: date) -> dict[str, float]:
        """Solved once; the two periods share the dates they have in common."""
        key = (v.id, m.id, day)
        if key not in known:
            names = tuple(blocks_of(books))
            if names not in weekly:
                weekly[names] = weekly_returns(x.histories, names, min(run.start.values()))
            got = window(weekly[names], pd.Timestamp(day), v.settings)
            sol = solve(study, m, v.settings, books, got.to_numpy(float))
            known[key] = sol.weights
            log.append({"variant": v.id, "method": m.id, "day": day, "weeks": len(got),
                        "first_week": got.index[0].date(), "last_week": got.index[-1].date(),
                        "status": sol.status, "solver": sol.solver, "relaxed": sol.relaxed,
                        "objective": sol.objective, "residual": sol.residual,
                        **{f"w_{b}": w for b, w in sol.weights.items()}})  # fmt: skip
        return known[key]

    base = Variant("base", study.settings)
    control = {w.id: run.run("control", w.id, Portfolio(
        "P0", "P0", {"etf": study.control}, True, study.rule, study.min_trade_eur))
        for w in study.windows}  # fmt: skip
    done: dict[tuple[str, str, str], Outcome] = {
        (w, "P0", "base"): o for w, o in control.items()
    }  # fmt: skip
    for v in (base, *study.variants):
        books = study.books_with(v.add_bonds)
        for w in study.windows:
            if v.windows and w.id not in v.windows:
                continue
            for own in study.methods:
                if v is not base and own.rule == "equal" and not v.add_bonds:
                    continue
                if v.methods and own.id not in v.methods:
                    continue
                m = replace(own, risk=v.risk) if v.risk and own.risk else own
                schedule = {d: weights(v, m, books, d) for d in days[w.id]}
                p = Portfolio(m.id, v.id, {"etf": equal_weights(books)}, True, study.rule,
                              study.min_trade_eur)  # fmt: skip
                settings = json.dumps([asdict(m), asdict(v.settings), list(blocks_of(books)),
                                       asdict(study.limits)], sort_keys=True)  # fmt: skip
                done[w.id, m.id, v.id] = run.run(f"{v.id}: {m.id}", w.id, p, method=settings,
                                                 schedule=schedule)  # fmt: skip
        say(f"{v.id}: done")

    cap = x.capital_eur
    results, against, changes, effects = [], [], [], []
    for (w_id, m_id, v_id), o in done.items():
        results.append({"window": w_id, "method": m_id, "variant": v_id,
                        **{k: o.row[k] for k in KEEP}})  # fmt: skip
        for versus in (study.baseline, "P0"):
            if m_id in (versus, "P0") or (v_id != "base" and versus == "P0"):
                continue
            ref = done.get((w_id, versus, v_id)) or done[w_id, versus, "base"]
            against.append({"window": w_id, "method": m_id, "variant": v_id, "versus": versus,
                            **judge(study, cap, o, ref)})  # fmt: skip
    cell = {(m.risk, m.rule): m.id for m in study.methods}
    for w in study.windows if study.two_by_two else ():
        for name, better, worse in (
            ("risk estimate: conditional minus static",
             [("conditional", "variance"), ("conditional", "es")],
             [("static", "variance"), ("static", "es")]),
            ("goal: shortfall minus variance",
             [("static", "es"), ("conditional", "es")],
             [("static", "variance"), ("conditional", "variance")]),
        ):  # fmt: skip
            a, b = (_average([done[w.id, cell[c], "base"] for c in cs]) for cs in (better, worse))
            effects.append({"window": w.id, "effect": name, **judge(study, cap, a, b)})
    for versus in (study.baseline, "P0"):
        t = pd.DataFrame(against)
        t = t[(t["variant"] == "base") & (t["versus"] == versus)]
        for m_id, rows in t.groupby("method", sort=False):
            changes.append({"method": m_id, "versus": versus,
                            "decision": decide(rows, first, second)})  # fmt: skip
    tables = {
        "methods": pd.DataFrame(results), "comparisons": pd.DataFrame(against),
        "effects": pd.DataFrame(effects), "decisions": pd.DataFrame(changes),
        "weights": pd.DataFrame(log),
        "instability": _instability(study, x, min(run.start.values())),
        "overfitting": _overfitting(study, run, done), "trials": run.trials(),
    }  # fmt: skip
    return tables, dict(run.start)


def _average(outcomes: Sequence[Outcome]) -> Outcome:
    """The average growth, month by month, as if it were one portfolio."""
    logs = pd.concat([np.log1p(o.real_months) for o in outcomes], axis=1)
    row = {"max_drawdown": float(np.mean([o.row["max_drawdown"] for o in outcomes]))}
    return replace(outcomes[0], real_months=np.expm1(logs.mean(axis=1)), row=row)


def _instability(study: MethodStudy, x: Inputs, start: date) -> pd.DataFrame:
    """Spread of the weights when the weeks behind them are redrawn in blocks."""
    k = study.instability
    weekly = weekly_returns(x.histories, blocks_of(study.books), start)
    rows = []
    for day in k.dates:
        got = window(weekly, pd.Timestamp(day), study.settings).to_numpy(float)
        draws = block_indices(len(got), k.draws, k.block_weeks, k.seed)
        for m in study.methods:
            if m.rule == "equal":
                continue
            w = pd.DataFrame([solve(study, m, study.settings, study.books, got[i]).weights
                              for i in draws])  # fmt: skip
            gap = (w - w.mean()).abs().sum(axis=1) / 2
            rows.append({"day": day, "method": m.id, "moved": float(gap.mean()),
                         **{f"sd_{b}": s for b, s in w.std().items()}})  # fmt: skip
    return pd.DataFrame(rows)


def _overfitting(
    study: MethodStudy, run: Runner, done: Mapping[tuple[str, str, str], Outcome]
) -> pd.DataFrame:
    rows = []
    for w in study.windows:
        got = {f"{m}, {v}": o.months for (k, m, v), o in done.items() if k == w.id}
        months = pd.DataFrame(got).dropna()
        ends = months.index.to_timestamp(how="end").normalize()
        cash = risk.cash_returns(run.cash, ends)
        excess = months.sub(cash.to_numpy(), axis=0).iloc[1:]
        dsr = deflated_sharpe(excess)
        best = str((excess.mean() / excess.std()).idxmax())
        rows.append({"window": w.id, "trials": len(got), "months": len(excess), "best": best,
                     "deflated_sharpe_of_best": float(dsr[best]),
                     "overfit_probability": overfit_probability(excess)})  # fmt: skip
    return pd.DataFrame(rows)


def write_methods(
    study: MethodStudy, tables: Mapping[str, pd.DataFrame], starts: Mapping[str, date],
    run: StagedRun, source: str,
) -> str:  # fmt: skip
    for k, df in tables.items():
        df.to_csv(run.file(f"tables/{k}.csv"), index=False)
    md = _markdown(study, tables, starts, source)
    run.write_text("study_report.md", md)
    return md


def _markdown(
    study: MethodStudy, t: Mapping[str, pd.DataFrame], starts: Mapping[str, date], source: str
) -> str:
    log = t["weights"]
    moved = log["relaxed"].str.contains(MOVED)
    relaxed = (log["relaxed"] != "") & (log["relaxed"] != MOVED)
    out = [
        f"# Weights chosen by risk ({study.id})", "",
        f"- Source: {source}. {len(t['trials'])} different backtests, all in `tables/trials.csv`; "
        f"{len(log)} sets of weights in `tables/weights.csv`, "
        f"{int(relaxed.sum())} of them with relaxed limits"
        + (f", {int(moved.sum())} moved to the limits." if moved.any() else "."),
        "- Research output on past data, not a forecast. After fund fees, trading costs and the "
        "base tax case; real = euro-area HICP.",
        "- Shares and bonds keep their share of the portfolio: "
        + ", ".join(f"{k} {b.share:.0%} ({', '.join(b.blocks)})" for k, b in study.books.items())
        + ".",
        f"- Median and 5th percentile: real wealth after {study.horizon_years} years against the "
        f"one compared with, with a {study.bootstrap.level:.0%} interval.",
    ]  # fmt: skip
    cols = {"method": "", "cagr": ".2%", "cagr_real": ".2%", "vol_monthly": ".1%",
            "sharpe": ".2f", "max_drawdown": ".1%", **{c[0]: ".1%" for c in CRISES},
            "turnover_per_year": ".0%", "fees_eur": ",.0f", "spread_eur": ",.0f"}  # fmt: skip
    diff = {"d_growth": ".2%", "d_growth_low": ".2%", "d_growth_high": ".2%",
            "d_median_eur": ",.0f", "d_median_eur_low": ",.0f", "d_median_eur_high": ",.0f",
            "d_p5_eur": ",.0f", "d_p5_eur_low": ",.0f", "d_p5_eur_high": ",.0f",
            "d_volatility": ".2%", "d_volatility_low": ".2%", "d_volatility_high": ".2%",
            "better_10y_starts": ".0%", "verdict": ""}  # fmt: skip
    for w in study.windows:

        def part(k: str, w: str = w.id) -> pd.DataFrame:
            return t[k][t[k]["window"] == w]

        r, c = part("methods"), part("comparisons")
        out += ["", f"## {w.label}, from {starts[w.id]}", "",
                table(r[r["variant"] == "base"], cols), ""]  # fmt: skip
        if study.two_by_two:
            out += ["### The two choices", "", table(part("effects"), {"effect": "", **diff}), ""]
        out += ["### Method by method", "",
                table(c[c["variant"] == "base"], {"method": "", "versus": "", **diff}), "",
                "### One thing changed", "",
                table(r[r["variant"] != "base"], {"variant": "", **cols})]  # fmt: skip
        g = log[(log["variant"] == "base") & (log["day"] >= quarter_starts(
            starts[w.id], starts[w.id])[0])]  # fmt: skip
        names = [f"w_{b}" for b in blocks_of(study.books)]
        mean = g.groupby("method", sort=False)[names].mean().reset_index()
        out += ["", "### Average target weights", "",
                table(mean, {"method": "", **dict.fromkeys(names, ".0%")})]  # fmt: skip
    sd = [f"sd_{b}" for b in blocks_of(study.books)]
    out += ["", "## How much the weights depend on the weeks they come from", "",
            "`moved`: average share of the portfolio that moves when the weeks are redrawn.", "",
            table(t["instability"], {"day": "", "method": "", "moved": ".1%",
                                     **dict.fromkeys(sd, ".1%")}),
            "", "## Could the best be luck? (diagnostic)", "",
            table(t["overfitting"], {"window": "", "trials": "", "months": "", "best": "",
                                     "deflated_sharpe_of_best": ".0%",
                                     "overfit_probability": ".0%"}),
            "", "## Outcome under the rules fixed beforehand", "",
            table(t["decisions"], {"method": "", "versus": "", "decision": ""})]  # fmt: skip
    return "\n".join(out) + "\n"
