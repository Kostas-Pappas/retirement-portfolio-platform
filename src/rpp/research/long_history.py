"""The core signals on market history before 2001: a monthly model (``rpp long-history``).

The rules come from :mod:`rpp.research.signals`. There is no ledger: before 2001 there are index
levels, partly one a month, and no funds. A trade is made at the close of the first trading day of
a month; until then the old weights earn the day's move of the shares and 1/21 of the month's
return of bonds and cash.
"""

from __future__ import annotations

import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray
from scipy.optimize import brentq

from rpp.backtest.report import table
from rpp.research.bootstrap import Verdict, compare, compare_worst_years
from rpp.research.signals import (
    AVERAGE,
    CANDIDATE,
    LEVEL,
    P0,
    PROTECTS,
    STAYS,
    Rule,
    adjustments,
    decisions,
    load_signals,
)
from rpp.research.study import Bootstrap, read_bootstrap

Floats = NDArray[np.float64]
DEM_PER_EUR = 1.95583
DEM_1970 = 3.66
DAYS = 21
ASSETS = ("shares", "bonds", "cash")


@dataclass(frozen=True)
class Period:
    id: str
    label: str
    start: pd.Period
    end: pd.Period


@dataclass(frozen=True)
class LongStudy:
    id: str
    rules: Sequence[Rule]
    sensitivities: Sequence[Rule]
    shares: float
    max_adjustments: int
    hurdle_eur: float
    horizon_years: int
    capital_eur: float
    cost: float
    dear_cost: float
    bootstrap: Bootstrap
    worst_share: float
    fall_points: float
    periods: Sequence[Period]

    def book(self, shares: float, refuge: str = "cash") -> Floats:
        """Weights of shares, bonds and cash, as :meth:`SignalStudy.book`."""
        bonds = 1 - self.shares
        if shares > self.shares or refuge == "bonds":
            bonds = 1 - shares
        return np.array([shares, bonds, max(1 - shares - bonds, 0.0)])


def load_long(path: Path) -> LongStudy:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    source = load_signals(path.parent / raw["rules_from"])
    most = int(raw["max_adjustments"])
    if any(r.max_adjustments != most for r in source.rules):
        raise ValueError("the limit on adjustments differs from the rules' own")
    by_id = {r.id: r for r in source.sensitivities}
    return LongStudy(
        id=str(raw["id"]), rules=source.rules,
        sensitivities=[by_id[i] for i in raw["sensitivities"]], shares=float(raw["shares"]),
        max_adjustments=most, hurdle_eur=float(raw["hurdle_eur"]),
        horizon_years=int(raw["horizon_years"]), capital_eur=float(raw["capital_eur"]),
        cost=float(raw["cost"]), dear_cost=float(raw["dear_cost"]),
        bootstrap=read_bootstrap(raw["bootstrap"]),
        worst_share=float(raw["protects"]["worst_share"]),
        fall_points=float(raw["protects"]["fall_points"]),
        periods=[Period(p["id"], p["label"], pd.Period(p["start"], "M"), pd.Period(p["end"], "M"))
                 for p in raw["periods"]],
    )  # fmt: skip


# ---- data -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Market:
    """By month. ``returns``: shares, bonds, cash; ``first_day``: shares on the first trading day,
    part of the month's return; ``levels``: month-end levels of the shares, with the months before
    the period that the signals need."""

    returns: pd.DataFrame
    first_day: pd.Series
    prices: pd.Series  # consumer prices, month-end
    levels: pd.Series


def read_zip(path: Path) -> dict[str, pd.Series]:
    """The daily series of the download of 30 December 2026, by Bloomberg code."""
    with zipfile.ZipFile(path) as z, z.open("1_long_history.csv") as f:
        d = pd.read_csv(f, usecols=["ID", "DATE", "VALUE"])
    d["DATE"] = pd.to_datetime(d["DATE"])
    if (d.groupby(["ID", "DATE"])["VALUE"].nunique() > 1).any():
        raise ValueError("two windows of the download disagree")
    d = d.drop_duplicates(["ID", "DATE"]).sort_values("DATE")
    return {str(k): g.set_index("DATE")["VALUE"].astype(float) for k, g in d.groupby("ID")}


def _month_end(s: pd.Series) -> pd.Series:
    return s.groupby(pd.DatetimeIndex(s.index).to_period("M")).last()


def _first_day(price: pd.Series) -> pd.Series:
    """Move from the last close of the month before to the first close of the month."""
    months = pd.DatetimeIndex(price.index).to_period("M")
    return price.groupby(months).first() / price.groupby(months).last().shift() - 1


def _filled(level: pd.Series, months: pd.PeriodIndex) -> pd.Series:
    """Missing months between two known ones at a constant rate of growth."""
    return pd.Series(np.exp(np.log(level.reindex(months)).interpolate()), months)


def _yearly(macro: pd.DataFrame, iso: str, months: pd.PeriodIndex) -> tuple[pd.Series, pd.Series]:
    """Cash return per month, and consumer prices: a year's average stands at its middle."""
    m = macro[macro["iso"] == iso].set_index("year")
    rate = pd.Series(m["stir"].reindex(months.year).to_numpy(float) / 100, months)
    cpi = pd.Series(np.log(m["cpi"].to_numpy(float)),
                    pd.PeriodIndex([pd.Period(f"{int(y)}-06", "M") for y in m.index]))  # fmt: skip
    span = pd.period_range(months[0] - 12, months[-1] + 12, freq="M")
    prices = np.exp(cpi.reindex(span).interpolate()).reindex(months)
    return (1 + rate) ** (1 / 12) - 1, prices


def market(
    period: str, first: pd.Period, last: pd.Period, daily: Mapping[str, pd.Series],
    macro: pd.DataFrame,
) -> Market:  # fmt: skip
    """``first`` includes the months the signals need before the period."""
    months = pd.period_range(first, last, freq="M")
    if period == "euro":
        fx = daily["USDDEM Curncy"]
        before = pd.Series(DEM_1970, pd.date_range("1969-12-31", fx.index[0], inclusive="left"))
        fx = pd.concat([before, fx]) / DEM_PER_EUR
        fx_end = _month_end(fx)
        level = _month_end(daily["NDDUWI Index"]) * fx_end
        price = daily["MXWO Index"]
        price = price * fx.reindex(price.index.union(fx.index)).ffill().reindex(price.index)
        bond = _filled(_month_end(daily["REXP Index"]), pd.period_range("1970-01", last, freq="M"))
        cash, prices = _yearly(macro, "DEU", months)
        bonds = bond.pct_change()
    elif period == "us":
        price = daily["SPX Index"]
        m = macro[macro["iso"] == "USA"].set_index("year")["eq_div_rtn"]
        end = _month_end(price)
        paid = pd.Series(m.reindex(pd.PeriodIndex(end.index).year).to_numpy(float) / 12, end.index)
        level = (1 + end.pct_change() + paid).fillna(1.0).cumprod()
        cash, prices = _yearly(macro, "USA", months)
        bonds = cash
    else:
        raise ValueError(f"unknown period {period!r}")
    r = pd.DataFrame({"shares": level.pct_change(), "bonds": bonds, "cash": cash}).reindex(months)
    out = Market(r, _first_day(price).reindex(months), prices, level.reindex(months))
    shares = pd.concat([out.returns["shares"], out.first_day], axis=1).iloc[1:]
    # Bonds and cash earn nothing before the period: only the signals use those months.
    if shares.isna().to_numpy().any() or out.returns.iloc[12:].isna().to_numpy().any():
        raise ValueError(f"{period}: months without data")
    return out


# ---- the model ------------------------------------------------------------------------------
@dataclass(frozen=True)
class Path_:
    returns: pd.Series  # nominal, by month
    real: pd.Series
    held: Floats  # average weights
    traded: int  # months with an adjustment
    turnover: float  # share of the portfolio bought a year


def follow(m: Market, months: pd.PeriodIndex, targets: Mapping[pd.Period, Floats], cost: float
           ) -> Path_:  # fmt: skip
    """Hold the weights of ``targets``, taken over on the first trading day of their month. The
    first month starts with the newest target known, without cost."""
    r = m.returns.loc[months].to_numpy(float)
    day = np.empty_like(r)
    day[:, 0] = m.first_day.loc[months].to_numpy(float)
    day[:, 1:] = (1 + r[:, 1:]) ** (1 / DAYS) - 1
    rest = (1 + r) / (1 + day) - 1
    known = [d for d in targets if d <= months[0]]
    w = np.array(targets[max(known)], dtype=float)
    out, held = [], []
    traded, bought = 0, 0.0
    for i, month in enumerate(months):
        v = w * (1 + day[i])
        if i and month in targets:
            total = v.sum()
            move = float(np.abs(targets[month] * total - v).sum())
            v = targets[month] * (total - cost * move)
            traded += 1
            bought += move / 2 / total
        v = v * (1 + rest[i])
        out.append(v.sum() - 1)
        w = v / v.sum()
        held.append(w)
    nominal = pd.Series(out, months)
    inflation = m.prices.pct_change().loc[months]
    years = len(months) / 12
    return Path_(nominal, (1 + nominal) / (1 + inflation) - 1, np.mean(held, axis=0), traded,
                 bought / years)  # fmt: skip


def every(months: pd.PeriodIndex, step: int, weights: Floats) -> dict[pd.Period, Floats]:
    """The same target each January (12) or each quarter (3), and at the start."""
    return {m: weights for i, m in enumerate(months) if i == 0 or (m.month - 1) % step == 0}


def figures(p: Path_, capital: float) -> dict[str, float]:
    n = len(p.returns)
    wealth = np.concatenate([[1.0], (1 + p.returns).cumprod()])
    real = np.concatenate([[1.0], (1 + p.real).cumprod()])
    peak = np.maximum.accumulate(wealth)
    return {
        "cagr": wealth[-1] ** (12 / n) - 1, "cagr_real": real[-1] ** (12 / n) - 1,
        "vol_monthly": float(p.returns.std() * np.sqrt(12)),
        "max_drawdown": float(np.min(wealth / peak - 1)),
        "max_drawdown_real": float(np.min(real / np.maximum.accumulate(real) - 1)),
        "end_real_eur": capital * real[-1], "shares_average": float(p.held[0]),
        "per_year": 12 * p.traded / n, "turnover_per_year": p.turnover,
    }  # fmt: skip


def judge(study: LongStudy, a: Path_, b: Path_) -> dict[str, Any]:
    k = study.bootstrap
    main = compare(a.real, b.real, capital=study.capital_eur, years=study.horizon_years,
                   draws=k.draws, block=k.block_months, level=k.level, seed=k.seed)  # fmt: skip
    row: dict[str, Any] = {}
    for name in ("growth", "median_eur", "p5_eur"):
        i = getattr(main, name)
        row |= {f"d_{name}": i.point, f"d_{name}_low": i.low, f"d_{name}_high": i.high}
    row["d_max_drawdown"] = figures(a, 1.0)["max_drawdown"] - figures(b, 1.0)["max_drawdown"]
    for n in (k.block_months, *k.other_blocks):
        j = compare_worst_years(a.real, b.real, share=study.worst_share, draws=k.draws, block=n,
                                level=k.level, seed=k.seed)  # fmt: skip
        row |= {"d_worst_years": j.point, f"d_worst_years_low_{n:.0f}": j.low,
                f"d_worst_years_high_{n:.0f}": j.high}  # fmt: skip
    return row | {"verdict": main.verdict(study.hurdle_eur).value}


def same_average(m: Market, months: pd.PeriodIndex, held: Floats, cost: float) -> Path_:
    """A fixed mix, put back each January, that holds ``held`` on average."""
    target = held.copy()
    for _ in range(50):
        p = follow(m, months, every(months, 12, target), cost)
        if np.abs(p.held - held).max() < 1e-6:
            return p
        target = target * np.divide(held, p.held, out=np.ones(3), where=p.held > 1e-9)
        target = target / target.sum()
    raise ValueError("no fixed mix holds these weights")


def same_volatility(study: LongStudy, m: Market, months: pd.PeriodIndex, a: Path_) -> Path_:
    aim = float(a.returns.std())

    def mix(s: float) -> Path_:
        return follow(m, months, every(months, 12, study.book(s)), study.cost)

    s = brentq(lambda s: float(mix(s).returns.std()) - aim, 0.05, 0.99, xtol=1e-8)
    return mix(float(s))


def label(study: LongStudy, rows: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The labels a rule earns in one period."""
    out = []
    if all(rows[v]["verdict"] == Verdict.PASS.value for v in (P0, AVERAGE)):
        out.append(CANDIDATE)
    level = rows[LEVEL]
    low = level[f"d_worst_years_low_{study.bootstrap.block_months:.0f}"]
    if level["d_max_drawdown"] >= study.fall_points and low > 0:
        out.append(PROTECTS)
    return out


def verdict(per_period: Sequence[Sequence[str]]) -> str:
    """Fixed before the results: a label counts only if every period gives it."""
    out = [x for x in (CANDIDATE, PROTECTS) if all(x in p for p in per_period)]
    part = [f"{x} in one period only" for x in (CANDIDATE, PROTECTS)
            if x not in out and any(x in p for p in per_period)]  # fmt: skip
    return "; ".join((out or [STAYS]) + part)


def schedule(study: LongStudy, levels: pd.Series, rule: Rule) -> dict[pd.Period, Floats]:
    wanted = decisions(levels, rule, study.shares)
    plan = adjustments(wanted, rule.max_adjustments)
    return {pd.Period(r.day, "M"): study.book(r.shares, rule.refuge) for r in plan.itertuples()}


def run_long(
    study: LongStudy, daily: Mapping[str, pd.Series], macro: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    results: list[dict[str, Any]] = []
    judged: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    labels: dict[str, list[list[str]]] = {r.id: [] for r in study.rules}
    first = {"euro": pd.Period("1969-12", "M"), "us": pd.Period("1927-12", "M")}
    for p in study.periods:
        m = market(p.id, first[p.id], p.end, daily, macro)
        months = pd.period_range(p.start, p.end, freq="M")
        base = study.book(study.shares)
        control = follow(m, months, every(months, 3, base), study.cost)
        january = follow(m, months, every(months, 12, base), study.cost)

        def show(case: str, x: Path_, main: bool, p: Period = p) -> None:
            results.append({"window": p.id, "case": case, "judged": main,
                            **figures(x, study.capital_eur)})  # fmt: skip

        show(P0, control, True)
        show(f"{P0}, put back each January", january, True)
        dear = [replace(r, id=f"{r.id}, cost {study.dear_cost:.2%}") for r in study.rules]
        show(f"{P0}, cost {study.dear_cost:.2%}",
             follow(m, months, every(months, 3, base), study.dear_cost), False)  # fmt: skip
        for rule in (*study.rules, *dear, *study.sensitivities):
            if p.id == "us" and rule.refuge == "bonds":
                continue
            main = rule in study.rules
            plan = schedule(study, m.levels, rule)
            on = follow(m, months, plan, study.dear_cost if rule in dear else study.cost)
            show(rule.id, on, main)
            if rule in dear:
                continue
            versus = {P0: control, AVERAGE: same_average(m, months, on.held, study.cost)}
            if main:
                versus[LEVEL] = same_volatility(study, m, months, on)
                changes += [{"window": p.id, "case": rule.id, "month": str(k), "shares": w[0]}
                            for k, w in plan.items() if p.start <= k <= p.end]  # fmt: skip
            rows = {name: judge(study, on, b) for name, b in versus.items()}
            for name, b in versus.items():
                if name != P0:
                    show(f"{rule.id}: {name}", b, main)
                judged.append({"window": p.id, "case": rule.id, "versus": name, "judged": main,
                               **rows[name]})  # fmt: skip
            if main:
                labels[rule.id].append(label(study, rows))
    found = [{"case": r, "outcome": verdict(x),
              **{p.id: ", ".join(y) or "none" for p, y in zip(study.periods, x, strict=True)}}
             for r, x in labels.items()]  # fmt: skip
    return {"outcomes": pd.DataFrame(found), "results": pd.DataFrame(results),
            "judged": pd.DataFrame(judged), "signal_log": pd.DataFrame(changes)}  # fmt: skip


def markdown(study: LongStudy, t: Mapping[str, pd.DataFrame], source: str) -> str:
    cols = {"case": "", "shares_average": ".0%", "cagr": ".2%", "cagr_real": ".2%",
            "vol_monthly": ".1%", "max_drawdown": ".1%", "max_drawdown_real": ".1%",
            "end_real_eur": ",.0f", "per_year": ".1f", "turnover_per_year": ".0%"}  # fmt: skip
    diff = {"case": "", "versus": "", "d_growth": ".2%", "d_max_drawdown": ".1%",
            "d_median_eur": ",.0f", "d_median_eur_low": ",.0f", "d_median_eur_high": ",.0f",
            "d_p5_eur": ",.0f", "d_p5_eur_low": ",.0f", "d_worst_years": ".1%",
            "d_worst_years_low_12": ".1%", "d_worst_years_high_12": ".1%",
            "verdict": ""}  # fmt: skip
    out = [
        f"# The core signals before 2001 ({study.id})", "", f"- Source: {source}.",
        "- Research output on past data, not a forecast. Index returns, before fund costs and tax; "
        f"trades cost {study.cost:.2%}.",
        "- Falls are measured on month-ends, so they are smaller than daily ones.", "",
        "## Outcome under the rules fixed beforehand", "",
        table(t["outcomes"], {c: "" for c in t["outcomes"]}),
    ]  # fmt: skip
    for p in study.periods:
        for name, main in (("Judged", True), ("Sensitivities (shown only)", False)):
            r, j = (t[k][(t[k]["window"] == p.id) & (t[k]["judged"] == main)]
                    for k in ("results", "judged"))  # fmt: skip
            out += ["", f"## {p.label}: {name}", "", table(r, cols), "", table(j, diff)]
    return "\n".join(out) + "\n"
