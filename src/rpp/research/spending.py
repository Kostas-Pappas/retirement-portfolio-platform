"""Step 5.11: spending rules, portfolios and a part in individual shares when money is paid out.

The plan, with the rules fixed before the results, is the study file. Nothing is selected here.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from rpp.backtest.report import Inputs, table
from rpp.research.simulation import (
    ALONE,
    CONTROL,
    FAIL,
    OPEN,
    PASS,
    WEAK,
    Run,
    Say,
    Setting,
    SimulationStudy,
    check_paths,
    confirmed,
    load_plans,
    load_simulation,
    matched,
    with_stocks,
)
from rpp.simulation.assumptions import (
    INFLATION,
    SHARES,
    Assumptions,
    Case,
    Floats,
    load_assumptions,
)
from rpp.simulation.generator import Markets, Method
from rpp.simulation.policies import STOCKS, Plan
from rpp.simulation.spending import (
    FIXED,
    GUARDRAILS,
    Account,
    Budget,
    Outcome,
    Prices,
    Rule,
    account,
    break_even,
    largest_spending,
    outcome_summary,
    paired_outcomes,
    path_prices,
    payment_in,
    price_level,
    spend,
)
from rpp.storage.hashing import sha256_file
from rpp.storage.runs import StagedRun

UNATTAINABLE = "not attainable"
FEASIBLE, SENSITIVE, INFEASIBLE = "yes", "model-sensitive", "not feasible under these assumptions"
OTHER_PATHS = "other_seed"  # the sensitivity on independent paths
WORLD_LINES = (*SHARES, "world", "world_hedged", "few_us", STOCKS)
SEARCH_STEPS = 12


@dataclass(frozen=True)
class SpendingStudy:
    id: str
    base_file: Path
    base: SimulationStudy  # paths, methods and charges, with our own portfolios and horizon
    years: tuple[int, ...]
    rates: tuple[float, ...]
    need: float
    main_rate: float
    main_years: int
    main_rule: str
    verdict_years: tuple[int, ...]
    rules: tuple[Rule, ...]
    hurdle: float
    some: tuple[str, ...]
    chances: tuple[float, ...]
    keep: tuple[float, ...]
    crash_fall: float
    crash_months: tuple[int, ...]
    flexibility: tuple[Mapping[str, Any], ...]
    targets: Mapping[str, Any]
    starts: tuple[pd.Timestamp, ...]
    happened: tuple[str, ...]
    average_growth: float
    fewer_misses: float

    @property
    def blocks(self) -> set[str]:
        return self.base.blocks

    @property
    def assumptions(self) -> Path:
        return self.base.assumptions

    def rule(self, rid: str) -> Rule:
        return next(r for r in self.rules if r.id == rid)

    def budget(self, capital: float, rate: float | None = None, **own: Any) -> Budget:
        start = capital * (self.main_rate if rate is None else rate)
        need = float(own.get("need", self.need))
        return Budget(start, start * need, float(own.get("income", 0)),
                      int(own.get("income_from", 0)))  # fmt: skip


def load_spending(path: Path) -> SpendingStudy:
    d: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    base_file = (path.parent / d["base"]).resolve()
    base = replace(
        load_simulation(base_file), id=str(d["id"]), seed=int(d["seed"]),
        years=tuple(d["years"]), portfolios=load_plans(d["portfolios"], d["shares"], d["bonds"]),
    )  # fmt: skip
    base.plan(CONTROL)
    study = SpendingStudy(
        id=str(d["id"]), base_file=base_file, base=base, years=tuple(d["years"]),
        rates=tuple(d["spending"]["rates"]), need=float(d["spending"]["need"]),
        main_rate=float(d["main"]["rate"]), main_years=int(d["main"]["years"]),
        main_rule=str(d["main"]["rule"]), verdict_years=tuple(d["main"]["verdict_years"]),
        rules=tuple(Rule(**r) for r in d["rules"]),
        hurdle=float(d["hurdle"]["miss"]), some=tuple(d["some"]), chances=tuple(d["chances"]),
        keep=tuple(d["keep"]), crash_fall=float(d["crash"]["fall"]),
        crash_months=tuple(d["crash"]["months"]), flexibility=tuple(d["flexibility"]),
        targets=d["targets"],
        starts=tuple(pd.Timestamp(str(x)) for x in d["as_happened"]["starts"]),
        happened=tuple(d["as_happened"]["portfolios"]),
        average_growth=float(d["limits"]["average_growth"]),
        fewer_misses=float(d["limits"]["fewer_misses"]),
    )  # fmt: skip
    if study.main_rate not in study.rates or study.main_years not in study.years:
        raise ValueError("the main reading must be among the rates and years")
    if study.main_years != max(study.verdict_years) or not set(study.verdict_years) <= set(
        study.years
    ):
        raise ValueError("the main horizon must be the longest one judged")
    study.rule(study.main_rule)
    for p in (*study.some, *study.happened):
        base.plan(p)
    return study


def judge(row: Mapping[str, float], p0_miss: float, hurdle: float) -> str:
    """M2-07 with withdrawals, as frozen: the central figure reaches the hurdle and its interval
    is above 0; for the two guardrails only a clear answer counts."""
    if p0_miss < hurdle:
        return UNATTAINABLE
    if (row["miss_gain"] < hurdle or row["end_p5_gain_high"] < 0
            or row["missed_gain_high"] < 0):  # fmt: skip
        return FAIL
    if row["miss_gain_low"] > 0 and row["end_p5_gain_low"] >= 0 and row["missed_gain_low"] >= 0:
        return PASS
    return OPEN


@dataclass
class SpendingReport:
    study: SpendingStudy
    assumptions: Assumptions
    capital: float
    tables: dict[str, pd.DataFrame]

    @property
    def passed(self) -> bool:
        return bool(self.tables["checks"]["result"].all())


Item = tuple[dict[str, Any], Plan, Floats | None]


class Book:
    """One method and one case, with money paid out."""

    def __init__(self, study: SpendingStudy, run: Run, s: Setting) -> None:
        self.study, self.run, self.s = study, run, s
        self.level = price_level(s.markets.prices)
        self.last = max(study.years)

    def growth(self, extra: Floats | None) -> dict[str, Floats]:
        return self.s.growth if extra is None else {**self.s.growth, STOCKS: extra}

    def account(self, p: Plan, extra: Floats | None = None, tax: str | None = None) -> Account:
        base = self.study.base
        return account(p, self.growth(extra), base.charges(tax or base.main_tax))

    def prices(self, p: Plan, extra: Floats | None = None) -> Prices:
        base = self.study.base
        return path_prices(p, self.growth(extra), base.charges(base.main_tax), self.level)

    def spend(self, acc: Account, r: Rule, b: Budget, years: int | None = None) -> Outcome:
        return spend(acc, self.level, r, b, self.s.capital, years or self.last)

    def summary(self, o: Outcome, b: Budget, years: int) -> dict[str, float]:
        return outcome_summary(o, years, b, self.s.capital)

    def compare(
        self, items: Iterable[Item], rules: Sequence[Rule], b: Budget, *, tax: str | None = None,
        rm: Mapping[Any, dict[str, Outcome]] | None = None, horizons: Sequence[int] = (),
    ) -> list[dict[str, Any]]:  # fmt: skip
        """Each plan with each rule, against P0 with the same rule; main horizon unless given."""
        years = self.study.main_years  # the longest one judged
        spans = tuple(horizons) or (years,)
        own = self.account(self.study.base.plan(CONTROL), tax=tax)
        p0 = {r.id: self.spend(own, r, b, years) for r in rules}
        base = {(k, y): self.summary(o, b, y) for k, o in p0.items() for y in spans}

        def one(item: Item) -> list[dict[str, Any]]:
            keys, p, extra = item
            acc = self.account(p, extra, tax)
            rows = []
            for r in rules:
                o = self.spend(acc, r, b, years)
                for y in spans:
                    row = {**keys, "rule": r.id, "years": y, **self.summary(o, b, y),
                           **paired_outcomes(o, p0[r.id], y, self.run.picks)}  # fmt: skip
                    was, hurdle = base[r.id, y], self.study.hurdle
                    row["verdict"] = judge(row, was["miss"], hurdle)
                    row["clear"] = row["verdict"] == PASS and row["miss_gain_low"] >= hurdle
                    row["worst5_p0"] = was["missed_eur_worst5"]
                    row["end_p5_binds"] = max(row["end_p5"], was["end_p5"]) > 0
                    key = (keys.get("stock_share"), keys.get("companies"))
                    if rm and key in rm:
                        other = self.summary(rm[key][r.id], b, y)
                        row["miss_gain_rm"] = other["miss"] - row["miss"]
                        row["end_p5_gain_rm"] = row["end_p5"] - other["end_p5"]
                    rows.append(row)
            return rows

        return [row for rows in self.run.pool.map(one, items) for row in rows]

    def largest(self, acc: Account, r: Rule, chance: float) -> tuple[float, dict[str, float]]:
        """Largest starting part of the capital with which the need is met with this probability."""
        years, low, high = self.study.main_years, 0.0, 0.20
        best: dict[str, float] = {}
        for _ in range(SEARCH_STEPS):
            mid = (low + high) / 2
            b = self.study.budget(self.s.capital, mid)
            f = self.summary(self.spend(acc, r, b, years), b, years)
            if f["miss"] <= 1 - chance:
                low, best = mid, f
            else:
                high = mid
        return low, best


def run_spending(
    study: SpendingStudy, x: Inputs, say: Say, *, allow_draft: bool = False
) -> SpendingReport:
    base = study.base
    a = load_assumptions(study.assumptions)
    if a.status != "frozen" and not allow_draft:
        raise ValueError(f"{study.assumptions.name} is {a.status}: freeze the assumptions first")
    run = Run(base, a, x)
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in base.methods.values():
        for case in a.cases.values():
            s, known = run.setting(m, case)
            check_paths(run, m, case, s, known)
            _average_growth(study, run, m, case, known)
            keys = {"method": m.id, "case": case.id}
            book = Book(study, run, s)
            main = case.id == base.middle_case and m.id in (base.main_method, base.second_method)
            _portfolios(book, keys, rows, full=main)
            _stocks(book, keys, rows, m.id, case)
            if main:
                _more_rules(book, keys, rows)
                _order_of_returns(book, keys, rows)
                _targets(book, keys, rows)
            if m.id == base.main_method and case.id == base.middle_case:
                for tax in base.taxes:
                    rows["taxes"] += [
                        {"tax": tax} | r
                        for r in book.compare(
                            _some(book), _judged(study), study.budget(s.capital), tax=tax
                        )
                    ]
            say(f"{m.id}, {case.id} done")
    _sensitivities(study, run, rows, say)
    _as_happened(study, run, rows)
    t = {k: pd.DataFrame(v) for k, v in rows.items()}
    t |= {k: pd.DataFrame(run.rows[k]) for k in ("checks", "markets")}
    t["break_even"] = pd.DataFrame([
        {"rate": r, **{f"{y} years": break_even(r, y) for y in study.years}} for r in study.rates
    ])  # fmt: skip
    t["stocks"] = pd.concat(
        [confirmed(base, g) for _, g in t["stocks"].groupby(["rule", "years"], sort=False)]
    ).reset_index(drop=True)
    t["compare"] = _confirm_portfolios(study, t["compare"])
    for k in ("compare", "stocks"):
        t[k]["clear"] &= t[k]["verdict"].isin([PASS, ALONE])
    t["needed"] = _needed(study, t["stocks"])
    t["lowest_risk"] = _lowest_risk(study, t["portfolios"], t["other_paths"], t["largest"])
    _monotone(study, run, t["portfolios"], t["largest"])
    t["checks"] = pd.DataFrame(run.rows["checks"])
    return SpendingReport(study, a, x.capital_eur, t)


def _average_growth(study: SpendingStudy, run: Run, m: Method, case: Case, known: Markets) -> None:
    """Average growth over the first years, in every method: the blocks of history included."""
    first = 12 * run.a.first_years
    for k in (*run.a.assets, "cash"):
        got = float(np.expm1(np.log(known.growth[k][:, :first]).mean() * 12))
        run.check(f"{m.id}, {case.id}", f"{k}: average growth, first ten years",
                  got - case.first[k], -study.average_growth, study.average_growth)  # fmt: skip


def _monotone(study: SpendingStudy, run: Run, port: pd.DataFrame, largest: pd.DataFrame) -> None:
    """More spending or more years never help. The searches need the first."""
    keys = ["method", "case", "portfolio", "rule"]
    for (m, case, rid), g in port.groupby(["method", "case", "rule"], sort=False):
        where, r = f"{m}, {case}", study.rule(str(rid))
        by_year = g.sort_values("years").groupby([*keys, "rate"])["miss"].diff().min()
        run.check(where, f"{rid}: misses never fall with the years", float(by_year), 0.0, 1.0)
        if g["rate"].nunique() > 1:
            # With a fixed amount this holds on every path. Steps and averages can break it on a few
            least = 0.0 if r.kind == FIXED else -study.fewer_misses
            by_rate = g.sort_values("rate").groupby([*keys, "years"])["miss"].diff().min()
            run.check(where, f"{rid}: misses never fall with the rate", float(by_rate), least, 1.0)
    chances = [f"{c:.0%}" for c in study.chances]
    spend_all = largest[largest["keep"] == 0].sort_values("years")
    for (m, case), g in spend_all.groupby(["method", "case"], sort=False):
        most = float(g.groupby("portfolio")[chances].diff().max().max())
        run.check(f"{m}, {case}", "largest amount never rises with the years", most, -1e9, 0.0)


def _lowest_risk(
    study: SpendingStudy, port: pd.DataFrame, other: pd.DataFrame, largest: pd.DataFrame
) -> pd.DataFrame:
    """E-09: among the portfolios that meet the need with the chance asked for, the one with the
    fewest euros missed in the worst 5% of the paths (then fewest misses, then most left)."""
    base, rows = study.base, []
    port = port[port["case"] == base.middle_case]
    at = ["rule", "rate", "years"]
    second = port[port["method"] == base.second_method].set_index([*at, "portfolio"])["miss"]
    paths = other.set_index([*at, "portfolio"])["miss"]
    most = largest[(largest["case"] == base.middle_case) & (largest["keep"] == 0)
                   & (largest["method"] == base.main_method)]  # fmt: skip
    for k, g in port[port["method"] == base.main_method].groupby(at, sort=False):
        for c in study.chances[:2]:
            row: dict[str, Any] = {**dict(zip(at, k, strict=True)), "chance": c}
            ok = g[g["miss"] <= 1 - c].sort_values(
                ["missed_eur_worst5", "miss", "end_worst5"], ascending=[True, True, False]
            )
            if ok.empty:
                row |= {"feasible": INFEASIBLE, "portfolio": "", "miss": g["miss"].min()}
            else:
                best = ok.iloc[0]
                pid = str(best["portfolio"])
                again = {"miss_second": float(second[(*k, pid)]),
                         "miss_other_paths": float(paths[(*k, pid)])}  # fmt: skip
                holds = max(again.values()) <= 1 - c
                row |= {"feasible": FEASIBLE if holds else SENSITIVE, "portfolio": pid,
                        "meeting": len(ok), "miss": best["miss"],
                        "missed_eur_worst5": best["missed_eur_worst5"], **again}  # fmt: skip
            if study.rule(str(row["rule"])).kind == FIXED:
                row["largest_amount"] = float(
                    most.loc[most["years"] == row["years"], f"{c:.0%}"].max()
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _judged(study: SpendingStudy) -> list[Rule]:
    return [study.rule(study.main_rule), *(r for r in study.rules if r.kind == GUARDRAILS)]


def _portfolios(
    book: Book, keys: dict[str, Any], rows: dict[str, list[dict[str, Any]]], *, full: bool
) -> None:
    """Every rule, rate and horizon in the main reading; one rate elsewhere."""
    study, capital = book.study, book.s.capital
    rates = study.rates if full else (study.main_rate,)

    def one(p: Plan) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        out = _outcomes(book, p, keys, rates)
        most = []
        if exact(book, p):
            of = book.prices(p)
            for y in study.years:
                for keep in (0.0, *study.keep):
                    w = largest_spending(of, capital, 0, y, keep)
                    most.append({**keys, "portfolio": p.id, "years": y, "keep": keep,
                                 **{f"{c:.0%}": float(np.percentile(w, 100 * (1 - c)))
                                    for c in study.chances}})  # fmt: skip
        return out, most

    for a, b in book.run.pool.map(one, study.base.portfolios):
        rows["portfolios"] += a
        rows["largest"] += b
    if keys["method"] in (study.base.main_method, study.base.second_method):
        items: list[Item] = [({"portfolio": p.id}, p, None) for p in study.base.portfolios
                             if p.id != CONTROL]  # fmt: skip
        rows["compare"] += [
            keys | r
            for r in book.compare(
                items, _judged(study), study.budget(capital), horizons=study.verdict_years
            )
        ]


def _outcomes(
    book: Book, p: Plan, keys: dict[str, Any], rates: Sequence[float]
) -> list[dict[str, Any]]:
    """Every rule, rate and horizon of one portfolio."""
    study, acc, out = book.study, book.account(p), []
    for r in study.rules:
        for rate in rates:
            b = study.budget(book.s.capital, rate)
            o = book.spend(acc, r, b)
            out += [
                {**keys, "portfolio": p.id, "rule": r.id, "rate": rate, "years": y,
                 **book.summary(o, b, y)}
                for y in study.years
            ]  # fmt: skip
    return out


def exact(book: Book, p: Plan) -> bool:
    """Can the largest amount be worked out without a search?"""
    base = book.study.base
    tax = base.charges(base.main_tax).gains_tax
    return p.reserve is None and not any(tax.get(k, 0.0) for k in p.names)


def _stocks(
    book: Book, keys: dict[str, Any], rows: dict[str, list[dict[str, Any]]], method: str, case: Case
) -> None:
    """As in step 5.10: everything with the main method, one number of companies elsewhere."""
    study, s, a = book.study, book.s, book.run.a
    base, b = study.base, study.budget(book.s.capital)
    p0, one = base.plan(CONTROL), base.confirm_companies
    full = method == base.main_method
    confirms = method == base.second_method and case.regional
    sizes = base.tracking_error if full else {one: base.tracking_error[one]}
    extras = base.extra_return if full or confirms else (0.0,)
    rules = _judged(study)

    def equal_risk(key: tuple[float, int]) -> dict[str, Outcome]:
        acc = book.account(matched(base, a, key[0], base.tracking_error[key[1]]))
        return {r.id: book.spend(acc, r, b, study.main_years) for r in rules}

    pairs = [(w, n) for w in base.stock_shares for n in sizes]
    rm = dict(zip(pairs, book.run.pool.map(equal_risk, pairs), strict=True))
    for n, e in sizes.items():
        for extra in extras:
            g = s.stocks(extra, e)
            items: list[Item] = [
                ({"stock_share": w, "companies": n, "extra_return": extra}, with_stocks(p0, w), g)
                for w in base.stock_shares
            ]
            for r in book.compare(items, rules, b, rm=rm, horizons=study.verdict_years):
                if not (case.regional and (full or confirms)):
                    r["verdict"], r["clear"] = "", False
                rows["stocks"].append(keys | r)


def _confirm_portfolios(study: SpendingStudy, d: pd.DataFrame) -> pd.DataFrame:
    keys = ["case", "portfolio", "rule", "years"]
    second = d[d["method"] == study.base.second_method].set_index(keys)["verdict"].to_dict()
    out = d.copy()
    out["verdict"] = [
        WEAK if v == PASS and m == study.base.main_method and second.get(tuple(k)) != PASS else v
        for v, m, k in zip(d["verdict"], d["method"], d[keys].itertuples(index=False), strict=True)
    ]
    return out


def _some(book: Book) -> list[Item]:
    base = book.study.base
    share, n = max(base.stock_shares), base.confirm_companies
    out: list[Item] = [({"portfolio": k}, base.plan(k), None) for k in book.study.some]
    own = book.s.stocks(0.0, base.tracking_error[n])
    label = {"portfolio": f"{share:.0%} in {n} companies"}
    return [*out, (label, with_stocks(base.plan(CONTROL), share), own)]


def _more_rules(book: Book, keys: dict[str, Any], rows: dict[str, list[dict[str, Any]]]) -> None:
    """How much the adaptive rules can start with, and what their settings do."""
    study, capital = book.study, book.s.capital

    def search(item: Item) -> list[dict[str, Any]]:
        acc = book.account(item[1], item[2])
        out = []
        for r in study.rules:
            for chance in study.chances[:2]:
                part, f = book.largest(acc, r, chance)
                out.append({**keys, **item[0], "rule": r.id, "chance": chance,
                            "start": part * capital, "rate": part, **f})  # fmt: skip
        return out

    some = _some(book)
    for found in book.run.pool.map(search, some):
        rows["search"] += found
    guard = next(r for r in study.rules if r.kind == GUARDRAILS)
    settings: dict[str, dict[str, Any]] = {
        "base": {"id": "base", "label": "As in the main reading"}
    }
    settings |= {str(d["id"]): dict(d) for d in study.flexibility}

    def flexible(item: Item) -> list[dict[str, Any]]:
        acc = book.account(item[1], item[2])
        out = []
        for d in settings.values():
            own = {k: d[k] for k in ("upper", "lower", "step") if k in d}
            b = study.budget(capital, **{k: d[k] for k in ("need", "income", "income_from")
                                         if k in d})  # fmt: skip
            todo = [replace(guard, **own)] if own else list(study.rules)
            if "need" in d:  # a fixed amount is paid in full until the money is gone
                todo = [r for r in todo if r.kind != FIXED]
            for r in todo:
                o = book.spend(acc, r, b, study.main_years)
                out.append({**keys, "setting": d["id"], "label": d["label"], **item[0],
                            "rule": r.id, **book.summary(o, b, study.main_years)})  # fmt: skip
        return out

    for found in book.run.pool.map(flexible, some):
        rows["flexibility"] += found


def _order_of_returns(
    book: Book, keys: dict[str, Any], rows: dict[str, list[dict[str, Any]]]
) -> None:
    study, s, capital = book.study, book.s, book.s.capital
    years, b = study.main_years, study.budget(book.s.capital)
    p0 = study.base.plan(CONTROL)
    acc, of = book.account(p0), book.prices(p0)
    most = largest_spending(of, capital, 0, years)
    real = 1 / of.of_keeping  # real value of one euro left alone, at the end of each year
    early = real[:, 10] ** 0.1 - 1
    outcomes = {r.id: book.spend(acc, r, b, years) for r in study.rules}
    groups = pd.qcut(early, 5, labels=False)
    for g in range(5):
        at = groups == g
        row = {**keys, "fifth": g + 1, "first_ten_low": float(early[at].min()),
               "first_ten_high": float(early[at].max()),
               "largest_p10": float(np.percentile(most[at], 10)),
               "largest_p50": float(np.median(most[at]))}  # fmt: skip
        for k, o in outcomes.items():
            row[f"miss_{k}"] = float((o.missed[at].sum(1) > 0).mean())
        rows["first_decade"].append(row)
    # Paths with about the same return over the whole time: what is left is the order
    total = np.log(real[:, years])
    middle = np.argsort(np.abs(total - np.median(total)))[: len(total) // 10]
    low, mid, high = np.percentile(most[middle], (5, 50, 95))
    logs = np.log(most)
    parts = {}
    for i in range(0, years, 10):
        decade = np.log(real[:, i + 10] / real[:, i])
        parts[f"years_{i + 1}_{i + 10}"] = float(np.corrcoef(logs, decade)[0, 1] ** 2)
    rows["order"].append({
        **keys, "return_low": float(np.exp(total[middle].min() / years) - 1),
        "return_high": float(np.exp(total[middle].max() / years) - 1),
        "largest_p5": float(low), "largest_p50": float(mid), "largest_p95": float(high),
        "whole_time": float(np.corrcoef(logs, total)[0, 1] ** 2), **parts})  # fmt: skip

    for month in (None, *study.crash_months):
        hurt = dict(s.growth)
        if month is not None:
            for k in WORLD_LINES:
                if k in hurt:
                    hurt[k] = hurt[k].copy()
                    hurt[k][:, month] *= 1 - study.crash_fall
        hit = Book(study, book.run, replace(s, growth=hurt))
        items = [i for i in _some(hit) if i[2] is None]

        def one(item: Item, hit: Book = hit, month: int | None = month) -> list[dict[str, Any]]:
            own = hit.account(item[1])
            return [{**keys, "fall": "none" if month is None else f"year {month // 12 + 1}",
                     **item[0], "rule": r.id,
                     **hit.summary(hit.spend(own, r, b, years), b, years)}
                    for r in study.rules]  # fmt: skip

        for found in book.run.pool.map(one, items):
            rows["crash"] += found


def _targets(book: Book, keys: dict[str, Any], rows: dict[str, list[dict[str, Any]]]) -> None:
    """The target calculator of E-09, for a fixed real amount."""
    study, capital, t = book.study, book.s.capital, book.study.targets
    years, wait = int(t["years"]), int(t["pay_in_years"])
    for pid in study.some:
        p = study.base.plan(pid)
        if not exact(book, p):
            continue
        of = book.prices(p)
        most = {d: largest_spending(of, capital, d, years) for d in range(book.last - years + 1)}
        for amount in t["amounts"]:
            row: dict[str, Any] = {**keys, "portfolio": pid, "amount": amount}
            pay = payment_in(of, capital, amount, wait, years)
            for c in study.chances[:2]:
                q = 100 * (1 - c)
                ready = [d for d, w in most.items() if np.percentile(w, q) >= amount]
                row[f"start_after_{c:.0%}"] = min(ready, default=np.nan)
                row[f"pay_in_{c:.0%}"] = float(np.percentile(pay, 100 * c))
                now = np.percentile(
                    np.maximum(amount * of.spending(0, years) - capital, 0), 100 * c
                )
                row[f"missing_today_{c:.0%}"] = float(now)
            rows["targets"].append(row)


def _sensitivities(
    study: SpendingStudy, run: Run, rows: dict[str, list[dict[str, Any]]], say: Say
) -> None:
    base = study.base
    for d in base.sensitivities:
        s, wider = run.sensitivity(d)
        book = Book(study, run, s)
        items = _some(book)[:-1]
        n, share = base.confirm_companies, max(base.stock_shares)
        grid = base.extra_return if d["id"] == "other_seed" else (0.0,)
        for extra in grid:
            g = s.stocks(extra, base.tracking_error[n] * wider)
            label = {"portfolio": f"{share:.0%} in {n} companies, {extra:+.0%}"}
            items.append((label, with_stocks(base.plan(CONTROL), share), g))
        keys = {"sensitivity": d["id"], "label": d["label"]}
        rows["sensitivities"] += [
            keys | r for r in book.compare(items, _judged(study), study.budget(s.capital))
        ]
        if d["id"] == OTHER_PATHS:
            for found in run.pool.map(
                lambda p, book=book: _outcomes(book, p, {}, study.rates), base.portfolios
            ):
                rows["other_paths"] += found
        say(f"sensitivity {d['id']} done")


def _needed(study: SpendingStudy, d: pd.DataFrame) -> pd.DataFrame:
    """The binding hurdle: extra return at which a part in shares first passes."""
    rows = []
    d = d[(d["method"] == study.base.main_method)]
    keys = ["rule", "years", "case", "stock_share", "companies"]
    for k, g in d.groupby(keys, sort=False):
        g = g.sort_values("extra_return")
        e = g["extra_return"].to_numpy(float)

        def solve(col: str, aim: float, e: Floats = e, g: pd.DataFrame = g) -> float:
            v = np.maximum.accumulate(g[col].to_numpy(float))
            return float(np.interp(aim, v, e)) if v[0] <= aim <= v[-1] else float("nan")

        passed = [float(v) for v in g.loc[g["verdict"].isin([PASS, ALONE]), "extra_return"]]
        rows.append({
            **dict(zip(keys, k, strict=True)), "miss_equal": solve("miss_gain", 0.0),
            "miss_hurdle": solve("miss_gain", study.hurdle),
            "miss_hurdle_low": solve("miss_gain_low", study.hurdle),
            "lowest_tested_pass": min(passed, default=np.nan),
        })  # fmt: skip
    return pd.DataFrame(rows)


def _as_happened(study: SpendingStudy, run: Run, rows: dict[str, list[dict[str, Any]]]) -> None:
    """Our own months in their real order, for each start. Without fund costs: see the plan."""
    base, capital = study.base, run.capital
    free = replace(base.charges(base.main_tax), drag=dict.fromkeys(base.drag, 0.0))
    for start in study.starts:
        past = run.past.loc[start:]
        years = len(past) // 12
        past = past.iloc[: 12 * years]
        growth = {k: np.exp(past[k].to_numpy(float))[None, :] for k in past.columns}
        level = price_level(growth[INFLATION])
        for pid in study.happened:
            p = base.plan(pid)
            acc = account(p, growth, free)
            for r in study.rules:
                b = study.budget(capital)
                o = spend(acc, level, r, b, capital, years)
                rows["as_happened"].append({
                    "start": f"{start:%Y-%m}", "years": years, "portfolio": pid, "rule": r.id,
                    "missed_eur": float(o.missed.sum()), "spent": float(o.spent.mean()),
                    "lowest_year": float(np.min(o.spent)), "lowest_wealth": float(np.min(o.wealth)),
                    "end": float(o.wealth[0, -1])})  # fmt: skip


# ---- report ---------------------------------------------------------------------------------
def write_spending(rep: SpendingReport, run: StagedRun, source: str) -> str:
    for k, df in rep.tables.items():
        df.to_csv(run.file(f"tables/{k}.csv"), index=False)
    md = _markdown(rep, source)
    run.write_text("study_report.md", md)
    return md


def _by(d: pd.DataFrame, index: Sequence[str], column: str, value: str, spec: str) -> str:
    p = d.pivot_table(index=list(index), columns=column, values=value, sort=False).reset_index()
    p.columns = pd.Index([str(c) for c in p.columns])
    return table(p, {c: "" if c in index else spec for c in p.columns})


def _verdicts(d: pd.DataFrame, index: Sequence[str]) -> pd.DataFrame:
    """One column a horizon, with the chance of a miss."""
    text = [f"{v}{'*' if c else ''} ({m:.1%})"
            for v, c, m in zip(d["verdict"], d["clear"], d["miss"], strict=True)]  # fmt: skip
    p = d.assign(text=text).pivot(index=list(index), columns="years", values="text").reset_index()
    p.columns = pd.Index([f"{c} years" if isinstance(c, int) else str(c) for c in p.columns])
    return p


def _markdown(rep: SpendingReport, source: str) -> str:
    st, t, a, base = rep.study, rep.tables, rep.assumptions, rep.study.base
    b = st.budget(rep.capital)
    y, mid = st.main_years, base.middle_case
    checks = t["checks"]
    failed = checks[~checks["result"]]
    port = t["portfolios"]
    comp, stock = (
        t[k].assign(
            end_p5_guard=np.where(t[k]["end_p5_binds"], "binds", "does not bind"),
            clear_pass=np.where(t[k]["clear"], "yes", ""),
        )
        for k in ("compare", "stocks")
    )
    spans = [f"{n} years" for n in st.verdict_years]
    main = port[(port["case"] == mid) & (port["rate"] == st.main_rate) & (port["years"] == y)]
    own = {"miss": ".1%", "missed_eur": ",.0f", "missed_eur_if_missed": ",.0f",
           "missed_eur_worst5": ",.0f", "first_miss_p50": ".0f", "years_missed": ".0%",
           "cut_need_paid": ".0%", "years_cut_need_paid": ".0%",
           "longest_below_start_p50": ".0f", "lowest_year_p50": ",.0f",
           "lowest_year_p5": ",.0f", "spent_p50": ",.0f", "end_p5": ",.0f", "end_p50": ",.0f",
           "kept_all": ".0%", "kept_half": ".0%"}  # fmt: skip
    gap = {"miss": ".1%", "miss_gain": "+.1%", "miss_gain_low": "+.1%", "miss_gain_high": "+.1%",
           "missed_gain": ",.0f", "missed_gain_low": ",.0f", "missed_gain_high": ",.0f",
           "end_p5_gain": ",.0f", "end_p5_gain_low": ",.0f", "end_p5_gain_high": ",.0f",
           "end_p5_guard": "", "missed_eur_worst5": ",.0f", "worst5_p0": ",.0f",
           "verdict": "", "clear_pass": ""}  # fmt: skip
    amounts = {f"{c:.0%}": ",.0f" for c in st.chances}
    judged = [r.id for r in _judged(st)]
    shares = stock[(stock["method"] == base.main_method) & (stock["verdict"] != "")]
    order = [PASS, ALONE, WEAK, OPEN, FAIL, UNATTAINABLE]
    counts = (
        shares.groupby(["rule", "years", "case", "extra_return", "verdict"])
        .size()
        .unstack(fill_value=0)
    )
    counts = counts.reindex(columns=order, fill_value=0).reset_index()
    proof = stock[(stock["method"] == base.second_method) & (stock["verdict"] != "")]
    fixed = port[(port["rule"] == st.main_rule) & (port["rate"] == st.main_rate)
                 & (port["years"] == y)]  # fmt: skip
    methods = (base.main_method, base.second_method)
    out = [
        f"# Spending from the portfolio ({st.id})", "",
        f"- Source: {source}; assumptions version {a.version} ({a.status}), SHA-256 "
        f"{sha256_file(st.assumptions)}; paths from {st.base_file.name}, SHA-256 "
        f"{sha256_file(st.base_file)}.",
        "- **Nothing is selected here.**",
        f"- Main reading: EUR {b.start:,.0f} a year from EUR {rep.capital:,.0f} for {y} years, "
        f"need EUR {b.need:,.0f}, in euros of today, from the first month. **Amount, need and "
        "horizon are ASSUMED, not agreed with the client.**",
        "- miss: paths on which the need is not paid at least once. missed_eur: average over ALL "
        "paths; _if_missed: over the paths with a miss; _worst5: over the worst 5% of the paths. "
        "years_missed: years in which the need was not fully paid. cut_need_paid: paths with a "
        "year of less spending than at the start while the need was paid; years_: the part of all "
        "years. end: real wealth left.",
        "- With the fixed rule the full amount is paid until the money is gone, so a miss means "
        "running out of money, whatever part of it is need.",
        "- The chances are those of the assumptions, not of the world. The four extra scenarios "
        "have no probability. Intervals cover the randomness of the paths only.",
        f"- Checks: {len(checks) - len(failed)} of {len(checks)} pass.",
    ]  # fmt: skip
    for m in methods:
        d = main[main["method"] == m]
        out += ["", f"## Rules and portfolios: {m}, {mid}", ""]
        for r in st.rules:
            out += [f"### {r.label}", "",
                    table(d[d["rule"] == r.id], {"portfolio": "", **own}), ""]  # fmt: skip
        out += ["### Chance of missing the need, by horizon", "",
                _by(port[(port["method"] == m) & (port["case"] == mid)
                         & (port["rate"] == st.main_rate)], ["rule", "portfolio"], "years", "miss",
                    ".1%"), "",
                f"### Chance of missing the need in {y} years, by starting rate", "",
                _by(port[(port["method"] == m) & (port["case"] == mid) & (port["years"] == y)],
                    ["rule", "portfolio"], "rate", "miss", ".1%"), "",
                "### Chance of keeping the capital in real terms, by horizon", "",
                _by(port[(port["method"] == m) & (port["case"] == mid)
                         & (port["rate"] == st.main_rate)], ["rule", "portfolio"], "years",
                    "kept_all", ".0%")]  # fmt: skip
    for m in methods:
        out += ["", f"## Fixed amount: chance of missing the need in {y} years, by case, {m}", "",
                _by(fixed[fixed["method"] == m], ["portfolio"], "case", "miss", ".1%")]  # fmt: skip
    out += ["", f"## The same by method, {mid}", "",
            _by(fixed[fixed["case"] == mid], ["portfolio"], "method", "miss", ".1%"),
            "", "## Other portfolios against P0 (M2-07)", "",
            f"PASS needs {st.hurdle:.0%} fewer paths with a miss (central figure, and the "
            "interval above 0), no less left at the 5th percentile and no more euros missed. "
            f"clear_pass: the lower end of the interval reaches {st.hurdle:.0%} too. Where the 5th "
            "percentile is zero for both it does not bind, and only the missed euros protect the "
            "client. "
            f"Not robust: a pass that {base.second_method} does not confirm. The verdict is the "
            f"one for {y} years; none of the horizons is agreed. {base.main_method}:",
            ""]  # fmt: skip
    for rid in judged:
        out += [f"### {rid}", "",
                table(comp[(comp["method"] == base.main_method) & (comp["rule"] == rid)
                           & (comp["years"] == y)], {"case": "", "portfolio": "", **gap}), "",
                "By horizon (* clear pass):", "",
                table(_verdicts(comp[(comp["method"] == base.main_method) & (comp["rule"] == rid)],
                                ["case", "portfolio"]),
                      dict.fromkeys(["case", "portfolio", *spans], "")), ""]  # fmt: skip
    out += [
        "## Largest fixed amount a year, by probability", "",
        "keep: part of the capital left at the end, in real terms.", "",
    ]  # fmt: skip
    for m in methods:
        big = t["largest"]
        out += [f"### {m}, {mid}", "",
                table(big[(big["method"] == m) & (big["case"] == mid)],
                      {"portfolio": "", "years": "", "keep": ".0%", **amounts}), ""]  # fmt: skip
    first = f"{st.chances[1]:.0%}"
    big = t["largest"]
    out += [
        f"### {first} probability, {y} years, by case and method", "",
        _by(big[(big["years"] == y) & (big["keep"] == 0)], ["method", "portfolio"], "case", first,
            ",.0f"),
        "", "## Portfolio with the smallest shortfall that meets the chance asked for", "",
        "The target calculator of E-09: among the portfolios of this study that meet the need with "
        "this probability, the one with the fewest euros missed in the worst 5% of the paths. "
        "**An arithmetic answer to an assumed need, not a selection.** Model-sensitive: "
        f"{base.second_method} or other random numbers do not meet the probability. meeting: "
        "number of portfolios that do. largest_amount: the most any portfolio can pay as a fixed "
        f"amount with this probability. {base.main_method}, {mid}:", "",
        table(t["lowest_risk"], {"rule": "", "rate": ".1%", "years": "", "chance": ".0%",
              "feasible": "", "portfolio": "", "meeting": ".0f", "miss": ".1%",
              "miss_second": ".1%", "miss_other_paths": ".1%", "missed_eur_worst5": ",.0f",
              "largest_amount": ",.0f"}),
        "", "## Largest start for each rule, by search", "",
        f"The need ({st.need:.0%} of the start) is met with this probability for {y} years.", "",
        table(t["search"], {"method": "", "portfolio": "", "rule": "", "chance": ".0%",
              "start": ",.0f", "rate": ".2%", "cut_need_paid": ".0%",
              "years_cut_need_paid": ".0%", "years_missed": ".0%",
              "lowest_year_p50": ",.0f", "lowest_year_p5": ",.0f", "spent_p50": ",.0f",
              "end_p50": ",.0f"}),
        "", "## The order of returns", "",
        "P0. Paths in fifths by the real return of the first ten years:", "",
        table(t["first_decade"], {"method": "", "fifth": "", "first_ten_low": ".1%",
              "first_ten_high": ".1%", "largest_p10": ",.0f", "largest_p50": ",.0f",
              **{f"miss_{r.id}": ".1%" for r in st.rules}}),
        "", f"The tenth of the paths with about the same return over {y} years: largest amount a "
        "year. Then the part of all differences in that amount that goes with the return of the "
        "whole time and of each decade alone:", "",
        table(t["order"], {"method": "", "return_low": ".2%", "return_high": ".2%",
              "largest_p5": ",.0f", "largest_p50": ",.0f", "largest_p95": ",.0f",
              **{k: ".0%" for k in t["order"].columns if k.startswith(("whole", "years_"))}}),
        "", f"### All shares fall by {st.crash_fall:.0%} in one month, without a recovery", "",
        "A hypothetical end-point test without a probability; bonds unchanged.", "",
        _by(t["crash"], ["method", "rule", "portfolio"], "fall", "miss", ".1%"),
        "", "## Flexibility", "",
        table(t["flexibility"], {"method": "", "label": "", "portfolio": "", "rule": "",
              "miss": ".1%", "missed_eur": ",.0f", "missed_eur_if_missed": ",.0f",
              "cut_need_paid": ".0%", "years_cut_need_paid": ".0%", "years_missed": ".0%",
              "lowest_year_p50": ",.0f", "lowest_year_p5": ",.0f",
              "spent_p50": ",.0f", "end_p5": ",.0f", "end_p50": ",.0f"}),
        "", "## Individual shares against P0 (M2-07)", "",
        f"Number of the {len(base.stock_shares) * len(base.tracking_error)} combinations of share "
        "and companies:", "",
        table(counts, {"rule": "", "years": "", "case": "", "extra_return": "+.0%",
                       **dict.fromkeys(order, "")}),
        "", "**The verdict on a stock share is the one at zero extra return.**", "",
        f"### {st.main_rule}, {mid}", "",
        table(shares[(shares["case"] == mid) & (shares["rule"] == st.main_rule)
                     & (shares["years"] == y)],
              {"stock_share": ".0%", "companies": "", "extra_return": "+.0%", **gap,
               "miss_gain_rm": "+.1%", "end_p5_gain_rm": ",.0f"}),
        "", f"### {base.confirm_companies} companies with {base.second_method}", "",
        table(proof, {"rule": "", "years": "", "case": "", "stock_share": ".0%",
                      "extra_return": "+.0%", **gap}),
        "", "### Extra return needed a year, before costs", "",
        "miss_equal: as many misses as P0. miss_hurdle: the hurdle met by the central figure; _low:"
        " by the lower end of the interval. Empty: not reached between the smallest and largest "
        "one tested.", "",
        table(t["needed"], {"rule": "", "years": "", "case": "", "stock_share": ".0%",
              "companies": "", "miss_equal": ".2%", "miss_hurdle": ".2%", "miss_hurdle_low": ".2%",
              "lowest_tested_pass": "+.0%"}),
        "", "## Taxes", "",
        table(t["taxes"], {"tax": "", "portfolio": "", "rule": "", "miss": ".1%",
              "miss_gain": "+.1%", "end_p5": ",.0f", "end_p50": ",.0f"}),
        "", "## Sensitivities", "",
        table(t["sensitivities"], {"label": "", "portfolio": "", "rule": "", "miss": ".1%",
              "miss_gain": "+.1%", "end_p5": ",.0f", "end_p50": ",.0f", "verdict": ""}),
        "", "## Target calculator (fixed real amount)", "",
        f"For {st.targets['years']} years of spending. start_after: whole years to wait. pay_in: "
        f"euros a year for {st.targets['pay_in_years']} years, spending after that. missing_today: "
        "capital missing if spending starts now. Empty: not within the paths.", "",
        table(t["targets"], {"method": "", "portfolio": "", "amount": ",.0f",
              **{k: ",.0f" for k in t["targets"].columns
                 if k.startswith(("start_after", "pay_in", "missing"))}}),
        "", "Constant real return a year at which the money lasts exactly that long. Arithmetic, "
        "not a forecast:", "",
        table(t["break_even"], {"rate": ".1%", **{f"{k} years": ".2%" for k in st.years}}),
        "", "## As it happened", "",
        "Our own months in their real order. One path each: not a test. No fund costs taken off.",
        "",
        table(t["as_happened"], {"start": "", "years": "", "portfolio": "", "rule": "",
              "missed_eur": ",.0f", "spent": ",.0f", "lowest_year": ",.0f",
              "lowest_wealth": ",.0f", "end": ",.0f"}),
        "", "## Checks that failed", "",
        table(failed, {"where": "", "check": "", "value": ".4f", "least": ".4f", "most": ".4f"}),
        "",
    ]  # fmt: skip
    return "\n".join(out)
