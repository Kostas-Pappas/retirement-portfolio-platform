"""Step 5.10: portfolios and a part in individual shares on simulated paths of 20 years.

The plan, with the rules fixed before the results, is the study file. Nothing is selected here.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from rpp.backtest.report import HICP_ID, Inputs, table
from rpp.simulation.assumptions import (
    BONDS,
    FX,
    INFLATION,
    SHARES,
    Assumptions,
    Case,
    Floats,
    load_assumptions,
    with_stock_bond,
)
from rpp.simulation.generator import (
    BOOTSTRAP,
    GAUSSIAN,
    Markets,
    Method,
    State,
    basket,
    blocks,
    bond_lift,
    draw,
    for_case,
    inflation_step,
    simulate,
)
from rpp.simulation.policies import (
    STOCKS,
    Charges,
    NDArrayInt,
    Plan,
    figures,
    follow,
    paired,
    quantile_draws,
    stock_growth,
    summary,
)
from rpp.storage.hashing import sha256_file
from rpp.storage.runs import StagedRun

CONTROL = "P0"
FUNDS = ("world", "world_hedged", "us", "developed", "emerging", *BONDS, "cash")
FACTOR_BLOCKS = {
    "us": "EQ_NORTH_AMERICA", "emerging": "EQ_EMERGING", "bonds_eur": "FI_EUR_GOVT",
    "bonds_us_hedged": "FI_UST_EURH", "gold": "RA_GOLD",
}  # fmt: skip
WORLD = "EQ_GLOBAL"
PASS, FAIL, OPEN, WEAK = "pass", "fail", "inconclusive", "not robust"
ALONE = "pass, not confirmed by a second method"
Say = Callable[[str], None]


@dataclass(frozen=True)
class SimulationStudy:
    id: str
    assumptions: Path
    paths: int
    years: tuple[int, ...]
    seed: int
    main_method: str
    second_method: str
    confirm_companies: int
    middle_case: str
    hurdle_eur: float
    draws: int
    interval_seed: int
    methods: Mapping[str, Method]
    history_start: pd.Timestamp
    developed: Mapping[str, float]
    drag: Mapping[str, float]
    trade: Mapping[str, float]
    hedge_carry: tuple[float, float]
    taxes: Mapping[str, Mapping[str, float]]
    portfolios: tuple[Plan, ...]
    stock_shares: tuple[float, ...]
    extra_return: tuple[float, ...]
    tracking_error: Mapping[int, float]
    few_us: float
    few_us_tracking_error: Mapping[int, float]
    sensitivities: tuple[Mapping[str, Any], ...]
    limits: Mapping[str, float]

    @property
    def months(self) -> int:
        return 12 * max(self.years)

    @property
    def blocks(self) -> set[str]:
        return {*FACTOR_BLOCKS.values(), *self.developed, WORLD}

    def plan(self, pid: str) -> Plan:
        return next(p for p in self.portfolios if p.id == pid)

    def charges(self, scenario: str) -> Charges:
        def rates(t: Mapping[str, float]) -> dict[str, float]:
            own = {STOCKS: t.get("stocks", 0.0), "gold": t.get("gold", 0.0)}
            return dict.fromkeys(FUNDS, t.get("funds", 0.0)) | own

        t = self.taxes[scenario]
        later = (12 * int(t["years"]), rates(self.taxes[self.main_tax])) if "years" in t else None
        return Charges(self.drag, self.trade, rates(t), later)

    @property
    def main_tax(self) -> str:
        return next(iter(self.taxes))


def _method(d: Mapping[str, Any]) -> Method:
    m = {k: v for k, v in d.items() if k != "states"}
    return Method(**m, states=tuple(State(**s) for s in d.get("states", ())))


def _weights(d: Mapping[str, Any], shares: float, split: Mapping[str, float],
             bonds: Mapping[str, float]) -> dict[str, float]:  # fmt: skip
    """Cash and gold as given; the rest in bonds. ``us`` splits the developed part openly."""
    w = {k: shares * v / sum(split.values()) for k, v in split.items()}
    world = w["world"]
    if "us" in d:
        w |= {"us": world * d["us"], "developed": world * (1 - d["us"]), "world": 0.0}
    elif "hedged" in d:
        w |= {"world_hedged": world * d["hedged"], "world": world * (1 - d["hedged"])}
    w |= {k: float(d[k]) for k in ("cash", "gold") if k in d}
    rest = 1 - sum(w.values())
    w |= {k: rest * v / sum(bonds.values()) for k, v in bonds.items()}
    return {k: v for k, v in w.items() if v > 0}


def load_plans(
    rows: Iterable[Mapping[str, Any]], split: Mapping[str, float], bonds: Mapping[str, float]
) -> tuple[Plan, ...]:
    plans = []
    for p in rows:
        ends = [_weights(p, float(p[k]), split, p.get("bonds", bonds))
                for k in ("shares", "shares_end") if k in p]  # fmt: skip
        plans.append(Plan(p["id"], p["label"], p["group"], ends[0], ends[1] if ends[1:] else None,
                          p.get("glide_years"), p.get("reserve")))  # fmt: skip
    if len({p.id for p in plans}) < len(plans):
        raise ValueError("portfolio ids must differ")
    return tuple(plans)


def load_simulation(path: Path) -> SimulationStudy:
    d: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    plans = load_plans(d["portfolios"], d["shares"], d["bonds"])
    s = d["stocks"]
    study = SimulationStudy(
        id=str(d["id"]), assumptions=(path.parent / d["assumptions"]).resolve(),
        paths=int(d["paths"]), years=tuple(d["years"]), seed=int(d["seed"]),
        main_method=d["main_method"], second_method=d["second_method"],
        confirm_companies=int(d["confirm_companies"]), middle_case=d["middle_case"],
        hurdle_eur=float(d["hurdle_eur"]), draws=int(d["interval"]["draws"]),
        interval_seed=int(d["interval"]["seed"]),
        methods={m["id"]: _method(m) for m in d["methods"]},
        history_start=pd.Timestamp(d["history"]["start"]), developed=d["history"]["developed"],
        drag=d["charges"]["drag"], trade=d["charges"]["trade"],
        hedge_carry=(float(d["hedge_carry"][0]), float(d["hedge_carry"][1])), taxes=d["taxes"],
        portfolios=plans, stock_shares=tuple(s["shares"]),
        extra_return=tuple(s["extra_return"]), tracking_error=s["tracking_error"],
        few_us=float(s["few_us"]["us"]), few_us_tracking_error=s["few_us"]["tracking_error"],
        sensitivities=tuple(d["sensitivities"]), limits=d["limits"],
    )  # fmt: skip
    if not {study.main_method, study.second_method} <= {*study.methods}:
        raise ValueError("the main and the second method must be among the methods")
    if 0.0 not in study.extra_return or study.confirm_companies not in study.tracking_error:
        raise ValueError("an extra return of zero and the size to be confirmed are needed")
    study.plan(CONTROL)
    return study


# ---- history --------------------------------------------------------------------------------
def monthly_history(study: SimulationStudy, a: Assumptions, x: Inputs) -> pd.DataFrame:
    """Monthly log changes of the factors; also of the world fund and the price level."""
    level = {k: x.histories[b].series["level"].astype(float) for k, b in FACTOR_BLOCKS.items()}
    level["world"] = x.histories[WORLD].series["level"].astype(float)
    level |= {b: x.histories[b].series["level"].astype(float) for b in study.developed}
    level[FX] = x.data.series("EURUSD Curncy", "px_last").astype(float)
    level[INFLATION] = x.data.series(HICP_ID, "px_last").astype(float)
    m = pd.DataFrame({k: v.resample("ME").last() for k, v in level.items()})
    r = np.log(m).diff().loc[study.history_start :].dropna()
    simple = np.expm1(r[list(study.developed)]) @ pd.Series(study.developed)
    r["developed"] = np.log1p(simple)
    for k in a.in_dollars:
        r[k] += r[FX]
    return r


def factor_history(a: Assumptions, r: pd.DataFrame, block_months: float) -> Floats:
    """Centred, volatility 1, in the order of the factors; inflation without its season.

    The simulation adds persistence to inflation, and blocks of real months already have some. So
    the inflation column is made smaller, until 12-month rates vary as much as they should.
    """
    f = r[list(a.order)].copy()
    months = pd.DatetimeIndex(f.index).month
    f[INFLATION] -= f[INFLATION].groupby(months).transform("mean")
    out: Floats = ((f - f.mean()) / f.std(ddof=0)).to_numpy(float)
    i = a.order.index(INFLATION)
    phi, step = inflation_step(a, 1.0)
    shock = out[blocks(np.random.default_rng(0), len(out), 2000, 240, block_months), i]
    now = np.zeros(len(shock))
    rate = np.empty_like(shock)
    for t in range(shock.shape[1]):
        now = phi * now + step * shock[:, t]
        rate[:, t] = now
    total = np.cumsum(rate, axis=1)[:, 60:]  # the first years still start from zero
    out[:, i] /= ((total[:, 12:] - total[:, :-12]) / 12).std()
    return out


# ---- one set of paths -----------------------------------------------------------------------
@dataclass
class Setting:
    """One method and one case: growth of every asset on every path."""

    study: SimulationStudy
    markets: Markets
    growth: dict[str, Floats]
    noise: Floats
    capital: float

    def value(self, p: Plan, scenario: str | None = None, extra: Floats | None = None) -> Floats:
        g = self.growth if extra is None else {**self.growth, STOCKS: extra}
        return follow(p, g, self.study.charges(scenario or self.study.main_tax))

    def figures(self, p: Plan, scenario: str | None = None, extra: Floats | None = None
                ) -> dict[str, Floats]:  # fmt: skip
        v = self.value(p, scenario, extra)
        return figures(v, self.markets.prices, self.capital, self.study.years)

    def stocks(self, extra: float, error: float, base: str = "world") -> Floats:
        """The gap moves with the volatility of the case and of each path."""
        size = error * self.markets.scale[:, None]
        return stock_growth(self.growth[base], self.noise, extra, size)


def _setting(
    study: SimulationStudy, a: Assumptions, case: Case, m: Method, capital: float,
    history: Floats | None, seed: int, uncertain: bool, lift: Mapping[str, Floats],
) -> tuple[Setting, Markets]:  # fmt: skip
    """The paths, and the same surprises with the averages known (for the checks)."""
    m = for_case(m, case)
    s = draw(m, case.correlation, a.order, study.paths, study.months, seed, history)
    known = simulate(a, case, s, uncertain=False, lift=lift)
    mk = simulate(a, case, s, uncertain=True, lift=lift) if uncertain else known
    g = dict(mk.growth)
    g["world"] = basket(g["us"], g["developed"], a.us_weight)
    middle = (np.arange(study.months) + 0.5) / 12
    carry = np.interp(middle, [0, a.first_years], study.hedge_carry)
    g["world_hedged"] = basket(g["us"] * g[FX] * (1 - carry / 12), g["developed"], a.us_weight)
    g["few_us"] = basket(g["us"], g["developed"], study.few_us)
    # The gap of the shares has the same kind of surprises, on its own dice.
    rng = np.random.default_rng([seed, 11])
    noise = rng.standard_normal((study.paths, study.months))
    if m.kind != GAUSSIAN:
        t = np.clip(rng.standard_t(5, noise.shape), -8, 8)
        noise = t / t.std()
    return Setting(study, mk, g, noise, capital), known


def with_stocks(p: Plan, share: float) -> Plan:
    """The shares come out of the world fund."""
    w = {**p.start, "world": p.start["world"] - share, STOCKS: share}
    return Plan(f"{p.id}+{share:.0%}", f"{p.label}, {share:.0%} individual shares", STOCKS, w)


def matched(study: SimulationStudy, a: Assumptions, share: float, error: float) -> Plan:
    """P0-RM: shares and bonds split as in P0, with as much expected volatility as P0 with the
    individual shares. All volatilities move together, so one split serves every path."""
    p0 = study.plan(CONTROL)
    parts = ("world", "emerging")
    s0 = sum(p0.start[k] for k in parts)

    def at(x: float) -> dict[str, float]:
        return {k: v * (x / s0 if k in parts else (1 - x) / (1 - s0)) for k, v in p0.start.items()}

    def vol(w: Mapping[str, float]) -> float:
        inside = {k: v for k, v in w.items() if k != "world"}
        inside |= {k: v * w["world"] for k, v in a.world().items()}
        return a.mix_volatility(inside)

    aim = float(np.hypot(vol(p0.start), share * error))
    low, high = s0, 1.0
    for _ in range(50):
        mid = (low + high) / 2
        low, high = (mid, high) if vol(at(mid)) < aim else (low, mid)
    return Plan("P0-RM", "P0 with the same expected risk", STOCKS, at(low))


def verdict(row: Mapping[str, float], hurdle: float) -> str:
    """D5-19 (b): only a clear answer counts, in both figures."""
    if row["median_gain_low"] >= hurdle and row["p5_gain_low"] >= 0:
        return PASS
    if row["median_gain_high"] < hurdle or row["p5_gain_high"] < 0:
        return FAIL
    return OPEN


# ---- run ------------------------------------------------------------------------------------
@dataclass
class SimulationReport:
    study: SimulationStudy
    assumptions: Assumptions
    capital: float
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(self.tables["checks"]["result"].all())


class Run:
    def __init__(self, study: SimulationStudy, a: Assumptions, x: Inputs) -> None:
        self.study, self.a, self.capital = study, a, x.capital_eur
        self.past = monthly_history(study, a, x)
        self.history: dict[float, Floats] = {}
        rng = np.random.default_rng(study.interval_seed)
        self.picks: NDArrayInt = rng.integers(0, study.paths, (study.draws, study.paths))
        self.rows: dict[str, list[dict[str, Any]]] = {
            k: [] for k in ("portfolios", "stocks", "taxes", "sensitivities", "markets", "past",
                            "checks")}  # fmt: skip
        middle = a.cases[study.middle_case]
        plain = Method(GAUSSIAN, GAUSSIAN, GAUSSIAN)
        s = draw(plain, middle.correlation, a.order, study.paths, study.months, study.seed)
        self.lift = bond_lift(a, middle, s)
        self.pool = ThreadPoolExecutor(min(4, os.cpu_count() or 1))

    def setting(self, m: Method, case: Case, a: Assumptions | None = None, seed: int | None = None,
                uncertain: bool = True) -> tuple[Setting, Markets]:  # fmt: skip
        k = m.block_months
        if m.kind == BOOTSTRAP and k not in self.history:
            self.history[k] = factor_history(self.a, self.past, k)
        return _setting(self.study, a or self.a, case, m, self.capital, self.history.get(k),
                        self.study.seed if seed is None else seed, uncertain,
                        self.lift)  # fmt: skip

    def sensitivity(self, d: Mapping[str, Any]) -> tuple[Setting, float]:
        """The middle case with one thing changed, and the factor on the tracking error."""
        study, a = self.study, self.a
        case, b = a.cases[study.middle_case], a
        m = study.methods[d.get("method", study.main_method)]
        if "block_months" in d:
            m = replace(m, block_months=float(d["block_months"]))
        if "volatility" in d:
            case = replace(case, volatility=case.volatility * float(d["volatility"]))
        if "stock_bond" in d:
            v = float(d["stock_bond"])
            corr = with_stock_bond(case.correlation, a.order, v)
            case = replace(case, correlation=corr, stock_bond=v)
        if "inflation_half_life" in d:
            b = replace(a, inflation_half_life=float(d["inflation_half_life"]))
        if own := {k: float(v) for k, v in d.items() if k in a.uncertainty and k != "volatility"}:
            b = replace(a, uncertainty={**a.uncertainty, **own})
        s, _ = self.setting(m, case, b, d.get("seed"), bool(d.get("uncertain", True)))
        return s, float(d.get("tracking_error", 1.0))

    def check(self, where: str, name: str, value: float, least: float, most: float) -> None:
        self.rows["checks"].append({
            "where": where, "check": name, "value": value, "least": least, "most": most,
            "result": bool(least <= value <= most)})  # fmt: skip

    def compare(
        self, s: Setting, plans: Iterable[tuple[dict[str, Any], Plan, Floats | None]],
        scenario: str | None = None, rm: Mapping[Any, Floats] | None = None,
    ) -> list[dict[str, Any]]:  # fmt: skip
        """Figures of each plan, and its gap to P0 on the same paths."""
        years, end = self.study.years, f"real_{max(self.study.years)}"
        control = s.figures(self.study.plan(CONTROL), scenario)[end]
        drawn = quantile_draws(control, self.picks)

        def one(item: tuple[dict[str, Any], Plan, Floats | None]) -> dict[str, Any]:
            keys, p, extra = item
            f = s.figures(p, scenario, extra)
            row = {**keys, **summary(f, s.capital, years),
                   **paired(f[end], control, self.picks, drawn),
                   "behind_p0": float((f[end] < control).mean())}  # fmt: skip
            key = (keys.get("stock_share"), keys.get("companies"))
            if rm and key in rm:
                other = rm[key]
                row["median_gain_rm"] = float(np.median(f[end]) - np.median(other))
                row["p5_gain_rm"] = float(np.percentile(f[end], 5) - np.percentile(other, 5))
            return row

        return list(self.pool.map(one, plans))


def check_paths(run: Run, m: Method, case: Case, s: Setting, known: Markets) -> None:
    """Do the paths earn, move and rise in price as assumed?"""
    a, lim, where = run.a, run.study.limits, f"{m.id}, {case.id}"
    first, last = 12 * a.first_years, 12 * a.long_run_from
    wide = lim["volatility"] * (3 if m.kind == BOOTSTRAP else 1)  # its own correlations
    big = max(float(np.max(v)) for v in s.growth.values())
    small = min(float(np.min(v)) for v in s.growth.values())
    run.check(where, "largest monthly growth", big, 0, lim["largest_month"])
    run.check(where, "smallest monthly growth", small, lim["smallest_month"], 9)
    prices = np.log(known.prices)
    rate = float(np.expm1(prices[:, :first].mean(0) * 12).mean())
    want = float(a.inflation_path(case, run.study.months)[:first].mean())
    run.check(where, "inflation, first ten years", rate - want, -lim["inflation_mean"],
              lim["inflation_mean"])  # fmt: skip
    year = np.exp(prices.cumsum(1)[:, last:] - prices.cumsum(1)[:, last - 12 : -12]) - 1
    aim = a.volatility["inflation_12m"] * case.volatility
    run.check(where, "spread of 12-month inflation, years 16-20", float(year.std()) - aim,
              -lim["inflation_spread"], lim["inflation_spread"])  # fmt: skip
    for k in (*a.assets, "cash"):
        log = np.log(known.growth[k])
        mid = float(np.expm1(np.median(log[:, :first].mean(1)) * 12))
        late = float(np.expm1(np.median(log[:, last:].mean(1)) * 12))
        sd = float((known.growth[k] - 1).std() * np.sqrt(12))
        run.rows["markets"].append({
            "method": m.id, "case": case.id, "asset": k, "assumed": case.first[k], "middle": mid,
            "assumed_long_run": case.long_run[k], "middle_long_run": late,
            "volatility": sd})  # fmt: skip
        if m.kind != BOOTSTRAP:
            run.check(where, f"{k}: middle return, first ten years", mid - case.first[k],
                      -lim["middle_return"], lim["middle_return"])  # fmt: skip
        if k == "cash":
            level = known.rates["cash"]
            move = float((level[:, 72:] - level[:, 60:-12]).std())
            move -= a.rates.cash_volatility * case.volatility
            run.check(where, "cash rate: spread of the change over a year",
                      move, -wide / 4, wide / 4)  # fmt: skip
        else:
            run.check(where, f"{k}: volatility against {case.volatility:g} x assumed",
                      sd - float(a.volatility[k]) * case.volatility, -wide, wide)  # fmt: skip
    if m.kind == BOOTSTRAP:
        return
    gap = known.rates[INFLATION] - known.rates[INFLATION].mean(0)
    news = np.diff(gap, axis=1)
    for k in BONDS:
        for name, x, y in (("inflation surprises", INFLATION, news),
                           ("US shares", "us", known.growth["us"][:, 1:])):  # fmt: skip
            got = float(np.corrcoef(known.growth[k][:, 1:].ravel(), y.ravel())[0, 1])
            i, j = a.order.index(k), a.order.index(x)
            want = float(case.correlation[i, j]) if x == INFLATION else _in_eur(a, case, k)
            run.check(where, f"{k}: correlation with {name}", got - want, -lim["correlation"],
                      lim["correlation"])  # fmt: skip
    if case.id == run.study.middle_case:
        flat = np.stack([np.log(known.growth[k])[:, :first].ravel() for k in (*SHARES, "gold", FX)])
        names = [a.order.index(k) for k in (*SHARES, "gold", FX)]
        gap = np.corrcoef(flat) - a.correlation_eur()[np.ix_(names, names)]
        run.check(where, "correlations in EUR, largest gap", float(np.abs(gap).max()), 0,
                  lim["correlation"])  # fmt: skip


def _in_eur(a: Assumptions, case: Case, bond: str) -> float:
    c = replace(a, correlation=case.correlation).correlation_eur()
    return float(c[a.order.index(bond), a.order.index("us")])


def _past(run: Run, s: Setting, where: str) -> None:
    """P0's real calendar years since 2005 inside the simulated years. Same past as the bootstrap
    and as part of the volatilities, so this shows whether the paths look like markets, no more."""
    p0 = run.study.plan(CONTROL).start
    simple = np.expm1(run.past[list(p0)]) @ pd.Series(p0)
    real = np.log1p(simple) - run.past[INFLATION]
    of = pd.DatetimeIndex(real.index)
    v = s.value(run.study.plan(CONTROL))
    level = np.concatenate([np.ones((len(v), 1)), np.cumprod(s.markets.prices, 1)], axis=1)
    line = (v / level)[:, ::12]
    years = np.sort((line[:, 1:] / line[:, :-1] - 1).ravel())
    for y in range(2005, of[-1].year + 1):
        got = real[of.year == y]
        if len(got) < 12:
            continue
        ret = float(np.expm1(got.sum()))
        run.rows["past"].append({"method": where, "year": y, "real_return": ret,
                                 "place": float(np.searchsorted(years, ret) / len(years)),
                                 })  # fmt: skip


def run_simulation(
    study: SimulationStudy, x: Inputs, say: Say, *, allow_draft: bool = False
) -> SimulationReport:
    a = load_assumptions(study.assumptions)
    if a.status != "frozen" and not allow_draft:
        raise ValueError(f"{study.assumptions.name} is {a.status}: freeze the assumptions first")
    run = Run(study, a, x)
    plans = [({"portfolio": p.id, "label": p.label, "group": p.group}, p, None)
             for p in study.portfolios]  # fmt: skip
    p0, main = study.plan(CONTROL), study.main_method
    middle = a.cases[study.middle_case]
    end = f"real_{max(study.years)}"

    for m in study.methods.values():
        for case in a.cases.values():
            s, known = run.setting(m, case)
            keys = {"method": m.id, "case": case.id}
            check_paths(run, m, case, s, known)
            run.rows["portfolios"] += [keys | r for r in run.compare(s, plans)]
            if case.id == middle.id:
                _past(run, s, m.id)
            # Individual shares. Next to the main method, the second one confirms one number of
            # companies in the regional cases; for the rest it is that number without extra return.
            full, one = m.id == main, study.confirm_companies
            confirms = m.id == study.second_method and case.regional
            sizes = study.tracking_error if full else {one: study.tracking_error[one]}
            extras = study.extra_return if full or confirms else (0.0,)
            rm = {(w, n): s.figures(matched(study, a, w, e))[end]
                  for w in study.stock_shares for n, e in sizes.items()}  # fmt: skip
            for n, e in sizes.items():
                for extra in extras:
                    g = s.stocks(extra, e)
                    todo = [({"stock_share": w, "companies": n, "extra_return": extra},
                             with_stocks(p0, w), g) for w in study.stock_shares]  # fmt: skip
                    for r in run.compare(s, todo, rm=rm):
                        judge = case.regional and (full or confirms)
                        r["verdict"] = verdict(r, study.hurdle_eur) if judge else ""
                        run.rows["stocks"].append(keys | r)
            if full and case.id == middle.id:
                _extras(run, s)
            say(f"{m.id}, {case.id} done")
    _sensitivities(run, say)
    t = {k: pd.DataFrame(v) for k, v in run.rows.items()}
    t["stocks"] = confirmed(study, t["stocks"])
    t["needed"] = _needed(study, t["stocks"], a)
    return SimulationReport(study, a, x.capital_eur, t)


def confirmed(study: SimulationStudy, d: pd.DataFrame) -> pd.DataFrame:
    """A pass of the main method that the second one does not give is not robust; one that the
    second method was not run for says so."""
    keys = ["case", "stock_share", "companies", "extra_return"]
    second = d[(d["method"] == study.second_method) & (d["verdict"] != "")]
    other = second.set_index(keys)["verdict"].to_dict()
    out = d.copy()

    def final(v: str, k: tuple[Any, ...]) -> str:
        return {PASS: PASS, None: ALONE}.get(other.get(k), WEAK) if v == PASS else v

    out["verdict"] = [
        final(v, tuple(k)) if m == study.main_method else v
        for v, m, k in zip(d["verdict"], d["method"], d[keys].itertuples(index=False), strict=True)
    ]
    return out


def _some(
    run: Run, s: Setting, wider: float = 1.0
) -> list[tuple[dict[str, Any], Plan, Floats | None]]:
    """P0, the ends of the range, one glide path, and 20% in 20 companies."""
    study = run.study
    out: list[tuple[dict[str, Any], Plan, Floats | None]] = [
        ({"portfolio": p}, study.plan(p), None) for p in (CONTROL, "S50", "S90", "G72-40", "AU10")
    ]
    share = max(study.stock_shares)
    own = s.stocks(0.0, study.tracking_error[study.confirm_companies] * wider)
    label = {"portfolio": f"{share:.0%} in {study.confirm_companies} companies"}
    return [*out, (label, with_stocks(study.plan(CONTROL), share), own)]


def _extras(run: Run, s: Setting) -> None:
    study = run.study
    for scenario in study.taxes:
        run.rows["taxes"] += [
            {"tax": scenario} | r for r in run.compare(s, _some(run, s), scenario=scenario)
        ]
    for n, e in study.few_us_tracking_error.items():
        todo = [({"sensitivity": "few_us", "label": f"Individual shares with {study.few_us:.0%} US",
                  "portfolio": f"{w:.0%} in {n} companies"},
                 with_stocks(study.plan(CONTROL), w), s.stocks(0.0, e, "few_us"))
                for w in study.stock_shares]  # fmt: skip
        run.rows["sensitivities"] += run.compare(s, todo)


def _sensitivities(run: Run, say: Say) -> None:
    for d in run.study.sensitivities:
        s, wider = run.sensitivity(d)
        keys = {"sensitivity": d["id"], "label": d["label"]}
        run.rows["sensitivities"] += [keys | r for r in run.compare(s, _some(run, s, wider))]
        say(f"sensitivity {d['id']} done")


def _needed(study: SimulationStudy, stocks: pd.DataFrame, a: Assumptions) -> pd.DataFrame:
    """Extra return at which the middle result equals P0's, and at which D5-19 (b) is passed."""
    rows = []
    d = stocks[stocks["method"] == study.main_method]
    for (case, w, n), g in d.groupby(["case", "stock_share", "companies"], sort=False):
        g = g.sort_values("extra_return")
        e = g["extra_return"].to_numpy(float)

        def solve(col: str, aim: float, e: Floats = e, g: pd.DataFrame = g) -> float:
            v = np.maximum.accumulate(g[col].to_numpy(float))
            return float(np.interp(aim, v, e)) if v[0] <= aim <= v[-1] else float("nan")

        rows.append({
            "case": case, "stock_share": w, "companies": n,
            "median_equal": solve("median_gain", 0.0),
            "median_hurdle": solve("median_gain", study.hurdle_eur),
            "p5_equal": solve("p5_gain", 0.0),
            "p5_equal_rm": solve("p5_gain_rm", 0.0),
            "lowest_tested_pass": min(
                g.loc[g["verdict"].isin([PASS, ALONE]), "extra_return"], default=np.nan
            ),
            "second_method": "yes" if n == study.confirm_companies else "no",
        })  # fmt: skip
    return pd.DataFrame(rows)


# ---- report ---------------------------------------------------------------------------------
def write_simulation(rep: SimulationReport, run: StagedRun, source: str) -> str:
    for k, df in rep.tables.items():
        df.to_csv(run.file(f"tables/{k}.csv"), index=False)
    md = _markdown(rep, source)
    run.write_text("study_report.md", md)
    return md


def _pivot(d: pd.DataFrame, index: Sequence[str], column: str, value: str, spec: str) -> str:
    p = d.pivot_table(index=list(index), columns=column, values=value, sort=False).reset_index()
    p.columns = pd.Index([str(c) for c in p.columns])
    return table(p, {c: "" if c in index else spec for c in p.columns})


def _pair(a: pd.DataFrame, b: pd.DataFrame, value: str, spec: str) -> str:
    """Portfolios by case, two methods in each cell."""
    x, y = (d.pivot(index="portfolio", columns="case", values=value) for d in (a, b))
    cases, rows = a["case"].unique(), a["portfolio"].unique()
    out = pd.DataFrame({"portfolio": rows})
    for c in cases:
        out[c] = [f"{x.loc[p, c]:{spec}} / {y.loc[p, c]:{spec}}" for p in rows]
    return table(out, dict.fromkeys(out, ""))


def _markdown(rep: SimulationReport, source: str) -> str:
    s, t, a = rep.study, rep.tables, rep.assumptions
    y = max(s.years)
    end = f"real_{y}"
    port, stock, checks = t["portfolios"], t["stocks"], t["checks"]
    main = port[port["method"] == s.main_method]
    mid = main[main["case"] == s.middle_case]
    second = port[port["method"] == s.second_method]
    mid2 = second[second["case"] == s.middle_case]
    both = f"{s.main_method} / {s.second_method}"
    failed = checks[~checks["result"]]
    regional = [c.id for c in a.cases.values() if c.regional]
    own = {f"{end}_p5": ",.0f", f"{end}_p10": ",.0f", f"{end}_p50": ",.0f", f"{end}_p90": ",.0f",
           f"{end}_worst5": ",.0f", f"{end}_loss": ".1%", "fall_p50": ".0%", "fall_p5": ".0%",
           "years_below_real_peak_p50": ".1f", "years_below_real_peak_p90": ".1f",
           "worst_real_year_p50": ".0%", "worst_real_decade_p5": ".1%"}  # fmt: skip
    early = {f"real_{k}_{q}": f for k in s.years[:-1]
             for q, f in (("p5", ",.0f"), ("p50", ",.0f"), ("loss", ".1%"))}  # fmt: skip
    gap = {"median_gain": ",.0f", "median_gain_low": ",.0f", "median_gain_high": ",.0f",
           "p5_gain": ",.0f", "p5_gain_low": ",.0f", "p5_gain_high": ",.0f"}  # fmt: skip
    judged = stock[(stock["method"] == s.main_method) & stock["case"].isin(regional)]
    zero = stock[(stock["extra_return"] == 0) & (stock["companies"] == s.confirm_companies)]
    counts = judged.groupby(["case", "extra_return", "verdict"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[PASS, ALONE, WEAK, OPEN, FAIL], fill_value=0).reset_index()
    proof = stock[(stock["method"] == s.second_method) & (stock["verdict"] != "")]
    dollar = np.sqrt(sum(a.uncertainty[k] ** 2 for k in ("shares_common", "shares_regional", FX)))
    past = t["past"].pivot(index="year", columns="method", values="place").reset_index()
    past.insert(1, "real_return", t["past"].drop_duplicates("year")["real_return"].to_numpy())
    past.columns = pd.Index([str(c) for c in past.columns])
    out = [
        f"# {y} years ahead ({s.id})", "",
        f"- Source: {source}; assumptions version {a.version} ({a.status}), SHA-256 "
        f"{sha256_file(s.assumptions)}.",
        "- **Nothing is selected here.** Spending from the portfolio, where cash reserves, glide "
        "paths and the order of returns matter, is step 5.11.",
        f"- {s.paths:,} paths for each method and case, EUR {rep.capital:,.0f} at the start, no "
        "payments in or out. Euros of today, after fund costs, dividend tax and trading.",
        f"- The regional cases are separate sets without weights; {s.middle_case} is the middle "
        "one, not the expected result. Shares do not make up for lasting inflation in any case.",
        "- The chances are those of the assumptions, not of the world. The four extra scenarios "
        "have no probability.",
        f"- The averages are not known: for US shares in EUR by {dollar:.1f} points a year, the "
        "doubt about the dollar included. The stressed correlations are no crisis test: falls are "
        "no deeper than with normal surprises.",
        f"- Checks: {len(checks) - len(failed)} of {len(checks)} pass.",
        "", f"## All portfolios: {s.main_method}, {s.middle_case}", "",
        table(mid, {"portfolio": "", "label": "", **own}),
        "", f"### The same with {s.second_method}", "",
        table(mid2, {"portfolio": "", "label": "", **own}),
        "", "The bond mixes (UST) have the same assumed return as P0's bonds: a difference comes "
        "from risk and the path of yields only. The fourth mix on the shortlist of step 5.7, with "
        "1-3 year euro bonds, was not tested (D5-29), so that shortlist is not closed.",
        "", "Earlier years:", "", table(mid, {"portfolio": "", **early}),
        "", "Gap to P0 on the same paths, with 90% intervals (randomness of the paths only):", "",
        table(mid[mid["portfolio"] != CONTROL], {"portfolio": "", **gap, "behind_p0": ".0%"}),
        "", f"### The same with {s.second_method}", "",
        table(mid2[mid2["portfolio"] != CONTROL], {"portfolio": "", **gap, "behind_p0": ".0%"}),
        "", f"## Middle real wealth after {y} years, by case ({both})", "",
        _pair(main, second, f"{end}_p50", ",.0f"),
        "", f"## 5th percentile after {y} years, by case ({both})", "",
        _pair(main, second, f"{end}_p5", ",.0f"),
        "", f"## Chance of less than the start in real terms, by case ({both})", "",
        _pair(main, second, f"{end}_loss", ".0%"),
        "", f"## 5th percentile by method, {s.middle_case}", "",
        _pivot(port[port["case"] == s.middle_case], ["portfolio"], "method", f"{end}_p5", ",.0f"),
        "", "## Largest fall, 5th percentile, by method", "",
        _pivot(port[port["case"] == s.middle_case], ["portfolio"], "method", "fall_p5", ".0%"),
        "", "## Individual shares against P0", "",
        f"Rule D5-19 (b): lower end of the interval of the median gain at least EUR "
        f"{s.hurdle_eur:,.0f}, and that of the 5th percentile not below 0. Number of the "
        f"{len(s.stock_shares) * len(s.tracking_error)} combinations of share and companies:", "",
        table(counts, {"case": "", "extra_return": "+.0%",
                       **dict.fromkeys((PASS, ALONE, WEAK, OPEN, FAIL), "")}),
        "", "**The verdict on a stock share is the one at zero extra return.** The other rows "
        f"show what would be needed. Not robust: a pass that {s.second_method} does not confirm "
        f"(checked for {s.confirm_companies} companies only).",
        "", f"### Gain or loss for each extra return, {s.middle_case}", "",
        table(judged[judged["case"] == s.middle_case],
              {"stock_share": ".0%", "companies": "", "extra_return": "+.0%", **gap,
               "median_gain_rm": ",.0f", "p5_gain_rm": ",.0f", "behind_p0": ".0%", "verdict": ""}),
        "", f"### {s.confirm_companies} companies with {s.second_method}", "",
        table(proof, {"case": "", "stock_share": ".0%", "extra_return": "+.0%", **gap,
                      "verdict": ""}),
        "", "### Extra return needed a year, before costs", "",
        "Empty: not reached between the smallest and largest one tested.", "",
        table(t["needed"], {"case": "", "stock_share": ".0%", "companies": "",
              "median_equal": ".2%", "median_hurdle": ".2%", "p5_equal": ".2%",
              "p5_equal_rm": ".2%", "lowest_tested_pass": "+.0%", "second_method": ""}),
        "", f"### No extra return, {s.confirm_companies} companies: median gain", "",
        _pivot(zero, ["method", "stock_share"], "case", "median_gain", ",.0f"),
        "", f"### No extra return, {s.confirm_companies} companies: 5th percentile gain", "",
        _pivot(zero, ["method", "stock_share"], "case", "p5_gain", ",.0f"),
        "", "## Taxes", "", "Wealth as if all were sold at the end.", "",
        table(t["taxes"], {"tax": "", "portfolio": "", f"{end}_p5": ",.0f", f"{end}_p50": ",.0f",
              "median_gain": ",.0f", "p5_gain": ",.0f"}),
        "", "## Sensitivities", "",
        table(t["sensitivities"], {"label": "", "portfolio": "", f"{end}_p5": ",.0f",
              f"{end}_p50": ",.0f", f"{end}_loss": ".1%", "median_gain": ",.0f",
              "p5_gain": ",.0f"}),
        "", "## P0's real calendar years inside the simulated ones", "",
        "Place 0 is the worst simulated year, 1 the best. The bootstrap knows these years.", "",
        table(past, {"year": "", "real_return": ".1%", **dict.fromkeys(s.methods, ".2f")}),
        "", "## Checks that failed", "",
        table(failed, {"where": "", "check": "", "value": ".4f", "least": ".4f", "most": ".4f"}),
        "",
    ]  # fmt: skip
    return "\n".join(out)
