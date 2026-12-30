"""Core signals: rules that move part of the ETF core a few times a year (``rpp study``).

A rule looks at the month-end levels of the core's shares and gives the part of the portfolio they
should have: less while their trend is negative, more after a fall. The rule, the limit on the
number of adjustments and the January rebalance together give a dated schedule of target weights;
the ledger trades on those days only.

Nothing in the schedule depends on the test period: it is worked out once from the first price on,
and every period starts with the weights in force on its first day.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq

from rpp.backtest.report import Inputs, Window, table
from rpp.config.models import TaxScenarioId
from rpp.portfolio.definitions import Check, Portfolio, RebalanceRule
from rpp.research.bootstrap import compare_worst_years
from rpp.research.study import (
    CRISES,
    KEEP,
    Bootstrap,
    Outcome,
    Runner,
    judge,
    read_bootstrap,
    read_windows,
)
from rpp.storage.runs import StagedRun
from rpp.universe.etf.build import BlockHistory

P0 = "P0"
P0_JANUARY = "P0, put back each January"
AVERAGE, LEVEL = "fixed mix, same average weights", "fixed mix, same volatility"
HELD = "fixed mix, same average held weights"
VOL_GAP = 0.002  # largest difference in volatility for a mix of the "same" one
CANDIDATE, PROTECTS, STAYS = "candidate", "protects better", "P0 stays"
TINY = 1e-9


@dataclass(frozen=True)
class Rule:
    id: str
    trend_months: int = 0  # 0: no trend cut
    cut: float = 0.0  # points of the portfolio that leave shares while the trend is negative
    refuge: str = "cash"  # where they go: "cash" or "bonds"
    falls: tuple[float, ...] = ()
    step: float = 0.0  # points added at each fall
    confirm_months: int = 0  # a step is bought only while this trend is positive
    late_months: int = 0  # act on levels this many months old
    max_adjustments: int = 5
    stress_months: int = 0  # stress: every series of ``stress`` above its average of so many months
    stress: tuple[str, ...] = ()  # with a trend as well, the cut needs both

    def __post_init__(self) -> None:
        if (self.stress_months > 0) != bool(self.stress):
            raise ValueError(f"{self.id}: stress needs months and series")
        if (self.trend_months + self.stress_months > 0) != (self.cut > 0) or bool(self.falls) != (
            self.step > 0
        ):
            raise ValueError(f"{self.id}: a signal needs a cut, falls need a step")
        if not self.cut and not self.falls:
            raise ValueError(f"{self.id}: does nothing")
        if self.refuge not in ("cash", "bonds"):
            raise ValueError(f"{self.id}: refuge {self.refuge!r}")
        if list(self.falls) != sorted(set(self.falls)) or any(not 0 < f < 1 for f in self.falls):
            raise ValueError(f"{self.id}: falls must rise and lie between 0 and 1")
        if self.max_adjustments < 1 or self.late_months < 0:
            raise ValueError(f"{self.id}: limit below 1, or levels from the future")


@dataclass(frozen=True)
class SignalStudy:
    id: str
    control: Mapping[str, float]
    shares: Sequence[str]
    cash_block: str
    rule: RebalanceRule
    min_trade_eur: float
    hurdle_eur: float
    horizon_years: int
    bootstrap: Bootstrap
    windows: Sequence[Window]  # the first decides, the others must not contradict it
    worst_share: float  # part of the 12-month returns that counts as the worst
    fall_points: float  # "protects better": smaller worst fall, at least
    worst_window: str  # "protects better": the period whose worst years count
    rules: Sequence[Rule]
    sensitivities: Sequence[Rule]
    stress: Mapping[str, str]  # name of a stress series -> Bloomberg code
    held_average: bool  # the mix with the same average weights holds them (from part 3 on)
    episodes: Sequence[tuple[str, pd.Period, pd.Period]]  # falls whose first cut is shown

    def __post_init__(self) -> None:
        ids = [r.id for r in (*self.rules, *self.sensitivities)]
        if len(set(ids)) != len(ids):
            raise ValueError("rule ids must differ")
        if not set(self.shares) < set(self.control) or self.cash_block in self.control:
            raise ValueError("shares must be part of the control, the cash block must not")
        if self.worst_window not in {w.id for w in self.windows}:
            raise ValueError(f"unknown period {self.worst_window!r}")
        for r in (*self.rules, *self.sensitivities):
            if not set(r.stress) <= set(self.stress):
                raise ValueError(f"{r.id}: unknown stress series")
            if r.cut >= self.base or self.base + len(r.falls) * r.step >= 1:
                raise ValueError(f"{r.id}: shares would leave the range 0 to 100%")

    @property
    def base(self) -> float:
        return sum(self.control[b] for b in self.shares)

    @property
    def blocks(self) -> set[str]:
        return {*self.control, self.cash_block}

    def book(self, shares: float, refuge: str = "cash") -> dict[str, float]:
        """Weights with this part in shares. Below the control's part the difference is in cash (or
        in the bonds); above it, it comes from the bonds. Always names every block."""
        bonds = 1 - self.base
        if shares > self.base or refuge == "bonds":
            bonds = 1 - shares
        out = {
            b: w * (shares / self.base if b in self.shares else bonds / (1 - self.base))
            for b, w in self.control.items()
        }
        return {**out, self.cash_block: max(1 - sum(out.values()), 0.0)}


def load_signals(path: Path) -> SignalStudy:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))

    def read(key: str) -> list[Rule]:
        most = {"max_adjustments": int(raw["max_adjustments"])}
        return [
            Rule(
                **{
                    **most,
                    **r,
                    "falls": tuple(r.get("falls", ())),
                    "stress": tuple(r.get("stress", ())),
                }
            )
            for r in raw[key]
        ]

    return SignalStudy(
        id=str(raw["id"]), control=raw["control"], shares=raw["shares"], cash_block=raw["cash"],
        rule=RebalanceRule(Check(raw["check"])), min_trade_eur=float(raw["min_trade_eur"]),
        hurdle_eur=float(raw["hurdle_eur"]), horizon_years=int(raw["horizon_years"]),
        bootstrap=read_bootstrap(raw["bootstrap"]), windows=read_windows(raw["windows"]),
        worst_share=float(raw["protects"]["worst_share"]),
        fall_points=float(raw["protects"]["fall_points"]),
        worst_window=str(raw["protects"]["worst_window"]),
        stress=raw.get("stress", {}), held_average=bool(raw.get("held_average", False)),
        episodes=[(str(e["id"]), pd.Period(e["start"], "M"), pd.Period(e["end"], "M"))
                  for e in raw.get("episodes", [])],
        rules=read("rules"), sensitivities=read("sensitivities"),
    )  # fmt: skip


# ---- signals --------------------------------------------------------------------------------
def month_ends(histories: Mapping[str, BlockHistory], weights: Mapping[str, float]) -> pd.Series:
    """Month-end levels of a basket put back to ``weights`` every month, by month. The last month
    may be incomplete: :func:`decisions` never uses it."""
    levels = pd.DataFrame({b: histories[b].series["level"] for b in weights}).ffill().dropna()
    last = levels.groupby(levels.index.to_period("M")).last()
    w = pd.Series(weights, dtype=float)
    growth = 1 + (last.pct_change() * (w / w.sum())).sum(axis=1)
    return growth.cumprod()


def read_stress(path: Path, codes: Mapping[str, str]) -> pd.DataFrame:
    """Month-end levels of the stress series from the download of 30 December 2026. A month without
    a figure stays empty."""
    with zipfile.ZipFile(path) as z, z.open("1_stress.csv") as f:
        d = pd.read_csv(f, usecols=["ID", "DATE", "VALUE"])
    d["MONTH"] = pd.DatetimeIndex(pd.to_datetime(d["DATE"])).to_period("M")
    last = d.sort_values("DATE").groupby(["ID", "MONTH"])["VALUE"].last().unstack("ID")
    return pd.DataFrame({name: last[code] for name, code in codes.items()})


def in_stress(stress: pd.DataFrame, rule: Rule) -> pd.Series:
    """Every series above its own average of the last months, by month. A gap starts it anew."""
    x = stress[list(rule.stress)].sort_index()
    x = x.reindex(pd.period_range(x.index[0], x.index[-1], freq="M"))
    empty = x.isna().any(axis=1)
    known = x.index[~empty]
    x = x.loc[known[0] : known[-1]]
    gaps = x.index[x.isna().any(axis=1)]
    x = x.loc[gaps[-1] + 1 :] if len(gaps) else x  # only the last stretch without gaps
    mean = x.rolling(rule.stress_months).mean()
    return (x > mean).all(axis=1)[mean.notna().all(axis=1)]


def decisions(
    levels: pd.Series, rule: Rule, base: float, stress: pd.DataFrame | None = None
) -> pd.DataFrame:
    """What the rule wants on the first day of each month, from the month-ends before it."""
    alarm = pd.Series(dtype=bool)
    if rule.stress:
        if stress is None:
            raise ValueError(f"{rule.id}: no stress series")
        alarm = in_stress(stress, rule)
        levels = levels.loc[: alarm.index[-1]]
    lv = levels.to_numpy(float)
    need = max(rule.trend_months, rule.confirm_months, 1)
    rows: list[dict[str, Any]] = []
    bought = 0

    def up(i: int, months: int) -> bool:
        return bool(lv[i] > lv[i - months + 1 : i + 1].mean())

    for i in range(need - 1, len(lv)):
        fall = 1 - lv[i] / lv[: i + 1].max()
        if fall <= TINY:
            bought = 0
        reached = sum(fall >= f - TINY for f in rule.falls)
        if not rule.confirm_months or up(i, rule.confirm_months):
            bought = max(bought, reached)
        month = levels.index[i]
        positive = not rule.trend_months or up(i, rule.trend_months)
        if rule.stress:
            if month < alarm.index[0]:
                continue
            # Without a trend rule the alarm alone decides; with one, the cut needs both.
            positive = not alarm[month] or (rule.trend_months > 0 and positive)
        rows.append({
            "day": (month + 1 + rule.late_months).start_time.date(), "seen_to": str(month),
            "fall": fall, "risk_on": positive, "steps": bought,
            "shares": base + rule.step * bought if positive else base - rule.cut,
        })  # fmt: skip
    return pd.DataFrame(rows)


def adjustments(wanted: pd.DataFrame, most: int) -> pd.DataFrame:
    """The days on which the core is traded: each January, and when the wanted share changes, at
    most ``most`` times a calendar year. A change beyond that waits until January."""
    rows: list[dict[str, Any]] = []
    year, used, held = None, 0, None
    for r in wanted.itertuples():
        if r.day.year != year:
            year, used = r.day.year, 0
        january = r.day.month == 1
        changed = held is None or abs(r.shares - held) > TINY
        if not january and (not changed or used >= most):
            continue
        used += 1
        rows.append({"day": r.day, "shares": r.shares, "changed": changed, "number": used})
        held = r.shares
    return pd.DataFrame(rows)


def waited(wanted: pd.DataFrame, plan: pd.DataFrame) -> list[date]:
    """Months in which the wanted share was not held, because the limit was used up."""
    held = pd.merge_asof(wanted.assign(at=pd.to_datetime(wanted["day"])),
                         plan.assign(at=pd.to_datetime(plan["day"]))[["at", "shares"]],
                         on="at", suffixes=("", "_held"))  # fmt: skip
    return list(held["day"][(held["shares"] - held["shares_held"]).abs() > TINY])


# ---- the study ------------------------------------------------------------------------------
def _held(study: SignalStudy, run: Runner, o: Outcome) -> dict[str, float]:
    """Average weights over the period."""
    d = o.result.daily
    mean = {b: float((d[f"value_{f.listing}"].astype(float) / d["nav_eur"].astype(float)).mean())
            for b, f in o.result.funds.items()}  # fmt: skip
    whole = sum(mean.values())  # a few cents are in the account
    return {b: w / whole for b, w in mean.items()}


def _fixed(study: SignalStudy, label: str, weights: Mapping[str, float]) -> Portfolio:
    """A fixed mix put back to target each January, like the rules."""
    w = {b: x for b, x in weights.items() if x > TINY}
    whole = sum(w.values())
    return Portfolio(label, label, {"etf": {b: x / whole for b, x in w.items()}}, True,
                     RebalanceRule(Check.ANNUAL), study.min_trade_eur)  # fmt: skip


def same_volatility(
    study: SignalStudy, x: Inputs, on: Outcome, average: Outcome, mean: Mapping[str, float]
) -> float:
    """The part in shares of a fixed mix (:meth:`SignalStudy.book`) as volatile as ``on``, from
    monthly returns of the blocks; the same-average mix scales them to the ledger's figures."""
    level = pd.DataFrame({b: x.histories[b].series["level"] for b in sorted(study.blocks)})
    last = level.ffill().groupby(level.index.to_period("M")).last()
    r = last.pct_change().reindex(on.months.index)

    def vol(w: Mapping[str, float]) -> float:
        return float((r * pd.Series(w).reindex(r.columns).fillna(0.0)).sum(axis=1).std())

    aim = vol(mean) * on.row["vol_monthly"] / average.row["vol_monthly"]
    lo, hi = 0.05, 0.99
    if not vol(study.book(lo)) < aim < vol(study.book(hi)):
        raise ValueError("no fixed mix is as volatile as the rule")
    return float(brentq(lambda s: vol(study.book(s)) - aim, lo, hi, xtol=1e-6))


def held_average(
    study: SignalStudy, run: Runner, window: str, label: str, mean: Mapping[str, float]
) -> Outcome:
    """A fixed mix whose average HELD weights are ``mean``. CHOSEN AFTER THE RESULTS: the mix of the
    plan has ``mean`` as its January target and drifts above it in shares, which is a little too
    hard on the rules."""
    target = dict(mean)
    for _ in range(6):
        o = run.run("held average", window, _fixed(study, label, target))
        held = _held(study, run, o)
        if max(abs(held.get(b, 0.0) - w) for b, w in mean.items()) < 1e-4:
            break
        target = {b: w * mean[b] / held[b] if held.get(b, 0.0) > TINY else w
                  for b, w in target.items()}  # fmt: skip
    return o


def worst(study: SignalStudy, a: Outcome, b: Outcome) -> dict[str, float]:
    """Difference in the average of the worst 12-month real returns, for every block length."""
    k = study.bootstrap
    out: dict[str, float] = {}
    for n in (k.block_months, *k.other_blocks):
        i = compare_worst_years(a.real_months, b.real_months, share=study.worst_share,
                                draws=k.draws, block=n, level=k.level, seed=k.seed)  # fmt: skip
        out |= {"d_worst_years": i.point, f"d_worst_years_low_{n:.0f}": i.low,
                f"d_worst_years_high_{n:.0f}": i.high}  # fmt: skip
    return out


def outcome(study: SignalStudy, judged: pd.DataFrame, matched: bool = True) -> str:
    """Fixed before the results. ``judged`` holds one rule: a row per window and comparison.
    Without a mix of the same volatility (``matched``) "protects better" is not judged."""
    windows = [w.id for w in study.windows]
    against = {v: g.set_index("window").loc[windows] for v, g in judged.groupby("versus")}
    both = [against[P0], against[AVERAGE]]
    if all(g["verdict"].iloc[0] == "pass" and bool((g["d_median_eur"] > 0).all()) for g in both):
        return CANDIDATE
    if not matched:
        return f"{STAYS}; protection not judged, no mix of the same volatility"
    level = against[LEVEL]
    low = f"d_worst_years_low_{study.bootstrap.block_months:.0f}"
    smaller = bool((level["d_max_drawdown"] >= study.fall_points).all())
    if smaller and level.loc[study.worst_window, low] > 0:
        return PROTECTS
    return STAYS


def first_cuts(study: SignalStudy, levels: pd.Series, log: pd.DataFrame) -> pd.DataFrame:
    """For each fall: the first cut of a rule, and how far shares were down at that month-end."""
    rows = []
    for name, start, end in study.episodes:
        lv = levels.loc[start:end]
        fall = lv / lv.cummax() - 1
        for case, g in log.groupby("case", sort=False):
            days = pd.PeriodIndex(g["day"], freq="M")
            held = g["shares"].to_numpy(float) < study.base - TINY
            cut = days[held & (days > start) & (days <= end)]
            before = held[days <= start]
            already = bool(before[-1]) if len(before) else False
            if already:
                cut = cut[:0]
            rows.append({
                "fall": name, "case": case, "deepest": float(fall.min()), "cut_already": already,
                "first_cut": str(cut[0]) if len(cut) else "",
                "down_at_cut": float(fall[cut[0] - 1]) if len(cut) else float("nan"),
            })  # fmt: skip
    return pd.DataFrame(rows)


def run_signals(
    study: SignalStudy,
    x: Inputs,
    context: str,
    say: Callable[[str], None] = lambda _: None,
    stress: pd.DataFrame | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, date]]:
    run = Runner(study.blocks, study.windows, x, context)
    names = [w.id for w in study.windows]
    cap = x.capital_eur
    p0 = Portfolio(P0, P0, {"etf": study.control}, True, study.rule, study.min_trade_eur)
    control = {w: run.run("control", w, p0) for w in names}
    levels = month_ends(x.histories, {b: study.control[b] for b in study.shares})
    results = [{"window": w, "case": P0, "judged": True,
                "shares_average": study.base, **{k: control[w].row[k] for k in KEEP}}
               for w in names]  # fmt: skip
    for w in names:
        o = run.run("control", w, _fixed(study, P0_JANUARY, study.control))
        results.append({"window": w, "case": P0_JANUARY, "judged": True,
                        "shares_average": study.base, **{k: o.row[k] for k in KEEP}})  # fmt: skip
    judged: list[dict[str, Any]] = []
    log, counts, taxed, matched, fairer = [], [], [], [], []
    denied = TaxScenarioId.UCITS_DENIED

    for main, rule in [(True, r) for r in study.rules] + [(False, r) for r in study.sensitivities]:
        wanted = decisions(levels, rule, study.base, stress)
        wanted = wanted[wanted["day"] <= max(run.end.values())]
        plan = adjustments(wanted, rule.max_adjustments)
        blocked = waited(wanted, plan)
        log.append(plan.merge(wanted.drop(columns="shares"), on="day").assign(case=rule.id))
        schedule = {r.day: study.book(r.shares, rule.refuge) for r in plan.itertuples()}
        start = Portfolio(rule.id, rule.id, {"etf": {b: 1 / len(study.blocks) for b in
                          sorted(study.blocks)}}, True, RebalanceRule(Check.SCHEDULE),
                          study.min_trade_eur)  # fmt: skip
        text = json.dumps(["signals", asdict(rule)])
        for w in names:
            if wanted["day"].iloc[0] > run.start[w]:
                if main:
                    raise ValueError(f"{rule.id}: no signal at the start of {w}")
                continue  # a sensitivity whose series start later is shown in fewer periods
            on = run.run("rule", w, start, method=text, schedule=schedule)
            mean = _held(study, run, on)
            title = f"{rule.id}: {AVERAGE}"
            if study.held_average:
                average = held_average(study, run, w, title, mean)
            else:
                average = run.run("fixed mix", w, _fixed(study, title, mean))
            books = {rule.id: (on, mean), f"{rule.id}: {AVERAGE}": (average, mean)}
            versus = {P0: control[w], AVERAGE: average}
            if main:
                part = study.book(same_volatility(study, x, on, average, mean))
                level = run.run("fixed mix", w, _fixed(study, f"{rule.id}: {LEVEL}", part))
                books[f"{rule.id}: {LEVEL}"] = (level, part)
                versus[LEVEL] = level
                even = (
                    average
                    if study.held_average
                    else held_average(study, run, w, f"{rule.id}: {HELD}", mean)
                )
                fairer.append({"window": w, "case": rule.id, "versus": HELD,
                               "mix_cagr": even.row["cagr"],
                               **judge(study, cap, on, even)})  # fmt: skip
                gap = level.row["vol_monthly"] - on.row["vol_monthly"]
                matched.append({"window": w, "case": rule.id, "shares": sum(part[b] for b in
                                study.shares), "rule": on.row["vol_monthly"], "gap": gap,
                                "passed": abs(gap) <= VOL_GAP})  # fmt: skip
                a, b = (run.run("taxed funds", w, p, denied, method=m, schedule=s)
                        for p, m, s in ((start, text, schedule), (p0, "", None)))  # fmt: skip
                taxed.append({"window": w, "case": rule.id, "cagr": a.row["cagr"],
                              "p0_cagr": b.row["cagr"], "after_sale_eur": a.row["after_sale_eur"],
                              "p0_after_sale_eur": b.row["after_sale_eur"]})  # fmt: skip
            for name, (o, weights) in books.items():
                results.append({"window": w, "case": name, "judged": main,
                                "shares_average": sum(weights[b] for b in study.shares),
                                **{k: o.row[k] for k in KEEP}})  # fmt: skip
            for name, o in versus.items():
                judged.append({"window": w, "case": rule.id, "versus": name, "judged": main,
                               **judge(study, cap, on, o), **worst(study, on, o)})  # fmt: skip
            days = pd.Series([d.year for d in on.result.rebalances], dtype=int)
            per_year = days.value_counts()
            inside = plan[(plan["day"] > run.start[w]) & (plan["day"] <= run.end[w])]
            steps = wanted.set_index("day")["steps"]
            early, later = steps[steps.index <= run.start[w]], steps[steps.index > run.start[w]]
            moves = later.diff().fillna(later.iloc[0] - early.iloc[-1])
            late = [d for d in blocked if run.start[w] < d <= run.end[w]]
            years = (run.end[w] - run.start[w]).days / 365.25
            counts.append({"window": w, "case": rule.id, "adjustments": len(days),
                           "per_year": len(days) / years,
                           "most_in_a_year": int(per_year.max()) if len(per_year) else 0,
                           "steps_at_start": int(early.iloc[-1]),
                           "steps_bought": int(moves.clip(lower=0).sum()),
                           "steps_sold": int(-moves.clip(upper=0).sum()),
                           "months_waited": len(late),
                           "waited": " ".join(f"{d:%Y-%m}" for d in late),
                           "signal_changes": int(inside["changed"].sum()),
                           "months_off_base": float(np.mean([
                               abs(sum(t[b] for b in study.shares) - study.base) > TINY
                               for t in (schedule[max(d for d in schedule if d <= m.date())]
                                         for m in pd.date_range(run.start[w], run.end[w],
                                                                freq="ME"))]))})  # fmt: skip
        say(f"{rule.id}: done")
    j = pd.DataFrame(judged)
    v = pd.DataFrame(matched)
    found = [
        {
            "case": r.id,
            "outcome": outcome(
                study, j[j["case"] == r.id], bool(v[v["case"] == r.id]["passed"].all())
            ),
        }
        for r in study.rules
    ]
    tables = {
        "results": pd.DataFrame(results), "judged": j, "adjustments": pd.DataFrame(counts),
        "signal_log": pd.concat(log, ignore_index=True), "taxed_funds": pd.DataFrame(taxed),
        "same_volatility": v, "chosen_after_results": pd.DataFrame(fairer),
        "outcomes": pd.DataFrame(found), "trials": run.trials(),
    }  # fmt: skip
    if study.held_average:
        del tables["chosen_after_results"]
    if study.episodes:
        tables["first_cuts"] = first_cuts(study, levels, tables["signal_log"])
    return tables, dict(run.start)


def write_signals(
    study: SignalStudy, tables: Mapping[str, pd.DataFrame], starts: Mapping[str, date],
    run: StagedRun, source: str,
) -> str:  # fmt: skip
    for k, df in tables.items():
        df.to_csv(run.file(f"tables/{k}.csv"), index=False)
    md = _markdown(study, tables, starts, source)
    run.write_text("study_report.md", md)
    return md


def _markdown(
    study: SignalStudy, t: Mapping[str, pd.DataFrame], starts: Mapping[str, date], source: str
) -> str:
    cols = {
        "case": "", "shares_average": ".0%", "end_real_eur": ",.0f", "cagr": ".2%",
        "vol_monthly": ".1%", "max_drawdown": ".1%", "longest_underwater_days": ",.0f",
        "turnover_per_year": ".0%", "fees_eur": ",.0f", "spread_eur": ",.0f",
        **{c[0]: ".1%" for c in CRISES},
    }  # fmt: skip
    diff = {
        "case": "", "versus": "", "d_growth": ".2%", "d_volatility": ".2%",
        "d_max_drawdown": ".1%", "d_median_eur": ",.0f", "d_median_eur_low": ",.0f",
        "d_median_eur_high": ",.0f", "d_p5_eur": ",.0f", "d_p5_eur_low": ",.0f",
        "d_p5_eur_high": ",.0f", "d_worst_years": ".1%", "d_worst_years_low_12": ".1%",
        "d_worst_years_high_12": ".1%", "better_10y_starts": ".0%", "verdict": "",
    }  # fmt: skip
    count = {"case": "", "adjustments": "", "per_year": ".1f", "most_in_a_year": "",
             "steps_at_start": "", "steps_bought": "", "steps_sold": "", "months_waited": "",
             "waited": "", "signal_changes": "", "months_off_base": ".0%"}  # fmt: skip
    tax = {"case": "", "cagr": ".2%", "p0_cagr": ".2%", "after_sale_eur": ",.0f",
           "p0_after_sale_eur": ",.0f"}  # fmt: skip
    out = [
        f"# Rules that move part of the ETF core ({study.id})", "",
        f"- Source: {source}. {len(t['trials'])} different backtests, all in "
        "`tables/trials.csv`.",
        "- Research output on past data, not a forecast. After fund fees, trading costs and the "
        "base tax case; real = euro-area HICP.",
        f"- Median and 5th percentile: real wealth after {study.horizon_years} years against the "
        f"one compared with, with a {study.bootstrap.level:.0%} interval.",
        "- A fixed mix with the rule's average weights or volatility is known only afterwards. It "
        "makes the comparison fair and is not a strategy.",
        "- Worst years: average of the worst 12-month real returns, against the one compared with. "
        "Other block lengths are in `tables/judged.csv`.",
        "- From 2015 there was no long fall: a fail there means \"not shown\", not \"disproved\".",
        "", "## Outcome under the rules fixed beforehand", "",
        table(t["outcomes"], {"case": "", "outcome": ""}), "",
        f"{len(study.rules)} rules with two labels each are judged, "
        "so one label by luck is possible.", "",
        f"Mixes of the same volatility: {int((~t['same_volatility']['passed']).sum())} of "
        f"{len(t['same_volatility'])} are more than {VOL_GAP:.1%} away from their rule"
        " (`tables/same_volatility.csv`).",
    ]  # fmt: skip
    for w in study.windows:

        def part(k: str, main: bool | None = None, w: str = w.id) -> pd.DataFrame:
            d = t[k][t[k]["window"] == w]
            return d if main is None else d[d["judged"] == main]

        out += ["", f"## {w.label}, from {starts[w.id]}", "",
                table(part("results", True), cols), "", table(part("judged", True), diff), "",
                "Adjustments, January included:", "", table(part("adjustments"), count), "",
                "Steps are those the rule wants. Where a change waited for the limit, or a trend "
                "cut is in force, the trade comes later or not at all.", "",
                "If funds were taxed on gains:", "", table(part("taxed_funds"), tax), "",
                "Sensitivities (shown only):", "",
                table(part("results", False), cols), "",
                table(part("judged", False), diff)]  # fmt: skip
    if "first_cuts" in t:
        out += ["", "## When each rule first cut", "",
                table(t["first_cuts"], {"fall": "", "case": "", "deepest": ".1%",
                                        "cut_already": "", "first_cut": "",
                                        "down_at_cut": ".1%"})]  # fmt: skip
    if "chosen_after_results" not in t:
        return "\n".join(out) + "\n"
    out += ["", "## Chosen after the results: a fairer mix of the same average weights", "",
            "The mix of the plan has the rule's average weights as its January target and then "
            "drifts to more shares. This one holds them on average. It decides nothing.", "",
            table(t["chosen_after_results"], {"window": "", **{k: f for k, f in diff.items()
                                               if "worst" not in k}})]  # fmt: skip
    return "\n".join(out) + "\n"
