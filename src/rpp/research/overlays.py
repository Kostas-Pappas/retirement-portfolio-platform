"""Step 5.7c: a volatility target on P0, and hedged against unhedged currency (``rpp study``).

* Volatility target: part of P0 moves to a euro money market fund while P0's recent volatility is
  above the target. It is judged against static mixes, one with the same average share of P0 and one
  with the same realised volatility, so that only its timing counts, not its risk level (M2-01).
* Hedging: the fund that holds the shares gets a synthetic hedge of its US dollar part.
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

from rpp.backtest.report import Inputs, Window, table
from rpp.construction.risk_models.estimates import Settings, volatility, window
from rpp.portfolio.definitions import Check, Portfolio, RebalanceRule
from rpp.research.methods import weekly_returns
from rpp.research.study import (
    CANDIDATE,
    CRISES,
    KEEP,
    Bootstrap,
    Outcome,
    Runner,
    decide,
    judge,
    less_risk,
    read_bootstrap,
    read_windows,
)
from rpp.storage.runs import StagedRun
from rpp.universe.etf.build import FX_ID, BlockHistory, UniverseData
from rpp.universe.etf.spec import USD_RATE_ID

SHORTLIST = "shortlist for step 5.10"
WORST_MONTHS = 10
EVEN, LEVEL = "mix with the same average share", "mix with the same volatility"


@dataclass(frozen=True)
class VolCase:
    id: str
    target: float
    half_life_weeks: float


@dataclass(frozen=True)
class HedgeCase:
    id: str
    ratio: float = 0.0  # hedged part of the fund's dollar share
    cost: float = 0.0  # per year, of the hedged amount
    swap: Mapping[str, str] | None = None  # block of P0 -> block that takes its place
    judged: bool = True


@dataclass(frozen=True)
class OverlayStudy:
    id: str
    control: Mapping[str, float]
    rule: RebalanceRule
    min_trade_eur: float
    hurdle_eur: float
    horizon_years: int
    bootstrap: Bootstrap
    windows: Sequence[Window]
    cash_block: str
    vol_rule: RebalanceRule
    vol_settings: Settings  # only the look-back is used
    vol_cases: Sequence[VolCase]  # the first one is judged
    hedged_block: str
    hedged_fund: str
    dollar_share_before: float
    hedge_cases: Sequence[HedgeCase]

    def __post_init__(self) -> None:
        ids = [c.id for c in self.vol_cases] + [c.id for c in self.hedge_cases]
        if len(set(ids)) != len(ids):
            raise ValueError("case ids must differ")
        if self.hedged_block not in self.control or self.cash_block in self.control:
            raise ValueError("the hedged block must be in the control, the cash block must not")
        for c in self.vol_cases:
            if c.target <= 0 or c.half_life_weeks <= 0:
                raise ValueError(f"{c.id}: target and half-life must be positive")
        for h in self.hedge_cases:
            if not 0 <= h.ratio <= 1 or not set(h.swap or {}) <= set(self.control):
                raise ValueError(f"{h.id}: ratio outside 0..1, or swap of a block not held")

    @property
    def blocks(self) -> set[str]:
        swaps = {b for h in self.hedge_cases for b in (h.swap or {}).values()}
        return {*self.control, self.cash_block, *swaps}


def load_overlays(path: Path) -> OverlayStudy:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    v, h = raw["volatility_target"], raw["hedging"]
    return OverlayStudy(
        id=str(raw["id"]), control=raw["control"], rule=RebalanceRule(Check(raw["check"])),
        min_trade_eur=float(raw["min_trade_eur"]), hurdle_eur=float(raw["hurdle_eur"]),
        horizon_years=int(raw["horizon_years"]), bootstrap=read_bootstrap(raw["bootstrap"]),
        windows=read_windows(raw["windows"]), cash_block=str(v["cash"]),
        vol_rule=RebalanceRule(Check(v["check"]), threshold_abs=float(v["threshold_abs"])),
        vol_settings=Settings(months=int(v["months"]), min_months=int(v["min_months"])),
        vol_cases=[VolCase(**c) for c in v["cases"]], hedged_block=str(h["block"]),
        hedged_fund=str(h["fund"]), dollar_share_before=float(h["dollar_share_before"]),
        hedge_cases=[HedgeCase(**c) for c in h["cases"]]
        + [HedgeCase(**c, judged=False) for c in h["sensitivities"]],
    )  # fmt: skip


# ---- synthetic hedge ------------------------------------------------------------------------
def dollar_share(
    holdings: pd.DataFrame, fund: str, days: pd.DatetimeIndex, before: float
) -> pd.Series:
    """Weight of US-listed shares in ``fund`` by the last snapshot known before each day."""
    h = holdings[(holdings["fund"] == fund) & holdings["security"].str.endswith(" US Equity")]
    if h.empty:
        raise ValueError(f"no holdings of {fund}")
    known = pd.DatetimeIndex(h["available_at"]).tz_localize(None).normalize()
    share = h.groupby(known)["weight"].sum().sort_index()
    at = share.index.searchsorted(days, side="left") - 1  # strictly before the day
    return pd.Series(np.where(at >= 0, share.to_numpy()[np.maximum(at, 0)], before), index=days)


def forward_gain(data: UniverseData, days: pd.DatetimeIndex) -> pd.Series:
    """EUR gain from one of ``days`` to the next on 1 EUR of dollars sold forward, rolled each day
    at overnight rates: rises when the dollar falls, and pays euro minus dollar interest."""
    eur = data.cash_index()
    usd = data.cash_index({"day_count": "ACT/360", "base": [{"id": USD_RATE_ID}]})
    fx = data.series(FX_ID, "px_last")  # dollars per euro
    if eur.empty or usd.empty or fx.empty:
        raise ValueError("the hedge needs both overnight rates and EURUSD")
    e, u, f = (s.reindex(s.index.union(days)).ffill().reindex(days) for s in (eur, usd, fx))
    return e / e.shift() - (u / u.shift()) * (f.shift() / f)


def hedged_history(
    h: BlockHistory, share: pd.Series, gain: pd.Series, ratio: float, cost: float
) -> BlockHistory:
    """``h`` with ``ratio`` of its dollar part hedged; days on the fund's own prices are marked as
    synthetic, so that reports count them as a proxy."""
    s = h.series.copy()
    part = ratio * share
    years = pd.Series(s.index, s.index).diff().dt.days / 365.0
    ret = s["level"] / s["level"].shift() - 1 + part * (gain - cost * years)
    s["ret"] = ret
    s["level"] = float(s["level"].iloc[0]) * (1 + ret.fillna(0.0)).cumprod()
    s["layer"] = s["layer"].where(s["layer"] == "index", "synthetic hedge")
    return replace(h, listing=f"{h.listing} (hedged)", series=s)


def _with_hedges(study: OverlayStudy, x: Inputs) -> tuple[Inputs, dict[str, str], pd.Series]:
    """The inputs plus one block per hedge; hedge case -> block id; the dollar share per day."""
    b = next(k for k in x.blocks if k.id == study.hedged_block)
    h = x.histories[b.id]
    if h.listing != study.hedged_fund:
        raise ValueError(f"{b.id} is priced with {h.listing}, not {study.hedged_fund}")
    days = pd.DatetimeIndex(h.series.index)
    share = dollar_share(x.data.holdings, study.hedged_fund, days, study.dollar_share_before)
    gain = forward_gain(x.data, days)
    blocks, histories, scores = list(x.blocks), dict(x.histories), [x.scores]
    ids: dict[str, str] = {}
    made: dict[tuple[float, float], str] = {}
    for c in study.hedge_cases:
        if c.ratio == 0:
            continue
        if (c.ratio, c.cost) not in made:
            name = f"{b.id} hedged {c.ratio:.0%} at {c.cost:.2%}"
            listing = f"{h.listing} hedged {c.ratio:.0%} at {c.cost:.2%}"
            cand = next(k for k in b.ucits if k.listing == h.listing)
            blocks.append(replace(b, id=name, ucits=(replace(cand, listing=listing),)))
            got = hedged_history(h, share, gain, c.ratio, c.cost)
            histories[name] = replace(got, block=name, listing=listing)
            own = x.scores[x.scores["listing"] == h.listing]
            scores.append(own.assign(listing=listing))
            made[c.ratio, c.cost] = name
        ids[c.id] = made[c.ratio, c.cost]
    more = replace(x, blocks=blocks, histories=histories,
                   scores=pd.concat(scores, ignore_index=True))  # fmt: skip
    return more, ids, share


# ---- the study ------------------------------------------------------------------------------
def month_starts(start: date, end: date) -> list[date]:
    return [d.date() for d in pd.date_range(pd.Timestamp(start).to_period("M").start_time,
                                            pd.Timestamp(end), freq="MS")]  # fmt: skip


def run_overlays(
    study: OverlayStudy, x: Inputs, context: str, say: Callable[[str], None] = lambda _: None
) -> tuple[dict[str, pd.DataFrame], dict[str, date]]:
    x, hedged, share = _with_hedges(study, x)
    run = Runner({*study.blocks, *hedged.values()}, study.windows, x, context)
    names = [w.id for w in study.windows]
    first, second = names[:2]
    p0 = Portfolio("P0", "P0", {"etf": study.control}, True, study.rule, study.min_trade_eur)
    control = {w: run.run("control", w, p0) for w in names}
    cap = x.capital_eur

    # Volatility target.
    weekly = weekly_returns(x.histories, list(study.control), min(run.start.values()))
    mix = weekly @ pd.Series(study.control).reindex(weekly.columns)
    log: list[dict[str, Any]] = []
    vol_rows, vol_judged = [], []

    def exposure(c: VolCase, day: date) -> float:
        got = window(mix.to_frame(), pd.Timestamp(day), study.vol_settings)
        est = volatility(got.iloc[:, 0].to_numpy(float), c.half_life_weeks)
        out = min(1.0, c.target / est)
        log.append({"case": c.id, "day": day, "last_week": got.index[-1].date(),
                    "volatility": est, "share": out})  # fmt: skip
        return out

    def book(part: float) -> dict[str, float]:
        """Blocks without weight stay in: a schedule must always name the same ones."""
        return {**{b: w * part for b, w in study.control.items()}, study.cash_block: 1 - part}

    for w in names:
        vol_rows.append({"window": w, "case": "P0", **{k: control[w].row[k] for k in KEEP}})
    for i, c in enumerate(study.vol_cases):
        known: dict[date, float] = {}
        for w in names:
            days = month_starts(run.start[w], run.end[w])
            for d in days:
                if d not in known:
                    known[d] = exposure(c, d)
            start = Portfolio(c.id, "", {"etf": book(0.5)}, True, study.vol_rule,
                              study.min_trade_eur)  # fmt: skip
            text = json.dumps(["volatility target", asdict(c), asdict(study.vol_settings)])
            on = run.run("volatility target", w, start, method=text,
                         schedule={d: book(known[d]) for d in days})  # fmt: skip
            daily = on.result.daily
            idle = daily[f"value_{run.fund[study.cash_block].listing}"] / daily["nav_eur"]
            held = 1 - float(idle.astype(float).mean())

            def static(part: float, label: str, start: Portfolio = start, w: str = w) -> Outcome:
                p = replace(start, id=f"static mix, {label}", sleeves={"etf": book(part)})
                return run.run("static mix", w, p)

            even = static(held, "same average share")
            # Money market adds next to no volatility, so volatility follows the share of P0.
            calm = min(held * on.row["vol_monthly"] / even.row["vol_monthly"], 0.9999)
            level = static(calm, "same volatility")
            for name, o, part in ((c.id, on, held), (f"{c.id}: {EVEN}", even, held),
                                  (f"{c.id}: {LEVEL}", level, calm)):  # fmt: skip
                vol_rows.append({"window": w, "case": name, "average_share": part,
                                 **{k: o.row[k] for k in KEEP}})  # fmt: skip
            for versus, o in ((EVEN, even), (LEVEL, level)):
                vol_judged.append({"window": w, "case": c.id, "versus": versus, "main": i == 0,
                                   **judge(study, cap, on, o)})  # fmt: skip
    say("volatility target: done")

    # Hedging.
    hedge_rows, hedge_judged, falls = [], [], []
    done: dict[tuple[str, str], Outcome] = {(w, "P0"): control[w] for w in names}
    for h in study.hedge_cases:
        to = {**(h.swap or {}), **({study.hedged_block: hedged[h.id]} if h.id in hedged else {})}
        p = replace(p0, id=h.id, sleeves={"etf": {to.get(b, b): w for b, w in
                                                  study.control.items()}})  # fmt: skip
        for w in names:
            done[w, h.id] = run.run("hedging", w, p)
            hedge_judged.append({"window": w, "case": h.id, "versus": "P0", "main": h.judged,
                                 **judge(study, cap, done[w, h.id], control[w])})  # fmt: skip
    for (w, name), o in done.items():
        hedge_rows.append({"window": w, "case": name, **{k: o.row[k] for k in KEEP}})
        level = x.histories[study.hedged_block].series["level"]
        shares = level.resample("ME").last().pct_change()
        shares.index = pd.DatetimeIndex(shares.index).to_period("M")
        worst = shares.reindex(o.months.index[1:]).nsmallest(WORST_MONTHS).index
        falls.append({"window": w, "case": name, "shares_mean": float(shares[worst].mean()),
                      "portfolio_mean": float(o.months[worst].mean())})  # fmt: skip
    say("hedging: done")

    decisions = []
    vol, hedge = pd.DataFrame(vol_judged), pd.DataFrame(hedge_judged)
    for part, t in (("volatility target", vol[vol["versus"] == EVEN]), ("hedging", hedge)):
        for name, g in t[t["main"]].groupby("case", sort=False):
            got = decide(g, first, second)
            if part == "hedging":
                listed = less_risk(g)
            else:
                k = vol[(vol["case"] == name) & (vol["versus"] == LEVEL)]
                listed = bool(((k["d_max_drawdown"] > 0) & (k["d_p5_eur_low"] > 0)).all())
            if got != CANDIDATE and listed:
                got = SHORTLIST
            decisions.append({"part": part, "case": name, "versus": g["versus"].iloc[0],
                              "decision": got})  # fmt: skip
    yearly = share.groupby(share.index.year).last()
    tables = {
        "volatility_target": pd.DataFrame(vol_rows), "volatility_judged": vol,
        "volatility_log": pd.DataFrame(log), "hedging": pd.DataFrame(hedge_rows),
        "hedging_judged": hedge, "worst_months": pd.DataFrame(falls),
        "dollar_share": yearly.rename_axis("year").rename("share").reset_index(),
        "decisions": pd.DataFrame(decisions), "trials": run.trials(),
    }  # fmt: skip
    return tables, dict(run.start)


def write_overlays(
    study: OverlayStudy, tables: Mapping[str, pd.DataFrame], starts: Mapping[str, date],
    run: StagedRun, source: str,
) -> str:  # fmt: skip
    for k, df in tables.items():
        df.to_csv(run.file(f"tables/{k}.csv"), index=False)
    md = _markdown(study, tables, starts, source)
    run.write_text("study_report.md", md)
    return md


def _markdown(
    study: OverlayStudy, t: Mapping[str, pd.DataFrame], starts: Mapping[str, date], source: str
) -> str:
    cols = {"cagr": ".2%", "cagr_real": ".2%", "vol_monthly": ".1%", "sharpe": ".2f",
            "max_drawdown": ".1%", **{c[0]: ".1%" for c in CRISES}, "turnover_per_year": ".0%",
            "fees_eur": ",.0f", "spread_eur": ",.0f"}  # fmt: skip
    diff = {"case": "", "versus": "", "d_growth": ".2%", "d_growth_low": ".2%",
            "d_growth_high": ".2%", "d_median_eur": ",.0f", "d_median_eur_low": ",.0f",
            "d_median_eur_high": ",.0f", "d_p5_eur": ",.0f", "d_p5_eur_low": ",.0f",
            "d_p5_eur_high": ",.0f", "d_volatility": ".2%", "d_volatility_low": ".2%",
            "d_volatility_high": ".2%", "d_max_drawdown": ".1%", "better_10y_starts": ".0%",
            "verdict": ""}  # fmt: skip
    out = [
        f"# Volatility target and currency hedging ({study.id})", "",
        f"- Source: {source}. {len(t['trials'])} different backtests, all in "
        "`tables/trials.csv`.",
        "- Research output on past data, not a forecast. After fund fees, trading costs and the "
        "base tax case; real = euro-area HICP.",
        f"- Median and 5th percentile: real wealth after {study.horizon_years} years against the "
        f"one compared with, with a {study.bootstrap.level:.0%} interval.",
        "- The hedge is synthetic (overnight rates, an assumed cost); no fund was bought or priced "
        "with it.",
    ]  # fmt: skip
    for w in study.windows:

        def part(k: str, w: str = w.id) -> pd.DataFrame:
            return t[k][t[k]["window"] == w]

        out += ["", f"## {w.label}, from {starts[w.id]}", "", "### Volatility target", "",
                table(part("volatility_target"), {"case": "", "average_share": ".0%", **cols}), "",
                table(part("volatility_judged"), diff), "", "### Hedging", "",
                table(part("hedging"), {"case": "", **cols}), "",
                table(part("hedging_judged"), diff), "",
                f"Average return in the {WORST_MONTHS} worst months of world shares:", "",
                table(part("worst_months"), {"case": "", "shares_mean": ".1%",
                                             "portfolio_mean": ".1%"})]  # fmt: skip
    out += ["", "## Dollar part of the world share fund used for the hedge, at each year-end", "",
            table(t["dollar_share"], {"year": "", "share": ".0%"}),
            "", "## Outcome under the rules fixed beforehand", "",
            table(t["decisions"], {"part": "", "case": "", "versus": "", "decision": ""}), "",
            "Only the first volatility case and the first hedging cases are judged; the others are "
            "sensitivities."]  # fmt: skip
    return "\n".join(out) + "\n"
