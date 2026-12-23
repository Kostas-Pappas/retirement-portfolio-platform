"""Step 5.7c: methods that spread risk, semivariance, volatility target, synthetic hedge."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_backtest import MIX, _fx, _inputs, _run, _steps
from test_methods import BOOKS, WIDE, _returns

from rpp.backtest.report import Inputs, Window
from rpp.construction.methods.optimise import Limits, optimise, semivariance
from rpp.construction.methods.spread import MOVED, hrp, risk_parity, spread, to_limits
from rpp.construction.risk_models.estimates import Settings, static_cov, volatility
from rpp.portfolio.definitions import Check, RebalanceRule
from rpp.research.methods import load_methods
from rpp.research.overlays import (
    HedgeCase,
    dollar_share,
    forward_gain,
    hedged_history,
    load_overlays,
    month_starts,
    run_overlays,
    write_overlays,
)
from rpp.storage.runs import RunStore
from rpp.universe.etf.registry import load_blocks

REPO = Path(__file__).parents[1]
PLAN = REPO / "config/research/step-5.7c-overlays.yaml"


# ---- methods that spread risk ---------------------------------------------------------------
def test_risk_parity_gives_equal_parts_of_the_variance() -> None:
    cov = static_cov(_returns(4, funds=5))
    w = risk_parity(cov)
    part = w * (cov @ w)
    assert part == pytest.approx(np.full(5, part.mean()), rel=1e-9)
    assert w.sum() == pytest.approx(1) and w.min() > 0
    # Two funds: by inverse volatility, whatever the correlation.
    two = np.array([[0.04, 0.012], [0.012, 0.01]])
    assert risk_parity(two) == pytest.approx([1 / 3, 2 / 3])


def test_max_diversification_by_hand_and_against_a_grid() -> None:
    # Without correlation the ratio is highest at inverse volatility: 1 : 2 and 1 : 1.
    cov = np.diag([0.04, 0.01, 0.02, 0.02])
    w = spread("max_diversification", BOOKS, WIDE, cov).weights
    assert w == pytest.approx({"A": 0.2, "C": 0.4, "B": 0.2, "D": 0.2}, abs=1e-5)
    cov = static_cov(_returns(5))
    got = spread("max_diversification", BOOKS, Limits(0.1, 0.45), cov)
    sd = np.sqrt(np.diag(cov))

    def ratio(at: list[int], v: np.ndarray) -> float:
        return float(sd[at] @ v / np.sqrt(v @ cov[np.ix_(at, at)] @ v))

    for at, share, names in (([0, 1], 0.6, "AC"), ([2, 3], 0.4, "BD")):
        mine = ratio(at, np.array([got.weights[b] for b in names]))
        first = np.linspace(max(0.1, share - 0.45), min(0.45, share - 0.1), 200)
        grid = [np.array([a, share - a]) for a in first]
        assert mine >= max(ratio(at, v) for v in grid) - 1e-9


def test_hrp_by_hand() -> None:
    # Funds 0 and 2 move together, so the order keeps them side by side; 1 is on its own.
    sd = np.array([0.1, 0.2, 0.1, 0.2])
    corr = np.array([[1, 0, 0.9, 0], [0, 1, 0, 0.8], [0.9, 0, 1, 0], [0, 0.8, 0, 1.0]])
    w = hrp(corr * np.outer(sd, sd))
    pair, other = 0.01 * 0.95, 0.04 * 0.9  # variance of each half at equal weights
    top = other / (pair + other)
    assert w == pytest.approx([top / 2, (1 - top) / 2, top / 2, (1 - top) / 2])
    for method in ("single", "average", "ward"):
        assert hrp(static_cov(_returns(6, funds=5)), method).sum() == pytest.approx(1)


def test_weights_outside_the_limits_move_to_the_closest_allowed() -> None:
    w = to_limits(np.array([0.7, 0.2, 0.1]), 0.15, 0.5)
    assert w == pytest.approx([0.5, 0.3, 0.2])
    with pytest.raises(ValueError, match="no weights"):
        to_limits(np.array([0.5, 0.5]), 0.0, 0.4)
    cov = np.diag([0.0001, 0.04, 0.02, 0.02])
    got = spread("risk_parity", BOOKS, Limits(0.05, 0.5), cov)
    assert got.relaxed == MOVED and got.weights["A"] == pytest.approx(0.5)
    assert sum(got.weights.values()) == pytest.approx(1)
    # Limits that cannot hold the book are relaxed as in the optimiser.
    assert "no limits" in spread("hrp", BOOKS, Limits(0.02, 0.25), cov).relaxed
    with pytest.raises(ValueError, match="unknown rule"):
        spread("magic", BOOKS, WIDE, cov)


def test_semivariance_is_the_lowest_on_a_grid() -> None:
    x = _returns(7) - 0.001
    hurdle = 0.001
    assert semivariance(np.array([0.0, 0.002, -0.001]), 0.001) == pytest.approx(5e-6 / 3)
    got = optimise("semivariance", BOOKS, Limits(0.02, 0.5), scen=x, hurdle=hurdle)
    grid = [np.array([a, 0.6 - a, b, 0.4 - b]) for a in np.linspace(0.1, 0.5, 41)
            for b in np.linspace(0.02, 0.38, 37)]  # fmt: skip
    assert got.objective <= min(semivariance(x @ w, hurdle) for w in grid) * (1 + 1e-6)


# ---- volatility target ----------------------------------------------------------------------
def test_volatility_weighs_recent_weeks_more() -> None:
    x = np.tile([0.01, -0.01], 100)
    assert volatility(x, 13) == pytest.approx(0.01 * np.sqrt(52))
    assert volatility(np.r_[x, 3 * x[:26]], 13) > 1.5 * volatility(np.r_[3 * x[:26], x], 13)


def test_threshold_looks_at_the_new_targets() -> None:
    flat = {b: _steps(("2024-01-01", 100.0)) for b in "ABC"}
    old, near, far = ({"A": a, "B": 0.9 - a, "C": 0.1} for a in (0.5, 0.52, 0.6))
    rule = RebalanceRule(Check.MONTHLY, threshold_abs=0.03)
    r = _run(flat, replace(MIX, rebalance=rule), schedule={date(2024, 1, 1): old, date(2024, 2, 1): near,
                                        date(2024, 4, 1): far})  # fmt: skip
    assert [d.month for d in r.rebalances] == [4]


# ---- synthetic hedge ------------------------------------------------------------------------
def test_dollar_share_uses_only_known_snapshots() -> None:
    h = pd.DataFrame(
        {"fund": "F", "security": ["X US Equity", "Y GY Equity"] * 2,
         "weight": [0.6, 0.4, 0.7, 0.3],
         "available_at": pd.to_datetime(["2016-01-30", "2016-01-30", "2017-01-30", "2017-01-30"],
                                        utc=True)}
    )  # fmt: skip
    days = pd.DatetimeIndex(["2016-01-29", "2016-01-30", "2016-02-01", "2017-01-30", "2017-01-31"])
    assert dollar_share(h, "F", days, 0.5).tolist() == [0.5, 0.5, 0.6, 0.6, 0.7]
    with pytest.raises(ValueError, match="no holdings"):
        dollar_share(h, "G", days, 0.5)


def _with_dollars() -> Inputs:
    """The synthetic inputs plus a US rate, a moving dollar and holdings of fund A."""
    x = _inputs()
    px = x.data.prices
    days = pd.bdate_range("2019-12-31", "2025-12-31")
    walk = 1.1 * np.cumprod(1 + np.random.default_rng(8).normal(0, 0.005, len(days)))
    fed = _fx(days).assign(id="FEDL01 Index", value=4.0, currency="USD")
    px = pd.concat([px[px["id"] != "EURUSD Curncy"], _fx(days).assign(value=walk), fed],
                   ignore_index=True)  # fmt: skip
    held = pd.DataFrame(
        {"fund": x.histories["A"].listing, "security": ["X US Equity", "Y GY Equity"],
         "weight": [0.6, 0.4], "available_at": pd.Timestamp("2021-01-30", tz="UTC")}
    )  # fmt: skip
    return replace(x, data=replace(x.data, prices=px, holdings=held))


def test_a_full_hedge_removes_the_dollar_and_leaves_the_interest_gap() -> None:
    x = _with_dollars()
    days = pd.DatetimeIndex(x.histories["A"].series.index)
    gain = forward_gain(x.data, days)
    fx = x.data.series("EURUSD Curncy", "px_last").reindex(days)
    # A dollar cash account in EUR, fully hedged, earns the euro rate.
    usd = x.data.cash_index({"day_count": "ACT/360", "base": [{"id": "FEDL01 Index"}]})
    account = (usd.reindex(days) / fx).pct_change()
    eur = x.data.cash_index().reindex(days).pct_change()
    assert (account + gain).iloc[1:].to_numpy() == pytest.approx(eur.iloc[1:].to_numpy(), abs=1e-12)

    h = x.histories["A"]
    share = pd.Series(1.0, index=days)
    got = hedged_history(h, share, gain, 0.5, 0.01)
    own = h.series["level"].pct_change()
    day = days[100]
    years = (days[100] - days[99]).days / 365
    assert got.series["level"].pct_change()[day] == pytest.approx(
        own[day] + 0.5 * (gain[day] - 0.01 * years)
    )
    assert set(got.series["layer"]) == {"index", "synthetic hedge"}
    same = hedged_history(h, share, gain, 0.0, 0.01).series["level"]
    assert same.to_numpy() == pytest.approx(h.series["level"].to_numpy())


# ---- the study ------------------------------------------------------------------------------
def test_plans_match_the_universe_and_refuse_mistakes() -> None:
    s = load_overlays(PLAN)
    known = {b.id for b in load_blocks(REPO / "config/universe/etf-blocks.yaml")}
    assert s.blocks <= known
    assert [h.judged for h in s.hedge_cases] == [True] * 3 + [False] * 3
    m = load_methods(REPO / "config/research/step-5.7c-methods.yaml")
    assert not m.two_by_two and m.blocks <= known
    assert m.variants[2].risk == "conditional" and m.variants[3].methods == ("HRP",)
    assert m.variants[3].settings == replace(m.settings, linkage="average")
    with pytest.raises(ValueError, match="unknown methods"):
        replace(m, variants=[replace(m.variants[3], methods=("NONE",))])
    with pytest.raises(ValueError, match="cash block"):
        replace(s, cash_block="EQ_GLOBAL")
    with pytest.raises(ValueError, match="ratio"):
        replace(s, hedge_cases=[HedgeCase("x", ratio=2.0)])
    assert month_starts(date(2015, 1, 5), date(2015, 3, 2))[-1] == date(2015, 3, 1)


def test_small_study(writer: tuple[RunStore, object]) -> None:
    x = _with_dollars()
    fund = x.histories["A"].listing
    assert fund is not None
    s = load_overlays(PLAN)
    s = replace(
        s, control={"A": 0.7, "B": 0.3}, cash_block="C", hedged_block="A", hedged_fund=fund,
        vol_settings=Settings(months=24, min_months=12),
        vol_cases=[replace(c, target=t) for c, t in zip(s.vol_cases, (0.09, 0.05), strict=False)],
        hedge_cases=[replace(h, swap={"B": "C"}) if h.swap else h for h in s.hedge_cases],
        bootstrap=replace(s.bootstrap, draws=200),
        windows=[Window("primary", "later", date(2022, 1, 3)),
                 Window("extended", "all", date(2021, 4, 1))],
    )  # fmt: skip
    t, starts = run_overlays(s, x, "ctx")
    log = t["volatility_log"]
    assert (pd.to_datetime(log["last_week"]) < pd.to_datetime(log["day"])).all()
    assert log["share"].between(0, 1).all() and log["share"].min() < 1
    v = t["volatility_target"].set_index(["window", "case"])
    for w in ("primary", "extended"):
        same = v.loc[(w, "10%: mix with the same volatility"), "vol_monthly"]
        assert same == pytest.approx(v.loc[(w, "10%"), "vol_monthly"], rel=0.05)
    assert set(t["decisions"]["case"]) == {"10%", *(h.id for h in s.hedge_cases if h.judged)}
    assert t["trials"]["trial"].is_unique
    dear = t["hedging"].set_index(["window", "case"])["cagr"]["extended"]
    assert dear["US shares 100% hedged, dearer fund"] < dear["US shares 100% hedged"]
    store, _ = writer
    with store.begin("study") as run:
        md = write_overlays(s, t, starts, run, "synthetic")
        folder = run.publish({})
    assert (folder / "tables/hedging_judged.csv").is_file() and "worst months" in md
