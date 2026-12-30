"""Core signals before 2001: the monthly model by hand, no look-ahead, matching mixes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rpp.research.long_history import (
    DEM_1970,
    DEM_PER_EUR,
    Market,
    every,
    figures,
    follow,
    load_long,
    markdown,
    market,
    run_long,
    same_average,
    same_volatility,
    schedule,
    verdict,
)
from rpp.research.signals import load_signals

REPO = Path(__file__).parents[1]
PLAN = REPO / "config/research/core-2-long-history.yaml"


def _market(shares: list[float], first: list[float], start: str = "2000-01") -> Market:
    months = pd.period_range(start, periods=len(shares), freq="M")
    r = pd.DataFrame({"shares": shares, "bonds": 0.0, "cash": 0.0}, months, dtype=float)
    level = (1 + r["shares"]).cumprod()
    return Market(r, pd.Series(first, months, dtype=float), pd.Series(1.0, months), level)


def test_trade_at_the_close_of_the_first_day() -> None:
    m = _market([0.0, 0.21, 0.0], [0.0, 0.10, 0.0])
    months = m.returns.index
    half, none = np.array([0.5, 0.5, 0.0]), np.array([0.0, 1.0, 0.0])
    p = follow(m, months, {months[0]: half, months[1]: none}, 0.01)
    # 10% on the first day on half the money: 1.05; sell 0.55 and buy 0.55, 1% of 1.10 = 0.011.
    assert p.returns.iloc[1] == pytest.approx(1.05 - 0.011 - 1)
    assert p.traded == 1
    late = follow(m, months, {months[0]: half, months[2]: none}, 0.0)
    assert late.returns.iloc[1] == pytest.approx(0.105)
    assert figures(late, 100.0)["end_real_eur"] == pytest.approx(110.5)


def _random(seed: int = 3) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    rng = np.random.default_rng(seed)

    def path(start: str, end: str, vol: float, drift: float = 0.0003) -> pd.Series:
        d = pd.bdate_range(start, end)
        return pd.Series(100 * np.cumprod(1 + rng.normal(drift, vol, len(d))), d)

    world = path("1969-12-31", "2000-12-29", 0.008)
    bond = path("1970-01-28", "2000-12-29", 0.002, 0.0002)
    monthly = bond[(bond.index.day == 28) | (bond.index >= "1988-01-01")]
    daily = {
        "MXWO Index": world, "NDDUWI Index": world * 1.5, "REXP Index": monthly,
        "USDDEM Curncy": path("1971-01-04", "2000-12-29", 0.004, 0.0) / 30,
        "SPX Index": path("1927-12-30", "1970-12-31", 0.01),
    }  # fmt: skip
    years = range(1926, 2003)
    macro = pd.DataFrame(
        [{"iso": c, "year": y, "stir": 3.0, "cpi": 100 * 1.02 ** (y - 1926), "eq_div_rtn": 0.04}
         for c in ("USA", "DEU") for y in years]
    )  # fmt: skip
    return daily, macro


def test_markets_from_the_sources() -> None:
    daily, macro = _random()
    e = market("euro", pd.Period("1969-12", "M"), pd.Period("2000-12", "M"), daily, macro)
    fx = daily["USDDEM Curncy"] / DEM_PER_EUR
    w = daily["NDDUWI Index"]
    assert e.levels["1970-06"] == pytest.approx(w["1970-06"].iloc[-1] * DEM_1970 / DEM_PER_EUR)
    want = w["1980-06"].iloc[-1] * fx["1980-06"].iloc[-1]
    assert e.levels["1980-06"] == pytest.approx(want)
    assert e.first_day["1980-07"] == pytest.approx(
        w["1980-07"].iloc[0] * fx["1980-07"].iloc[0] / want - 1
    )
    assert e.returns["cash"].iloc[5] == pytest.approx(1.03 ** (1 / 12) - 1)
    assert e.prices["1981-06"] / e.prices["1980-06"] == pytest.approx(1.02)
    u = market("us", pd.Period("1927-12", "M"), pd.Period("1970-12", "M"), daily, macro)
    s = daily["SPX Index"]
    got = s["1950-05"].iloc[-1] / s["1950-04"].iloc[-1] - 1 + 0.04 / 12
    assert u.returns["shares"]["1950-05"] == pytest.approx(got)
    with pytest.raises(ValueError, match="without data"):
        market("us", pd.Period("1927-12", "M"), pd.Period("1971-12", "M"), daily, macro)


def test_matching_mixes_and_no_look_ahead() -> None:
    study = load_long(PLAN)
    daily, macro = _random()
    m = market("us", pd.Period("1927-12", "M"), pd.Period("1970-12", "M"), daily, macro)
    months = pd.period_range("1929-01", "1970-12", freq="M")
    plan = schedule(study, m.levels, study.rules[0])
    on = follow(m, months, plan, study.cost)
    assert same_average(m, months, on.held, study.cost).held == pytest.approx(on.held, abs=1e-6)
    level = same_volatility(study, m, months, on)
    assert level.returns.std() == pytest.approx(on.returns.std(), rel=1e-6)
    changed = m.levels.copy()
    changed[changed.index >= "1950-03"] *= 0.4
    other = schedule(study, changed, study.rules[0])
    cut = pd.Period("1950-03", "M")
    assert {k: v[0] for k, v in plan.items() if k <= cut} == {
        k: v[0] for k, v in other.items() if k <= cut
    }
    assert set(every(months, 12, study.book(0.72))) == {x for x in months if x.month == 1}


def test_plan_keeps_the_rules_of_part_1_and_labels_need_both_periods() -> None:
    study = load_long(PLAN)
    first = load_signals(REPO / "config/research/core-1-signals.yaml")
    assert list(study.rules) == list(first.rules) and len(study.sensitivities) == 8
    for s, refuge in ((0.52, "cash"), (0.52, "bonds"), (0.87, "cash")):
        assert study.book(s, refuge).sum() == pytest.approx(1)
    assert verdict([["protects better"], ["protects better", "candidate"]]) == (
        "protects better; candidate in one period only"
    )
    assert verdict([[], []]) == "P0 stays"


def test_whole_study_on_made_up_data() -> None:
    study = load_long(PLAN)
    t = run_long(study, *_random())
    assert len(t["outcomes"]) == 4
    r = t["results"].set_index(["window", "case"])
    assert r["per_year"].max() <= 5
    assert not any("into the bonds" in c for w, c in r.index if w == "us")
    dear = r.loc[("us", "Trend, cost 0.50%"), "cagr"]
    assert dear < r.loc[("us", "Trend"), "cagr"]
    assert "Outcome under the rules" in markdown(study, t, "made up")
