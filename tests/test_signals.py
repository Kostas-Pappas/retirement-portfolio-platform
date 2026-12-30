"""Core signals: the rules by hand, the limit on adjustments, trades on the schedule's days only."""

from __future__ import annotations

import zipfile
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_backtest import DAYS, _history, _inputs, _run, _steps

from rpp.backtest.report import Window
from rpp.portfolio.definitions import Check, Portfolio, RebalanceRule
from rpp.research import signals as module
from rpp.research.bootstrap import compare_worst_years, worst_years
from rpp.research.signals import (
    AVERAGE,
    LEVEL,
    P0,
    Rule,
    SignalStudy,
    adjustments,
    decisions,
    first_cuts,
    held_average,
    in_stress,
    load_signals,
    month_ends,
    outcome,
    read_stress,
    run_signals,
    waited,
    write_signals,
)
from rpp.research.study import Runner
from rpp.storage.runs import RunStore
from rpp.universe.etf.registry import load_blocks

REPO = Path(__file__).parents[1]
PLAN = REPO / "config/research/core-1-signals.yaml"
DIP = Rule("dip", falls=(0.1, 0.2, 0.3), step=0.05)


def _levels(*x: float) -> pd.Series:
    return pd.Series(x, pd.period_range("2020-01", periods=len(x), freq="M"), dtype=float)


def test_trend_by_hand() -> None:
    d = decisions(_levels(100, 110, 120, 105, 104, 130), Rule("t", trend_months=3, cut=0.2), 0.72)
    # Averages of three: 110, 111.67, 109.67, 113; the first decision is for April.
    assert d["day"].tolist() == [date(2020, m, 1) for m in (4, 5, 6, 7)]
    assert d["seen_to"].iloc[0] == "2020-03"
    assert d["shares"].tolist() == pytest.approx([0.72, 0.52, 0.52, 0.72])


def test_dip_by_hand_and_confirmed() -> None:
    lv = _levels(100, 89, 78, 85, 99, 100, 65)
    d = decisions(lv, DIP, 0.72)
    assert d["steps"].tolist() == [0, 1, 2, 2, 2, 0, 3]  # held until a new high, not sold before
    assert d["shares"].iloc[2] == pytest.approx(0.82)
    # Confirmed by the average of two months: the fall buys nothing. In April 85 is above 81.5 and
    # still 15% down: one step. It stays until the high of June.
    got = decisions(lv, replace(DIP, confirm_months=2), 0.72)
    assert got["steps"].tolist() == [0, 0, 1, 1, 0, 0]
    # With the trend cut on top, the steps wait while the trend is negative.
    both = replace(DIP, confirm_months=2, trend_months=2, cut=0.2)
    assert decisions(lv, both, 0.72)["shares"].tolist() == pytest.approx(
        [0.52, 0.52, 0.77, 0.77, 0.72, 0.52]
    )
    late = decisions(lv, replace(DIP, late_months=1), 0.72)
    assert late["day"].iloc[1] == date(2020, 4, 1) and late["steps"].iloc[1] == 1


def test_stress_by_hand() -> None:
    lv = _levels(100, 110, 90, 95, 120, 121)
    x = pd.DataFrame({"a": [1.0, 2, 3, 2, 3, 1], "b": [5.0, 4, 6, 7, 1, 1]}, lv.index)
    both = Rule("s", cut=0.2, stress_months=2, stress=("a", "b"))
    # a rises in February, March and May; b in March and April: both only in March.
    got = decisions(lv, both, 0.72, x)
    assert got["day"].iloc[0] == date(2020, 3, 1)
    assert got["shares"].tolist() == pytest.approx([0.72, 0.52, 0.72, 0.72, 0.72])
    one = replace(both, stress=("a",), stress_months=2)
    assert (decisions(lv, one, 0.72, x)["shares"] < 0.6).tolist() == [
        True,
        True,
        False,
        True,
        False,
    ]
    # With the trend as well: in February shares are above their average, in May too.
    joint = replace(one, trend_months=2)
    assert (decisions(lv, joint, 0.72, x)["shares"] < 0.6).tolist() == [False, True] + [False] * 3
    # Figures after a month change nothing before it, and months without figures are left out.
    y = x.copy()
    y.iloc[4:] = 99.0
    pd.testing.assert_frame_equal(decisions(lv, both, 0.72, y).iloc[:3], got.iloc[:3])
    assert len(decisions(lv, both, 0.72, x.iloc[:4])) == 3
    gap = x.copy()
    gap.iloc[1] = np.nan  # the average starts anew after a month without a figure
    assert decisions(lv, both, 0.72, gap)["day"].iloc[0] == date(2020, 5, 1)
    with pytest.raises(ValueError, match="no stress"):
        decisions(lv, both, 0.72)
    with pytest.raises(ValueError, match="months and series"):
        Rule("s", cut=0.2, stress_months=2)


def test_stress_plan_and_small_study() -> None:
    s = load_signals(REPO / "config/research/core-3-stress.yaml")
    assert [r.id for r in s.rules] == ["Risk-on/risk-off", "Trend and stress together"]
    assert s.held_average and len(s.episodes) == 7
    months = pd.period_range("2019-12", "2025-12", freq="M")
    rng = np.random.default_rng(2)
    x = pd.DataFrame(rng.normal(size=(len(months), 4)).cumsum(axis=0), months, columns=[*s.stress])
    s = replace(
        s, control={"A": 0.72, "C": 0.28}, shares=["A"], cash_block="B",
        bootstrap=replace(s.bootstrap, draws=100), sensitivities=s.sensitivities[:1],
        worst_window="extended", episodes=[("x", months[13], months[30])],
        windows=[Window("primary", "later", date(2022, 1, 3)),
                 Window("extended", "all", date(2021, 4, 1))],
    )  # fmt: skip
    t, _ = run_signals(s, _inputs(), "ctx", stress=x)
    assert "chosen_after_results" not in t
    r = t["results"].set_index(["window", "case"])["shares_average"]
    assert (
        t["adjustments"]["most_in_a_year"].max() <= 5 and r.loc[("extended", s.rules[0].id)] < 0.75
    )
    c = t["first_cuts"].set_index("case")
    first = t["signal_log"].query("case == 'Risk-on/risk-off' and shares < 0.7")["day"]
    inside = [d for d in first if date(2021, 1, 31) < d <= date(2022, 6, 30)]
    assert c.loc["Risk-on/risk-off", "first_cut"] == f"{inside[0]:%Y-%m}"


def test_later_prices_change_nothing_before() -> None:
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2015-01-01", "2020-12-31")
    a = pd.Series(np.cumprod(1 + rng.normal(0, 0.01, len(days))), days)
    b = a.copy()
    b[b.index >= "2018-05-01"] *= 0.5
    rule = replace(DIP, trend_months=10, cut=0.2, confirm_months=10)
    got = []
    for s in (a, b):
        d = decisions(month_ends({"A": _history("A", s)}, {"A": 1.0}), rule, 0.72)
        got.append(d[d["day"] <= date(2018, 5, 1)].reset_index(drop=True))
    pd.testing.assert_frame_equal(got[0], got[1])


def test_basket_is_put_back_every_month() -> None:
    days = pd.bdate_range("2020-01-01", "2020-03-31")
    a = _steps(("2020-01-01", 100.0), ("2020-02-10", 200.0), ("2020-03-10", 100.0), days=days)
    b = _steps(("2020-01-01", 100.0), days=days)
    hist = {"A": _history("A", a), "B": _history("B", b)}
    got = month_ends(hist, {"A": 0.36, "B": 0.36})
    assert got.tolist() == pytest.approx([1.0, 1.5, 1.125])
    # Three quarters in A, also when the weights do not add up to one.
    got = month_ends(hist, {"A": 0.54, "B": 0.18})
    assert got.tolist() == pytest.approx([1.0, 1.75, 1.75 * 0.625])


def test_limit_on_adjustments_and_january() -> None:
    days = [date(2020 + m // 12, m % 12 + 1, 1) for m in range(24)]
    flip = [0.72 if m % 2 else 0.52 for m in range(24)]  # wants a change every month
    wanted = pd.DataFrame({"day": days, "shares": flip})
    got = adjustments(wanted, 5)
    assert [d.month for d in got["day"]] == [1, 2, 3, 4, 5] * 2
    assert got["number"].max() == 5
    assert waited(wanted, got) == [date(y, m, 1) for y in (2020, 2021) for m in (6, 8, 10, 12)]
    still = adjustments(pd.DataFrame({"day": days, "shares": 0.72}), 5)
    assert still["day"].tolist() == [date(2020, 1, 1), date(2021, 1, 1)]
    # The sixth change waits: in June the share wanted in May is still held.
    assert got["shares"].iloc[4] == flip[4]


def test_trades_on_the_days_of_the_schedule_only() -> None:
    p = Portfolio("s", "", {"etf": {"A": 0.5, "B": 0.5}}, rebalance=RebalanceRule(Check.SCHEDULE))
    prices = {
        "A": _steps(("2024-01-01", 100.0), ("2024-02-15", 120.0)),
        "B": _steps(("2024-01-01", 100.0)),
    }
    plan = {
        date(2023, 6, 1): {"A": 0.6, "B": 0.4}, date(2024, 1, 1): {"A": 0.5, "B": 0.5},
        date(2024, 6, 1): {"A": 0.2, "B": 0.8}, date(2025, 1, 1): {"A": 0.2, "B": 0.8},
    }  # fmt: skip
    r = _run(prices, p, schedule=plan)
    # 1 June 2024 is a Saturday. 110,000 on the Friday: 20% is 22,000.
    assert r.rebalances == [date(2024, 6, 3), date(2025, 1, 1)]
    assert float(r.daily.loc["2024-06-03", "value_A GY Equity"]) == pytest.approx(22_000, abs=1)
    trades = r.ledger.journal[r.ledger.journal["kind"].isin(["buy", "sell"])]
    assert set(pd.to_datetime(trades["date"])) == {DAYS[0], pd.Timestamp("2024-06-03")}
    with pytest.raises(ValueError, match="needs a schedule"):
        _run(prices, p)
    with pytest.raises(ValueError, match="no threshold"):
        RebalanceRule(Check.SCHEDULE, threshold_abs=0.05)


def test_plan_matches_the_universe_and_refuses_mistakes() -> None:
    s = load_signals(PLAN)
    assert s.blocks <= {b.id for b in load_blocks(REPO / "config/universe/etf-blocks.yaml")}
    assert s.base == pytest.approx(0.72) and len(s.rules) == 4
    assert all(r.max_adjustments == 5 for r in s.rules)
    for shares, refuge in ((0.52, "cash"), (0.52, "bonds"), (0.72, "cash"), (0.87, "cash")):
        w = s.book(shares, refuge)
        assert sum(w.values()) == pytest.approx(1) and min(w.values()) >= 0
        assert w["EQ_GLOBAL"] + w["EQ_EMERGING"] == pytest.approx(shares)
    assert s.book(0.52)["FI_EUR_MONEY_MARKET"] == pytest.approx(0.20)
    assert s.book(0.52, "bonds")["FI_EUR_MONEY_MARKET"] == pytest.approx(0)
    assert s.book(0.87)["FI_EUR_GOVT"] == pytest.approx(0.13 * 20 / 28)
    with pytest.raises(ValueError, match="range"):
        replace(s, rules=[Rule("x", trend_months=10, cut=0.8)])
    with pytest.raises(ValueError, match="does nothing"):
        Rule("x")
    with pytest.raises(ValueError, match="needs a cut"):
        Rule("x", trend_months=10)


def test_outcome_needs_both_comparisons_and_every_period() -> None:
    s = load_signals(PLAN)
    good = {"verdict": "pass", "d_median_eur": 1.0, "d_max_drawdown": 0.04,
            "d_worst_years_low_12": 0.01}  # fmt: skip
    names = ["primary", "extended", "long"]
    d = pd.DataFrame([{"window": w, "versus": v, **good} for w in names
                      for v in (P0, AVERAGE, LEVEL)])  # fmt: skip
    level = d["versus"] == LEVEL
    assert outcome(s, d) == "candidate"
    d.loc[(d["window"] == "long") & (d["versus"] == P0), "d_median_eur"] = -1.0
    assert outcome(s, d) == "protects better"
    d.loc[level & (d["window"] != "long"), "d_worst_years_low_12"] = -1.0  # shown only
    assert outcome(s, d) == "protects better"
    assert outcome(s, d, matched=False).startswith("P0 stays; protection not judged")
    e = d.copy()
    e.loc[level & (e["window"] == "long"), "d_worst_years_low_12"] = -0.01
    assert outcome(s, e) == "P0 stays"
    d.loc[level & (d["window"] == "primary"), "d_max_drawdown"] = 0.029
    assert outcome(s, d) == "P0 stays"


def test_worst_years_by_hand() -> None:
    r = np.zeros(32)
    r[20] = np.log(0.8)  # 21 windows of 12 months; 12 of them hold the fall
    assert worst_years(r, 0.05) == pytest.approx(-0.2)  # the worst two
    assert worst_years(r, 1.0) == pytest.approx(-0.2 * 12 / 21)
    months = pd.period_range("2020-01", periods=32, freq="M")
    a, b = pd.Series(np.expm1(r), months), pd.Series(0.0, months)
    kw = {"share": 0.05, "draws": 200, "block": 12.0, "level": 0.9, "seed": 1}
    got = compare_worst_years(a, b, **kw)  # type: ignore[arg-type]
    assert got.point == pytest.approx(-0.2) and got.low < got.high <= 0
    same = compare_worst_years(a, a, **kw)  # type: ignore[arg-type]
    assert (same.low, same.high) == (0, 0)


def test_small_study(writer: tuple[RunStore, object]) -> None:
    s = load_signals(PLAN)
    s = replace(
        s, control={"A": 0.72, "C": 0.28}, shares=["A"], cash_block="B",
        bootstrap=replace(s.bootstrap, draws=200), sensitivities=s.sensitivities[4:6],
        worst_window="extended",
        windows=[Window("primary", "later", date(2022, 1, 3)),
                 Window("extended", "all", date(2021, 4, 1))],
    )  # fmt: skip
    t, starts = run_signals(s, _inputs(), "ctx")
    r = t["results"].set_index(["window", "case"])
    for w in ("primary", "extended"):
        for rule in s.rules:
            on = r.loc[(w, rule.id)]
            level, average = (r.loc[(w, f"{rule.id}: {k}")] for k in (LEVEL, AVERAGE))
            assert level["vol_monthly"] == pytest.approx(on["vol_monthly"], rel=0.05)
            assert average["shares_average"] == pytest.approx(on["shares_average"])
    fair = t["trials"][t["trials"]["used_in"].str.contains("held average")]
    assert len(fair) and len(t["chosen_after_results"]) == 8
    assert t["adjustments"]["most_in_a_year"].max() <= 5
    assert set(t["outcomes"]["case"]) == {x.id for x in s.rules}
    assert (t["same_volatility"]["gap"].abs() < 0.01).all()
    assert (t["adjustments"].query("case == 'Trend'")[["steps_at_start", "steps_bought"]] == 0).all(
        axis=None
    )
    assert t["trials"]["trial"].is_unique
    store, _ = writer
    with store.begin("study") as run:
        md = write_signals(s, t, starts, run, "synthetic")
        folder = run.publish({})
    assert (folder / "tables/signal_log.csv").is_file() and "Outcome under the rules" in md


def _small(**changes: object) -> SignalStudy:
    s = load_signals(REPO / "config/research/core-3-stress.yaml")
    return replace(
        s, control={"A": 0.72, "C": 0.28}, shares=["A"], cash_block="B",
        bootstrap=replace(s.bootstrap, draws=50), sensitivities=[], worst_window="primary",
        rules=[Rule("Trend", trend_months=3, cut=0.2)], episodes=[],
        windows=[Window("primary", "later", date(2022, 1, 3))], **changes,
    )  # type: ignore[arg-type] # fmt: skip


def test_mix_holds_the_average_weights() -> None:
    s = _small()
    run = Runner(s.blocks, s.windows, _inputs(), "ctx")
    want = {"A": 0.6, "C": 0.4}
    o = held_average(s, run, "primary", "x", want)
    assert module._held(s, run, o) == pytest.approx(want, abs=1e-4)
    plain = run.run("fixed mix", "primary", module._fixed(s, "plain", want))
    assert abs(module._held(s, run, plain)["A"] - 0.6) > 1e-3  # so the search was needed


def test_volatility_match_is_checked_and_switch_of_the_mix(monkeypatch: pytest.MonkeyPatch) -> None:
    t, _ = run_signals(_small(), _inputs(), "ctx")
    assert t["same_volatility"]["passed"].all() and "chosen_after_results" not in t
    before, _ = run_signals(_small(held_average=False), _inputs(), "ctx")
    a, b = (x["results"].set_index("case").loc[f"Trend: {AVERAGE}", "cagr"] for x in (t, before))
    assert "chosen_after_results" in before and a != b
    monkeypatch.setattr(module, "VOL_GAP", -1.0)
    t, _ = run_signals(_small(), _inputs(), "ctx")
    assert not t["same_volatility"]["passed"].any()
    assert "protection not judged" in t["outcomes"]["outcome"].iloc[0]


def test_judged_rule_needs_a_signal_at_the_start() -> None:
    months = pd.period_range("2022-06", "2025-12", freq="M")
    x = pd.DataFrame({"a": np.arange(len(months), dtype=float)}, months)
    rule = Rule("s", cut=0.2, stress_months=2, stress=("a",))
    s = replace(_small(stress={"a": "A Index"}), rules=[rule])
    with pytest.raises(ValueError, match="no signal at the start"):
        run_signals(s, _inputs(), "ctx", stress=x)
    s = replace(s, rules=[Rule("Trend", trend_months=3, cut=0.2)], sensitivities=[rule])
    t, _ = run_signals(s, _inputs(), "ctx", stress=x)
    assert set(t["adjustments"]["case"]) == {"Trend"}


def test_stress_takes_month_ends_and_starts_anew_after_a_gap(tmp_path: Path) -> None:
    rows = "ID,DATE,VALUE\nX,2020-01-31,1\nX,2020-01-15,9\nX,2020-02-27,2\nY,2020-01-31,5\n"
    with zipfile.ZipFile(tmp_path / "d.zip", "w") as z:
        z.writestr("1_stress.csv", rows)
    got = read_stress(tmp_path / "d.zip", {"x": "X", "y": "Y"})
    assert got["x"].tolist() == [1, 2] and got["y"].iloc[0] == 5 and np.isnan(got["y"].iloc[1])
    x = pd.DataFrame(
        {"a": [1.0, 2, np.nan, 3, 4, 3]}, pd.period_range("2020-01", periods=6, freq="M")
    )
    rule = Rule("s", cut=0.2, stress_months=2, stress=("a",))
    alarm = in_stress(x, rule)
    assert alarm.tolist() == [True, False] and str(alarm.index[0]) == "2020-05"


def test_first_cut_of_each_fall() -> None:
    lv = _levels(100, 90, 120, 108, 96, 84, 90)
    fall = [("f", pd.Period("2020-03", "M"), pd.Period("2020-07", "M"))]
    s = replace(_small(), episodes=fall)

    def log(*cuts: tuple[int, float]) -> pd.DataFrame:
        return pd.DataFrame([{"case": "r", "day": date(2020, m, 1), "shares": w} for m, w in cuts])

    # The trade of 1 May has seen April: 10% below March. The cut of March itself is an older one.
    r = first_cuts(s, lv, log((1, 0.72), (5, 0.52), (6, 0.52))).iloc[0]
    assert (r["first_cut"], r["cut_already"]) == ("2020-05", False)
    assert r["down_at_cut"] == pytest.approx(-0.1) and r["deepest"] == pytest.approx(-0.3)
    r = first_cuts(s, lv, log((3, 0.52), (4, 0.72), (6, 0.52))).iloc[0]
    assert (r["first_cut"], r["cut_already"]) == ("", True) and np.isnan(r["down_at_cut"])
    r = first_cuts(s, lv, log((1, 0.72), (8, 0.52))).iloc[0]
    assert r["first_cut"] == ""
