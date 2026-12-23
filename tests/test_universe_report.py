"""Step 5.4a universe report: gate checks, suspect prices and the written files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rpp.universe.etf.build import BlockHistory, UniverseData, proxy_fit
from rpp.universe.etf.registry import Block, Candidate, Extra, Layer
from rpp.universe.etf.report import (
    build_report,
    gate_checks,
    join_jumps,
    suspect_days,
    write_report,
)
from rpp.universe.etf.watch import monthly_returns, watch_table

DAYS = pd.bdate_range("2005-01-03", "2025-12-31")


def _px(sid: str, fld: str, v: np.ndarray, ccy: str | None, days: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"id": sid, "field": fld, "value_date": days, "value": v, "currency": ccy})


def _data() -> UniverseData:
    rng = np.random.default_rng(7)
    idx = 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, len(DAYS)))
    fd = DAYS[DAYS >= "2012-01-02"]
    fund = idx[DAYS.get_indexer(fd)] / idx[DAYS.get_loc(fd[0])] * 50
    hold = pd.DataFrame(
        {
            "fund": ["EUNL GY Equity"] * 2 + ["XDWD GY Equity"] * 2,
            "as_of_date": pd.Timestamp("2024-12-31"),
            "security": ["A US Equity", "B US Equity"] * 2,
            "position_type": "",
            "weight": [0.6, 0.4, 0.58, 0.42],
        }
    )
    prices = pd.concat(
        [
            _px("IDX Index", "px_last", idx, "EUR", DAYS),
            _px("EUNL GY Equity", "px_last", fund, "EUR", fd),
            _px("EUNL GY Equity", "tot_return_index_gross_dvds", fund, "EUR", fd),
        ]
    )
    ref = pd.DataFrame(
        [("EUNL GY Equity", "fund_expense_ratio", "0.2")], columns=["id", "field", "value"]
    )
    return UniverseData(prices, ref, pd.DataFrame(), hold)


BLOCKS = [
    Block(id="EQ", group="equity", label="", index=Layer("IDX Index"), us_etf=None,
          ucits=(Candidate("IE00B4L5Y983", "EUNL GY Equity"),
                 Candidate("IE00BJ0KDQ92", "XDWD GY Equity")))
]  # fmt: skip


def test_report_passes_the_gate_and_writes_its_files(tmp_path: Path) -> None:
    rep = build_report(BLOCKS, _data(), pd.Timestamp("2025-12-31"))
    assert rep.passed, rep.gate
    assert rep.histories["EQ"].listing == "EUNL GY Equity"  # XDWD has no data: first candidate
    assert rep.overlap.loc["EUNL GY Equity", "XDWD GY Equity"] == pytest.approx(0.98)
    out = tmp_path / "rep"
    path = write_report(rep, out, pd.Timestamp("2025-12-31"), "test")
    assert "**Gate: PASS**" in path.read_text(encoding="utf-8")
    names = {"scores.csv", "overlap.csv", "block_histories_summary.csv",
             "block_histories_levels.csv", "gate_checks.csv", "universe_report.md"}  # fmt: skip
    assert {p.name for p in out.iterdir()} == names
    with pytest.raises(FileExistsError):
        write_report(rep, out, pd.Timestamp("2025-12-31"), "test")


def test_gate_fails_on_a_join_jump_a_late_start_and_missing_overlap() -> None:
    days = pd.bdate_range("2010-01-01", periods=200)
    ret = pd.Series(0.001, index=days)
    ret.iloc[0] = np.nan
    ret.iloc[150] = 0.05  # the join day jumps
    layer = ["index"] * 150 + ["ucits"] * 50
    s = pd.DataFrame({"ret": ret, "layer": layer, "level": (1 + ret.fillna(0)).cumprod()})
    joins = pd.DataFrame({"from": ["index"], "to": ["ucits"]}, index=[days[150]])
    h = BlockHistory("EQ", "X", s, {}, joins)
    assert join_jumps(h) == [f"{days[150].date()} +5.00%"]
    g = gate_checks({"EQ": h}, pd.DataFrame()).set_index("check")["result"]  # no groups
    assert not g["EQ: no jump at a join"]
    assert not g["EQ: starts by 2005-03-01"]
    assert g["EQ: one layer per day"]
    assert not g.filter(like="overlap").any()


def test_gate_fails_when_a_proxy_does_not_track_the_fund() -> None:
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2005-01-03", "2012-12-31")
    idx = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, len(days))), index=days)
    other = pd.Series(50 * np.cumprod(1 + rng.normal(0, 0.01, len(days))), index=days)
    fund = other[other.index >= "2009-01-02"]  # the fund follows something else
    corr, te = proxy_fit(idx, fund)
    assert abs(corr) < 0.3 and te > 0.15
    assert proxy_fit(idx, idx[idx.index >= "2009-01-02"] * 2)[0] == pytest.approx(1.0)
    s = pd.DataFrame({"ret": idx.pct_change(), "layer": "index", "level": idx / idx.iloc[0]})
    h = BlockHistory("EQ", "X", s, {"index": 0.0}, pd.DataFrame(columns=["from", "to"]),
                     fit={"index": (corr, te)})  # fmt: skip
    gate = gate_checks({"EQ": h}, pd.DataFrame(), {"EQ": "equity"}).set_index("check")
    assert not gate.loc["EQ: index TE vs fund <= 2.5%/y", "result"]
    assert gate.loc["EQ: index TE vs fund <= 2.5%/y", "severity"] == "fail"
    assert gate.loc["EQ: index weekly corr >= 0.8", "severity"] == "warn"
    # A block's own index budget (D5-12) replaces the one for its proxy type, and is shown.
    own = gate_checks({"EQ": h}, pd.DataFrame(), {"EQ": "equity"}, {"EQ": 0.40})
    row = own.set_index("check").loc["EQ: index TE vs fund <= 40.0%/y"]
    assert row["result"] and "budget set for this block" in row["detail"]


def test_gate_lists_blocks_that_are_late_or_sparse_from_2000() -> None:
    def row(days: pd.DatetimeIndex, flat_to: str = "1999-12-01") -> pd.Series:
        flat = days[(days <= flat_to) & ~days.is_month_end]
        s = pd.DataFrame({"ret": 0.001, "layer": "index", "level": 1.0}, index=days)
        h = BlockHistory("EQ", "X", s, {"index": 0.005}, pd.DataFrame(columns=["from", "to"]),
                         repeated=flat)  # fmt: skip
        return gate_checks({"EQ": h}, pd.DataFrame()).set_index("check").filter(
            like="daily from 2000", axis=0).iloc[0]  # fmt: skip

    full = pd.bdate_range("1999-12-01", "2010-12-31")
    assert row(full)["result"] and row(full)["severity"] == "warn"
    assert "starts 2005-02-18" in row(full[full >= "2005-02-18"])["detail"]
    monthly = pd.date_range("1999-12-31", "2007-09-30", freq="ME").union(full[full >= "2007-10-01"])
    r = row(monthly)
    assert not r["result"] and "no new price for over 10 days until 2007-09-30" in r["detail"]
    # A month-end level repeated on every day is monthly data too.
    assert "until 2000-06-30" in row(full, flat_to="2000-06-29")["detail"]


def test_suspect_days_are_large_moves_reversed_next_day() -> None:
    r = pd.Series(np.tile([0.001, -0.001], 50), index=pd.bdate_range("2020-01-01", periods=100))
    r.iloc[70], r.iloc[71] = 0.03, -0.029  # bad print, reversed
    r.iloc[80] = 0.03  # big move, not reversed
    r.iloc[90], r.iloc[91] = 0.005, -0.005  # reversed but under the 1% floor
    assert list(suspect_days(r).index) == [r.index[70]]


def test_a_chosen_implementation_fund_outranks_the_score() -> None:
    from dataclasses import replace

    pinned = [replace(BLOCKS[0], implementation="XDWD GY Equity")]
    h = build_report(pinned, _data(), pd.Timestamp("2025-12-31")).histories["EQ"]
    assert h.listing == "XDWD GY Equity"  # no prices in this fixture: index layer only
    assert set(h.series["layer"]) == {"index"}
    rep = build_report(BLOCKS, _data(), pd.Timestamp("2025-12-31"))
    assert rep.histories["EQ"].listing == "EUNL GY Equity"


def test_watch_table_hedges_usd_research_and_shows_when_a_fund_has_enough_history() -> None:
    months = pd.date_range("2022-12-31", "2025-12-31", freq="ME")
    days = pd.date_range("2022-12-31", "2025-12-31", freq="D")
    n = np.arange(len(months))
    clo = 100 * 1.004**n  # +0.4% a month
    loans = 50 * np.cumprod(np.where(n % 2, 1.02, 0.99))
    young = months[months >= "2024-06-30"]
    prices = pd.concat(
        [
            _px("OLD GY Equity", "fund_net_asset_val", clo, "EUR", months),
            _px("NEW GY Equity", "fund_net_asset_val", clo[-len(young):], "EUR", young),
            _px("LOAN Index", "px_last", loans, "USD", months),
            _px("ESTRON Index", "px_last", np.full(len(days), 2.0), "EUR", days),
            _px("FEDL01 Index", "px_last", np.full(len(days), 5.0), "USD", days),
        ]
    )  # fmt: skip
    ref = pd.DataFrame(
        [("OLD GY Equity", "fund_expense_ratio", "0.25")], columns=["id", "field", "value"]
    )
    data = UniverseData(prices, ref, pd.DataFrame(), pd.DataFrame())
    extras = [
        Extra("OLD GY Equity", "watch", "clo", "etf_listing", isin="IE000Y2JPPS4"),
        Extra("NEW GY Equity", "watch", "clo", "etf_listing", isin="LU2941599081"),
        Extra("LOAN Index", "research", "loans", "index"),
        Extra("NONE US Equity", "research", "loans", "etf_listing"),
    ]
    block = pd.Series(loans, index=months)
    t = watch_table(extras, data, {"FI_EUR_GOVT": block}, months[-1]).set_index("id")
    assert t.loc["OLD GY Equity", "cagr"] == pytest.approx(1.004**12 - 1)
    assert t.loc["OLD GY Equity", "ter"] == pytest.approx(0.0025)
    assert t.loc["OLD GY Equity", "status"] == "enough history: review for a block"
    assert t.loc["NEW GY Equity", "status"] == "under 3 years"
    # Hedged to EUR: about 3 points a year of rate difference comes off the USD return.
    usd = (loans[-1] / loans[0]) ** (1 / 3) - 1
    assert (1 + t.loc["LOAN Index", "cagr"]) / (1 + usd) == pytest.approx(1.0205 / 1.052, abs=5e-4)
    assert t.loc["LOAN Index", "corr_FI_EUR_GOVT"] == pytest.approx(1.0, abs=1e-3)
    assert t.loc["LOAN Index", "status"] == "research only"
    assert t.loc["NONE US Equity", "basis"].startswith("no data")


def test_an_unfinished_month_is_left_out() -> None:
    s = pd.Series([100.0, 101.0, 90.0], pd.to_datetime(["2025-10-31", "2025-11-28", "2025-12-22"]))
    assert list(monthly_returns(s, pd.Timestamp("2025-12-22")).index.astype(str)) == ["2025-11"]
