"""Step 5.4a candidate metrics, scores and overlap on a small hand-made market."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from rpp.universe.etf.build import (
    UniverseData,
    block_history,
    candidate_metrics,
    holdings_overlap,
    qualify_from,
    score_candidates,
)
from rpp.universe.etf.registry import Block, Candidate, Layer

DAYS = pd.bdate_range("2020-01-01", "2025-12-31")
AS_OF = pd.Timestamp("2025-12-31")


def _px(
    sid: str, fld: str, values: np.ndarray | float, ccy: str | None, days: pd.DatetimeIndex = DAYS
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": sid,
            "field": fld,
            "value_date": days,
            "value": np.broadcast_to(values, len(days)),
            "currency": ccy,
        }
    )


def _data(holdings: pd.DataFrame | None = None) -> UniverseData:
    t = np.arange(len(DAYS)) / 252.0
    idx_usd = 100 * np.exp(0.08 * t)  # index in USD
    fx = 1.10 * np.exp(0.01 * t)  # EURUSD: USD per EUR, so the index earns 7%/y in EUR
    fund_a = 50 * np.exp(0.068 * t)  # EUR fund lagging the EUR index by ~0.2%/y
    prices = pd.concat(
        [
            _px("IDX Index", "px_last", idx_usd, None),
            _px("EURUSD Curncy", "px_last", fx, "USD"),
            _px("A GY Equity", "px_last", fund_a, "EUR"),
            _px("A GY Equity", "tot_return_index_gross_dvds", fund_a, "EUR"),
            _px("A GY Equity", "px_bid", fund_a * 0.9995, "EUR"),
            _px("A GY Equity", "px_ask", fund_a * 1.0005, "EUR"),
            _px("A GY Equity", "fund_total_assets", 2e9, "EUR"),
            # B: two years of history only, quoted in USD, AUM in JPY
            _px("B LN Equity", "px_last", 10.0, "USD", DAYS[-500:]),
            _px("B LN Equity", "tot_return_index_gross_dvds", 10.0, "USD", DAYS[-500:]),
            _px("B LN Equity", "fund_total_assets", 1e12, "JPY", DAYS[-500:]),
        ]
    )
    ref = pd.DataFrame(
        [
            ("IDX Index", "crncy", "USD"),
            ("A GY Equity", "fund_expense_ratio", "0.2"),
            ("A GY Equity", "fund_euro_direct_ucits", "Yes"),
            ("B LN Equity", "fund_expense_ratio", "0.1"),
            ("B LN Equity", "fund_euro_direct_ucits", "Yes"),
        ],
        columns=["id", "field", "value"],
    )
    divs = pd.DataFrame({"id": ["B LN Equity"], "ex_date": [pd.Timestamp("2025-06-02")]})
    return UniverseData(prices, ref, divs, holdings if holdings is not None else pd.DataFrame())


BLOCK = Block(
    id="EQ", group="equity", label="", index=Layer("IDX Index"), us_etf=None,
    ucits=(Candidate("IE0000000001", "A GY Equity"), Candidate("IE0000000002", "B LN Equity")),
)  # fmt: skip


def test_metrics_convert_to_eur_and_follow_the_stated_conventions() -> None:
    m = candidate_metrics([BLOCK], _data(), AS_OF).set_index("listing")
    a, b = m.loc["A GY Equity"], m.loc["B LN Equity"]
    # A: 6.8% vs the index's 7% in EUR (8% USD less 1% EUR appreciation, continuously compounded)
    expected = np.exp(0.068) - np.exp(0.07)
    assert a["tracking_difference_3y"] == pytest.approx(expected, abs=2e-4)
    assert a["ter"] == pytest.approx(0.002) and a["aum_eur"] == 2e9 and a["accumulating"] == 1.0
    assert a["spread_bps"] == pytest.approx(10.0, rel=1e-6) and a["ucits"] and a["kid"]
    assert a["history_years"] == pytest.approx(6.0, abs=0.01)
    # B: under 3 years with the index, JPY AUM not converted, a dividend in the last 3 years
    assert np.isnan(b["tracking_difference_3y"]) and np.isnan(b["aum_eur"])
    assert b["accumulating"] == 0.0 and "JPY" in b["notes"] and "under 3y" in b["notes"]


def test_scores_rank_eligible_funds_and_explain_failures() -> None:
    s = score_candidates([BLOCK], _data(), AS_OF).set_index("listing")
    assert s.loc["A GY Equity", "eligible"] and s.loc["A GY Equity", "rank"] == 1
    reasons = s.loc["B LN Equity", "fail_reasons"]
    assert reasons == "AUM unknown; history 1.9y < 3y"


def test_index_layer_currency_overrides_bloomberg() -> None:
    blk = Block(
        id="G", group="real_assets", label="", index=Layer("IDX Index", currency="XAU"),
        us_etf=None, ucits=(Candidate("IE0000000001", "A GY Equity"),),
    )  # fmt: skip
    m = candidate_metrics([blk], _data(), AS_OF)
    assert "index currency XAU not convertible" in m.loc[0, "notes"]


def test_overlap_uses_latest_snapshot_with_usable_weights() -> None:
    def snap(fund: str, d: str, w: list[float]) -> pd.DataFrame:
        secs = ["X US Equity", "Y US Equity", "EUR Curncy"]
        return pd.DataFrame(
            {"fund": fund, "as_of_date": pd.Timestamp(d), "security": secs, "weight": w}
        )

    h = pd.concat(
        [
            snap("A GY Equity", "2024-12-31", [0.5, 0.4, 0.1]),
            snap("B LN Equity", "2024-12-31", [0.2, 0.8, 0.0]),
            snap("A GY Equity", "2025-12-31", [0.6, 0.3, 0.1]),
            snap("B LN Equity", "2025-12-31", [0.0, 0.0, 0.0]),  # weights missing (seen for XMJP)
        ]
    )
    m, d = holdings_overlap(_data(h), ["A GY Equity", "B LN Equity"], AS_OF)
    assert d == pd.Timestamp("2024-12-31")
    # cash line dropped, weights renormalised: A = (5/9, 4/9), B = (0.2, 0.8)
    assert m.loc["A GY Equity", "B LN Equity"] == pytest.approx(0.2 + 4 / 9)


TR = "tot_return_index_gross_dvds"
NAV = "fund_net_asset_val"


def _hist_data() -> UniverseData:
    """Index from 2020 (USD), US ETF from 2021 (USD), UCITS from 2023 (EUR) after an early
    sparse listing in 2022 and a 2022 stretch quoted in USD."""
    t = np.arange(len(DAYS)) / 252.0
    idx = 100 * np.exp(0.08 * t)
    fx = 1.10 * np.exp(0.01 * t)
    etf_days = DAYS[DAYS >= "2021-01-01"]
    ucits_days = DAYS[DAYS >= "2023-01-02"]
    sparse = DAYS[(DAYS >= "2022-03-01") & (DAYS < "2022-12-01")][::15]  # a price every 3 weeks
    pos = DAYS.get_indexer
    etf = 30 * np.exp(0.079 * t[pos(etf_days)])  # USD, 0.1%/y below the index
    ucits_eur = 50 * np.exp(0.068 * t[pos(ucits_days)])  # EUR, ~0.2%/y below the EUR index
    prices = pd.concat(
        [
            _px("IDX Index", "px_last", idx, None),
            _px("EURUSD Curncy", "px_last", fx, "USD"),
            _px("ETF US Equity", "px_last", etf, "USD", etf_days),
            _px("ETF US Equity", "tot_return_index_gross_dvds", etf, "USD", etf_days),
            _px("A GY Equity", "px_last", 999.0, "USD", sparse),  # old USD quotes: dropped
            _px("A GY Equity", "tot_return_index_gross_dvds", 999.0, None, sparse),
            _px("A GY Equity", "px_last", ucits_eur, "EUR", ucits_days),
            _px("A GY Equity", "tot_return_index_gross_dvds", ucits_eur, None, ucits_days),
            _px("A GY Equity", NAV, ucits_eur, "EUR", ucits_days),
        ]
    )
    ref = pd.DataFrame([("IDX Index", "crncy", "USD")], columns=["id", "field", "value"])
    return UniverseData(prices, ref, pd.DataFrame(), pd.DataFrame())


def test_block_history_splices_index_us_etf_ucits_in_eur() -> None:
    block = Block(
        id="EQ", group="equity", label="", index=Layer("IDX Index"),
        us_etf=Layer("ETF US Equity"), ucits=(Candidate("IE0000000001", "A GY Equity"),),
    )  # fmt: skip
    h = block_history(block, _hist_data(), AS_OF)
    s = h.series
    assert h.listing == "A GY Equity"
    assert s.index[0] == DAYS[0] and s.index[-1] == AS_OF
    assert list(h.joins["to"]) == ["us_etf", "ucits"]
    # A join is dated on the higher layer's first return, the day after the handover day.
    assert h.joins.index[0] == pd.Timestamp("2021-01-04")
    # NAV from 2023-01-02; qualifies after 52 weeks and three month-ends (D5-05).
    assert h.joins.index[1] == pd.Timestamp("2024-03-04")
    assert any("quoted in USD dropped" in n for n in h.notes)
    assert any("ucits: NAV from 2023-01-02, qualifies from 2024-03-01 against index" in n
               for n in h.notes)  # fmt: skip
    # Proxies are adjusted to the UCITS fund: everything grows at the UCITS fund's EUR rate.
    yrs = len(s) / 252.0
    assert s["level"].iloc[-1] ** (1 / yrs) == pytest.approx(np.exp(0.068), abs=2e-4)
    assert h.adjustments["index"] == pytest.approx(1 - np.exp(0.068 - 0.07), abs=2e-4)
    assert s["ret"].dropna().abs().max() < 0.01  # no jump at either join


def test_block_history_uses_the_cash_index_for_a_rate_block_and_skips_sparse_listings() -> None:
    days = pd.bdate_range("2019-01-01", "2021-12-31")
    rate = pd.concat(
        [
            _px("EONIA Index", "px_last", -0.4, None, days[days <= "2019-09-30"]),
            _px("ESTRON Index", "px_last", -0.5, None, days[days >= "2019-10-01"]),
            _px("MM GY Equity", NAV, 100.0, "EUR", days[:3]),  # sparse early NAVs
            _px("MM GY Equity", NAV, 99.0, "EUR", days[days >= "2020-01-02"]),
        ]
    )  # fmt: skip
    block = Block(
        id="MM", group="fixed_income", label="", index=Layer("ESTRON Index"), us_etf=None,
        ucits=(Candidate("LU0000000001", "MM GY Equity"),),
    )  # fmt: skip
    h = block_history(block, UniverseData(rate, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
                      pd.Timestamp("2021-12-31"))  # fmt: skip
    # NAV from 2020-01-02 (after its gap); 52 weeks, then Dec 2020, Jan and Feb 2021 pass.
    assert h.joins.index[0] == pd.Timestamp("2021-03-02")  # first UCITS return after handover
    assert any("ucits: NAV from 2020-01-02 (after its last gap), qualifies from 2021-03-01"
               in n for n in h.notes)  # fmt: skip
    s = h.series[h.series.index < "2021-03-01"]
    assert (s["layer"] == "index").all()
    # The cash index accrues the negative rates, and its adjustment to the flat fund offsets them.
    assert h.adjustments["index"] == pytest.approx(-0.5 / 100 * 365 / 360, abs=2e-4)
    # EONIA at -0.4% leaves +0.1%/y after that adjustment: a few millionths a day, no jumps.
    assert s["ret"].dropna().abs().max() < 1e-5


def _nav_first_data(noisy_closes: bool = True) -> UniverseData:
    """A fund whose exchange closes start in 2008 and are noisy until 2011, with a NAV from
    2010-01-04, distributing 1.0 per share on 2012-06-01; its own benchmark differs from the
    block index by a little noise."""
    days = pd.bdate_range("2005-01-03", "2014-12-31")
    rng = np.random.default_rng(11)
    r = rng.normal(0.0002, 0.002, len(days))
    own = pd.Series(100 * np.cumprod(1 + r), index=days)  # the fund's benchmark
    block_ix = own * np.cumprod(1 + rng.normal(0, 0.0003, len(days)))
    tr = own * 0.5  # the fund's total return (no fee, for simplicity)
    div_day = pd.Timestamp("2012-06-01")
    nav = tr.copy()  # 1.0 paid on the ex-date: NAV drops by it, then grows like the TR
    after = nav.index >= div_day
    nav[after] = tr[after] * (tr[div_day] - 1.0) / tr[div_day]
    closes = tr[tr.index >= "2008-01-02"].copy()
    if noisy_closes:
        bad = closes.index[(closes.index < "2011-01-01")][::40]
        closes[bad] *= 0.96  # one-day bad prints
    nav = nav[nav.index >= "2010-01-04"]
    prices = pd.concat(
        [
            _px("OWN Index", "px_last", own.to_numpy(), "EUR", days),
            _px("BLK Index", "px_last", block_ix.to_numpy(), "EUR", days),
            _px("F GY Equity", "px_last", closes.to_numpy(), "EUR", closes.index),
            _px("F GY Equity", TR, closes.to_numpy(), "EUR", closes.index),
            _px("F GY Equity", NAV, nav.to_numpy(), "EUR", nav.index),
        ]
    )
    divs = pd.DataFrame(
        {"id": ["F GY Equity"], "ex_date": [div_day], "amount": [1.0], "currency": ["EUR"]}
    )
    return UniverseData(prices, pd.DataFrame(), divs, pd.DataFrame())


NAV_BLOCK = Block(
    id="GOV", group="fixed_income", label="", index=Layer("BLK Index"), us_etf=None,
    ucits=(Candidate("LU0000000009", "F GY Equity", benchmark="OWN Index"),),
)  # fmt: skip


def test_nav_first_reinvests_dividends_and_uses_the_funds_own_benchmark() -> None:
    data = _nav_first_data()
    nav_tr, note = data.fund_nav_tr_eur("F GY Equity")
    assert note == ""
    own = data.series("OWN Index", "px_last")
    ratio = (nav_tr / own.reindex(nav_tr.index)).dropna()
    assert ratio.max() / ratio.min() == pytest.approx(1.0, abs=1e-9)  # dividend reinvested
    h = block_history(NAV_BLOCK, data, pd.Timestamp("2014-12-31"))
    assert any("fund benchmark OWN Index" in n and "basis vs block index BLK Index" in n
               for n in h.notes)  # fmt: skip
    assert h.basis is not None and h.basis[0] > 0.95
    # Noisy closes before the NAV never qualify: index -> NAV, no close layer.
    assert set(h.series["layer"]) == {"index", "ucits"}
    assert h.joins.index[0] == pd.Timestamp("2011-03-02")  # NAV qualifies from 2011-03-01
    assert h.adjustments["index"] == pytest.approx(0.0, abs=1e-9)
    assert any("closes never qualify" in n for n in h.notes)


def test_clean_closes_before_the_nav_qualify_only_after_a_year_and_three_month_ends() -> None:
    h = block_history(NAV_BLOCK, _nav_first_data(noisy_closes=False), pd.Timestamp("2014-12-31"))
    assert list(h.joins["to"]) == ["ucits_close", "ucits"]
    # 52 weeks from 2008-01-04 (first weekly return), then 3 passing month-ends in a row:
    # Dec 2008, Jan and Feb 2009; used from the next day, never back-dated.
    assert h.joins.index[0] == pd.Timestamp("2009-03-03")


def test_qualify_from_refuses_flagged_or_short_windows() -> None:
    days = pd.bdate_range("2010-01-01", "2012-12-31")
    ref = pd.Series(np.cumprod(1 + np.random.default_rng(2).normal(0, 0.003, len(days))), days)
    # First full 52-week window at end-2010, then Jan and Feb 2011: used from 2011-03-01.
    assert qualify_from(ref * 2, ref, 0.02)[0] == pd.Timestamp("2011-03-01")
    assert qualify_from(ref[:200] * 2, ref, 0.02)[0] is None  # under 50 weeks
    noisy = ref * np.exp(np.random.default_rng(5).normal(0, 0.005, len(days)))
    assert qualify_from(noisy, ref, 0.01)[0] is None  # tracking error over budget
    assert qualify_from(noisy, ref, 0.10)[0] is not None


def test_block_index_covers_the_time_before_the_fund_benchmark_starts() -> None:
    """D5-09 (TENGDNU from 2006-07-31): block index returns before, the benchmark after."""
    base = _nav_first_data()
    p = base.prices
    late = p[~((p["id"] == "OWN Index") & (p["value_date"] < pd.Timestamp("2006-07-31")))]
    data = UniverseData(late, pd.DataFrame(), base.dividends, pd.DataFrame())
    h = block_history(NAV_BLOCK, data, pd.Timestamp("2014-12-31"))
    assert h.series.index[0] == pd.Timestamp("2005-01-03")
    assert any("block index BLK Index before 2006-07-31" in n for n in h.notes)
    blk = data.series("BLK Index", "px_last")
    ix = h.series[(h.series["layer"] == "index") & (h.series.index <= "2006-07-31")]["ret"]
    expect = blk.pct_change().reindex(ix.index)
    assert np.allclose(ix.dropna(), expect.reindex(ix.dropna().index))
    assert h.basis is not None and h.basis[0] > 0.95  # measured from 2006-07-31 only


def test_early_index_joins_on_the_first_shared_day_or_is_left_out_with_a_note() -> None:
    days = pd.bdate_range("2000-01-03", "2006-12-29")
    lvl = pd.Series(100 * 1.0002 ** np.arange(len(days)), index=days)
    lvl[lvl.index >= "2004-12-31"] *= 1.01  # a move on the main index's first day
    main = lvl[lvl.index >= "2004-12-31"]
    block = Block(
        id="T", group="fixed_income", label="", index=Layer("MAIN Index", currency="EUR"),
        us_etf=None, ucits=(), early_index=Layer("OLD Index", currency="EUR"),
    )  # fmt: skip

    def run(hole_to: str | None) -> tuple[pd.DataFrame, list[str]]:
        old = lvl * 3
        if hole_to:
            old = old[(old.index < "2004-12-31") | (old.index > hole_to)]
        px = pd.concat([_px("MAIN Index", "px_last", main.to_numpy(), None, main.index),
                        _px("OLD Index", "px_last", old.to_numpy(), None, old.index)])  # fmt: skip
        e = pd.DataFrame()
        h = block_history(block, UniverseData(px, e, e, e), pd.Timestamp("2006-12-29"))
        return h.series, h.notes

    for hole in (None, "2004-12-31"):  # with and without a shared price on the first day
        s, notes = run(hole)
        assert s.index[0] == days[0]
        assert any("OLD Index before" in n for n in notes)
        # No return is lost or doubled: the total growth is that of the full index.
        assert s["level"].iloc[-1] == pytest.approx(lvl.iloc[-1] / lvl.iloc[0])
    s, notes = run("2005-01-31")
    assert s.index[0] == pd.Timestamp("2004-12-31")
    assert any("its earlier history is not used" in n for n in notes)


def test_hedged_block_gets_the_synthetic_carry() -> None:
    """USD index flat, EUR 1% and USD 5% (ACT/360): the hedged history loses about 4% a year,
    and EURUSD does not enter."""
    days = pd.bdate_range("2005-01-03", "2008-12-31")
    px = pd.concat(
        [
            _px("UST Index", "px_last", 100.0, "USD", days),
            _px("EURUSD Curncy", "px_last", np.linspace(1.2, 1.6, len(days)), "USD", days),
            _px("EONIA Index", "px_last", 1.0, None, days),
            _px("FEDL01 Index", "px_last", 5.0, None, days),
        ]
    )
    block = Block(
        id="H", group="fixed_income", label="", index=Layer("UST Index"), us_etf=None,
        ucits=(), hedged_to="EUR",
    )  # fmt: skip
    e = pd.DataFrame()
    h = block_history(block, UniverseData(px, e, e, e), days[-1])
    n = np.diff(days).astype("timedelta64[D]").astype(float)
    expect = np.prod((1 + 0.01 * n / 360) / (1 + 0.05 * n / 360))
    assert h.series["level"].iloc[-1] == pytest.approx(expect)
    assert any("SYNTHETIC hedge" in x for x in h.notes)
    # Without the US rate the index stays in USD, and the note says so.
    h = block_history(block, UniverseData(px[px["id"] != "FEDL01 Index"], e, e, e), days[-1])
    assert h.series["level"].iloc[-1] == pytest.approx(1.0)
    assert any("hedge carry not modelled" in x for x in h.notes)


def test_a_bad_nav_print_delays_qualification_unless_cleared() -> None:
    """Review M1 (SXRM 2010): a +8% NAV print undone the next day, absent from the proxy."""
    days = pd.bdate_range("2009-01-01", "2012-12-31")
    ref = pd.Series(np.cumprod(1 + np.random.default_rng(2).normal(0, 0.003, len(days))), days)
    nav = ref * 2
    bad = pd.Timestamp("2010-02-08")
    nav[bad] *= 1.08
    q, flags = qualify_from(nav, ref, 0.10)
    assert list(flags.index) == [bad] and flags[bad] == pytest.approx(0.08, abs=0.01)
    # The flag blocks every trailing year that holds it: first clean window ends 2011-02-28,
    # then March and April 2011 pass.
    assert q == pd.Timestamp("2011-05-02")
    q_clear, flags_clear = qualify_from(nav, ref, 0.10, cleared={bad})
    assert flags_clear.empty and q_clear == pd.Timestamp("2010-03-01")


def test_a_real_crash_day_moving_fund_and_proxy_is_not_flagged() -> None:
    days = pd.bdate_range("2019-01-01", "2021-12-31")
    rets = np.random.default_rng(3).normal(0, 0.003, len(days))
    crash = days.get_loc(pd.Timestamp("2020-03-16"))
    rets[crash], rets[crash + 1] = -0.12, 0.10  # a crash and a rebound, both layers
    ref = pd.Series(np.cumprod(1 + rets), days)
    assert qualify_from(ref * 3, ref, 0.10)[1].empty


def test_usd_dividend_on_a_eur_nav_is_converted_at_the_ex_date_fixing() -> None:
    base = _nav_first_data()
    div_day = pd.Timestamp("2012-06-01")
    fx = _px("EURUSD Curncy", "px_last", 1.25, "USD", pd.bdate_range("2005-01-03", "2014-12-31"))
    usd = pd.DataFrame(
        {"id": ["F GY Equity"], "ex_date": [div_day], "amount": [1.25], "currency": ["USD"]}
    )
    data = UniverseData(pd.concat([base.prices, fx]), pd.DataFrame(), usd, pd.DataFrame())
    eur_tr, _ = base.fund_nav_tr_eur("F GY Equity")
    usd_tr, note = data.fund_nav_tr_eur("F GY Equity")
    assert note == ""  # 1.25 USD at 1.25 USD per EUR = the same 1.0 EUR dividend
    pd.testing.assert_series_equal(usd_tr, eur_tr, rtol=1e-12)
    jpy = usd.assign(currency="JPY")
    _, note = UniverseData(data.prices, pd.DataFrame(), jpy, pd.DataFrame()).fund_nav_tr_eur(
        "F GY Equity"
    )
    assert "in JPY not reinvested" in note


def test_tracking_difference_is_measured_against_the_funds_own_benchmark() -> None:
    m = candidate_metrics([NAV_BLOCK], _nav_first_data(), pd.Timestamp("2014-12-31"))
    row = m.iloc[0]
    assert "TD vs own benchmark OWN Index" in row["notes"]
    assert row["tracking_difference_3y"] == pytest.approx(0.0, abs=1e-9)  # NAV = 0.5 x own


def test_an_index_priced_hours_apart_validates_the_nav_on_the_wider_budget() -> None:
    """D5-13 (gold): the NAV comes first; spot gold gets the 10% budget of a US ETF."""
    days = pd.bdate_range("2005-01-03", "2014-12-31")
    rng = np.random.default_rng(5)
    spot = 100 * np.cumprod(1 + rng.normal(0.0002, 0.01, len(days)))
    fund = spot * np.exp(rng.normal(0, 0.004, len(days)))  # priced at another hour
    data = UniverseData(
        pd.concat([_px("XAU Curncy", "px_last", spot, "EUR", days),
                   _px("G LN Equity", NAV, fund, "EUR", days)]),
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
    )  # fmt: skip
    block = Block(id="AU", group="real_assets", label="", index=Layer("XAU Curncy"), us_etf=None,
                  ucits=(Candidate("IE0000000001", "G LN Equity"),))  # fmt: skip
    at = pd.Timestamp("2014-12-31")
    assert set(block_history(block, data, at).series["layer"]) == {"index"}
    h = block_history(replace(block, async_index=True), data, at)
    assert set(h.series["layer"]) == {"index", "ucits"}


def test_repeated_index_levels_are_found_in_the_source_currency() -> None:
    days = pd.bdate_range("2000-01-03", "2000-12-29")
    usd = pd.Series(np.arange(len(days), dtype=float) + 100, index=days)
    flat = usd.copy()
    flat[flat.index < "2000-07-01"] = 100.0  # repeated in USD, moving in EUR
    data = UniverseData(
        pd.concat([_px("U Index", "px_last", flat.to_numpy(), "USD", days),
                   _px("EURUSD Curncy", "px_last", np.linspace(1.0, 0.9, len(days)), "USD", days)]),
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
    )  # fmt: skip
    block = Block(id="E", group="equity", label="", index=Layer("U Index"), us_etf=None, ucits=())
    h = block_history(block, data, days[-1])
    assert h.series["ret"].iloc[1:60].abs().min() > 0
    assert h.repeated[0] == days[1] and h.repeated[-1] == pd.Timestamp("2000-06-30")


def test_withholding_drag_by_domicile_replication_and_region() -> None:
    from pathlib import Path

    from rpp.tax.model import load_tax_config
    from rpp.universe.etf.withholding import dividend_yields, withholding_drag

    tax = load_tax_config(Path(__file__).parents[1] / "config/tax/greece.yaml")
    t = np.arange(len(DAYS)) / 252.0
    prices = pd.concat(
        [_px("IVV US Equity", "px_last", 100.0, "USD"),
         _px("IVV US Equity", "tot_return_index_gross_dvds", 100 * np.exp(0.02 * t), "USD")]
    )  # fmt: skip
    ref = [(f, "cntry_of_domicile", c) for f, c in (("I", "IE"), ("L", "LU"), ("S", "IE"))]
    ref += [("I", "replication_strategy", "Full"), ("S", "replication_strategy", "Derivative")]
    hold = pd.DataFrame(
        [(f, "2025-06-30", s, w) for f in ("I", "L") for s, w in
         (("AAPL US Equity", 0.5), ("HSBA LN Equity", 0.3), ("912828 Govt", 0.2))]
        + [("I", "2026-06-30", "SAP GR Equity", 1.0)],  # after the report date: not used
        columns=["fund", "as_of_date", "security", "weight"],
    )  # fmt: skip
    data = UniverseData(
        prices, pd.DataFrame(ref, columns=["id", "field", "value"]), pd.DataFrame(), hold
    )
    y = dividend_yields(data, AS_OF)
    assert y["US"] == pytest.approx(np.exp(0.02 * 261 / 252) - 1, abs=2e-4)
    block = Block(id="EQ", group="equity", label="", index=None, us_etf=None, ucits=())
    args = (data, AS_OF, tax, y)
    # US share of the equities is 5/8 and the UK withholds nothing:
    # 0.625 x 2.1% x 15% = 0.20%; Luxembourg pays 30%: 0.39% -> 0.40%.
    assert withholding_drag(block, "I", *args)[0] == pytest.approx(0.0020)
    assert withholding_drag(block, "L", *args)[0] == pytest.approx(0.0040)
    assert withholding_drag(block, "S", *args)[0] == 0.0  # synthetic
    assert np.isnan(withholding_drag(block, "Z", *args)[0])  # domicile unknown
    bond = replace(block, group="fixed_income")
    assert withholding_drag(bond, "L", *args)[0] == 0.0
