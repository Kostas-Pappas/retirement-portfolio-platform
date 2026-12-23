"""Step 5.6: target-weight backtests, worked by hand, plus the report on synthetic data."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rpp.analytics import attribution as attr
from rpp.analytics import performance as perf
from rpp.backtest.engine import (
    BacktestResult,
    CashFlow,
    Fund,
    common_start,
    model_market,
    run_backtest,
)
from rpp.backtest.ledger import Trade
from rpp.backtest.policy import TargetWeights
from rpp.backtest.report import Inputs, Window, build_backtest, load_plan, write_backtest
from rpp.config.models import TaxScenarioId as S
from rpp.costs.ibkr import CostSchedule
from rpp.costs.spread import SpreadModel
from rpp.portfolio.definitions import Check, Portfolio, RebalanceRule, load_portfolios
from rpp.storage.runs import RunStore
from rpp.tax import TaxClass, load_tax_config
from rpp.universe.etf.build import BlockHistory, UniverseData
from rpp.universe.etf.registry import Block, Candidate, Layer

REPO = Path(__file__).parents[1]
TAX = load_tax_config(REPO / "config/tax/greece.yaml")
IBKR = CostSchedule.from_yaml(REPO / "config/costs/ibkr.yaml")
FREE = CostSchedule.from_dict(
    {
        "name": "zero",
        "stock_eu": {"rate": 0.0, "min_per_order": 0.0, "max_per_order": 0.0},
        "stock_us": {
            "per_share": 0.0, "min_per_order": 0.0, "max_pct_of_value": 1.0,
            "clearing_per_share": 0.0, "cat_per_share": 0.0, "sec_fee_rate_on_sales": 0.0,
            "finra_taf_per_share_sold": 0.0, "exchange_fee_per_share": 0.0,
        },
        "fx": {"rate": 0.0, "min_usd": 0.0},
    }
)  # fmt: skip
NO_SPREAD = SpreadModel(default_bps=0.0)
DAYS = pd.bdate_range("2024-01-02", "2025-12-31")
FUND = {
    b: Fund(b, f"{b} GY Equity", g, TAX.profile(f"{b} GY Equity", TaxClass.UCITS_ETF, "IE"))
    for b, g in (("A", "equity"), ("B", "fixed_income"), ("C", "equity"))
}
MIX = Portfolio(
    "MIX", "", {"etf": {"A": 0.3, "B": 0.3, "C": 0.2}, "stock": {"A": 0.2}}, min_trade_eur=500.0
)


def _steps(*steps: tuple[str, float], days: pd.DatetimeIndex = DAYS) -> pd.Series:
    s = pd.Series({pd.Timestamp(d): v for d, v in steps})
    return s.reindex(s.index.union(days)).ffill().reindex(days)


def _history(block: str, price: pd.Series, layer: str = "ucits") -> BlockHistory:
    df = pd.DataFrame({"ret": price.pct_change(), "layer": layer, "level": price / price.iloc[0]})
    return BlockHistory(block, FUND[block].listing, df, {}, pd.DataFrame())


def _fx(days: pd.DatetimeIndex = DAYS) -> pd.DataFrame:
    return pd.DataFrame(
        {"id": "EURUSD Curncy", "field": "px_last", "value_date": days, "value": 1.1,
         "currency": "USD", "available_at": days.tz_localize("UTC") + pd.Timedelta(days=1),
         "ingested_at": pd.Timestamp("2000-01-01", tz="UTC")}
    )  # fmt: skip


def _run(
    prices: dict[str, pd.Series],
    p: Portfolio = MIX,
    scenario: S = S.BASE,
    costs: CostSchedule = FREE,
    spreads: SpreadModel = NO_SPREAD,
    **kw: object,
) -> BacktestResult:
    hist = {b: _history(b, s) for b, s in prices.items()}
    args: dict[str, object] = {"start": date(2024, 1, 1), "end": date(2025, 12, 31),
                               "capital_eur": 100_000.0, **kw}  # fmt: skip
    return run_backtest(
        p, hist, FUND, model_market(hist, _fx()), costs, spreads, TAX, scenario, **args
    )  # type: ignore[arg-type]


# Three funds over two years. A: 100, 120 from February 2024, 150 from February 2025. B: 100.
# C: 100, 80 from March 2024. Targets 50/30/20, quarterly, EUR 100,000, no costs.
GOLDEN = {
    "A": _steps(("2024-01-01", 100.0), ("2024-02-15", 120.0), ("2025-02-03", 150.0)),
    "B": _steps(("2024-01-01", 100.0)),
    "C": _steps(("2024-01-01", 100.0), ("2024-03-01", 80.0)),
}


def _units(r: BacktestResult, day: str) -> list[float]:
    return [float(r.daily.loc[day, f"units_{FUND[b].listing}"]) for b in "ABC"]


def test_golden_three_funds_two_years() -> None:
    r = _run(GOLDEN)
    assert _units(r, "2024-01-02") == pytest.approx([500, 300, 200], abs=0.001)
    # 1 April 2024: 60,000 + 30,000 + 16,000 = 106,000; targets 53,000 / 31,800 / 21,200.
    assert _units(r, "2024-03-29") == pytest.approx([500, 300, 200], abs=0.001)
    assert _units(r, "2024-04-01") == pytest.approx([441.6667, 318, 265], abs=0.001)
    # 1 April 2025: 66,250 + 31,800 + 21,200 = 119,250; targets 59,625 / 35,775 / 23,850.
    assert _units(r, "2025-04-01") == pytest.approx([397.5, 357.75, 298.125], abs=0.002)
    assert r.nav().iloc[-1] == pytest.approx(119_250.0, abs=0.01)
    assert [d.isoformat() for d in r.rebalances] == [
        "2024-04-01", "2024-07-01", "2024-10-01", "2025-01-01",
        "2025-04-01", "2025-07-01", "2025-10-01",
    ]  # fmt: skip
    trades = r.ledger.journal[r.ledger.journal["kind"].isin(["buy", "sell"])]
    assert len(trades) == 9  # nothing to do in the other quarters
    # Gains: A 500 x 20 + 441.6667 x 30 = 23,250; C 200 x -20 = -4,000. They add up to 19,250.
    pnl = attr.daily_pnl(r).sum()
    assert pnl["A"] == pytest.approx(23_250.0, abs=0.01)
    assert pnl["C"] == pytest.approx(-4_000.0, abs=0.01)
    assert pnl[["B", "spread", "fees", "tax", "other"]].abs().max() < 1e-6
    # The same fund in two sleeves is one position: 20 of A's 50 points belong to "stock".
    parts = attr.return_attribution(r)
    assert parts.sum() == pytest.approx(0.1925, abs=1e-6)
    sleeves = attr.by_sleeve(MIX, parts)
    assert sleeves["stock"] == pytest.approx(0.4 * parts["A"])
    assert sleeves.sum() == pytest.approx(0.1925, abs=1e-6)


def test_golden_tax_bill_is_raised_by_selling_and_taxed_again() -> None:
    r = _run(GOLDEN, scenario=S.UCITS_DENIED)
    # 2024: 58.3333 units of A sold with a gain of 20: 1,166.67 x 15% = 175, paid 31 July 2025.
    # Holdings are on target then, so 175 is sold 50/30/20: A 87.50 with a third of it gain
    # (29.1667), B without gain, C 35 with a fifth of its cost lost (-8.75).
    # 2025: 44.1667 x 50 = 2,208.3333 + 29.1667 - 8.75 = 2,228.75 x 15% = 334.3125, still owed.
    t = r.ledger.tax.set_index("year")
    assert t.loc[2024, "tax_eur"] == pytest.approx(175.0, abs=0.01)
    assert t.loc[2024, "paid"] == date(2025, 7, 31)
    assert t.loc[2025, "tax_eur"] == pytest.approx(334.3125, abs=0.02)
    assert r.nav().iloc[-1] == pytest.approx(119_250.0 - 175.0 - 334.3125, abs=0.05)
    assert r.nav(before_tax=True).iloc[-1] == pytest.approx(119_250.0, abs=0.05)
    sold = r.ledger.journal.query("kind == 'sell' and date == @day", local_dict={
        "day": date(2025, 7, 31)})  # fmt: skip
    assert sorted(sold["amount"].round()) == [35.0, 52.0, 88.0]
    assert r.daily["cash_EUR"].min() >= 0
    parts = attr.return_attribution(r)
    assert parts["tax"] < 0
    assert parts.sum() == pytest.approx(r.nav().iloc[-1] / 100_000 - 1, abs=1e-9)


def test_trades_use_the_previous_close_for_size_and_the_day_for_price() -> None:
    jump = {**GOLDEN, "A": _steps(("2024-01-01", 100.0), ("2024-02-15", 120.0),
                                  ("2024-04-01", 200.0))}  # fmt: skip
    r = _run(jump)
    # Decided on 31 March's values: sell 7,000 of A; filled at the 200 of 1 April: 35 units.
    assert _units(r, "2024-04-01")[0] == pytest.approx(465.0, abs=0.001)
    # Nothing before the jump depends on it.
    cols = ["nav_eur", "cash_EUR"]
    a, b = r.daily.loc[:"2024-03-29", cols], _run(GOLDEN).daily.loc[:"2024-03-29", cols]
    pd.testing.assert_frame_equal(a, b)


def test_costs_come_out_of_the_money_invested() -> None:
    spreads = SpreadModel(default_bps=20.0)  # 0.1% paid on each side
    r = _run(GOLDEN, costs=IBKR, spreads=spreads)
    first = r.ledger.journal[r.ledger.journal["date"] == date(2024, 1, 2)]
    buys = first[first["kind"] == "buy"]
    assert -buys["amount"].sum() == pytest.approx(100_000, abs=0.1)
    fees = sum(IBKR.order_cost("EU", u, p) for u, p in zip(buys["units"], buys["price"],
                                                         strict=True))  # fmt: skip
    assert buys["fees"].sum() == pytest.approx(fees, abs=0.011)
    assert buys["price"].to_numpy() == pytest.approx(100.1)
    lost = attr.daily_pnl(r).iloc[0]
    assert lost["spread"] == pytest.approx(-(100_000 - fees) * 0.1 / 100.1, abs=0.1)
    assert r.nav().iloc[0] == pytest.approx(100_000 + lost["spread"] + lost["fees"], abs=1e-6)


def test_thresholds_trade_only_when_a_weight_is_off() -> None:
    # A stands at 60,000 / 106,000 = 56.6% against 50% from March 2024: 6.6 points off.
    wide = replace(MIX, rebalance=RebalanceRule(Check.QUARTERLY, threshold_abs=0.07))
    tight = replace(MIX, rebalance=RebalanceRule(Check.DAILY, threshold_abs=0.06))
    first = [r.rebalances[:1] for r in (_run(GOLDEN, wide), _run(GOLDEN, tight))]
    # Wide: only from 2025, when A stands at 75,000 of 121,000 = 62%.
    assert first[0] == [date(2025, 4, 1)]
    # Tight: seen at the close of 1 March (Friday), traded on Monday the 4th.
    assert first[1] == [date(2024, 3, 4)]
    never = _run(GOLDEN, replace(MIX, rebalance=RebalanceRule(Check.NONE)))
    assert never.rebalances == [] and never.nav().iloc[-1] == pytest.approx(121_000, abs=0.01)
    with pytest.raises(ValueError, match="needs a threshold"):
        RebalanceRule(Check.DAILY)


def test_new_money_goes_to_what_lags_and_withdrawals_come_from_what_leads() -> None:
    p = replace(MIX, rebalance=RebalanceRule(Check.NONE))
    r = _run(GOLDEN, p, cash_flow=CashFlow(1_000.0))
    j = r.ledger.journal
    march = j[(j["date"] == date(2024, 3, 1)) & (j["kind"] == "buy")]
    # A is 20% up at the previous close, so B and C get it all.
    assert set(march["instrument"]) == {FUND["B"].listing, FUND["C"].listing}
    assert r.flows().sum() == 100_000 + 23 * 1_000
    r = _run(GOLDEN, p, cash_flow=CashFlow(-1_000.0))
    j = r.ledger.journal
    march = j[(j["date"] == date(2024, 3, 1)) & (j["kind"] == "sell")]
    assert list(march["instrument"]) == [FUND["A"].listing]
    assert r.daily["cash_EUR"].between(-0.005, 5).all()
    # Time-weighted return does not see the withdrawals; the money-weighted one does.
    twr = perf.twr_returns(r.nav(), r.flows())
    assert attr.return_attribution(r).sum() == pytest.approx((1 + twr).prod() - 1, abs=1e-9)


def test_raising_cash_by_buying_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    trade = Trade(date(2024, 3, 1), FUND["A"].listing, 1.0, 120.0)
    monkeypatch.setattr(TargetWeights, "raise_cash", lambda self, view, need: [trade])
    with pytest.raises(ValueError, match="may only sell"):
        _run(GOLDEN, cash_flow=CashFlow(-1_000.0))


def test_withdrawal_on_a_rebalance_day_leaves_the_targets_right() -> None:
    r = _run(GOLDEN, cash_flow=CashFlow(-2_000.0))
    row = r.daily.loc["2024-04-01"]
    w = [row[f"value_{FUND[b].listing}"] / row["nav_eur"] for b in "ABC"]
    assert w == pytest.approx([0.5, 0.3, 0.2], abs=1e-4)


def test_rebalance_waits_for_a_day_on_which_every_fund_trades() -> None:
    late = GOLDEN["C"].drop(pd.Timestamp("2024-04-01"))
    r = _run({**GOLDEN, "C": late})
    assert r.rebalances[0] == date(2024, 4, 2)


def test_random_paths_keep_the_books() -> None:
    rng = np.random.default_rng(56)
    for k in range(4):
        px = {b: pd.Series(100 * np.cumprod(1 + rng.normal(0.0002, 0.012, len(DAYS))), DAYS)
              for b in "ABC"}  # fmt: skip
        r = _run(px, scenario=list(S)[k], costs=IBKR, spreads=SpreadModel(),
                 cash_flow=CashFlow([0.0, 500.0, -500.0, 0.0][k]))  # fmt: skip
        twr = perf.twr_returns(r.nav(), r.flows())
        assert attr.return_attribution(r).sum() == pytest.approx((1 + twr).prod() - 1, abs=1e-9)
        assert attr.daily_pnl(r)["other"].abs().max() < 1e-6
        assert r.daily["cash_EUR"].min() > -0.005
        for d in r.rebalances:
            row = r.daily.loc[pd.Timestamp(d)]
            w = [row[f"value_{FUND[b].listing}"] / r.daily.loc[pd.Timestamp(d), "positions_eur"]
                 for b in "ABC"]  # fmt: skip
            assert w == pytest.approx([0.5, 0.3, 0.2], abs=0.02)  # one day's moves and EUR 500


def test_start_waits_for_daily_prices_in_every_block() -> None:
    late = _steps(("2024-01-01", 100.0), days=DAYS[DAYS >= "2024-02-01"])
    hist = {"A": _history("A", GOLDEN["A"]), "B": _history("B", late), "C": _history("C", late)}
    assert common_start(MIX, hist, pd.Timestamp("2024-01-01")) == pd.Timestamp("2024-02-01")
    # A month-end level repeated on every day is not a daily price.
    flat = _history("A", GOLDEN["A"], layer="index")
    flat.repeated = pd.bdate_range("2024-02-02", "2024-03-14")
    assert common_start(MIX, {**hist, "A": flat}, pd.Timestamp("2024-01-01")) == pd.Timestamp(
        "2024-03-15"
    )


def test_portfolio_file_and_mistakes(tmp_path: Path) -> None:
    plan = load_plan(REPO / "config/portfolios/reference.yaml")
    p0, r1, r2 = plan.portfolios
    assert (p0.id, r1.id, r2.id) == ("P0", "R1", "R2")
    assert p0.provisional and sum(p0.sleeves["etf"].values()) == pytest.approx(0.80)
    assert p0.sleeves["stock"] == {"EQ_GLOBAL": 0.20}  # the MSCI World stand-in (M2-02)
    assert p0.rebalance == RebalanceRule(Check.QUARTERLY)
    assert [w.start.year for w in plan.windows] == [2015, 2005]
    with pytest.raises(ValueError, match="sum to 1"):
        Portfolio("X", "", {"etf": {"A": 0.5}})
    bad = tmp_path / "p.yaml"
    bad.write_text("portfolios: [{id: X, label: x, sleeves: {etf: {A: 1.0}}},"
                   " {id: X, label: y, sleeves: {etf: {B: 1.0}}}]")  # fmt: skip
    with pytest.raises(ValueError, match="duplicate"):
        load_portfolios(bad)


# ---- the report on synthetic data ----------------------------------------------------------------
def _inputs() -> Inputs:
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2019-12-31", "2025-12-31")
    frames = [_fx(days)]
    hist = {}
    for b, vol in (("A", 0.01), ("B", 0.003), ("C", 0.012)):
        px = pd.Series(50 * np.cumprod(1 + rng.normal(0.0003, vol, len(days))), days)
        px.iloc[0] = 50.0
        hist[b] = _history(b, px)
        hist[b].series.loc[: pd.Timestamp("2020-12-31"), "layer"] = "index"
        frames.append(_fx(days).assign(id=FUND[b].listing, value=px.to_numpy(), currency="EUR"))
    cash = _fx(days[days >= "2020-01-01"]).assign(id="ESTRON Index", value=2.0)
    early = _fx(days[days < "2020-01-01"]).assign(id="ESTRON Index", value=2.0)
    months = pd.date_range("2019-12-31", "2025-11-30", freq="ME")
    hicp = _fx(months).assign(id="CPALEMU Index", value=100 * 1.002 ** np.arange(len(months)))
    prices = pd.concat([*frames, cash, early, hicp], ignore_index=True)
    ref = pd.DataFrame(columns=["id", "field", "value"])
    data = UniverseData(prices, ref, pd.DataFrame(), pd.DataFrame())
    blocks = [
        Block(b, f.group, "", Layer("I Index"), None, (Candidate(f"IE000000000{i}", f.listing),))
        for i, (b, f) in enumerate(FUND.items())
    ]
    scores = pd.DataFrame({"listing": [f.listing for f in FUND.values()], "spread_bps": 5.0})
    return Inputs(data, blocks, hist, scores, TAX, IBKR, 400_000.0, date(2025, 12, 31))


def test_report_runs_everything_and_is_published(writer: tuple[RunStore, object]) -> None:
    plan = load_plan(REPO / "config/portfolios/reference.yaml")
    plan = replace(
        plan,
        portfolios=[MIX, Portfolio("ONE", "", {"etf": {"A": 1.0}})],
        windows=[Window("primary", "2022 on", date(2022, 1, 1)),
                 Window("extended", "all", date(2020, 1, 1))],
        subperiods=[Window("2021", "", date(2020, 12, 31), date(2021, 12, 31))],
    )  # fmt: skip
    x = _inputs()
    rep = build_backtest(plan, x)
    assert rep.passed, rep.gate[~rep.gate["result"]]
    s = rep.tables["summary"].set_index(["window", "portfolio", "scenario"])
    assert len(s) == 2 * 2 * 4
    row = s.loc[("extended", "ONE", "TAX-BASE")]
    level = x.histories["A"].series["level"]
    start = pd.Timestamp(row["start"])
    growth = level.iloc[-1] / level[start]
    assert row["end_eur"] == pytest.approx(400_000 * growth, rel=2e-3)  # less the costs of one buy
    assert row["proxy_share"] == pytest.approx(
        (x.histories["A"].series["layer"][start:] == "index").mean()
    )
    # HICP grows 0.2% a month: from the level of December 2019 to November 2025, 71 months.
    assert row["end_eur"] / row["end_real_eur"] == pytest.approx(1.002**71)
    assert row["cash_cagr"] == pytest.approx(np.exp(0.02 * 365.25 / 360) - 1, abs=1e-4)
    denied = s.loc[("extended", "MIX", "TAX-UCITS-DENIED")]
    assert denied["after_sale_eur"] < denied["end_eur"] < s.loc[
        ("extended", "MIX", "TAX-BASE"), "end_eur"]  # fmt: skip
    b = rep.tables["equity_risk_budget"].set_index(["window", "portfolio"])
    assert b.loc[("extended", "MIX"), "equity_weight"] == pytest.approx(0.7)
    assert b.loc[("extended", "MIX"), "sleeve_share_of_equity_capital"] == pytest.approx(2 / 7)
    w = rep.tables["spread_sensitivity"]
    w = w[w["portfolio"] == "MIX"].set_index("spread_multiple")
    assert w.loc[1, "end_eur"] == s.loc[("extended", "MIX", "TAX-BASE"), "end_eur"]
    assert w["end_eur"].is_monotonic_decreasing
    # Paid in proportion to the spread, a little less as the portfolio is smaller.
    assert w.loc[10, "spread_eur"] == pytest.approx(10 * w.loc[1, "spread_eur"], rel=0.02)
    r = rep.tables["risk_contributions"]
    assert r.groupby(["window", "portfolio"])["vol_share"].sum().to_numpy() == pytest.approx(1.0)

    store, _ = writer
    with store.begin("backtest") as run:
        md = write_backtest(rep, plan, run, "synthetic")
        folder = run.publish({"checks_passed": rep.passed})
    assert "**Checks: PASS**" in md and "all, TAX-BASE" in md
    saved = pd.read_csv(folder / "tables" / "summary.csv")
    assert saved["end_eur"].to_numpy() == pytest.approx(s["end_eur"].to_numpy())
    daily = pd.read_parquet(folder / "ledgers/extended_ONE_TAX-BASE/daily.parquet")
    assert daily["nav_eur"].iloc[-1] == pytest.approx(row["end_eur"])
