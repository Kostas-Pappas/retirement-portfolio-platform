from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rpp.acceptance.fixture53 import Fixture
from rpp.acceptance.gate53 import run_gate
from rpp.backtest.ledger import Contribution, FxOrder, Instrument, Ledger, MarketData, Trade
from rpp.costs.ibkr import CostSchedule

REPO = Path(__file__).resolve().parents[1]
COSTS = CostSchedule.from_yaml(REPO / "config/costs/ibkr.yaml")
ZERO = CostSchedule.from_dict(
    {
        "name": "zero",
        "stock_eu": {"rate": 0.0, "min_per_order": 0.0, "max_per_order": 0.0},
        "stock_us": {
            "per_share": 0.0, "min_per_order": 0.0, "max_pct_of_value": 0.0,
            "clearing_per_share": 0.0, "cat_per_share": 0.0, "sec_fee_rate_on_sales": 0.0,
            "finra_taf_per_share_sold": 0.0, "exchange_fee_per_share": 0.0,
        },
        "fx": {"rate": 0.0, "min_usd": 0.0},
    }
)  # fmt: skip
ETF = Instrument("E GY Equity", "EUR", "EU")
STK = Instrument("S US Equity", "USD", "US", withholding_rate=0.15)
DAYS = pd.bdate_range("2025-01-02", "2025-01-31")


def _prices(e: float = 100.0, s: float = 50.0, fx: float = 1.10) -> pd.DataFrame:
    rows = []
    for d in DAYS:
        for sid, v in ((ETF.id, e), (STK.id, s), ("EURUSD Curncy", fx)):
            rows.append(
                {
                    "id": sid, "field": "px_last", "value_date": d, "value": v,
                    "available_at": d.tz_localize("UTC") + pd.Timedelta(days=1),
                    "ingested_at": pd.Timestamp("2026-01-01", tz="UTC"),
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def _div(ex: str, pay: str, amount: float, known: str, sid: str = STK.id) -> dict[str, object]:
    return {
        "id": sid, "ex_date": pd.Timestamp(ex), "pay_date": pd.Timestamp(pay), "amount": amount,
        "currency": "USD", "dividend_type": "Regular Cash",
        "available_at": pd.Timestamp(known, tz="UTC"),
        "ingested_at": pd.Timestamp("2026-01-01", tz="UTC"),
    }  # fmt: skip


def _d(s: str) -> date:
    return date.fromisoformat(s)


# ---- costs ---------------------------------------------------------------------------------
def test_ibkr_costs_minimum_maximum_and_fx() -> None:
    eu, us, fx = COSTS.stock_eu, COSTS.stock_us, COSTS.fx
    # commission + exchange (0.004%, min 0.50) + clearing (0.02 + 0.0008%) + regulatory 0.01
    assert eu.cost(10, 100) == pytest.approx(1.25 + 0.50 + 0.028 + 0.01)  # both minimums
    assert eu.cost(100, 100) == pytest.approx(5.0 + 0.50 + 0.10 + 0.01)
    assert eu.cost(1000, 100) == pytest.approx(29.0 + 4.0 + 0.82 + 0.01)  # commission maximum
    assert eu.cost(100_000, 100) == pytest.approx(29.0 + 400.0 + 4.02 + 0.01)  # clearing maximum
    # The ledger books what IBKR bills: whole cents.
    assert COSTS.order_cost("EU", 10, 100) == 1.79
    assert COSTS.order_cost("US", 100, 200) == 0.67
    assert COSTS.transaction_tax("GB", 10_000) == 50.0
    assert COSTS.transaction_tax("GB", 10_000, sell=True) == 0.0
    assert COSTS.transaction_tax("GR", 1_234.56, sell=True) == 1.23
    assert COSTS.transaction_tax("US", 10_000) == 0.0
    assert COSTS._round(1.005) == 1.01  # half a cent rounds up
    # 100 shares: commission 0.35 + clearing 0.02 + CAT 0.0003 + exchange 0.30
    assert us.cost(100, 200) == pytest.approx(0.6703)
    fees_1 = 0.0002 + 0.000003 + 0.003
    assert us.cost(1, 100) == pytest.approx(0.35 + fees_1)  # minimum
    assert us.cost(1, 10) == pytest.approx(0.10 + fees_1)  # capped at 1% of value
    assert us.cost(-100, 200, sell=True) == pytest.approx(0.6703 + 20000 * 0.0000206)
    assert fx.cost_eur(1000.0, 1.1) == pytest.approx(2.0 / 1.1)  # minimum USD 2, in EUR
    assert fx.cost_eur(20_000_000.0, 1.1) == pytest.approx(400.0 / 1.1)


# ---- ledger rules ----------------------------------------------------------------------------
def test_fifo_relief_across_lots_with_cost_shared_by_units() -> None:
    led = Ledger([ETF], ZERO, MarketData(_prices()))
    res = led.run(
        [
            Contribution(_d("2025-01-02"), "EUR", 10_000.0),
            Trade(_d("2025-01-02"), ETF.id, 30, 90.0),
            Trade(_d("2025-01-03"), ETF.id, 20, 95.0),
            Trade(_d("2025-01-06"), ETF.id, -40, 100.0),
        ],
        _d("2025-01-02"),
        _d("2025-01-07"),
    )
    r = res.realised.set_index("lot_id")
    assert r.loc[f"{ETF.id}#1", "units"] == 30 and r.loc[f"{ETF.id}#2", "units"] == 10
    assert r.loc[f"{ETF.id}#1", "gain_eur"] == pytest.approx(30 * 10.0)
    assert r.loc[f"{ETF.id}#2", "gain_eur"] == pytest.approx(10 * 5.0)
    last = res.lots[res.lots["date"] == _d("2025-01-07")]
    assert list(last["units"]) == [10] and list(last["cost_eur"]) == [pytest.approx(950.0)]


def test_dividend_entitlement_uses_prior_close_and_withholding_per_lot() -> None:
    md = MarketData(_prices(), pd.DataFrame([_div("2025-01-10", "2025-01-20", 1.0, "2025-01-03")]))
    res = Ledger([STK], ZERO, md).run(
        [
            Contribution(_d("2025-01-02"), "USD", 10_000.0),
            Trade(_d("2025-01-02"), STK.id, 100, 50.0),
            Trade(_d("2025-01-10"), STK.id, 50, 50.0),  # bought on the ex-date: not entitled
        ],
        _d("2025-01-02"),
        _d("2025-01-24"),
    )
    w = res.withholding
    assert list(w["lot_id"]) == [f"{STK.id}#1"] and list(w["units"]) == [100]
    assert w["withholding"].iloc[0] == pytest.approx(15.0) and w["net"].iloc[0] == pytest.approx(
        85.0
    )
    daily = res.daily.set_index("date")
    # receivable carried net of withholding between ex and pay date, then moved to cash
    assert daily.loc[_d("2025-01-17"), "receivable_eur"] == pytest.approx(85.0 / 1.10)
    assert daily.loc[_d("2025-01-20"), "receivable_eur"] == 0
    assert daily.loc[_d("2025-01-20"), "cash_USD"] == pytest.approx(10_000 - 7_500 + 85.0)


def test_split_keeps_total_cost_and_scales_units() -> None:
    splits = pd.DataFrame(
        [{"id": STK.id, "effective_date": pd.Timestamp("2025-01-08"), "ratio": 2.0,
          "available_at": pd.Timestamp("2025-01-03", tz="UTC"),
          "ingested_at": pd.Timestamp("2026-01-01", tz="UTC")}]
    )  # fmt: skip
    res = Ledger([STK], ZERO, MarketData(_prices(), None, splits)).run(
        [
            Contribution(_d("2025-01-02"), "USD", 6_000.0),
            Trade(_d("2025-01-02"), STK.id, 100, 50.0),
        ],
        _d("2025-01-02"),
        _d("2025-01-09"),
    )
    lots = res.lots.set_index("date")
    assert lots.loc[_d("2025-01-07"), "units"] == 100
    assert lots.loc[_d("2025-01-08"), "units"] == 200
    assert lots.loc[_d("2025-01-08"), "cost_eur"] == lots.loc[_d("2025-01-07"), "cost_eur"]


def test_late_dividend_is_booked_when_known_and_earlier_days_do_not_change() -> None:
    orders = [
        Contribution(_d("2025-01-02"), "USD", 6_000.0),
        Trade(_d("2025-01-02"), STK.id, 100, 50.0),
    ]
    base = Ledger([STK], ZERO, MarketData(_prices())).run(
        orders, _d("2025-01-02"), _d("2025-01-31")
    )
    late = MarketData(
        _prices(), pd.DataFrame([_div("2025-01-08", "2025-01-10", 1.0, "2025-01-22")])
    )
    res = Ledger([STK], ZERO, late).run(orders, _d("2025-01-02"), _d("2025-01-31"))
    before = res.daily[res.daily["date"] < _d("2025-01-21")]
    pd.testing.assert_frame_equal(before, base.daily[base.daily["date"] < _d("2025-01-21")])
    j = res.journal[res.journal["kind"] == "dividend_payment"]
    assert list(j["date"]) == [_d("2025-01-21")]  # known at 2025-01-22 00:00 = end of 01-21


def test_overselling_and_negative_cash_are_refused() -> None:
    led = Ledger([ETF], ZERO, MarketData(_prices()))
    with pytest.raises(ValueError, match="only 10"):
        led.run(
            [
                Contribution(_d("2025-01-02"), "EUR", 2_000.0),
                Trade(_d("2025-01-02"), ETF.id, 10, 100.0),
                Trade(_d("2025-01-03"), ETF.id, -11, 100.0),
            ],
            _d("2025-01-02"),
            _d("2025-01-03"),
        )
    with pytest.raises(ValueError, match="negative EUR cash"):
        Ledger([ETF], COSTS, MarketData(_prices())).run(
            [Trade(_d("2025-01-02"), ETF.id, 1, 100.0)], _d("2025-01-02"), _d("2025-01-02")
        )
    with pytest.raises(ValueError, match="without prices"):
        Ledger([ETF], COSTS, MarketData(_prices())).run(
            [Contribution(_d("2025-01-04"), "EUR", 1.0)], _d("2025-01-02"), _d("2025-01-06")
        )


# ---- conservation (property tests) ------------------------------------------------------------
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.lists(
        st.tuples(st.integers(0, 15), st.integers(-60, 60), st.floats(80, 120)),
        min_size=1,
        max_size=12,
    )
)
def test_cash_units_and_cost_are_conserved(trades: list[tuple[int, int, float]]) -> None:
    days = list(DAYS[:16].date)
    orders: list[Contribution | FxOrder | Trade] = [Contribution(days[0], "EUR", 1_000_000.0)]
    held = 0
    for day, units, price in sorted(trades, key=lambda t: t[0]):
        units = max(units, -held)  # never sell more than held
        if units:
            orders.append(Trade(days[day], ETF.id, float(units), round(price, 2)))
            held += units
    res = Ledger([ETF], COSTS, MarketData(_prices())).run(orders, days[0], days[-1])
    tr = [o for o in orders if isinstance(o, Trade)]
    j = res.journal
    fees = float(j["fees"].sum()) if "fees" in j else 0.0
    buys = sum(o.units * o.price for o in tr if o.units > 0)
    sells = sum(-o.units * o.price for o in tr if o.units < 0)
    last = res.daily.iloc[-1]
    assert last[f"units_{ETF.id}"] == pytest.approx(held, abs=1e-9)
    assert last["cash_EUR"] == pytest.approx(1_000_000.0 - buys + sells - fees, abs=1e-6)
    # cost conservation: cost bought (incl. buy fees) = cost relieved + cost still in lots
    buy_cost = -float(j.loc[j["kind"] == "buy", "amount"].sum()) if len(j) else 0.0
    relieved = float(res.realised["cost_eur"].sum()) if len(res.realised) else 0.0
    lots = res.lots[res.lots["date"] == days[-1]] if len(res.lots) else res.lots
    remaining = float(lots["cost_eur"].sum()) if len(lots) else 0.0
    assert relieved + remaining == pytest.approx(buy_cost, abs=1e-6)
    if len(lots):
        assert float(lots["units"].sum()) == pytest.approx(held, abs=1e-9)


# ---- the gate -------------------------------------------------------------------------------
def test_fixture_orders_have_prices_and_fit_the_cash() -> None:
    fx = Fixture.load()
    assert set(fx.portfolios()) == {"P0", "P8020"}
    assert {i.id for i in fx.held_instruments("P8020")} == {"FXW GY Equity", "FXS US Equity"}


def test_gate53_passes_end_to_end(tmp_path: Path) -> None:
    result = run_gate(tmp_path / "gate")
    assert result.passed, result.markdown()
    assert (tmp_path / "gate" / "gate53_report.md").is_file()


def test_gate53_refuses_a_non_empty_folder(tmp_path: Path) -> None:
    (tmp_path / "x").write_text("x")
    with pytest.raises(ValueError, match="empty"):
        run_gate(tmp_path)


def test_reconciliation_catches_a_wrong_cost(tmp_path: Path) -> None:
    from rpp.acceptance.gate53 import run_ledgers, sheet_path
    from rpp.acceptance.gate53_check import reconcile
    from rpp.data.ingest.pipeline import ingest_bundle
    from rpp.storage.workspace import init_workspace

    fx = Fixture.load()
    ws = init_workspace(tmp_path / "ws")
    assert ingest_bundle(ws, fx.build_bundle(tmp_path / "b")).accepted
    res = run_ledgers(fx, ws)["P0"]
    res.daily.loc[res.daily.index[-1], "nav_eur"] += 0.02  # outside the 1-cent tolerance
    bad = [c for c in reconcile(fx, "P0", res, sheet_path(fx)) if not c.ok]
    assert [c.item for c in bad] == ["NAV EUR"]


def test_closed_market_values_at_last_close_and_refuses_trades() -> None:
    px = _prices(s=50.0)
    holiday = pd.Timestamp("2025-01-20")  # US holiday: Xetra trades, the US stock does not
    px = px[~((px["id"] == STK.id) & (px["value_date"] == holiday))]
    px.loc[(px["id"] == STK.id) & (px["value_date"] == pd.Timestamp("2025-01-17")), "value"] = 55.0
    md = MarketData(px)
    orders = [
        Contribution(_d("2025-01-02"), "EUR", 10_000.0),
        Contribution(_d("2025-01-02"), "USD", 6_000.0),
        Trade(_d("2025-01-02"), ETF.id, 10, 100.0),
        Trade(_d("2025-01-02"), STK.id, 100, 50.0),
    ]
    res = Ledger([ETF, STK], ZERO, md).run(orders, _d("2025-01-02"), _d("2025-01-21"))
    day = res.daily.set_index("date").loc[_d("2025-01-20")]
    assert day["positions_eur"] == pytest.approx(10 * 100.0 + 100 * 55.0 / 1.10)
    with pytest.raises(ValueError, match="no close that day"):
        Ledger([ETF, STK], ZERO, md).run(
            [*orders, Trade(_d("2025-01-20"), STK.id, -10, 55.0)],
            _d("2025-01-02"),
            _d("2025-01-21"),
        )


def test_a_close_older_than_the_stale_limit_is_refused() -> None:
    px = _prices()
    px = px[~((px["id"] == STK.id) & (px["value_date"] > pd.Timestamp("2025-01-03")))]
    orders = [
        Contribution(_d("2025-01-02"), "USD", 6_000.0),
        Trade(_d("2025-01-02"), STK.id, 10, 50.0),
    ]
    with pytest.raises(LookupError, match="no close"):
        Ledger([ETF, STK], ZERO, MarketData(px)).run(orders, _d("2025-01-02"), _d("2025-01-31"))


def test_closes_count_only_in_the_instruments_own_currency() -> None:
    from datetime import UTC, datetime

    days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    px = pd.DataFrame(
        {
            "id": "X GY Equity",
            "field": "px_last",
            "value_date": days,
            "value": [110.0, 100.0, 101.0],
            "currency": ["USD", "EUR", "EUR"],
            "available_at": (days + pd.Timedelta(days=1)).tz_localize("UTC"),
            "ingested_at": pd.Timestamp("2024-02-01"),
        }
    )
    md = MarketData(px)
    known = datetime(2024, 2, 1, tzinfo=UTC)
    x = "X GY Equity"
    assert md.last_close(x, date(2024, 1, 4), known, "EUR") == (date(2024, 1, 4), 101.0)
    with pytest.raises(LookupError):
        md.last_close(x, date(2024, 1, 2), known, "EUR")
    assert md.calendar(date(2024, 1, 1), date(2024, 1, 5), [x], {x: "EUR"}) == [
        date(2024, 1, 3), date(2024, 1, 4)
    ]  # fmt: skip
    # No look-ahead: on 2024-01-02 a USD instrument sees its USD close, whatever came later.
    assert md.last_close(x, date(2024, 1, 2), known, "USD") == (date(2024, 1, 2), 110.0)
    assert md.close(x, date(2024, 1, 2), known, currency="USD") == 110.0
