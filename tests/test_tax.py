"""Step 5.5: tax lots, the four scenarios (golden, worked by hand), spreads and duties."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from rpp.backtest.ledger import Contribution, FxOrder, MarketData, Trade
from rpp.backtest.scenarios import instrument, run_tax_scenarios, tax_summary
from rpp.config.models import TaxScenarioId as S
from rpp.costs.ibkr import CostSchedule
from rpp.costs.spread import SpreadModel
from rpp.tax import Lot, LotMethod, TaxBook, TaxClass, load_tax_config, payment_date, relieve

REPO = Path(__file__).parents[1]
TAX_FILE = REPO / "config/tax/greece.yaml"
CFG = load_tax_config(TAX_FILE)
ZERO = CostSchedule.from_dict(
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


def _d(s: str) -> date:
    return date.fromisoformat(s)


# ---- lots --------------------------------------------------------------------------------------
def _lots() -> list[Lot]:
    return [
        Lot("E#1", "E", _d("2025-01-02"), 100.0, 10_000.0, 10_000.0),
        Lot("E#2", "E", _d("2025-03-03"), 100.0, 12_000.0, 12_000.0),
    ]


@pytest.mark.parametrize(
    ("method", "cost"),
    # sell 150: FIFO 100 x 100 + 50 x 120; average 150 x 110; dearest first 100 x 120 + 50 x 100
    [(LotMethod.FIFO, 16_000.0), (LotMethod.AVERAGE, 16_500.0), (LotMethod.MIN_GAIN, 17_000.0)],
)
def test_lot_methods_by_hand(method: LotMethod, cost: float) -> None:
    lots = _lots()
    parts = relieve(lots, 150.0, method)
    assert sum(p.cost_eur for p in parts) == pytest.approx(cost)
    assert sum(x.cost_eur for x in lots) == pytest.approx(22_000.0 - cost)
    assert sum(x.units for x in lots) == pytest.approx(50.0)


def test_every_lot_method_conserves_units_and_cost() -> None:
    rng = np.random.default_rng(1)
    for method in LotMethod:
        for _ in range(50):
            n = int(rng.integers(1, 6))
            lots = [
                Lot(
                    f"E#{i}", "E", date(2025, 1, i + 1), *(float(x) for x in rng.uniform(1, 500, 3))
                )
                for i in range(n)
            ]
            units, cost = sum(x.units for x in lots), sum(x.cost_eur for x in lots)
            qty = float(rng.uniform(0, units))
            parts = relieve(lots, qty, method)
            assert sum(p.units for p in parts) == pytest.approx(qty, abs=1e-6)
            assert sum(x.units for x in lots) == pytest.approx(units - qty, abs=1e-6)
            left = sum(x.cost_eur for x in lots)
            assert left + sum(p.cost_eur for p in parts) == pytest.approx(cost)
    with pytest.raises(ValueError, match="only 200"):
        relieve(_lots(), 201.0)


# ---- golden: one portfolio, four scenarios -----------------------------------------------------
# EURUSD is 1.25 throughout and there are no trading costs, so every number is worked by hand.
#   ETF   IE UCITS: buy 100 at 100, buy 100 at 120, get 2.00 per unit on 200 units, sell 100 at 130
#   GOLD  IE ETC:   buy 50 at 100, sell 20 at 110
#   STOCK US share: buy 100 at $50 (EUR 4,000), $1 dividend, sell 40 at $60
PROFILES = {
    p.id: p
    for p in (
        CFG.profile("ETF", TaxClass.UCITS_ETF, "IE"),
        CFG.profile("GOLD", TaxClass.GOLD_ETC, "IE"),
        CFG.profile("STOCK", TaxClass.FOREIGN_STOCK, "US"),
    )
}
INSTRUMENTS = [
    instrument(PROFILES["ETF"], "EUR", "EU"),
    instrument(PROFILES["GOLD"], "EUR", "EU"),
    instrument(PROFILES["STOCK"], "USD", "US"),
]
ORDERS = [
    Contribution(_d("2025-01-02"), "EUR", 100_000.0),
    Trade(_d("2025-01-02"), "ETF", 100, 100.0),
    Trade(_d("2025-01-02"), "GOLD", 50, 100.0),
    FxOrder(_d("2025-01-02"), 10_000.0),
    Trade(_d("2025-01-02"), "STOCK", 100, 50.0),
    Trade(_d("2025-03-03"), "ETF", 100, 120.0),
    Trade(_d("2025-09-01"), "ETF", -100, 130.0),
    Trade(_d("2025-09-01"), "GOLD", -20, 110.0),
    Trade(_d("2025-10-01"), "STOCK", -40, 60.0),
]


def _market() -> MarketData:
    days = pd.bdate_range("2025-01-02", "2026-12-31")
    steps = {
        "ETF": [("2025-01-01", 100.0), ("2025-03-03", 120.0), ("2025-09-01", 130.0)],
        "GOLD": [("2025-01-01", 100.0), ("2025-09-01", 110.0)],
        "STOCK": [("2025-01-01", 50.0), ("2025-10-01", 60.0)],
        "EURUSD Curncy": [("2025-01-01", 1.25)],
    }
    frames = []
    for sid, st in steps.items():
        s = pd.Series({pd.Timestamp(k): v for k, v in st})
        px = s.reindex(s.index.union(days)).ffill().reindex(days)
        frames.append(pd.DataFrame({"id": sid, "field": "px_last", "value_date": days,
                                    "value": px.to_numpy()}))  # fmt: skip
    prices = pd.concat(frames, ignore_index=True)
    prices["available_at"] = prices["value_date"].dt.tz_localize("UTC") + pd.Timedelta(days=1)
    prices["ingested_at"] = pd.Timestamp("2027-01-01", tz="UTC")
    div = pd.DataFrame(
        [("STOCK", "2025-05-05", "2025-05-15", 1.0, "USD"),
         ("ETF", "2025-06-12", "2025-06-25", 2.0, "EUR")],
        columns=["id", "ex_date", "pay_date", "amount", "currency"],
    )  # fmt: skip
    div["ex_date"], div["pay_date"] = (
        pd.to_datetime(div["ex_date"]),
        pd.to_datetime(div["pay_date"]),
    )
    div["dividend_type"] = "Regular Cash"
    div["available_at"] = pd.Timestamp("2025-04-01", tz="UTC")
    div["ingested_at"] = pd.Timestamp("2027-01-01", tz="UTC")
    return MarketData(prices, div)


@pytest.fixture(scope="module")
def results() -> dict:
    return run_tax_scenarios(
        INSTRUMENTS, PROFILES, CFG, ZERO, _market(), ORDERS, _d("2025-01-02"), _d("2026-12-31")
    )


# FIFO sells the ETF units bought at 100: gain 100 x (130 - 100) = 3,000. Gold 20 x 10 = 200.
# Stock: 40 x $60 / 1.25 = 1,920 less 1,600 = 320. ETF distribution 200 x 2 = 400.
# Stock dividend $100 = EUR 80, of which the US withholds 30% = 24.
GOLDEN = {
    # scenario: (tax on gains, tax on distributions, paid on, latent tax at the end)
    # 15% x 200 gold; 5% x 80 = 4 is below the 24 withheld. Latent: gold 30 x 10 x 15%.
    S.BASE: (30.0, 0.0, "2026-07-31", 45.0),
    S.CUSTOM: (30.0, 0.0, "2026-07-31", 45.0),
    # 15% x (3,000 + 200); 5% x 400. Latent: the units bought at 120: 15% x (1,000 + 300).
    S.UCITS_DENIED: (480.0, 20.0, "2026-07-31", 195.0),
    # 7% x (3,000 + 200 + 320); 7% x 400; 7% x 80 = 5.60 below 24. Latent: 7% x (1,000 + 300 + 480).
    S.ART5B: (246.4, 28.0, "2026-12-31", 124.6),
}


@pytest.mark.parametrize("sid", list(S))
def test_golden_tax_of_each_scenario(sid: S, results: dict) -> None:
    on_gains, on_dist, paid, latent = GOLDEN[sid]
    r = results[sid]
    y25 = r.tax.set_index("year").loc[2025]
    assert y25["gains_tax_eur"] == pytest.approx(on_gains, abs=0.005)
    assert y25["distributions_tax_eur"] == pytest.approx(on_dist, abs=0.005)
    assert y25["paid"] == _d(paid)
    last = r.daily.iloc[-1]
    # ETF 4,000 + 400; gold 500; stock 800 + 56 net dividend: 105,756 before Greek tax.
    assert last["nav_before_tax_eur"] == pytest.approx(105_756.0, abs=0.005)
    assert last["nav_eur"] == pytest.approx(105_756.0 - on_gains - on_dist, abs=0.005)
    assert last["tax_owed_eur"] == pytest.approx(0.0, abs=1e-9)
    assert last["latent_tax_eur"] == pytest.approx(latent, abs=0.005)
    assert r.withholding["withholding_eur"].sum() == pytest.approx(24.0)


def test_average_cost_moves_tax_from_now_to_later(results: dict) -> None:
    """The setting PK can switch to (D5-14). Average cost 110: gain 2,000 now and 2,000 later, so
    15% x (2,000 + 200) now and 15% x (2,000 + 300) latent; the total is the same as with FIFO."""
    assert CFG.scenarios[S.UCITS_DENIED].lot_method is LotMethod.FIFO
    sc = replace(CFG.scenarios[S.UCITS_DENIED], lot_method=LotMethod.AVERAGE)
    cfg = replace(CFG, scenarios={S.UCITS_DENIED: sc})
    days = (_d("2025-01-02"), _d("2026-12-31"))
    r = run_tax_scenarios(
        INSTRUMENTS, PROFILES, cfg, ZERO, _market(), ORDERS, *days, [S.UCITS_DENIED]
    )[S.UCITS_DENIED]
    assert r.tax.set_index("year").loc[2025, "gains_tax_eur"] == pytest.approx(330.0)
    last, fifo = r.daily.iloc[-1], results[S.UCITS_DENIED].daily.iloc[-1]
    assert last["latent_tax_eur"] == pytest.approx(345.0)
    total = last["tax_paid_eur"] + last["latent_tax_eur"]
    assert total == pytest.approx(fifo["tax_paid_eur"] + fifo["latent_tax_eur"])


def test_tax_lowers_nav_when_it_arises_and_not_again_when_paid(results: dict) -> None:
    d = results[S.UCITS_DENIED].daily.set_index("date")
    assert d.loc[_d("2025-08-29"), "tax_owed_eur"] == pytest.approx(20.0)  # the distribution
    assert d.loc[_d("2025-09-01"), "tax_owed_eur"] == pytest.approx(500.0)
    before, after = d.loc[_d("2026-07-30")], d.loc[_d("2026-07-31")]
    assert after["cash_EUR"] == pytest.approx(before["cash_EUR"] - 500.0)
    assert after["nav_eur"] == pytest.approx(before["nav_eur"])
    assert after["tax_paid_eur"] == pytest.approx(500.0)


def test_summary_reports_before_and_after_tax_and_what_is_unconfirmed(results: dict) -> None:
    t = tax_summary(results, CFG, PROFILES).set_index("scenario")
    assert list(t.index) == [s.value for s in S]
    row = t.loc["TAX-ART5B"]
    assert row["nav_before_tax_eur"] - row["nav_after_tax_eur"] == pytest.approx(274.4)
    assert row["nav_after_sale_of_all_eur"] == pytest.approx(105_756 - 274.4 - 124.6)
    assert all("rule gold_etc" in x and "cost basis" in x for x in t["to_confirm"])
    assert "withholding US" not in t.loc["TAX-BASE", "to_confirm"]  # verified on the IRS table


# ---- the yearly assessment ---------------------------------------------------------------------
def _book(sid: S = S.UCITS_DENIED) -> TaxBook:
    extra = CFG.profile("USFUND", TaxClass.NON_UCITS_FUND, "US")
    return TaxBook(CFG.scenarios[sid], {**PROFILES, "USFUND": extra})


def test_losses_carry_forward_five_years_oldest_first() -> None:
    b = _book()
    b.record_gain(_d("2020-05-04"), "ETF", -1_000.0)
    b.record_gain(_d("2021-05-04"), "ETF", -500.0)
    b.record_gain(_d("2022-05-04"), "GOLD", 300.0)  # uses 300 of 2020
    b.record_gain(_d("2025-05-05"), "ETF", 400.0)  # 2020 still counts: 300 left
    b.record_gain(_d("2026-05-04"), "ETF", 1_000.0)  # 2020 has expired; 400 + 500 of 2021
    b.advance(_d("2027-01-04"))
    a = {x.year: x for x in b.closed}
    assert a[2020].losses_carried_eur == 1_000.0 and a[2021].losses_carried_eur == 1_500.0
    assert a[2022].gains_tax_eur == 0.0 and a[2022].losses_carried_eur == 1_200.0
    assert a[2025].gains_tax_eur == 0.0  # 400 against the 700 left of 2020; the other 300 expire
    assert a[2025].losses_carried_eur == 500.0
    assert a[2026].gains_net_eur == 500.0 and a[2026].gains_tax_eur == pytest.approx(75.0)


def test_losses_outside_the_eu_and_exempt_losses_do_not_count() -> None:
    b = _book()
    b.record_gain(_d("2025-02-03"), "USFUND", -1_000.0)
    b.record_gain(_d("2025-02-03"), "ETF", 100.0)
    b.record_gain(_d("2025-02-03"), "STOCK", -5_000.0)  # exempt class: rate 0
    assert b.liability() == pytest.approx(15.0)
    base = _book(S.BASE)
    base.record_gain(_d("2025-02-03"), "ETF", -5_000.0)  # exempt in the base case
    base.record_gain(_d("2025-02-03"), "GOLD", 100.0)
    assert base.liability() == pytest.approx(15.0)


def test_eu_losses_are_set_off_against_gains_outside_the_eu() -> None:
    same_year = _book()
    same_year.record_gain(_d("2025-02-03"), "ETF", -1_000.0)
    same_year.record_gain(_d("2025-03-03"), "USFUND", 1_000.0)
    assert same_year.liability() == 0.0
    assert same_year.latent({"USFUND": 200.0}) == pytest.approx(30.0)
    carried = _book()
    carried.record_gain(_d("2025-02-03"), "ETF", -1_000.0)
    carried.record_gain(_d("2026-02-03"), "USFUND", -400.0)  # not recognised: hides no gain
    carried.record_gain(_d("2026-03-03"), "USFUND", 1_500.0)
    assert carried.liability() == pytest.approx(75.0)  # 15% of 1,500 less the 1,000 of 2025
    art5b = _book(S.ART5B)
    art5b.record_gain(_d("2025-02-03"), "ETF", -1_000.0)
    art5b.record_gain(_d("2025-03-03"), "STOCK", 1_600.0)  # a US share
    assert art5b.liability() == pytest.approx(42.0)  # 7% of 600


def test_a_tax_bill_without_enough_cash_stops_the_run() -> None:
    spent = [*ORDERS, Trade(_d("2025-10-02"), "ETF", 602, 130.0)]  # leaves EUR 340 of 78,600
    with pytest.raises(ValueError, match="2026-07-31: negative EUR cash -160"):
        run_tax_scenarios(
            INSTRUMENTS, PROFILES, CFG, ZERO, _market(), spent,
            _d("2025-01-02"), _d("2026-12-31"), [S.UCITS_DENIED],
        )  # fmt: skip


def test_withholding_is_credited_only_up_to_the_greek_tax() -> None:
    b = _book(S.BASE)
    assert b.record_distribution(_d("2025-02-03"), "STOCK", 100.0, 30.0) == 0.0  # 30 lost, not 5
    assert b.record_distribution(_d("2025-02-03"), "STOCK", 100.0, 2.0) == pytest.approx(3.0)
    assert b.record_distribution(_d("2025-02-03"), "STOCK", 100.0, 0.0) == pytest.approx(5.0)
    assert b.liability() == pytest.approx(8.0)


def test_payment_dates_and_order_of_days() -> None:
    assert payment_date(2025, 7) == _d("2026-07-31")
    assert payment_date(2026, 7) == _d("2027-07-30")  # 31 July 2027 is a Saturday
    assert payment_date(2025, 12) == _d("2026-12-31")
    b = _book()
    b.advance(_d("2025-01-02"))
    with pytest.raises(ValueError, match="2025"):
        b.advance(_d("2024-12-31"))


# ---- config ------------------------------------------------------------------------------------
def test_config_covers_every_scenario_and_custom_starts_as_the_base_case() -> None:
    assert set(CFG.scenarios) == set(S)
    base, custom = CFG.scenarios[S.BASE], CFG.scenarios[S.CUSTOM]
    assert custom.rules == base.rules and custom.lot_method == base.lot_method
    assert CFG.withholding_rate("US")[0] == 0.30  # IRS treaty table 1: no cut for Greece
    assert CFG.withholding_rate("US", "fund_ie")[0] == 0.15
    assert CFG.withholding_rate("ZZ") == (0.15, "CONFIRM")
    with pytest.raises(ValueError, match="does not fit"):
        CFG.profile("OPAP GA Equity", TaxClass.FOREIGN_STOCK, "GR")


def test_config_mistakes_are_refused(tmp_path: Path) -> None:
    def load(change) -> None:
        raw = yaml.safe_load(TAX_FILE.read_text(encoding="utf-8"))
        change(raw)
        f = tmp_path / "t.yaml"
        f.write_text(yaml.safe_dump(raw), encoding="utf-8")
        load_tax_config(f)

    load(lambda r: None)
    with pytest.raises(ValueError, match="not a fraction"):
        load(lambda r: r["scenarios"]["TAX-ART5B"]["rules"]["gold_etc"].update(gains=7))
    with pytest.raises(ValueError, match="missing"):
        load(lambda r: r["scenarios"].pop("TAX-CUSTOM"))
    with pytest.raises(ValueError, match="circle"):
        load(lambda r: r["scenarios"]["TAX-BASE"].update(inherits="TAX-CUSTOM"))
    with pytest.raises(ValueError, match="no rule for"):
        load(lambda r: r["scenarios"]["TAX-BASE"]["rules"].pop("greek_stock"))


# ---- spreads and share taxes in the ledger -----------------------------------------------------
def test_half_the_spread_is_paid_on_each_side() -> None:
    m = SpreadModel({"E": 20.0}, default_bps=10.0)
    assert m.execution_price("E", 100.0, sell=False) == pytest.approx(100.10)
    assert m.execution_price("E", 100.0, sell=True) == pytest.approx(99.90)
    assert m.execution_price("X", 100.0, sell=False) == pytest.approx(100.05)
    assert SpreadModel({"E": 20.0}, multiplier=2.0).bps("E") == 40.0
    with pytest.raises(ValueError, match="zero or more"):
        SpreadModel({"E": -1.0})


def test_spread_and_stamp_duty_reach_the_journal_and_the_lot_cost() -> None:
    from rpp.backtest.ledger import Instrument, Ledger

    costs = replace(ZERO, transaction_taxes={"GB": {"buy": 0.005}})
    share = Instrument("ETF", "EUR", "EU", share_country="GB")
    px = SpreadModel({"ETF": 20.0}).execution_price("ETF", 100.0, sell=False)
    res = Ledger([share], costs, _market()).run(
        [Contribution(_d("2025-01-02"), "EUR", 20_000.0), Trade(_d("2025-01-02"), "ETF", 100, px)],
        _d("2025-01-02"), _d("2025-01-03"),
    )  # fmt: skip
    buy = res.journal[res.journal["kind"] == "buy"].iloc[0]
    assert buy["spread_cost"] == pytest.approx(10.0)
    assert buy["transaction_tax"] == pytest.approx(10_010.0 * 0.005)
    assert res.lots.iloc[0]["cost_eur"] == pytest.approx(10_010.0 * 1.005)
