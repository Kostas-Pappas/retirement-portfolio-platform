"""Step 5.8: random stock sleeves, on made-up companies."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_backtest import IBKR, TAX, _inputs

from rpp.backtest.sleeves import (
    Costs,
    Policy,
    StockPanel,
    build_panel,
    draw,
    expected_quarters,
    largest,
    simulate,
)
from rpp.research.sleeves import SleeveStudy, load_sleeves, run_sleeves
from rpp.research.study import study_kind
from rpp.universe.stocks.eligible import StockRules
from rpp.universe.stocks.returns import weekly_payouts, weekly_returns_eur

REPO = Path(__file__).resolve().parents[1]
FILE = REPO / "config/research/step-5.8-random-stocks.yaml"
RULES = StockRules(1e9, 8000.0, 500.0, 3)
FREE = replace(IBKR, transaction_taxes={})


def _companies(count: int = 80, seed: int = 1) -> dict[str, pd.DataFrame]:
    """Weekly prices from 2019-09 to 2025-12. S0 ends in a takeover, S1 collapses, S2 leaves the
    index, S3 is too small, S4 pays a dividend each year; every third one trades in dollars."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2019-09-06", "2025-12-26", freq="W-FRI")
    lists = pd.date_range("2019-12-31", "2025-09-30", freq="QE")
    months = pd.date_range("2019-09-30", "2025-12-31", freq="ME")
    world = rng.normal(0.001, 0.02, len(weeks))
    weekly, monthly, members, ref = [], [], [], []
    for i in range(count):
        sid = f"S{i}"
        ccy, land = ("USD", "US") if i % 3 == 0 else ("EUR", "FR" if i % 3 == 1 else "DE")
        r = world + rng.normal(0, 0.04, len(weeks))
        px = 100 * np.cumprod(1 + r)
        tr = px.copy()
        if i == 4:
            tr = px * 1.04 ** ((weeks.year - 2019).to_numpy())
        n = len(weeks)
        if i in (0, 1):
            n = 130
            if i == 1:
                px[125:] = tr[125:] = px[124] * 0.2
        days = weeks[:n]
        weekly.append(pd.DataFrame({"id": sid, "date": days, "tr": tr[:n], "px": px[:n],
                                    "currency": ccy}))  # fmt: skip
        size = 0.5e9 if i == 3 else (i + 2) * 1e9
        monthly.append(pd.DataFrame({"id": sid, "month": months, "market_cap_eur": size,
                                     "traded_value_eur": 1e8, "trading_days": 21.0}))  # fmt: skip
        mine = lists[lists <= days[-1]] if n < len(weeks) else lists
        mine = mine[:8] if i == 2 else mine
        members.append(pd.DataFrame({"index": "BIG Index", "region": "europe", "list_date": mine,
                                     "id": sid}))  # fmt: skip
        ref.append({"id": sid, "crncy": ccy, "cntry_of_risk": land, "fundamental_ticker": sid})
    fx = pd.DataFrame({"currency": "USD", "date": weeks, "per_eur": 1.1})
    out = {"weekly": pd.concat(weekly), "monthly": pd.concat(monthly), "fx": fx,
           "members": pd.concat(members), "reference": pd.DataFrame(ref)}  # fmt: skip
    return {k: v.reset_index(drop=True) for k, v in out.items()}


@pytest.fixture(scope="module")
def panel() -> StockPanel:
    return _panel(_companies())


def _panel(t: dict[str, pd.DataFrame]) -> StockPanel:
    from rpp.universe.stocks.eligible import eligible

    s = weekly_returns_eur(t)
    days = pd.date_range("2019-09-01", "2025-12-31")
    cash = pd.Series(1.0001 ** np.arange(len(days)), days)
    fx = pd.Series(1.1, days)
    return build_panel(s.ret, weekly_payouts(t, s.log), eligible(t, RULES), t, cash, fx, IBKR, TAX,
                       0.05)  # fmt: skip


def _costs(p: StockPanel, multiplier: float = 1.0) -> Costs:
    usd = np.full(len(p.list_week), 1.1)
    return Costs(IBKR, usd, np.array([2e-4, 3e-4]), 5e-4, 3e-4, multiplier)


def _etf(p: StockPanel) -> np.ndarray:
    return np.random.default_rng(3).normal(0.001, 0.01, (len(p.weeks), 2))


def test_the_study_file_loads() -> None:
    s = load_sleeves(FILE)
    assert study_kind(FILE) == "sleeves"
    assert s.control == {"EQ_GLOBAL": 0.64, "EQ_EMERGING": 0.08, "FI_EUR_GOVT": 0.2,
                         "FI_UST_EURH": 0.08}  # fmt: skip
    assert s.counts == [10, 15, 20, 30] and s.sleeves == 10_000


def test_dividends_are_taxed_and_a_correction_is_not_a_dividend(panel: StockPanel) -> None:
    t = _companies()
    s = weekly_returns_eur(t)
    paid = weekly_payouts(t, s.log)
    assert (paid["S4"] > 1e-9).sum() == 6 and (paid.drop(columns="S4") < 1e-9).all().all()
    k = int(np.argmax(paid["S4"].to_numpy()))
    i = panel.ids.index("S4")  # a French company
    rate = TAX.withholding_rate("FR")[0]
    want = s.ret["S4"].iloc[k] - rate * paid["S4"].iloc[k]
    assert panel.ret[k, i] == pytest.approx(want)
    # A country that withholds nothing: the Greek 5% remains.
    t["reference"]["cntry_of_risk"] = "GB"
    assert _panel(t).ret[k, i] == pytest.approx(s.ret["S4"].iloc[k] - 0.05 * paid["S4"].iloc[k])


def test_ended_shares_earn_the_overnight_rate_and_a_collapse_loses_all(panel: StockPanel) -> None:
    bid, bust = panel.ids.index("S0"), panel.ids.index("S1")
    assert panel.ret[130:, bid] == pytest.approx(1.0001**7 - 1)
    assert panel.ret[130, bust] == -1.0
    assert panel.ret[131:, bust] == pytest.approx(1.0001**7 - 1)
    after = panel.list_week >= 130
    assert not panel.ok[after][:, [bid, bust]].any() and not panel.keep[after][:, [bid, bust]].any()
    assert "S3" not in panel.ids  # never large enough


def test_draws_hold_only_what_could_be_held(panel: StockPanel) -> None:
    got = draw(panel, 1, 400, 12, 0.15, [1, 2])
    assert got.shape == (len(panel.list_week) - 1, 400, 12)
    for k, now in enumerate(got):
        q = 1 + k
        assert all(len(set(row)) == 12 for row in now)
        assert panel.keep[q, now].all()
        fresh = now if k == 0 else now[now != got[k - 1]]
        assert panel.ok[q, fresh].all()
    # Replaced by chance: 1 - exp(-0.15 / 4) a quarter, plus the few that had to go.
    share = float((got[1:] != got[:-1]).mean())
    assert 0.036 < share < 0.045
    assert (draw(panel, 1, 400, 12, 0.15, [1, 2]) == got).all()
    assert (draw(panel, 1, 400, 12, 0.15, [1, 3]) != got).any()
    # In proportion to size, the larger half is drawn far more often.
    big = draw(panel, 1, 400, 12, 0.15, [1, 2], by_size=True)[0]
    assert panel.size[1, big].mean() > 1.25 * panel.size[1, got[0]].mean()


def test_the_future_does_not_change_the_past(panel: StockPanel) -> None:
    t = _companies()
    late = t["weekly"]["date"] > "2023-06-30"
    t["weekly"].loc[late, ["tr", "px"]] *= 3.0
    other = _panel(t)
    assert other.ids == panel.ids
    cut = int(panel.weeks.get_loc(pd.Timestamp("2023-06-30")))
    k = int((panel.list_week <= cut).sum())
    a, b = (draw(p, 0, 50, 10, 0.15, [5]) for p in (panel, other))
    assert (a[:k] == b[:k]).all()
    pol = Policy(0.2, min_trade_eur=500)
    w = np.array([0.6, 0.4])
    x, y = (simulate(p, 0, d, _etf(p), w, pol, _costs(p), 4e5).wealth
            for p, d in ((panel, a), (other, b)))  # fmt: skip
    n = cut - int(panel.list_week[0]) + 1
    assert np.array_equal(x[:n], y[:n]) and not np.allclose(x[-1], y[-1])


def _by_hand(
    p: StockPanel, picks: np.ndarray, etf_ret: np.ndarray, w: np.ndarray, pol: Policy,
    multiplier: float,
) -> list[float]:  # fmt: skip
    """The same policy for one sleeve, written out with the ledger's own fee functions."""
    fx = 1.1
    n = picks.shape[1]

    def fee(i: int, eur: float, q: int, sell: bool) -> float:
        if eur <= 0:
            return 0.0
        if p.us[i]:
            price = p.unit_eur[q, i] * fx
            c = FREE.stock_us.cost(eur * fx / price, price, sell=sell) / fx + eur * 3e-4
        else:
            c = FREE.stock_eu.cost(eur, 1.0, sell=sell)
        duty = (p.tax_sell if sell else p.tax_buy)[i]
        return (c + eur * 5e-4 + eur * duty) * multiplier

    held: dict[int, float] = {}
    etf = [0.0, 0.0]
    out = []
    lists = list(p.list_week)
    for t in range(lists[0], len(p.weeks)):
        if t > lists[0]:
            held = {i: v * (1 + p.ret[t, i]) for i, v in held.items()}
            etf = [v * (1 + etf_ret[t, j]) for j, v in enumerate(etf)]
        total = sum(held.values()) + sum(etf) if t > lists[0] else 4e5
        if t in lists:
            q = lists.index(t)
            now = [int(i) for i in picks[q]]
            whole = sum(p.size[q, i] for i in now)
            cost, new = 0.0, {}
            for i in now:
                goal = pol.sleeve * total * (p.size[q, i] / whole if pol.by_size else 1 / n)
                old = held.get(i, 0.0)
                if i in held and abs(goal - old) < pol.min_trade_eur:
                    goal = old
                cost += fee(i, abs(goal - old), q, goal < old)
                new[i] = goal
            for i, v in held.items():
                if i not in new and p.trades[q, i]:
                    cost += fee(i, v, q, True)
            held = new
            left = total - sum(held.values())
            for j in range(2):
                move = abs(left * w[j] - etf[j])
                half = (2e-4, 3e-4)[j]
                cost += (FREE.stock_eu.cost(move, 1.0) + move * half) * multiplier
            etf = [(left - cost) * w[j] for j in range(2)]
        out.append(sum(held.values()) + sum(etf))
    return out


@pytest.mark.parametrize("by_size", [False, True])
def test_one_sleeve_by_hand(panel: StockPanel, by_size: bool) -> None:
    picks = draw(panel, 0, 30, 8, 0.6, [9])
    pol = Policy(0.2, by_size=by_size, min_trade_eur=500)
    w, etf = np.array([0.7, 0.3]), _etf(panel)
    got = simulate(panel, 0, picks, etf, w, pol, _costs(panel, 1.5), 4e5)
    for s in (0, 7, 29):
        assert got.wealth[:, s] == pytest.approx(_by_hand(panel, picks[:, s], etf, w, pol, 1.5))


def test_an_ended_share_is_turned_into_cash_without_a_fee(panel: StockPanel) -> None:
    bid = panel.ids.index("S0")
    over = int(np.argmax(panel.list_week >= 130))  # the first list after the takeover
    picks = np.tile(np.array([panel.ids.index(f"S{i}") for i in (10, 11, 12)] + [bid]),
                    (len(panel.list_week), 1, 1)).astype(np.int32)  # fmt: skip
    picks[over:, 0, 3] = panel.ids.index("S13")
    pol, w, etf = Policy(0.2, min_trade_eur=500), np.array([0.7, 0.3]), _etf(panel)
    assert not panel.trades[over, bid] and panel.trades[over - 1, bid]
    got = simulate(panel, 0, picks, etf, w, pol, _costs(panel), 4e5).wealth[:, 0]
    assert got == pytest.approx(_by_hand(panel, picks[:, 0], etf, w, pol, 1.0))
    sold = replace(panel, trades=np.ones_like(panel.trades))
    fee = simulate(sold, 0, picks, etf, w, pol, _costs(panel), 4e5).wealth[:, 0]
    k = int(panel.list_week[over] - panel.list_week[0])
    assert (fee[:k] == got[:k]).all() and fee[k] < got[k]


def test_a_missing_market_value_is_the_last_known_one() -> None:
    t = _companies()
    mine = t["monthly"]["id"].eq("S10")
    month = t["monthly"]["month"]
    t["monthly"].loc[mine & (month >= "2022-01-01"), "market_cap_eur"] = 50e9
    gap = (month >= "2021-01-01") & (month < "2022-01-01")
    t["monthly"].loc[mine & gap, "market_cap_eur"] = np.nan
    p = _panel(t)
    size = pd.Series(p.size[:, p.ids.index("S10")], p.weeks[p.list_week])
    assert (size[:"2022-01-15"] == 12e9).all()
    assert (size["2022-03-01":] == 50e9).all()


def test_drifting_companies_keep_their_proportions(panel: StockPanel) -> None:
    picks = draw(panel, 0, 5, 6, 0.0, [4])
    free = _costs(panel, 0.0)
    w = np.array([0.7, 0.3])
    p = simulate(panel, 0, picks, _etf(panel), w, Policy(0.2, drift=True), free, 4e5)
    same = (picks == picks[0]).all(axis=(0, 2))
    assert same.any()
    s = int(np.flatnonzero(same)[0])
    # Without a replacement the sleeve is a buy-and-hold basket.
    growth = np.cumprod(1 + panel.ret[panel.list_week[0] + 1 :][:, picks[0, s]], axis=0).mean(1)
    assert np.cumprod(1 + p.sleeve_ret[:, s]) == pytest.approx(growth)


def test_the_average_sleeve_earns_what_is_expected(panel: StockPanel) -> None:
    picks = draw(panel, 0, 4000, 10, 0.3, [6])
    p = simulate(panel, 0, picks, _etf(panel), np.array([0.7, 0.3]), Policy(0.2),
                 _costs(panel, 0.0), 4e5)  # fmt: skip
    want = expected_quarters(panel, 0, 0.3)
    at = [*(panel.list_week - panel.list_week[0]), len(p.sleeve_ret)]
    for k, q in enumerate(want):
        r = np.prod(1 + p.sleeve_ret[at[k] : at[k + 1]], axis=0) - 1
        assert abs(r.mean() - q) < 4 * r.std() / np.sqrt(r.size) + 1e-3


def test_the_largest_companies_keep_their_place(panel: StockPanel) -> None:
    got = largest(panel, 0, 5)
    names = [{panel.ids[i] for i in row[0]} for row in got]
    assert all(s == {"S75", "S76", "S77", "S78", "S79"} for s in names)
    assert (got == got[0]).all()


def _study() -> SleeveStudy:
    s = load_sleeves(FILE)
    # The made-up companies are few and all alike, so the limits of the real study do not apply.
    limits = {**s.limits, "expected_growth_gap": 0.01, "zero_alpha_gap": 0.002,
              "tracking_ratio": [1.2, 2.5], "control_growth_gap": 0.002}  # fmt: skip
    return replace(
        s, etf_book={"A": 0.5, "B": 0.3}, stand_in="A", sleeves=300, counts=[5, 10],
        windows=[replace(s.windows[0], start=date(2020, 1, 1)),
                 replace(s.windows[1], start=date(2022, 1, 1))],
        sensitivities=s.sensitivities[2:4], limits=limits,
    )  # fmt: skip


def test_the_whole_study_on_made_up_data() -> None:
    x = _inputs()
    days = pd.bdate_range("2019-08-30", "2025-12-31")
    fx = x.data.prices["id"].eq("EURUSD Curncy")
    index = pd.DataFrame({"id": "I Index", "field": "px_last", "value_date": days,
                          "value": 100 * 1.0004 ** np.arange(len(days))})  # fmt: skip
    prices = x.data.prices
    first = prices[fx].iloc[[0]]
    early = pd.concat([first.assign(value_date=pd.Timestamp("2019-08-30")),
                       first.assign(id="ESTRON Index", value=2.0,
                                    value_date=pd.Timestamp("2019-08-30")),
                       first.assign(id="CPALEMU Index", value=100.0,
                                    value_date=pd.Timestamp("2019-08-31"))])  # fmt: skip
    data = replace(x.data, prices=pd.concat([prices, early, index], ignore_index=True))
    x = replace(x, data=data, blocks=[replace(b, group="equity" if b.id == "A" else "bonds")
                                      for b in x.blocks if b.id in "AB"])  # fmt: skip
    rep = run_sleeves(_study(), x, _companies(), RULES, "test")
    c = rep.tables["checks"]
    assert rep.passed, c[~c["result"]].to_string()
    s = rep.tables["sleeves"]
    assert len(s) == 2 * 2 * 2 * 2 and len(rep.paths) == len(s) * 300
    zero = s[s["reading"].eq("zero alpha") & s["weights"].eq("equal") & s["window"].eq("primary")]
    five, ten = zero.iloc[0], zero.iloc[1]
    assert five["tracking_error_p50"] > ten["tracking_error_p50"]
    assert five["equity_risk_share_p50"] > ten["equity_risk_share_p50"] > 0
    assert five["equity_capital_share_p50"] == pytest.approx(0.2 / 0.7)
    h = rep.tables["hurdle_alpha"]
    assert len(h) == len(s) and h["alpha"].notna().all()
    assert set(h.loc[h["quoted"], "reading"]) == {"as happened"}
    assert (rep.tables["below_size_floor"]["below_size_floor"] == 0).all()


def test_a_change_of_company_is_two_orders(panel: StockPanel) -> None:
    a, b, c = np.flatnonzero(panel.keep.all(0) & panel.ok.all(0))[:3]
    picks = np.empty((len(panel.list_week), 2, 2), dtype=np.int32)
    picks[:] = a, b
    picks[5:, 0, 1] = c
    # Changes of weight are too small to be traded, so only the exchange of b for c is left.
    policy = Policy(0.2, min_trade_eur=1e9)
    got = simulate(panel, 0, picks, _etf(panel), np.array([0.7, 0.3]), policy, _costs(panel), 4e5)
    assert got.orders.tolist() == [2, 0]
    # Everything is traded: a sale or a purchase per company and list, two for the exchange.
    got = simulate(panel, 0, picks, _etf(panel), np.array([0.7, 0.3]), Policy(0.2), _costs(panel),
                   4e5)  # fmt: skip
    lists = len(panel.list_week) - 1
    assert got.orders.tolist() == [2 * lists + 1, 2 * lists]
