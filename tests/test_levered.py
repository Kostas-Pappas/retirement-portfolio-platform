"""The three levered strategies: worked examples, no look-ahead, futures accounting."""

import numpy as np
import pandas as pd
import pytest

from rpp.research.levered import (
    Future,
    QsRsi,
    VolMa,
    equal_weight,
    qs_rsi,
    qs_rsi_signal,
    run_futures,
    short_term_weights,
    stop_exits,
    trades,
    vix_expiry,
    vol_edge_target,
    vol_ma_signal,
)

FREE = Future(multiplier=1.0, cost_rate=0.0)


def made_up(n: int = 700, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n)
    vol = 0.012 * np.exp(np.sin(np.arange(n) / 40) * 0.6)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0005, 1, n) * vol)), days)
    open_ = close.shift().fillna(100.0) * np.exp(rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.005, n)))
    vix = pd.Series(18 + 8 * np.sin(np.arange(n) / 25) + rng.normal(0, 1.5, n), days)
    vix3m = 19 + 0.5 * (vix - 18)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "vix": vix, "vix3m": vix3m}
    )


def signals(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "vol": vol_ma_signal(d["close"]),
        "rsi": qs_rsi_signal(d["high"], d["low"], d["close"]),
        "rsi_trend": qs_rsi_signal(d["high"], d["low"], d["close"], QsRsi(trend_filter=200)),
        "edge": vol_edge_target(d["vix"], d["vix3m"], d["close"]),
    })  # fmt: skip


def one(prices: pd.Series) -> dict[str, pd.DataFrame]:
    return {"prices": prices.to_frame("F"), "split": pd.DataFrame(1.0, prices.index, ["F"])}


def flat(days: pd.DatetimeIndex, value: float) -> pd.Series:
    return pd.Series(value, days)


def test_later_prices_never_change_an_earlier_signal() -> None:
    d = made_up()
    base = signals(d)
    assert (base != 0).any().all()
    for cut in (260, 400, 555):
        other = d.copy()
        other.iloc[cut:] = made_up(seed=9).iloc[cut:]
        pd.testing.assert_frame_equal(signals(other).iloc[:cut], base.iloc[:cut])


def test_vol_ma_needs_both_conditions() -> None:
    d = made_up()["close"]
    r = d.pct_change()
    calm = r.rolling(40).std() < r.rolling(252).std()
    rising = d.rolling(21).mean() > d.rolling(180).mean()
    s = vol_ma_signal(d)
    assert ((s == 1) == (calm & rising)).all()
    assert (calm & ~rising).any() and (rising & ~calm).any()
    assert (s.iloc[:252] == 0).all()
    with pytest.raises(ValueError):
        VolMa(vol_short=252, vol_long=40)


def test_qs_rsi_by_hand() -> None:
    days = pd.bdate_range("2024-01-01", periods=5)
    close = pd.Series([10.0, 11.0, 10.0, 9.0, 10.0], days)
    high, low = close + 1, close - 1
    # RSI(3), Wilder from the first change: up 1, .667, .444, .630; down 0, .333, .556, .370
    # day place 50; five-day range 8 to 12, close at 50
    assert qs_rsi(high, low, close).iloc[-1] == pytest.approx((62.963 + 50 + 50) / 3, abs=1e-3)


def test_qs_rsi_enters_low_and_leaves_high_or_after_ten_days(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    days = pd.bdate_range("2024-01-01", periods=20)
    score = pd.Series([50, 19, 30, 61, 50, 20, 15, *[40] * 13], days, dtype=float)
    monkeypatch.setattr("rpp.research.levered.qs_rsi", lambda *_: score)
    s = qs_rsi_signal(score, score, score)
    # in on day 1, out on day 3 (above 60); 20 is not below 20; in on day 6, out on day 16
    assert list(np.flatnonzero(s)) == [1, 2, *range(6, 16)]


@pytest.mark.parametrize(
    ("vix", "vix3m", "expected"),
    [  # realised volatility of the made-up index is 20
        (25.0, 27.0, (-0.2, -0.2, -0.2, -0.25)),
        (15.0, 17.0, (-0.2, 0.0, -0.1, -0.075)),
        (15.0, 14.0, (-0.2, 0.0, 0.2, 0.15)),
        (25.0, 24.0, (-0.2, -0.2, 0.0, 0.0)),
    ],
)
def test_volatility_edge_table(vix: float, vix3m: float, expected: tuple[float, ...]) -> None:
    days = pd.bdate_range("2024-01-01", periods=11)
    step = 0.20 / np.sqrt(252) / np.sqrt(10 / 9)  # +step, -step: standard deviation 20% a year
    spy = pd.Series(np.cumprod([100.0, *[1 + step, 1 - step] * 5]), days)
    got = [
        vol_edge_target(flat(days, vix), flat(days, vix3m), spy, v).iloc[-1]
        for v in ("passive", "evrp", "dual", "dynamic")
    ]
    assert got == pytest.approx(expected)


def test_vix_expiries() -> None:
    known = {(2018, 2): "2018-02-14", (2024, 6): "2024-06-18", (2019, 3): "2019-03-19",
             (2020, 3): "2020-03-18", (2021, 5): "2021-05-19", (2022, 3): "2022-03-15",
              (2026, 12): "2026-12-16"}  # fmt: skip
    assert {k: str(vix_expiry(*k).date()) for k in known} == known


def test_vix_roll_moves_a_little_every_day() -> None:
    ends = {f"{m:02d}": vix_expiry(2024, m) for m in range(1, 6)}
    w = short_term_weights(pd.bdate_range("2024-02-13", "2024-03-19"), ends)
    assert w.sum(axis=1).to_numpy() == pytest.approx(1.0)
    # At the close before the February expiry everything is in March; at the next one, in April.
    assert w.loc["2024-02-13", "03"] == 1.0
    assert w.loc["2024-03-19", "04"] == 1.0
    assert w["03"].iloc[:-1].is_monotonic_decreasing


def test_the_signal_day_is_not_earned() -> None:
    days = pd.bdate_range("2024-01-01", periods=4)
    price = pd.Series([100.0, 110.0, 121.0, 121.0], days)
    target = pd.Series([0.0, 1.0, 0.0, 0.0], days)
    zero, par = flat(days, 0.0), flat(days, 1.0)
    first = run_futures(target, future=FREE, cash=zero, fx=par, lag=1, **one(price))
    late = run_futures(target, future=FREE, cash=zero, fx=par, lag=2, **one(price))
    assert first.nav.tolist() == pytest.approx([1.0, 1.0, 1.1, 1.1])
    assert late.nav.tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        run_futures(target, future=FREE, cash=zero, fx=par, lag=0, **one(price))


def test_currency_touches_the_gain_only_and_the_account_earns_interest() -> None:
    days = pd.bdate_range("2024-01-01", periods=2)
    price = pd.Series([100.0, 101.0], days)
    fx = pd.Series([1.0, 0.5], days)
    r = run_futures(flat(days, 3.0), future=FREE, cash=flat(days, 0.001), fx=fx, **one(price))
    assert r.nav.iloc[-1] == pytest.approx(1 + 0.03 * 0.5 + 0.001)


def test_a_roll_earns_no_price_gap_and_pays_twice() -> None:
    days = pd.bdate_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"A": [100.0, 100.0, np.nan], "B": [np.nan, 110.0, 110.0]}, days)
    split = pd.DataFrame({"A": [1.0, 0.0, 0.0], "B": [0.0, 1.0, 1.0]}, days)
    r = run_futures(flat(days, 1.0), prices, split, Future(1.0, 0.001), flat(days, 0.0),
                    flat(days, 1.0))  # fmt: skip
    assert r.nav.iloc[-1] == pytest.approx(1 - 0.003, abs=1e-5)


def test_whole_contracts_and_band() -> None:
    days = pd.bdate_range("2024-01-01", periods=3)
    price = pd.Series([100.0, 104.0, 104.0], days)
    args = {"future": Future(0.2, 0.0), "cash": flat(days, 0.0), "fx": flat(days, 1.0)}
    r = run_futures(flat(days, 3.0), capital=1000.0, whole=True, **args, **one(price))
    assert r.exposure.iloc[0] == pytest.approx(3.0)
    assert r.nav.iloc[1] == pytest.approx(1000 + 150 * 0.2 * 4)
    kept = run_futures(flat(days, 0.2), band=0.02, **args, **one(price))
    assert kept.exposure.iloc[1] == pytest.approx(0.2 * 1.04 / 1.008)


def test_stop_leaves_during_the_day_and_waits_for_a_fresh_signal() -> None:
    days = pd.bdate_range("2024-01-01", periods=6)
    close = pd.Series([100.0, 99.0, 99.0, 99.0, 100.0, 100.0], days)
    open_ = pd.Series([100.0, 100.0, 99.0, 99.0, 99.0, 100.0], days)
    low = pd.Series([100.0, 98.0, 99.0, 99.0, 99.0, 100.0], days)
    s = pd.Series([1.0, 1.0, 1.0, 0.0, 1.0, 1.0], days)
    held, exits = stop_exits(s, open_, low, close, threshold=0.05, leverage=3)
    assert held.tolist() == [1, 0, 0, 0, 1, 1]
    assert exits.iloc[1] == pytest.approx(1 - 0.05 / 3) and exits.notna().sum() == 1
    r = run_futures(held * 3, future=FREE, cash=flat(days, 0.0), fx=flat(days, 1.0),
                    stop_ratio=exits, **one(close))  # fmt: skip
    assert r.nav.iloc[1] == pytest.approx(0.95)
    again, _ = stop_exits(s, open_, low, close, threshold=0.05, leverage=3, reentry="next bar")
    assert again.tolist() == [1, 1, 1, 0, 1, 1]
    _, out = stop_exits(s, open_ * 0.9, low * 0.8, close, threshold=0.05, leverage=3)
    assert out.iloc[1] == pytest.approx(0.9)


def test_equal_weight_drifts_within_the_quarter_and_starts_equal() -> None:
    days = pd.to_datetime(["2024-03-28", "2024-03-29", "2024-04-01"])
    r = pd.DataFrame({"a": [1.0, 0.0, 0.3], "b": [0.0, 0.5, 0.0], "c": [0.0, 0.0, 0.0]}, days)
    got = equal_weight(r)
    assert got.tolist() == pytest.approx([1 / 3, 0.5 / 4, 0.1])


def test_trades_leave_out_an_open_one() -> None:
    days = pd.bdate_range("2024-01-01", periods=5)
    t = trades(pd.Series([0, 1, 1, 0, 1], days), pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], days))
    assert t["return"].tolist() == [1.0]


def test_a_ruined_strategy_stays_ruined_in_the_mix() -> None:
    days = pd.bdate_range("2024-01-02", periods=4)
    price = pd.Series([100.0, 60.0, 60.0, 90.0], days)
    r = run_futures(flat(days, 3.0), future=FREE, cash=flat(days, 0.0), fx=flat(days, 1.0),
                    **one(price))  # fmt: skip
    assert r.returns.tolist() == [-1.0, 0.0, 0.0]
    still = pd.Series(0.0, r.returns.index)
    mix = equal_weight(pd.DataFrame({"a": r.returns, "b": still, "c": still}))
    assert mix.tolist() == pytest.approx([-1 / 3, 0.0, 0.0])
    with pytest.raises(ValueError):
        equal_weight(pd.DataFrame({"a": [0.1, np.nan]}, days[:2]))


def test_whole_contracts_keep_their_number_through_a_roll() -> None:
    days = pd.bdate_range("2024-01-02", periods=5)
    near = np.array([1.0, 0.75, 0.5, 0.25, 0.0])
    split = pd.DataFrame({"A": near, "B": 1 - near}, days)
    prices = pd.DataFrame(10.0, days, ["A", "B"])
    for number in (1, -1, 3):
        r = run_futures(flat(days, number / 10), prices, split, FREE, flat(days, 0.0),
                        flat(days, 1.0), capital=100.0, whole=True)  # fmt: skip
        assert (r.exposure * 100 / 10).tolist() == pytest.approx([number] * 5)


def test_missing_values_are_refused() -> None:
    d = made_up()
    broken = d["close"].copy()
    broken.iloc[453] = np.nan
    with pytest.raises(ValueError):
        vol_ma_signal(broken)
    with pytest.raises(ValueError):
        vol_edge_target(d["vix"], d["vix3m"], broken)
    days, one_day = d.index[:3], flat(d.index[:3], 1.0)
    args = one(d["close"].iloc[:3])
    with pytest.raises(ValueError):
        run_futures(one_day, future=FREE, cash=flat(days[:2], 0.0), fx=one_day, **args)
    with pytest.raises(ValueError):
        run_futures(one_day, future=FREE, cash=0 * one_day, fx=one_day, lag=2,
                    stop_ratio=one_day * np.nan, **args)  # fmt: skip
    with pytest.raises(ValueError):
        stop_exits(one_day, one_day * np.nan, one_day, one_day, threshold=0.05, leverage=3)


def test_a_stopped_trade_ends_at_the_stop() -> None:
    days = pd.bdate_range("2024-01-02", periods=3)
    close = pd.Series([100.0, 92.0, 93.0], days)
    low = pd.Series([99.0, 90.0, 92.0], days)
    for how, count in (("fresh signal", 1), ("next bar", 1)):
        held, exits = stop_exits(flat(days, 1.0), close.shift().bfill(), low, close,
                                 threshold=0.05, leverage=3, reentry=how)  # type: ignore[arg-type]  # fmt: skip
        t = trades(held, close, exits)
        assert len(t) == count and t["return"].iloc[0] == pytest.approx(-0.05 / 3)


def test_the_split_counts_contracts_not_value() -> None:
    days = pd.bdate_range("2024-01-02", periods=2)
    prices = pd.DataFrame({"A": [10.0, 11.0], "B": [30.0, 30.0]}, days)
    split = pd.DataFrame(0.5, days, ["A", "B"])
    r = run_futures(flat(days, 1.0), prices, split, FREE, flat(days, 0.0), flat(days, 1.0))
    assert r.nav.iloc[1] == pytest.approx(41 / 40)  # one of each: 40 becomes 41


def test_costs_fees_and_changes_are_counted() -> None:
    days = pd.bdate_range("2024-01-02", periods=4)
    price, par, zero = flat(days, 100.0), flat(days, 1.0), flat(days, 0.0)
    target = pd.Series([1.0, 1.0, -1.0, 0.0], days)
    r = run_futures(target, future=Future(1.0, 0.0, fee=0.1), cash=zero, fx=par, capital=1000.0,
                    **one(price))  # fmt: skip
    # 10 contracts bought: 1.00; at the next close 9.99 are wanted; then about 20 sold, 10 bought
    assert r.nav.iloc[0] == pytest.approx(999.0)
    assert r.nav.iloc[-1] == pytest.approx(1000 - 0.1 * 40, abs=0.01)
    assert r.costs == pytest.approx(0.004, abs=1e-5)
    assert r.changes == 3


def test_the_band_does_not_hold_a_position_on_the_wrong_side() -> None:
    days = pd.bdate_range("2024-01-02", periods=3)
    target = pd.Series([0.01, -0.005, 0.0], days)
    r = run_futures(target, future=FREE, cash=flat(days, 0.0), fx=flat(days, 1.0), band=0.02,
                    **one(flat(days, 100.0)))  # fmt: skip
    assert r.exposure.tolist() == pytest.approx([0.01, -0.005, 0.0])


def test_a_stop_pays_to_leave() -> None:
    days = pd.bdate_range("2024-01-02", periods=2)
    stop = pd.Series([np.nan, 0.98], days)
    r = run_futures(pd.Series([1.0, 0.0], days), future=Future(1.0, 0.001), cash=flat(days, 0.0),
                    fx=flat(days, 1.0), stop_ratio=stop, **one(flat(days, 100.0)))  # fmt: skip
    assert r.nav.iloc[1] == pytest.approx(1 - 0.001 - 0.02 - 0.001, abs=5e-5)
    assert r.costs == pytest.approx(0.002, abs=1e-5)


def test_qs_rsi_limits_and_trend_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    days = pd.bdate_range("2024-01-01", periods=6)
    score = pd.Series([50.0, 10.0, 60.0, 60.1, 10.0, 50.0], days)
    monkeypatch.setattr("rpp.research.levered.qs_rsi", lambda *_: score)
    assert qs_rsi_signal(score, score, score).tolist() == [0, 1, 1, 0, 1, 1]  # 60 is not above 60
    close = pd.Series([10.0, 9.0, 9.0, 9.0, 12.0, 12.0], days)  # below, then above its average
    assert qs_rsi_signal(close, close, close, QsRsi(trend_filter=2)).tolist() == [0, 0, 0, 0, 1, 1]


def test_vix_equal_to_vix3m_counts_as_contango() -> None:
    d = made_up(30)
    level = flat(d.index, 99.0)  # above the realised volatility
    assert vol_edge_target(level, level, d["close"], "dual").iloc[-1] == -0.2


def test_the_mix_is_reset_every_quarter_and_no_sooner() -> None:
    days = pd.to_datetime(["2024-01-31", "2024-02-01", "2024-03-28", "2024-04-01"])
    r = pd.DataFrame({"a": [1.0, 1.0, 0.0, 0.5], "b": 0.0}, days)
    assert equal_weight(r).tolist() == pytest.approx([0.5, 2.0 / 3, 0.0, 0.25])
