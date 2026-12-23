"""Step 5.6: performance and risk figures, by hand and against independent libraries (QuantStats,
SciPy), as the gate of step 5.6 asks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import quantstats.stats as qs
from scipy import optimize, stats

from rpp.analytics import attribution as attr
from rpp.analytics import exposure, risk
from rpp.analytics import performance as perf
from rpp.portfolio.definitions import Portfolio
from rpp.repro import correlated_normal
from rpp.universe.etf.registry import Block

DAYS = pd.bdate_range("2010-01-04", "2024-12-31")


def _returns(seed: int = 3, df: float = 6.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(0.0003 + 0.007 * rng.standard_t(df, len(DAYS)), DAYS)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_against_quantstats(seed: int) -> None:
    r = _returns(seed)
    n = 252
    assert risk.volatility(r, n) == pytest.approx(qs.volatility(r, periods=n), rel=1e-9)
    assert risk.sharpe(r, n) == pytest.approx(qs.sharpe(r, periods=n), rel=1e-9)
    assert risk.sortino(r, n) == pytest.approx(qs.sortino(r, periods=n), rel=1e-9)
    dd = perf.drawdowns(r)
    assert dd[0].depth == pytest.approx(qs.max_drawdown(r), rel=1e-9)
    assert perf.drawdown_series(r).to_numpy() == pytest.approx(
        qs.to_drawdown_series(r).to_numpy(), abs=1e-12
    )
    assert perf.wealth_index(r).iloc[-1] - 1 == pytest.approx(qs.comp(r), rel=1e-9)
    for level in (0.95, 0.99):
        # QuantStats' value at risk is the normal one, as a (negative) return.
        assert risk.var_cvar(r, level, "normal")[0] == pytest.approx(
            -qs.value_at_risk(r, confidence=level), rel=1e-9
        )
    ours = perf.monthly_returns(r)
    theirs = r.groupby([r.index.year, r.index.month]).apply(qs.comp)
    assert ours.to_numpy() == pytest.approx(theirs.to_numpy(), abs=1e-12)


def test_shortfall_against_scipy() -> None:
    r = _returns()
    x = r.to_numpy()
    for level in (0.95, 0.99):
        a = 1 - level
        var, es = risk.var_cvar(r, level, "historical")
        assert var == pytest.approx(-np.quantile(x, a))
        assert es == pytest.approx(-np.sort(x)[: int(np.ceil(a * (len(x) - 1)))].mean(), rel=1e-6)
        # The normal shortfall is the mean of the normal tail, integrated by SciPy.
        d = stats.norm(x.mean(), x.std(ddof=1))
        tail = d.expect(lambda v: v, lb=-np.inf, ub=d.ppf(a)) / a
        assert risk.var_cvar(r, level, "normal")[1] == pytest.approx(-tail, rel=1e-6)
        # Cornish-Fisher with SciPy's skewness and kurtosis.
        z, s, k = stats.norm.ppf(a), stats.skew(x), stats.kurtosis(x)
        q = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
        v, e = risk.var_cvar(r, level, "cornish_fisher")
        assert v == pytest.approx(-(x.mean() + x.std(ddof=1) * q), rel=1e-9)
        assert e > v


def test_cornish_fisher_is_missing_where_it_is_not_a_quantile() -> None:
    r = pd.Series(np.r_[np.full(400, 0.001), -0.3], pd.bdate_range("2020-01-01", periods=401))
    assert all(np.isnan(v) for v in risk.var_cvar(r, 0.99, "cornish_fisher"))
    # With no skewness or excess kurtosis it is the normal figure.
    assert risk._cf_z(-1.5, 0.0, 0.0) == pytest.approx(-1.5)


def test_money_weighted_return() -> None:
    days = pd.DatetimeIndex(["2020-01-01", "2021-01-01", "2023-01-01"])
    # 1,000 at 5% for three years and 500 at 5% for two.
    y1, y2 = [(days[2] - d).days / 365.25 for d in days[:2]]
    end = 1_000 * 1.05**y1 + 500 * 1.05**y2
    flows = pd.Series([1_000.0, 500.0, 0.0], days)
    assert perf.money_weighted(end, flows) == pytest.approx(0.05)
    flows = pd.Series([1_000.0, -200.0, 0.0], days)
    want = optimize.brentq(lambda x: 1_000 * (1 + x) ** y1 - 200 * (1 + x) ** y2 - 1_300, -0.5, 1)
    assert perf.money_weighted(1_300, flows) == pytest.approx(want)


def test_time_weighted_return_ignores_flows() -> None:
    days = pd.bdate_range("2024-01-01", periods=3)
    nav = pd.Series([99.0, 158.9, 143.01], days)  # 100 in (cost 1), then 50 in, then -10%
    r = perf.twr_returns(nav, pd.Series([100.0, 50.0, 0.0], days))
    assert r.to_numpy() == pytest.approx([-0.01, 0.10, -0.10])
    assert perf.cagr(r) < 0


def test_drawdown_dates_and_recovery() -> None:
    days = pd.bdate_range("2024-01-01", periods=7)
    w = pd.Series([1.0, 1.1, 0.88, 0.99, 1.1, 1.2, 1.14], days)
    r = w.pct_change().fillna(0.0)
    first, second = perf.drawdowns(r)
    assert first.depth == pytest.approx(-0.20)
    assert (first.peak, first.trough, first.recovered) == (days[1], days[2], days[4])
    assert second.recovered is None and second.depth == pytest.approx(-0.05)
    # A fall on the very first day counts from the money put in.
    assert perf.drawdowns(pd.Series([-0.01, 0.0], days[:2]))[0].depth == pytest.approx(-0.01)


def test_real_returns_and_rolling() -> None:
    r = pd.Series(0.0, DAYS)
    months = pd.date_range("2009-12-31", "2024-11-30", freq="ME")
    hicp = pd.Series(100 * 1.002 ** np.arange(len(months)), months)
    real = perf.real_returns(r, hicp)
    assert (1 + real).prod() == pytest.approx(1.002**-179)  # November 2024 is the last level
    with pytest.raises(ValueError, match="no HICP"):
        perf.deflator(hicp.iloc[2:], DAYS)
    steady = pd.Series(1.05 ** (1 / 260.89) - 1, DAYS)
    roll = perf.rolling(steady, 3)
    assert roll.to_numpy() == pytest.approx(0.05, abs=0.002)
    assert perf.window_return(steady, "2009-01-01", "2010-06-30") is None


def test_risk_contributions_add_up_and_match_a_nudge() -> None:
    rng = np.random.default_rng(8)
    cov = np.array([[4, 1, 0.5], [1, 1, -0.2], [0.5, -0.2, 2]]) / 1e4
    x = pd.DataFrame(correlated_normal(rng, np.zeros(3), cov, 3_000), columns=list("ABC"))
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    c = attr.volatility_contributions(w, x.cov())
    port = (x * w).sum(axis=1)
    assert c.sum() == pytest.approx(port.std())
    up = w.copy()
    up["A"] += 1e-6
    slope = ((x * up).sum(axis=1).std() - port.std()) / 1e-6
    assert c["A"] == pytest.approx(w["A"] * slope, rel=1e-4)
    es = attr.shortfall_contributions(w, x, 0.95)
    assert es.sum() == pytest.approx(risk.var_cvar(port, 0.95, "historical")[1])


def test_equity_risk_budget_by_hand() -> None:
    # Equity: A (ETF 30, stock sleeve 20) and C (ETF 20). Volatilities 20% and 10%, uncorrelated.
    p = Portfolio("X", "", {"etf": {"A": 0.3, "B": 0.3, "C": 0.2}, "stock": {"A": 0.2}})
    cov = pd.DataFrame(np.diag([0.04, 0.01, 0.01]), list("ABC"), list("ABC"))
    groups = {"A": "equity", "B": "fixed_income", "C": "equity"}
    b = attr.equity_budget(p, groups, cov)
    assert b["equity_weight"] == pytest.approx(0.7)
    assert b["sleeve_share_of_equity_capital"] == pytest.approx(2 / 7)
    # Equity variance is (0.5^2 x 0.04 + 0.2^2 x 0.01) / 0.7^2; the sleeve has 0.2 x 0.5 x 0.04.
    assert b["sleeve_share_of_equity_risk"] == pytest.approx(0.004 / 0.0104)
    # Of the whole portfolio the bonds take 0.3^2 x 0.01 = 0.0009 more.
    assert b["sleeve_share_of_portfolio_risk"] == pytest.approx(0.004 / 0.0113)
    bonds = attr.equity_budget(Portfolio("Y", "", {"etf": {"B": 1.0}}), groups, cov)
    assert np.isnan(bonds["sleeve_share_of_equity_risk"])


def test_look_through_adds_funds_and_measures_concentration() -> None:
    blocks = {
        b: Block(b, g, "", None, None, ())
        for b, g in (("W", "equity"), ("E", "equity"), ("FI_X", "fixed_income"),
                     ("FI_UST_UNHEDGED", "fixed_income"), ("N", "equity"))
    }  # fmt: skip
    p = Portfolio("X", "", {"etf": {"W": 0.5, "E": 0.1, "FI_X": 0.2, "FI_UST_UNHEDGED": 0.1,
                                    "N": 0.1}})  # fmt: skip
    h = pd.DataFrame(
        [("W", "2025-12-31", "AAA US Equity", 0.6), ("W", "2025-12-31", "BBB GR Equity", 0.2),
         ("W", "2024-12-31", "OLD US Equity", 1.0), ("W", "2025-12-31", "USD Curncy", 0.2),
         ("E", "2025-12-31", "AAA US Equity", 0.5), ("E", "2025-12-31", "CCC TB Equity", 0.5)],
        columns=["fund", "as_of_date", "security", "weight"],
    )  # fmt: skip
    ex = exposure.look_through(p, blocks, {b: b for b in blocks}, h, pd.Timestamp("2026-06-30"))
    w = ex.set_index("name")["weight"]
    # Shares of W are rescaled without its cash line: AAA 75% x 50 + 50% x 10.
    assert w["AAA US Equity"] == pytest.approx(0.425) and "OLD US Equity" not in w
    assert w["BBB GR Equity"] == pytest.approx(0.125)
    by_ccy = ex.groupby("currency")["weight"].sum()
    assert by_ccy["USD"] == pytest.approx(0.525) and by_ccy["EUR"] == pytest.approx(0.325)
    assert by_ccy["other"] == pytest.approx(0.15)  # Thai baht, and N without holdings
    c = exposure.concentration(ex)
    shares = np.array([0.425, 0.125, 0.05, 0.1]) / 0.7
    assert c["largest"] == pytest.approx(0.425) and c["top10"] == pytest.approx(0.7)
    assert c["effective_names"] == pytest.approx(1 / (shares**2).sum())
