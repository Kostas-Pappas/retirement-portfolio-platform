"""Step 5.7b: risk estimates, optimised weights, target schedules, overfitting diagnostics."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.covariance import ledoit_wolf
from test_backtest import _inputs, _run, _steps

from rpp.backtest.report import Window
from rpp.construction.methods import optimise as opt
from rpp.construction.methods.optimise import Book, Limits, optimise, shortfall
from rpp.construction.risk_models.estimates import (
    Settings,
    conditional_cov,
    scenarios,
    static_cov,
    window,
)
from rpp.research.methods import (
    MethodStudy,
    load_methods,
    quarter_starts,
    run_methods,
    weekly_returns,
    write_methods,
)
from rpp.research.overfit import deflated_sharpe, expected_best, overfit_probability
from rpp.storage.runs import RunStore
from rpp.universe.etf.registry import load_blocks

REPO = Path(__file__).parents[1]
PLAN = REPO / "config/research/step-5.7b.yaml"
BOOKS = {"equity": Book(0.6, ("A", "C")), "bonds": Book(0.4, ("B", "D"))}
WIDE = Limits(0.0, 1.0)


def _returns(seed: int, weeks: int = 260, funds: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    common = rng.standard_t(4, (weeks, 1)) * 0.01
    own = rng.standard_t(4, (weeks, funds)) * np.linspace(0.004, 0.02, funds)
    return np.asarray(common + own)


# ---- risk estimates -------------------------------------------------------------------------
def test_static_estimate_is_ledoit_wolf() -> None:
    x = _returns(1)
    assert static_cov(x) == pytest.approx(ledoit_wolf(x)[0])


def test_conditional_estimate_follows_recent_weeks_and_keeps_a_valid_matrix() -> None:
    x = _returns(2)
    x[-26:] *= 3.0
    s = Settings()
    cond, static = conditional_cov(x, s), static_cov(x)
    assert (np.diag(cond) > 1.5 * np.diag(static)).all()
    assert np.linalg.eigvalsh(cond)[0] > 0
    assert cond == pytest.approx(cond.T)
    assert conditional_cov(x, replace(s, static_share=1.0)) == pytest.approx(static)
    # With endless memory and every factor the recent part is the plain covariance.
    plain = conditional_cov(x, Settings(half_life_vol=1e9, half_life_corr=1e9, factors=3,
                                        static_share=0.0))  # fmt: skip
    assert np.diag(plain) == pytest.approx(x.var(axis=0), rel=1e-6)


def test_scenarios_have_the_covariance_of_the_estimate_and_keep_the_shape() -> None:
    x = _returns(3)
    for cov in (static_cov(x), conditional_cov(x, Settings())):
        s = scenarios(x, cov)
        assert s.mean(axis=0) == pytest.approx(np.zeros(4), abs=1e-12)
        assert s.T @ s / len(s) == pytest.approx(cov, rel=1e-9)
    assert np.corrcoef(scenarios(x, static_cov(x))[:, 3], x[:, 3])[0, 1] > 0.99


def test_window_never_sees_the_day_or_later() -> None:
    weeks = pd.date_range("2010-01-01", periods=400, freq="W-FRI")
    df = pd.DataFrame({"A": np.arange(400.0)}, index=weeks)
    got = window(df, weeks[300], Settings())
    assert got.index[-1] == weeks[299]
    assert got.index[0] >= weeks[300] - pd.DateOffset(months=60)
    with pytest.raises(ValueError, match="only"):
        window(df, weeks[50], Settings())


# ---- optimiser ------------------------------------------------------------------------------
def test_two_fund_book_by_hand() -> None:
    # Independent funds: inside a book the lowest variance is 1/variance weighted. A 0.01 and C
    # 0.03 give 3:1, B 0.02 and D 0.02 give 1:1.
    cov = np.diag([0.01, 0.03, 0.02, 0.02])
    w = optimise("variance", BOOKS, WIDE, cov=cov).weights
    assert w == pytest.approx({"A": 0.45, "C": 0.15, "B": 0.2, "D": 0.2}, abs=1e-5)
    w = optimise("variance", BOOKS, Limits(0.02, 0.4), cov=cov).weights
    assert w == pytest.approx({"A": 0.4, "C": 0.2, "B": 0.2, "D": 0.2}, abs=1e-5)


@pytest.mark.parametrize("seed", range(3))
def test_no_grid_point_beats_the_optimiser(seed: int) -> None:
    x = _returns(seed)
    cov = static_cov(x)
    scen = scenarios(x, cov)
    limits = Limits(0.02, 0.5)
    v = optimise("variance", BOOKS, limits, cov=cov)
    e = optimise("es", BOOKS, limits, scen=scen, level=0.95)
    grid = [
        np.array([a, 0.6 - a, b, 0.4 - b])
        for a, b in product(np.linspace(0.1, 0.5, 41), np.linspace(0.02, 0.38, 37))
    ]
    assert v.objective <= min(float(w @ cov @ w) for w in grid) + 1e-12
    assert e.objective <= min(shortfall(-scen @ w, 0.95) for w in grid) + 1e-9
    for s in (v, e):
        w = np.array(list(s.weights.values()))
        assert w.min() >= 0.02 - 1e-9 and w.max() <= 0.5 + 1e-9
        assert w[:2].sum() == pytest.approx(0.6) and w[2:].sum() == pytest.approx(0.4)
        assert s.relaxed == "" and s.status == "optimal"


def test_shortfall_by_hand() -> None:
    losses = np.array([5.0, 1.0, 4.0, 3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert shortfall(losses, 0.8) == pytest.approx(4.5)
    assert shortfall(losses, 0.75) == pytest.approx((5 + 4 + 0.5 * 3) / 2.5)


def test_limits_are_relaxed_in_order_and_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    cov = np.diag([0.01, 0.03, 0.02, 0.02])
    # A minimum of 25% does not fit two funds in 40%; dropping it does.
    assert optimise("variance", BOOKS, Limits(0.25, 0.5), cov=cov).relaxed == "no minimum"
    # A maximum of 25% cannot hold 60% in two funds, with or without a minimum.
    assert optimise("variance", BOOKS, Limits(0.02, 0.25), cov=cov).relaxed == "no limits"
    monkeypatch.setattr(opt, "_solve", lambda *a: (None, "infeasible", "CLARABEL"))
    last = optimise("variance", BOOKS, WIDE, cov=cov)
    assert last.relaxed == "equal weights" and last.status == "infeasible"
    assert last.weights == {"A": 0.3, "C": 0.3, "B": 0.2, "D": 0.2}
    # An answer that breaks a limit is refused, whatever the solver says.
    monkeypatch.setattr(opt, "_solve", lambda *a: (np.full(4, 0.3), "optimal", "CLARABEL"))
    assert optimise("variance", BOOKS, WIDE, cov=cov).relaxed == "equal weights"
    with pytest.raises(ValueError, match="needs its risk input"):
        optimise("es", BOOKS, WIDE, cov=cov)


# ---- schedule of targets --------------------------------------------------------------------
FLAT = {b: _steps(("2024-01-01", 100.0)) for b in "ABC"}


def test_new_targets_wait_for_the_rebalance() -> None:
    old, new = {"A": 0.5, "B": 0.3, "C": 0.2}, {"A": 0.2, "B": 0.6, "C": 0.2}
    r = _run(FLAT, schedule={date(2024, 1, 1): old, date(2024, 5, 15): new})
    share = r.daily[[f"value_{b} GY Equity" for b in "ABC"]].div(r.nav(), axis=0)
    assert share.loc["2024-06-28"].to_list() == pytest.approx([0.5, 0.3, 0.2], abs=1e-6)
    assert share.loc["2024-07-01"].to_list() == pytest.approx([0.2, 0.6, 0.2], abs=1e-6)
    assert r.targets.loc["2024-07-01", ["A", "B", "C"]].to_list() == [0.2, 0.6, 0.2]


def test_schedule_mistakes_are_refused() -> None:
    with pytest.raises(ValueError, match="no target weights known"):
        _run(FLAT, schedule={date(2024, 5, 1): {"A": 0.5, "B": 0.3, "C": 0.2}})
    with pytest.raises(ValueError, match="same instruments"):
        _run(FLAT, schedule={date(2024, 1, 1): {"A": 0.5, "B": 0.5, "C": 0.2}})


# ---- diagnostics ----------------------------------------------------------------------------
def _noise(seed: int, trials: int, months: int = 144) -> pd.DataFrame:
    return pd.DataFrame(np.random.default_rng(seed).normal(0, 0.03, (months, trials)))


def test_expected_best_matches_simulation() -> None:
    rng = np.random.default_rng(7)
    best = rng.normal(0, 1, (20_000, 30)).max(axis=1).mean()
    sample = pd.Series(stats.norm.ppf((np.arange(30) + 0.5) / 30))
    assert expected_best(sample / sample.std()) == pytest.approx(best, rel=0.02)


def test_diagnostics_tell_luck_from_skill() -> None:
    luck, prob = [], []
    for k in range(40):
        x = _noise(k, 20)
        sharpe = x.mean() / x.std()
        luck.append(deflated_sharpe(x)[sharpe.idxmax()])
        prob.append(overfit_probability(x))
    assert 0.3 < np.mean(luck) < 0.7  # the best of worthless trials looks like the best of them
    assert 0.35 < np.mean(prob) < 0.65
    good = _noise(99, 20)
    good[0] += 0.02
    assert deflated_sharpe(good)[0] > 0.95
    assert overfit_probability(good) < 0.05
    with pytest.raises(ValueError, match="even"):
        overfit_probability(good, parts=5)


# ---- the study ------------------------------------------------------------------------------
def test_plan_matches_the_universe_and_refuses_mistakes() -> None:
    s = load_methods(PLAN)
    assert s.blocks <= {b.id for b in load_blocks(REPO / "config/universe/etf-blocks.yaml")}
    assert s.variants[1].windows == ("primary",) and s.variants[1].settings.months == 120
    assert s.variants[0].settings == replace(s.settings, months=36)
    assert s.books_with(["X"])["bonds"].blocks[-1] == "X"
    with pytest.raises(ValueError, match="2 x 2"):
        replace(s, methods=s.methods[:-1])
    with pytest.raises(ValueError, match="baseline"):
        replace(s, baseline="NONE")
    assert quarter_starts(date(2015, 1, 2), date(2015, 7, 1)) == [
        date(2015, 1, 1), date(2015, 4, 1), date(2015, 7, 1)
    ]  # fmt: skip


def _small() -> MethodStudy:
    s = load_methods(PLAN)
    return replace(
        s, control={"A": 0.5, "B": 0.5},
        books={"equity": Book(0.6, ("A", "C")), "bonds": Book(0.4, ("B",))},
        limits=Limits(0.02, 0.5), settings=Settings(months=24, min_months=12),
        variants=[replace(s.variants[2], settings=Settings(24, 12, es_level=0.9))],
        bootstrap=replace(s.bootstrap, draws=200),
        instability=replace(s.instability, dates=(date(2022, 1, 3),), draws=5),
        windows=[Window("primary", "later", date(2022, 1, 3)),
                 Window("extended", "all", date(2021, 4, 1))],
    )  # fmt: skip


def test_small_study_uses_only_the_past_and_is_published(writer: tuple[RunStore, object]) -> None:
    x = _inputs()
    study = _small()
    t, starts = run_methods(study, x, "ctx")
    log = t["weights"]
    assert (pd.to_datetime(log["last_week"]) < pd.to_datetime(log["day"])).all()
    assert (log["relaxed"] == "").all()
    assert log[["w_A", "w_C"]].sum(axis=1).to_numpy() == pytest.approx(0.6)
    # The periods share the weights of the dates they have in common.
    assert not log.duplicated(["variant", "method", "day"]).any()
    assert t["trials"]["trial"].is_unique
    m = t["methods"].set_index(["window", "variant", "method"])
    # The best choice in hindsight of its own goal is not guaranteed, but variance stays close.
    assert m.loc[("extended", "base", "VAR_STATIC"), "vol_monthly"] < 1.1 * min(
        m.loc[("extended", "base", k), "vol_monthly"] for k in ("EQUAL", "ES_STATIC")
    )
    assert set(t["effects"]["window"]) == {"primary", "extended"}
    assert set(t["decisions"]["versus"]) == {"VAR_STATIC", "P0"}
    assert t["overfitting"]["trials"].tolist() == [10, 10]

    # Later prices change nothing about earlier weights.
    late = replace(x, histories={b: replace(h, series=h.series.copy())
                                 for b, h in x.histories.items()})  # fmt: skip
    for h in late.histories.values():
        h.series.loc["2024-01-01":, "level"] *= 0.5  # type: ignore[misc]
    other = run_methods(study, late, "ctx")[0]["weights"]
    past = pd.to_datetime(log["day"]) <= pd.Timestamp("2024-01-01")
    pd.testing.assert_frame_equal(log[past], other[past])

    store, _ = writer
    with store.begin("study") as run:
        md = write_methods(study, t, starts, run, "synthetic")
        folder = run.publish({})
    assert (folder / "tables/weights.csv").is_file()
    assert "The two choices" in md


def test_repeated_month_end_levels_are_not_weekly_returns() -> None:
    x = _inputs()
    h = x.histories["A"]
    days = h.series.index[h.series.index < "2020-06-30"]
    monthly = days[~days.to_series().dt.to_period("M").duplicated()]
    x.histories["A"] = replace(h, repeated=days.difference(monthly))  # type: ignore[index]
    got = weekly_returns(x.histories, ["A", "B"], date(2021, 1, 4))
    assert got.index[0] > pd.Timestamp("2020-06-30")
    assert weekly_returns(x.histories, ["B"], date(2021, 1, 4)).index[0] < pd.Timestamp(
        "2020-01-31"
    )


def test_a_later_gap_does_not_move_the_start() -> None:
    x = _inputs()
    h = x.histories["A"]
    s = h.series[(h.series.index < "2023-03-01") | (h.series.index > "2023-04-30")]
    before = weekly_returns(x.histories, ["A", "B"], date(2021, 1, 4))
    x.histories["A"] = replace(h, series=s)  # type: ignore[index]
    after = weekly_returns(x.histories, ["A", "B"], date(2021, 1, 4))
    pd.testing.assert_frame_equal(before[:"2023-02-24"], after[:"2023-02-24"])  # type: ignore[misc]
