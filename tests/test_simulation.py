"""Market paths, portfolios on them, and the study of step 5.10."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from rpp.research import simulation as study_module
from rpp.research.simulation import (
    ALONE,
    FAIL,
    OPEN,
    PASS,
    WEAK,
    Run,
    Setting,
    SimulationReport,
    SimulationStudy,
    _needed,
    _past,
    _sensitivities,
    _setting,
    confirmed,
    factor_history,
    load_simulation,
    matched,
    monthly_history,
    run_simulation,
    verdict,
    with_stocks,
)
from rpp.simulation.assumptions import load_assumptions
from rpp.simulation.generator import (
    Method,
    State,
    basket,
    bond_lift,
    draw,
    for_case,
    simulate,
    state_correlations,
)
from rpp.simulation.policies import (
    Charges,
    Plan,
    figures,
    follow,
    longest_below_peak,
    paired,
    quantile_draws,
    stock_growth,
    summary,
)

CONFIG = Path(__file__).parents[1] / "config"
A = load_assumptions(CONFIG / "assumptions/capital-markets.yaml")
MIDDLE = A.cases["gap_narrows"]
STUDY = load_simulation(CONFIG / "research/step-5.10-simulation.yaml")
N = len(A.order)
GAUSS = STUDY.methods["gaussian"]


@pytest.mark.parametrize("kind", ["gaussian", "fat", "regimes"])
def test_surprises_have_the_assumed_correlations(kind: str) -> None:
    s = draw(STUDY.methods[kind], A.correlation, A.order, 4000, 120, 3)
    x = s.factors.reshape(-1, N)
    np.testing.assert_allclose(x.std(0), 1, atol=0.02)
    np.testing.assert_allclose(np.corrcoef(x.T), A.correlation, atol=0.02)
    assert abs(x.mean()) < 0.005


def test_fat_tails_are_fat_but_bounded() -> None:
    wide = {k: np.abs(draw(STUDY.methods[k], A.correlation, A.order, 4000, 120, 3).factors)
            for k in ("gaussian", "fat")}  # fmt: skip
    assert (wide["fat"] > 4).mean() > 10 * (wide["gaussian"] > 4).mean()
    assert wide["fat"].max() < 20


def test_stressed_states_average_to_the_assumed_covariance() -> None:
    states = STUDY.methods["regimes"].states
    corrs, vols = state_correlations(A.correlation, A.order, states)
    share = [1 - sum(s.share_of_time for s in states), *(s.share_of_time for s in states)]
    total = sum(p * v**2 * c for p, v, c in zip(share, vols, corrs, strict=True))
    np.testing.assert_allclose(total, A.correlation, atol=1e-12)


def test_a_case_with_its_own_correlation_keeps_it_in_stress() -> None:
    m = STUDY.methods["regimes"]
    case = A.cases["stagflation"]
    assert {s.stock_bond for s in for_case(m, case).states} == {case.stock_bond}
    assert for_case(m, MIDDLE) is m


def test_impossible_states_are_refused() -> None:
    bad = (State("x", 0.4, 6, 2.0, 0.99, -0.9),)
    with pytest.raises(ValueError, match="correlation"):
        state_correlations(A.correlation, A.order, bad)


def test_bootstrap_takes_whole_months_in_a_row() -> None:
    history = np.arange(300.0)[:, None] * np.ones(N)
    x = draw(STUDY.methods["bootstrap"], A.correlation, A.order, 500, 240, 1, history).factors
    assert (x == x[:, :, :1]).all()
    follows = np.diff(x[:, :, 0], axis=1) % 300 == 1
    assert follows.mean() == pytest.approx(1 - 1 / 12, abs=0.01)


@pytest.mark.parametrize("case", ["gap_narrows", "stagflation", "lost_decade"])
def test_paths_earn_the_assumed_returns(case: str) -> None:
    c = A.cases[case]
    lift = bond_lift(A, MIDDLE, draw(GAUSS, MIDDLE.correlation, A.order, 4000, 240, 5))
    s = draw(STUDY.methods["fat"], c.correlation, A.order, 6000, 240, 5)
    m = simulate(A, c, s, uncertain=False, lift=lift)
    for k in (*A.assets, "cash"):
        got = np.expm1(np.median(np.log(m.growth[k][:, :120]).mean(1)) * 12)
        assert got == pytest.approx(c.first[k], abs=0.005), k
        if k != "cash":
            sd = (m.growth[k] - 1).std() * 12**0.5
            assert sd == pytest.approx(A.volatility[k] * c.volatility, abs=0.004), k


def test_inflation_reaches_rates_once() -> None:
    """The slow pull and the surprises together give the stated volatility and correlation."""
    s = draw(GAUSS, MIDDLE.correlation, A.order, 6000, 240, 5)
    m = simulate(A, MIDDLE, s, uncertain=False, lift=bond_lift(A, MIDDLE, s))
    news = np.diff(m.rates["inflation"] - m.rates["inflation"].mean(0), axis=1).ravel()
    got = np.corrcoef(m.growth["bonds_eur"][:, 1:].ravel(), news)[0, 1]
    assert got == pytest.approx(A.corr("bonds_eur", "inflation"), abs=0.02)
    cash = m.rates["cash"]
    assert (cash[:, 72:] - cash[:, 60:-12]).std() == pytest.approx(0.01, abs=0.001)


def test_uncertain_averages_widen_the_result() -> None:
    s = draw(STUDY.methods["fat"], MIDDLE.correlation, A.order, 3000, 240, 5)
    lift = bond_lift(A, MIDDLE, s)
    wide, known = (
        np.log(simulate(A, MIDDLE, s, uncertain=u, lift=lift).growth["us"]).sum(1).std()
        for u in (True, False)
    )
    assert wide > 1.03 * known


def test_each_doubt_moves_its_own_market() -> None:
    """Every figure of the assumptions file, in points a year, and its own draw for each path."""
    u = {
        "shares_common": 1.25,
        "shares_regional": 0.75,
        "emerging_extra": 0.75,
        "bonds": 0.40,
        "cash": 0.50,
        "gold": 2.0,
        "eurusd": 1.0,
        "inflation": 0.30,
        "volatility": 0.10,
    }
    assert A.uncertainty == u
    s = draw(GAUSS, MIDDLE.correlation, A.order, 200, 240, 5)
    z = s.averages.copy()
    z[:, 9] = 0.05  # half the spread: volatility stays as it is
    s = replace(s, averages=z)
    # far from the floor, so that the cash rate stays linear
    a = replace(A, rates=replace(A.rates, cash_floor=-1.0))
    lift = dict.fromkeys(("bonds_eur", "bonds_us_hedged"), np.zeros(240))
    known, drawn = (simulate(a, MIDDLE, s, uncertain=x, lift=lift) for x in (False, True))
    common, fx, prices = 1.25 * z[:, 0], 1.0 * z[:, 6], 0.30 * z[:, 7]
    want = {
        "us": common + 0.75 * z[:, 1] - fx, "developed": common + 0.75 * z[:, 2],
        "emerging": common + 0.75 * z[:, 3] + 0.75 * z[:, 8], "gold": 2.0 * z[:, 5] - fx,
        "eurusd": fx,
    }  # fmt: skip
    assert set(A.in_dollars) == {"us", "gold"}
    for k, x in want.items():
        got = 1200 * np.log(drawn.growth[k] / known.growth[k])
        np.testing.assert_allclose(got, np.tile(x[:, None], 240), atol=1e-8, err_msg=k)
    gap = {k: 100 * (drawn.rates[k] - known.rates[k]) for k in known.rates}
    np.testing.assert_allclose(gap["inflation"], np.tile(prices[:, None], 240), atol=1e-8)
    # Rates are drawn to their new level: half the way in each half-life.
    r, months = A.rates, np.arange(1, 241)
    for k, own, part, half in (
        ("cash", 0.50, r.cash_pass_through, r.cash_half_life),
        ("bonds_eur", 0.40, r.yield_pass_through, r.yield_half_life),
        ("bonds_us_hedged", 0.40, r.yield_pass_through, r.yield_half_life),
    ):
        level = own * z[:, 4] + part * prices
        way = 1 - 0.5 ** (months / 12 / half)
        np.testing.assert_allclose(gap[k], level[:, None] * way, atol=1e-8, err_msg=k)

    # The doubt about volatility: every surprise of a path is larger by the same factor.
    one = replace(s, averages=np.eye(10)[[9] * 200] * 1.0)
    wide = simulate(a, MIDDLE, one, uncertain=True, lift=lift)
    flat = simulate(a, MIDDLE, replace(s, factors=0 * s.factors), uncertain=False, lift=lift)
    larger, usual = (np.log(m.growth["gold"] / flat.growth["gold"]) for m in (wide, known))
    np.testing.assert_allclose(larger, usual * np.exp(0.1 - 0.005), atol=1e-12)
    larger, usual = (m.rates["inflation"] - flat.rates["inflation"] for m in (wide, known))
    np.testing.assert_allclose(larger, usual * np.exp(0.1 - 0.005), atol=1e-12)


def test_a_setting_uses_its_case_and_its_doubt() -> None:
    study = replace(STUDY, paths=1500)
    lift = dict.fromkeys(("bonds_eur", "bonds_us_hedged"), np.zeros(study.months))

    def link(case: str) -> float:
        _, m = _setting(study, A, A.cases[case], GAUSS, 1.0, None, 1, True, lift)
        shares = np.log(m.growth["us"] * m.growth["eurusd"]).ravel()
        return float(np.corrcoef(shares, np.log(m.growth["bonds_eur"]).ravel())[0, 1])

    assert A.cases["stagflation"].stock_bond == 0.5
    assert link("stagflation") == pytest.approx(0.5, abs=0.03)
    order = A.order
    usual = A.correlation[order.index("us"), order.index("bonds_eur")]
    assert usual < 0.3 and link("gap_narrows") == pytest.approx(usual, abs=0.03)

    for doubt in (True, False):
        got, known = _setting(study, A, MIDDLE, GAUSS, 1.0, None, 1, doubt, lift)
        s = draw(GAUSS, MIDDLE.correlation, A.order, study.paths, study.months, 1)
        want = [simulate(A, MIDDLE, s, uncertain=x, lift=lift).growth["us"] for x in (doubt, False)]
        np.testing.assert_array_equal(got.growth["us"], want[0])
        np.testing.assert_array_equal(known.growth["us"], want[1])
        assert np.array_equal(*want) != doubt


def test_the_cash_rate_stops_at_its_floor() -> None:
    s = draw(GAUSS, MIDDLE.correlation, A.order, 300, 240, 5)
    a = replace(A, rates=replace(A.rates, cash_volatility=0.03))
    lift = dict.fromkeys(("bonds_eur", "bonds_us_hedged"), np.zeros(240))
    rate = simulate(a, MIDDLE, s, uncertain=False, lift=lift).rates["cash"]
    assert rate.min() == A.rates.cash_floor == -0.0075
    assert 0.01 < (rate == rate.min()).mean() < 0.5


# ---- portfolios -----------------------------------------------------------------------------
NOTHING = Charges({"a": 0.0, "b": 0.0}, {"a": 0.0, "b": 0.0}, {})


def _growth(paths: int = 3, months: int = 24) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    return {k: np.exp(rng.normal(0.005, 0.05, (paths, months))) for k in "ab"}


def test_one_asset_without_charges_is_its_own_product() -> None:
    g = _growth()
    v = follow(Plan("x", "x", "x", {"a": 1.0}), g, NOTHING)
    np.testing.assert_allclose(v[:, 1:], np.cumprod(g["a"], 1))


def test_a_glide_path_with_costs_and_tax_worked_out_by_hand() -> None:
    g = _growth(2, 24)
    c = Charges({"a": 0.01, "b": 0.0}, {"a": 0.002, "b": 0.001}, {"a": 0.15})
    got = follow(Plan("x", "x", "x", {"a": 0.8, "b": 0.2}, {"a": 0.4, "b": 0.6}), g, c)
    for p in range(2):
        a, b, paid = 0.8 * 0.998, 0.2 * 0.999, 0.8
        for t in range(24):
            a, b = a * g["a"][p, t] * 0.99 ** (1 / 12), b * g["b"][p, t]
            assert got[p, t + 1] == pytest.approx(a + b - max(a - paid, 0) * 0.15)
            if (t + 1) % 3 or t == 23:
                continue
            total = a + b
            want = (0.8 - 0.4 * ((t + 1) / 24)) * total
            cost = abs(want - a) * 0.002 + abs(want - a) * 0.001
            if want < a:
                part = (a - want) / a
                cost += max(a - want - part * paid, 0) * 0.15
                paid *= 1 - part
            else:
                paid += want - a
            keep = 1 - cost / total
            a, b = want * keep, (total - want) * keep


def test_figures_on_a_known_path() -> None:
    value = np.array([[1.0, 1.1, 0.88, 0.99, *[1.21] * 9]])
    f = figures(value, np.ones((1, 12)), 100.0, [1])
    assert f["real_1"][0] == pytest.approx(121)
    assert f["fall"][0] == pytest.approx(-0.2)
    assert f["years_below_real_peak"][0] == pytest.approx(2 / 12)
    assert longest_below_peak(np.array([[2.0, 1.0, 1.0, 1.0]]))[0] == 3


def test_shares_without_extra_return_earn_the_index_on_average() -> None:
    rng = np.random.default_rng(2)
    world = np.exp(rng.normal(0.004, 0.045, (4000, 240)))
    noise = rng.standard_normal(world.shape)
    for extra in (0.0, 0.03):
        r = stock_growth(world, noise, extra, 0.09)
        assert (r / world).mean() == pytest.approx((1 + extra) ** (1 / 12), abs=1e-4)
        assert (r / world).std() * 12**0.5 == pytest.approx(0.09, abs=1e-3)


def test_the_gap_of_the_shares_moves_with_volatility() -> None:
    s = draw(GAUSS, MIDDLE.correlation, A.order, 500, 60, 5)
    lift = dict.fromkeys(("bonds_eur", "bonds_us_hedged"), np.zeros(60))
    for case, want in ((MIDDLE, 1.0), (A.cases["stagflation"], 1.2)):
        known = simulate(A, case, s, uncertain=False, lift=lift).scale
        np.testing.assert_allclose(known, np.full(500, want))
        wide = simulate(A, case, s, uncertain=True, lift=lift).scale
        assert wide.std() == pytest.approx(0.1 * want, rel=0.15)
        world = np.ones((500, 60))
        gap = stock_growth(world, s.cash, 0.0, 0.09 * wide[:, None]) - 1
        assert np.corrcoef(gap.std(1), wide)[0, 1] > 0.6


def test_a_tax_scheme_that_ends() -> None:
    """7% for a year, then nothing: only the sales of the first year pay."""
    g = _growth(2, 24)
    plan = Plan("x", "x", "x", {"a": 0.5, "b": 0.5})
    ends = replace(NOTHING, gains_tax={"a": 0.07, "b": 0.07}, later=(12, {}))
    full = follow(plan, g, replace(ends, later=None))
    none, got = follow(plan, g, NOTHING), follow(plan, g, ends)
    np.testing.assert_allclose(got[:, :13], full[:, :13])
    keep = got[:, 13:] / none[:, 13:]
    np.testing.assert_allclose(keep, np.repeat(keep[:, :1], 12, axis=1))
    assert (keep <= 1).all() and (got[:, -1] >= full[:, -1]).all()


def test_a_pass_needs_the_second_method() -> None:
    keys = {"case": "c", "stock_share": 0.2, "companies": 20}
    rows = [
        {**keys, "method": m, "extra_return": e, "verdict": v}
        for m, e, v in (("fat", 0.02, PASS), ("bootstrap", 0.02, OPEN), ("fat", 0.03, PASS),
                        ("bootstrap", 0.03, PASS), ("fat", 0.0, FAIL), ("bootstrap", 0.0, OPEN))
    ]  # fmt: skip
    rows.append({**keys, "companies": 30, "method": "fat", "extra_return": 0.02, "verdict": PASS})
    got = confirmed(STUDY, pd.DataFrame(rows))
    assert list(got["verdict"]) == [WEAK, OPEN, PASS, PASS, FAIL, OPEN, ALONE]


def test_common_luck_cancels_in_the_intervals() -> None:
    rng = np.random.default_rng(3)
    b = rng.lognormal(13, 0.5, 4000)
    picks = rng.integers(0, 4000, (100, 4000))
    got = paired(b + 25_000, b, picks, quantile_draws(b, picks))
    assert got["median_gain_low"] == pytest.approx(25_000)
    assert got["p5_gain_high"] == pytest.approx(25_000)


# ---- study ----------------------------------------------------------------------------------
def test_p0_is_the_decided_one() -> None:
    want = {"world": 0.64, "emerging": 0.08, "bonds_eur": 0.20, "bonds_us_hedged": 0.08}
    got = STUDY.plan("P0").start
    assert got.keys() == want.keys()
    for k, v in want.items():
        assert got[k] == pytest.approx(v)
    with_shares = with_stocks(STUDY.plan("P0"), 0.2).start
    assert with_shares["world"] == pytest.approx(0.44)
    assert STUDY.plan("UST20").start["bonds_us_hedged"] == pytest.approx(0.20)


def test_matched_portfolio_has_the_same_expected_volatility() -> None:
    p = matched(STUDY, A, 0.2, 0.0890).start
    w = {**p, **{k: v * p["world"] for k, v in A.world().items()}}
    del w["world"]
    p0 = {"us": 0.4608, "developed": 0.1792, "emerging": 0.08, "bonds_eur": 0.2,
          "bonds_us_hedged": 0.08}  # fmt: skip
    want = np.hypot(A.mix_volatility(p0), 0.2 * 0.0890)
    assert A.mix_volatility(w) == pytest.approx(want, abs=1e-6)


@pytest.mark.parametrize(
    ("gain", "p5", "want"),
    [((21, 30), (0, 5), PASS), ((19, 30), (0, 5), OPEN), ((21, 30), (-1, 5), OPEN),
     ((5, 19), (1, 5), FAIL), ((25, 30), (-9, -1), FAIL)],
)  # fmt: skip
def test_only_a_clear_answer_passes(gain: tuple[int, int], p5: tuple[int, int], want: str) -> None:
    row = dict(zip(("median_gain_low", "median_gain_high", "p5_gain_low", "p5_gain_high"),
                   (*gain, *p5), strict=True))  # fmt: skip
    assert verdict(row, 20) == want


def _inputs(study: SimulationStudy) -> Any:
    rng = np.random.default_rng(4)
    days = pd.date_range("1999-11-30", "2026-10-31", freq="ME")
    common = rng.standard_normal(len(days))

    def level(vol: float = 0.04) -> pd.Series:
        x = vol * (0.7 * common + 0.7 * rng.standard_normal(len(days)))
        return pd.Series(np.exp(np.cumsum(x)), days)

    histories = {
        b: SimpleNamespace(series=pd.DataFrame({"level": level()})) for b in sorted(study.blocks)
    }
    data = SimpleNamespace(series=lambda i, f: level(0.003 if "CPALEMU" in i else 0.03))
    return SimpleNamespace(histories=histories, data=data, capital_eur=400_000.0)


SMALL = replace(STUDY, paths=300, draws=20, stock_shares=(0.2,), extra_return=(-0.03, 0.0, 0.03),
                tracking_error={20: 0.089})  # fmt: skip
DRAFT = replace(A, status="draft", cases={k: A.cases[k] for k in ("gap_narrows", "stagflation")})


@pytest.fixture(scope="module")
def report() -> SimulationReport:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study_module, "load_assumptions", lambda _: DRAFT)
        with pytest.raises(ValueError, match="freeze"):
            run_simulation(SMALL, _inputs(SMALL), lambda _: None)
        return run_simulation(SMALL, _inputs(SMALL), lambda _: None, allow_draft=True)


def test_the_study_runs_from_end_to_end(report: SimulationReport) -> None:
    study, rep, t = SMALL, report, report.tables
    assert len(t["portfolios"]) == 4 * 2 * len(study.portfolios)
    p0 = t["portfolios"][t["portfolios"]["portfolio"] == "P0"]
    assert (p0["median_gain"] == 0).all()
    s = t["stocks"][(t["stocks"]["method"] == "fat") & (t["stocks"]["case"] == "gap_narrows")]
    assert s.sort_values("extra_return")["median_gain"].is_monotonic_increasing
    assert set(t["stocks"].loc[t["stocks"]["case"] == "stagflation", "verdict"]) == {""}
    assert {"certain", "few_us", "other_seed"} <= set(t["sensitivities"]["sensitivity"])
    text = study_module._markdown(rep, "test")
    assert "Nothing is selected here" in text and "nan" not in text


# ---- the figures in the tables, each worked out a second time -------------------------------
@pytest.fixture(scope="module")
def setting() -> Setting:
    """The paths of the main method in the middle case, as the report used them."""
    run = Run(SMALL, DRAFT, _inputs(SMALL))
    return run.setting(SMALL.methods["fat"], DRAFT.cases["gap_narrows"])[0]


def _end(s: Setting, p: Plan, growth: Any = None, tax: Any = None, later: Any = None) -> Any:
    """Real wealth after 20 years, with the charges written out."""
    c = Charges(STUDY.drag, STUDY.trade, tax or {"gold": 0.15}, later)
    v = follow(p, growth or s.growth, c)[:, -1]
    return 400_000 * v / np.prod(s.markets.prices, axis=1)


def _shares(s: Setting, extra: float, error: float, base: str = "world") -> dict[str, Any]:
    """Growth with the individual shares; their gap follows the volatility of each path."""
    gap = np.maximum(error * s.markets.scale[:, None] / np.sqrt(12) * s.noise, -0.9)
    return {**s.growth, "stocks": s.growth[base] * (1 + gap) * (1 + extra) ** (1 / 12)}


def _only(t: pd.DataFrame, **where: Any) -> Any:
    got = t[np.logical_and.reduce([t[k] == v for k, v in where.items()])]
    assert len(got) == 1
    return got.iloc[0]


def _gap(a: Any, b: Any) -> list[float]:
    return [np.median(a) - np.median(b), np.percentile(a, 5) - np.percentile(b, 5)]


def test_the_figures_of_a_path_by_hand() -> None:
    rng = np.random.default_rng(6)
    v = np.c_[[1.0, 1.0], np.exp(rng.normal(0.004, 0.04, (2, 240))).cumprod(1)]
    prices = np.exp(rng.normal(0.004, 0.003, (2, 240)))
    got = figures(v, prices, 100.0, [5, 20])
    for k in range(2):
        nominal = pd.Series(v[k])
        real = 100 * nominal / np.r_[1, prices[k].cumprod()]
        want = {
            "real_5": real[60], "real_20": real[240],
            "fall": (nominal / nominal.cummax() - 1).min(),
            "real_fall": (real / real.cummax() - 1).min(),
            "worst_real_year": real.pct_change(12).min(),
            "worst_real_decade": ((real / real.shift(120)) ** (1 / 10) - 1).min(),
            "volatility": nominal.pct_change().std() * np.sqrt(12),
        }  # fmt: skip
        for name, x in want.items():
            assert got[name][k] == pytest.approx(x), name


def test_the_summary_by_hand() -> None:
    n = 200
    f = {"real_20": np.arange(1.0, n + 1), "fall": -np.arange(1.0, n + 1) / 1000,
         "volatility": np.full(n, 0.1), "years_below_real_peak": np.arange(n) / 10}  # fmt: skip
    got = summary(f, 50.5, [20])
    for q in (5, 10, 50, 90):
        assert got[f"real_20_p{q}"] == pytest.approx(1 + (n - 1) * q / 100)
    assert got["real_20_worst5"] == pytest.approx(5.5) and got["real_20_loss"] == 0.25
    assert got["fall_p50"] == pytest.approx(-0.1005) and got["fall_p5"] == pytest.approx(-0.19005)
    assert got["years_below_real_peak_p90"] == pytest.approx(17.91)


def test_the_rows_of_the_main_tables(report: SimulationReport, setting: Setting) -> None:
    s, t = setting, report.tables
    keys = {"method": "fat", "case": "gap_narrows"}
    p0, half = (_end(s, STUDY.plan(k)) for k in ("P0", "S50"))
    row = _only(t["portfolios"], portfolio="S50", **keys)
    assert row["real_20_p50"] == pytest.approx(np.median(half))
    assert row["real_20_loss"] == pytest.approx((half < 400_000).mean())
    assert [row["median_gain"], row["p5_gain"]] == pytest.approx(_gap(half, p0))
    assert row["behind_p0"] == pytest.approx((half < p0).mean()) and row["behind_p0"] != 0.5

    rm = _end(s, matched(SMALL, DRAFT, 0.2, 0.089))
    for extra in (0.0, 0.03):
        own = _end(s, with_stocks(STUDY.plan("P0"), 0.2), _shares(s, extra, 0.089))
        row = _only(t["stocks"], extra_return=extra, **keys)
        assert [row["median_gain"], row["p5_gain"]] == pytest.approx(_gap(own, p0))
        assert [row["median_gain_rm"], row["p5_gain_rm"]] == pytest.approx(_gap(own, rm))


def test_the_tax_table(report: SimulationReport, setting: Setting) -> None:
    s, t = setting, report.tables["taxes"]
    funds = ("world", "emerging", "bonds_eur", "bonds_us_hedged", "cash")
    denied = dict.fromkeys(funds, 0.15) | {"gold": 0.15}
    art5b = dict.fromkeys((*funds, "stocks", "gold"), 0.07)
    label = "20% in 20 companies"
    mix, growth = with_stocks(STUDY.plan("P0"), 0.2), _shares(s, 0.0, 0.089)
    for tax, rates, later in (("TAX-CUSTOM", {"gold": 0.15}, None),
                              ("TAX-UCITS-DENIED", denied, None),
                              ("TAX-ART5B", art5b, (180, {"gold": 0.15}))):  # fmt: skip
        p0 = _end(s, STUDY.plan("P0"), None, rates, later)
        for name, plan, g in (("AU10", STUDY.plan("AU10"), None), (label, mix, growth)):
            want = _end(s, plan, g, rates, later)
            row = _only(t, tax=tax, portfolio=name)
            assert row["real_20_p50"] == pytest.approx(np.median(want))
            # P0 pays the same taxes.
            assert [row["median_gain"], row["p5_gain"]] == pytest.approx(_gap(want, p0))


def test_mixes_made_from_the_regions(report: SimulationReport, setting: Setting) -> None:
    s, g = setting, setting.growth

    def held(us: Any, part: float) -> Any:
        """Monthly growth of an amount split once and then left alone."""
        value = part * us.cumprod(1) + (1 - part) * g["developed"].cumprod(1)
        return value / np.c_[np.ones(len(value)), value[:, :-1]]

    years = (np.arange(240) + 0.5) / 12
    carry = 0.014 * np.maximum(1 - years / 10, 0)
    np.testing.assert_allclose(g["world"], held(g["us"], A.us_weight))
    np.testing.assert_allclose(g["few_us"], held(g["us"], 0.27))
    # Hedged: the return in dollars, less the gap between the overnight rates.
    in_dollars = g["us"] * g["eurusd"] * (1 - carry / 12)
    np.testing.assert_allclose(g["world_hedged"], held(in_dollars, A.us_weight))

    p0, plan = _end(s, STUDY.plan("P0")), with_stocks(STUDY.plan("P0"), 0.2)
    want = _end(s, plan, _shares(s, 0.0, STUDY.few_us_tracking_error[20], "few_us"))
    row = _only(
        report.tables["sensitivities"], sensitivity="few_us", portfolio="20% in 20 companies"
    )
    assert [row["median_gain"], row["p5_gain"]] == pytest.approx(_gap(want, p0))


def test_each_sensitivity_changes_what_it_says() -> None:
    seen: list[Any] = []

    class Paths:
        def stocks(self, extra: float, error: float) -> None:
            assert extra == 0
            seen[-1].error = error

    def setting(m: Method, case: Any, a: Any, seed: Any, uncertain: bool) -> Any:
        seen.append(SimpleNamespace(m=m, case=case, a=a, seed=seed, uncertain=uncertain))
        return Paths(), None

    run: Any = SimpleNamespace(study=STUDY, a=A, rows={"sensitivities": []}, setting=setting,
                               compare=lambda s, plans: [])  # fmt: skip
    run.sensitivity = lambda d: Run.sensitivity(run, d)
    _sensitivities(run, lambda _: None)
    got = {d["id"]: x for d, x in zip(STUDY.sensitivities, seen, strict=True)}
    fat, boot = STUDY.methods["fat"], STUDY.methods["bootstrap"]
    same = {"m": fat, "case": MIDDLE, "a": A, "seed": None, "uncertain": True, "error": 0.089}
    want: dict[str, dict[str, Any]] = {
        "certain": {"uncertain": False},
        "wide_gap": {"error": pytest.approx(0.089 * 1.2)},
        "high_vol": {"case": replace(MIDDLE, volatility=1.2)},
        "low_vol": {"case": replace(MIDDLE, volatility=0.8)},
        "stock_bond_up": {},
        "unsure": {"a": replace(A, uncertainty={**A.uncertainty, "shares_common": 2.0,
                                                "shares_regional": 1.2})},
        "fast_inflation": {"a": replace(A, inflation_half_life=5.0)},
        "short_blocks": {"m": replace(boot, block_months=6.0)},
        "long_blocks": {"m": replace(boot, block_months=24.0)},
        "other_seed": {"seed": 7},
    }  # fmt: skip
    assert got.keys() == want.keys()
    i, j = A.order.index("us"), A.order.index("bonds_eur")
    moved = got.pop("stock_bond_up").case
    assert moved.stock_bond == 0.6 and moved.correlation[i, j] == pytest.approx(0.6)
    for name, x in got.items():
        for key, value in (same | want[name]).items():
            if key == "case":
                fields = ("id", "volatility", "stock_bond", "first", "long_run")
                for f in fields:
                    assert getattr(x.case, f) == getattr(value, f), name
                assert np.array_equal(x.case.correlation, MIDDLE.correlation)
            elif key == "a":
                assert x.a.uncertainty == value.uncertainty, name
                assert x.a.inflation_half_life == value.inflation_half_life, name
            else:
                assert getattr(x, key) == value, (name, key)


def test_the_needed_return_is_read_from_the_right_line() -> None:
    e = [0.0, 0.01, 0.02, 0.03]
    t = pd.DataFrame({
        "method": "fat", "case": "c", "stock_share": 0.2, "companies": 20, "extra_return": e,
        "median_gain": [-10_000.0, 10_000, 30_000, 50_000],
        "p5_gain": [-30_000.0, -20_000, -10_000, 10_000],
        "p5_gain_rm": [-10_000.0, 30_000, 40_000, 50_000], "verdict": [FAIL, WEAK, ALONE, PASS],
    })  # fmt: skip
    other = t.assign(method="bootstrap", median_gain=0.0, p5_gain=0.0, verdict=PASS)
    got = _needed(STUDY, pd.concat([t, other]), A).iloc[0]
    assert got["median_equal"] == pytest.approx(0.005)
    assert got["median_hurdle"] == pytest.approx(0.015)
    assert got["p5_equal"] == pytest.approx(0.025)
    assert got["p5_equal_rm"] == pytest.approx(0.0025)
    assert got["lowest_tested_pass"] == 0.02 and got["second_method"] == "yes"
    low = _needed(STUDY, t.assign(median_gain=-1.0, verdict=FAIL), A).iloc[0]
    assert low[["median_equal", "lowest_tested_pass"]].isna().all()


def test_the_past_years_are_placed_in_real_terms() -> None:
    # 2005 brings 1% a month and 2006 nothing; prices rise by 0.2% a month.
    days = pd.date_range("2005-01-31", "2007-06-30", freq="ME")
    past = pd.DataFrame(0.0, days, [*STUDY.plan("P0").start, "inflation"])
    past["inflation"] = np.log(1.002)
    past.loc["2005", list(STUDY.plan("P0").start)] = np.log(1.01)
    # Ten simulated years on one path: real returns of -5% to 13%, with prices up 12% a year.
    real = np.arange(-0.05, 0.14, 0.02)
    prices = np.full((1, 120), 1.12 ** (1 / 12))
    line = np.repeat((1 + real) ** (1 / 12), 12)[None, :].cumprod(1) * prices.cumprod(1)
    paths: Any = SimpleNamespace(value=lambda p: np.c_[[1.0], line],
                                 markets=SimpleNamespace(prices=prices))  # fmt: skip
    run: Any = SimpleNamespace(study=STUDY, past=past, rows={"past": []})
    _past(run, paths, "fat")
    got = pd.DataFrame(run.rows["past"]).set_index("year")
    assert list(got.index) == [2005, 2006]  # 2007 is not complete
    want = [(1.01 / 1.002) ** 12 - 1, 1.002**-12 - 1]  # 10.0% and -2.4%
    assert got["real_return"].to_numpy() == pytest.approx(want)
    assert got["place"].to_numpy() == pytest.approx([0.8, 0.2])


def test_the_history_of_the_factors() -> None:
    x = _inputs(STUDY)
    made_up, fixed = x.data.series, dict[str, pd.Series]()
    x.data.series = lambda i, f: fixed.setdefault(i, made_up(i, f))
    r = monthly_history(STUDY, A, x)

    def change(level: pd.Series) -> pd.Series:
        return np.log(level / level.shift()).loc[r.index]

    fx = change(fixed["EURUSD Curncy"])
    us = change(x.histories["EQ_NORTH_AMERICA"].series["level"])
    assert "us" in A.in_dollars and r.index[0] == pd.Timestamp("2000-01-31")
    np.testing.assert_allclose(r["us"], us + fx)
    parts = {"EQ_EUROPE": 0.65, "EQ_JAPAN": 0.22, "EQ_PACIFIC_EX_JAPAN": 0.13}
    simple = sum(w * np.expm1(change(x.histories[b].series["level"])) for b, w in parts.items())
    np.testing.assert_allclose(r["developed"], np.log1p(simple))

    # Real inflation comes in waves; a season in prices is taken out before the blocks are drawn.
    r["inflation"] = r["inflation"].rolling(12, min_periods=1).mean()
    f = factor_history(A, r, 12)
    season = pd.Series(np.sin(np.arange(12)) / 50, range(1, 13))
    moved = r.assign(inflation=r["inflation"] + season.loc[r.index.month].to_numpy())
    np.testing.assert_allclose(factor_history(A, moved, 12), f, atol=1e-9)
    other = [k for k in range(N) if A.order[k] != "inflation"]
    np.testing.assert_allclose(f[:, other].std(0), 1)

    # Blocks of it, with the persistence of the simulation, move 12-month inflation as assumed.
    s = draw(STUDY.methods["bootstrap"], MIDDLE.correlation, A.order, 2000, 240, 9, f)
    m = simulate(A, MIDDLE, s, uncertain=False, lift=dict.fromkeys(("bonds_eur", "bonds_us_hedged"),
                                                                 np.zeros(240)))  # fmt: skip
    level = np.log(m.prices).cumsum(1)
    year = np.exp(level[:, 72:] - level[:, 60:-12]) - 1
    gap = year - year.mean(0)
    assert gap.std() == pytest.approx(A.volatility["inflation_12m"], rel=0.1)


def test_a_basket_is_left_alone() -> None:
    us, rest = np.array([[2.0, 1.0]]), np.array([[1.0, 2.0]])
    np.testing.assert_allclose(basket(us, rest, 0.5), [[1.5, 2.0 / 1.5]])


def test_unknown_method_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        draw(Method("x", "x", "x"), A.correlation, A.order, 2, 3, 1)
