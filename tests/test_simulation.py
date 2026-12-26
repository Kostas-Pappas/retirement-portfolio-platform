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
    SimulationStudy,
    confirmed,
    load_simulation,
    matched,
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

    histories = {b: SimpleNamespace(series=pd.DataFrame({"level": level()})) for b in study.blocks}
    data = SimpleNamespace(series=lambda i, f: level(0.003 if "CPALEMU" in i else 0.03))
    return SimpleNamespace(histories=histories, data=data, capital_eur=400_000.0)


def test_the_study_runs_from_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    study = replace(STUDY, paths=300, draws=20, stock_shares=(0.2,),
                    extra_return=(-0.03, 0.0, 0.03), tracking_error={20: 0.089})  # fmt: skip
    x = _inputs(study)
    draft = replace(
        A, status="draft", cases={k: A.cases[k] for k in ("gap_narrows", "stagflation")}
    )
    monkeypatch.setattr(study_module, "load_assumptions", lambda _: draft)
    with pytest.raises(ValueError, match="freeze"):
        run_simulation(study, x, lambda _: None)
    rep = run_simulation(study, x, lambda _: None, allow_draft=True)
    t = rep.tables
    assert len(t["portfolios"]) == 4 * 2 * len(study.portfolios)
    p0 = t["portfolios"][t["portfolios"]["portfolio"] == "P0"]
    assert (p0["median_gain"] == 0).all()
    s = t["stocks"][(t["stocks"]["method"] == "fat") & (t["stocks"]["case"] == "gap_narrows")]
    assert s.sort_values("extra_return")["median_gain"].is_monotonic_increasing
    assert set(t["stocks"].loc[t["stocks"]["case"] == "stagflation", "verdict"]) == {""}
    assert {"certain", "few_us", "other_seed"} <= set(t["sensitivities"]["sensitivity"])
    text = study_module._markdown(rep, "test")
    assert "Nothing is selected here" in text and "nan" not in text


def test_a_basket_is_left_alone() -> None:
    us, rest = np.array([[2.0, 1.0]]), np.array([[1.0, 2.0]])
    np.testing.assert_allclose(basket(us, rest, 0.5), [[1.5, 2.0 / 1.5]])


def test_unknown_method_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        draw(Method("x", "x", "x"), A.correlation, A.order, 2, 3, 1)
