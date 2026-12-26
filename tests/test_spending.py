"""Money paid out of a portfolio, and the study of step 5.11."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from rpp.research import simulation as simulation_module
from rpp.research import spending as spending_module
from rpp.research.simulation import CONTROL, FAIL, OPEN, PASS, WEAK
from rpp.research.spending import (
    UNATTAINABLE,
    SpendingStudy,
    _confirm_portfolios,
    judge,
    load_spending,
    run_spending,
)
from rpp.simulation.policies import Charges, Plan
from rpp.simulation.spending import (
    Budget,
    Holdings,
    Rule,
    Series,
    account,
    break_even,
    largest_spending,
    longest_run,
    outcome_summary,
    paired_outcomes,
    path_prices,
    payment_in,
    price_level,
    spend,
)

STUDY = load_spending(Path(__file__).parents[1] / "config/research/step-5.11-spending.yaml")
FREE = Charges({"a": 0, "b": 0, "cash": 0}, {"a": 0, "b": 0, "cash": 0}, {})
COSTS = Charges(
    {"a": 0.004, "b": 0.001, "cash": 0.001}, {"a": 0.001, "b": 0.002, "cash": 0.0005}, {}
)
FIXED = Rule("fixed", "", "fixed")
YEARS = 20


def markets(paths: int = 300, years: int = YEARS) -> tuple[dict[str, Any], Any]:
    rng = np.random.default_rng(5)
    shape = (paths, 12 * years)
    g = {
        "a": np.exp(rng.normal(0.004, 0.045, shape)),
        "b": np.exp(rng.normal(0.002, 0.015, shape)),
        "cash": np.full(shape, 1.001),
    }
    return g, price_level(np.exp(rng.normal(0.0018, 0.003, shape)))


def flat(years: int, monthly: float = 1.0) -> tuple[dict[str, Any], Any]:
    return {"a": np.full((1, 12 * years), monthly)}, np.ones((1, 12 * years + 1))


ONE = Plan("one", "", "", {"a": 1.0})
MIX = Plan("mix", "", "", {"a": 0.7, "b": 0.3})


def test_without_return_the_money_lasts_as_long_as_it_can() -> None:
    g, level = flat(5)
    o = spend(account(ONE, g, FREE), level, FIXED, Budget(30, 20), 100, 5)
    np.testing.assert_allclose(o.wealth[0], [100, 70, 40, 10, 0, 0], atol=1e-9)
    np.testing.assert_allclose(o.spent[0], [30, 30, 30, 10, 0], atol=1e-9)
    # year 4: four months at 2.5, then nothing against a need of 20 / 12 a month
    np.testing.assert_allclose(o.missed[0], [0, 0, 0, 20 * 8 / 12, 20], atol=1e-9)


def test_payments_follow_prices() -> None:
    g = {"a": np.full((1, 24), 1.01)}
    level = 1.01 ** np.arange(25)[None, :]
    o = spend(account(ONE, g, FREE), level, FIXED, Budget(12, 12), 100, 2)
    np.testing.assert_allclose(o.wealth[0], [100, 88, 76])  # the return only keeps up with prices
    np.testing.assert_allclose(o.spent[0], [12, 12])


def test_percentage_never_runs_out_but_can_miss_the_need() -> None:
    g, level = flat(3)
    g["a"][:, 0] = 0.5
    r = Rule("p", "", "percent")
    o = spend(account(ONE, g, FREE), level, r, Budget(12, 9), 120, 3)
    # 1 is paid, the rest halves: 59.5; 11 more payments leave 48.5; a tenth of that is 4.85
    np.testing.assert_allclose(o.wealth[0], [120, 48.5, 43.65, 39.285])
    np.testing.assert_allclose(o.spent[0], [12, 4.85, 4.365])
    np.testing.assert_allclose(o.missed[0], [0, 4.15, 4.635])
    kept = replace(r, keeps_need=True, average_years=2)
    o = spend(account(ONE, g, FREE), level, kept, Budget(12, 6), 120, 3)
    np.testing.assert_allclose(o.spent[0], [12, (120 + 48.5) / 2 / 10, 6])
    assert o.missed.sum() == 0


def test_guardrails_cut_and_raise_but_keep_the_need() -> None:
    g, level = flat(4)
    r = Rule("g", "", "guardrails", upper=1.2, lower=0.8, step=0.1)
    g["a"][:, 0] = 0.5
    o = spend(account(ONE, g, FREE), level, r, Budget(12, 10), 120, 4)
    np.testing.assert_allclose(o.spent[0], [12, 10.8, 10, 10])  # the second cut stops at the need
    g["a"][:, 0] = 2.0
    o = spend(account(ONE, g, FREE), level, r, Budget(12, 10), 120, 4)
    np.testing.assert_allclose(o.spent[0], [12, 13.2, 14.52, 15.972])


def test_other_income_is_taken_off_the_payment() -> None:
    g, level = flat(3)
    o = spend(account(ONE, g, FREE), level, FIXED, Budget(12, 9, 5, 1), 100, 3)
    np.testing.assert_allclose(o.wealth[0], [100, 88, 81, 74])
    np.testing.assert_allclose(o.spent[0], [12, 12, 12])


@pytest.mark.parametrize("rule", STUDY.rules, ids=lambda r: r.id)
def test_one_series_gives_the_same_as_every_holding(rule: Rule) -> None:
    g, level = markets()
    glide = Plan("glide", "", "", {"a": 0.8, "b": 0.2}, {"a": 0.3, "b": 0.7}, 10)
    b = Budget(18_000, 12_600)
    for plan in (MIX, glide):
        one, all_of = Series(plan, g, COSTS), Holdings(plan, g, COSTS)
        x, y = (spend(k, level, rule, b, 400_000, YEARS) for k in (one, all_of))
        np.testing.assert_allclose(x.wealth, y.wealth, atol=400)
        np.testing.assert_allclose(x.spent, y.spent, atol=60)


def test_a_glide_path_ends_where_it_should() -> None:
    w = Plan("glide", "", "", {"a": 0.8, "b": 0.2}, {"a": 0.4, "b": 0.6}, 2).weights(12)
    np.testing.assert_allclose(w[[0, 4, 8, 12], 0], [0.8, 0.6, 0.4, 0.4])


def test_the_largest_amount_just_lasts() -> None:
    g, level = markets()
    p = path_prices(MIX, g, COSTS, level)
    acc = account(MIX, g, COSTS)
    for keep in (0.0, 0.5):
        most = largest_spending(p, 400_000, 0, YEARS, keep)
        for i in (0, 7, 100):
            for part, fine in ((0.999, True), (1.001, False)):
                b = Budget(most[i] * part, most[i] * part)
                o = spend(acc, level, FIXED, b, 400_000, YEARS)
                enough = o.missed[i].sum() == 0 and o.wealth[i, -1] >= keep * 400_000
                assert enough == fine


def test_waiting_and_paying_in() -> None:
    g, level = flat(4)
    p = path_prices(ONE, g, FREE, level)
    np.testing.assert_allclose(largest_spending(p, 100, 2, 2), 50)
    np.testing.assert_allclose(payment_in(p, 100, 60, 2, 2), 10)  # 120 needed, 100 there
    np.testing.assert_allclose(payment_in(p, 100, 40, 2, 2), 0)


def test_break_even_return() -> None:
    assert break_even(0.05, 20) == pytest.approx(0, abs=1e-9)
    r = break_even(0.04, 30)
    paid = 0.04 / 12 * sum((1 + r) ** (-t / 12) for t in range(360))
    assert paid == pytest.approx(1)
    assert 0.012 < r < 0.015


def test_a_reserve_is_spent_first_and_filled_up_after_the_recovery() -> None:
    plan = Plan("r", "", "", {"a": 0.8, "cash": 0.2}, reserve=0.10)
    g, _ = flat(1)
    g["cash"] = np.ones((1, 12))
    g["a"][0, 1], g["a"][0, 5] = 0.5, 2.0  # down in month 2, back in month 6
    acc = Holdings(plan, g, FREE)
    acc.open(100)
    cash, shares = [], []
    for t in range(12):
        acc.pay(t, np.array([1.0]))
        acc.step(t)
        shares.append(acc.held[0, 0])
        cash.append(acc.held[0, 1])
    np.testing.assert_allclose(cash[:5], [19, 18, 17, 16, 15])  # no refill in month 3
    np.testing.assert_allclose(shares[:5], [80, 40, 40, 40, 40])
    assert cash[5] == pytest.approx(0.2 * (80 + 14))  # all is back: rebalanced in month 6
    # when cash is gone, the rest pays
    acc.open(100)
    assert acc.pay(0, np.array([30.0]))[0] == pytest.approx(30)
    np.testing.assert_allclose(acc.held[0], [70, 0])
    assert acc.pay(1, np.array([90.0]))[0] == pytest.approx(70)


def test_gains_tax_on_what_is_sold() -> None:
    c = replace(FREE, gains_tax={"a": 0.2})
    g, _ = flat(1)
    g["a"][0, 0] = 2.0
    acc = Holdings(ONE, g, c)
    acc.open(100)
    acc.step(0)
    assert acc.balance()[0] == pytest.approx(180)
    # to pay 90, sell 100, of which 50 gain: tax 10
    assert acc.pay(1, np.array([90.0]))[0] == pytest.approx(90)
    assert acc.held[0, 0] == pytest.approx(100)
    assert acc.paid_for[0, 0] == pytest.approx(50)


def test_summary_counts_misses_and_cuts() -> None:
    g, level = flat(5)
    b = Budget(30, 20)
    o = spend(account(ONE, g, FREE), level, FIXED, b, 100, 5)
    s = outcome_summary(o, 5, b, 100)
    assert (s["miss"], s["first_miss_p50"], s["below_start"]) == (1, 4, 1)
    assert s["missed_eur"] == pytest.approx(20 * 8 / 12 + 20)
    assert (s["years_below_start"], s["longest_below_start_p50"]) == (0.4, 2)
    assert (s["years_missed"], s["cut_need_paid"], s["years_cut_need_paid"]) == (0.4, 0, 0)
    assert s["missed_eur_if_missed"] == s["missed_eur"] == pytest.approx(s["missed_eur_worst5"])
    # A smaller need: the fourth year is cut, but its need is paid
    b = Budget(30, 5)
    late = outcome_summary(spend(account(ONE, g, FREE), level, FIXED, b, 100, 5), 5, b, 100)
    assert (late["miss"], late["years_missed"]) == (1, 0.4)
    early = outcome_summary(o, 3, b, 100)
    assert (early["miss"], early["end_p50"], early["kept_all"]) == (0, pytest.approx(10), 0)
    np.testing.assert_array_equal(longest_run(np.array([[1, 1, 0, 1], [0, 0, 0, 0]])), [2, 0])


def test_gains_against_p0_are_positive_when_better() -> None:
    g, level = markets()
    b = Budget(28_000, 28_000)
    good = {**g, "a": g["a"] * 1.002}
    a, p0 = (spend(account(MIX, k, FREE), level, FIXED, b, 400_000, YEARS) for k in (good, g))
    picks = np.random.default_rng(1).integers(0, 300, (100, 300))
    r = paired_outcomes(a, p0, YEARS, picks)
    assert r["miss_gain"] > 0 and r["missed_gain"] > 0
    assert r["miss_gain_low"] <= r["miss_gain"] <= r["miss_gain_high"]


def _row(gain: float, low: float, end: tuple[float, float], euros: tuple[float, float]) -> Any:
    names = ("end_p5_gain", "missed_gain")
    return {"miss_gain": gain, "miss_gain_low": low} | {
        f"{n}_{k}": v for n, x in zip(names, (end, euros), strict=True)
        for k, v in zip(("low", "high"), x, strict=True)}  # fmt: skip


@pytest.mark.parametrize(
    ("gain", "low", "end", "euros", "p0", "want"),
    [
        (0.020, 0.015, (0, 0), (1, 5), 0.10, PASS),  # frozen wording: the central figure decides
        (0.020, 0.000, (0, 0), (1, 5), 0.10, OPEN),  # interval not above 0
        (0.019, 0.015, (0, 0), (1, 5), 0.10, FAIL),
        (0.025, 0.021, (-5, -1), (1, 5), 0.10, FAIL),
        (0.025, 0.021, (-5, 1), (1, 5), 0.10, OPEN),
        (0.025, 0.021, (0, 0), (-5, -1), 0.10, FAIL),
        (0.025, 0.021, (0, 0), (-5, 1), 0.10, OPEN),
        (0.015, 0.012, (0, 0), (1, 5), 0.019, UNATTAINABLE),
    ],
)
def test_the_verdict_follows_the_frozen_wording(
    gain: float, low: float, end: tuple[float, float], euros: tuple[float, float], p0: float,
    want: str,
) -> None:  # fmt: skip
    assert judge(_row(gain, low, end, euros), p0, 0.02) == want


def test_a_pass_of_a_portfolio_needs_the_second_method() -> None:
    base = {"case": "c", "rule": "fixed", "years": 30}
    main, second = STUDY.base.main_method, STUDY.base.second_method
    d = pd.DataFrame([
        base | {"method": m, "portfolio": p, "verdict": v}
        for m, p, v in ((main, "x", PASS), (second, "x", PASS), (main, "y", PASS),
                        (second, "y", OPEN), (main, "z", FAIL), (second, "z", PASS))
    ])  # fmt: skip
    got = _confirm_portfolios(STUDY, d)
    assert list(got["verdict"]) == [PASS, PASS, WEAK, OPEN, FAIL, PASS]


def test_the_plan_is_the_registered_one() -> None:
    p0 = STUDY.base.plan(CONTROL).start
    want = {"world": 0.64, "emerging": 0.08, "bonds_eur": 0.20, "bonds_us_hedged": 0.08}
    assert p0 == pytest.approx(want)
    assert (STUDY.main_rate, STUDY.main_years, STUDY.main_rule) == (0.04, 30, "fixed")
    assert STUDY.verdict_years == (20, 25, 30) and STUDY.hurdle == 0.02
    assert len(STUDY.base.portfolios) == 17  # P0 and the 16 that are judged
    b = STUDY.budget(400_000)
    assert (b.start, b.need) == (16_000, pytest.approx(11_200))
    assert STUDY.base.months == 420
    assert STUDY.base.plan("R10").reserve == 0.10
    with pytest.raises(ValueError, match="needs cash"):
        Holdings(Plan("x", "", "", {"a": 1.0}, reserve=0.1), flat(1)[0], FREE)


def _small() -> SpendingStudy:
    keep = {"fat", "bootstrap"}
    base = STUDY.base
    base = replace(
        base, paths=400, draws=20, years=(5, 20),
        methods={k: v for k, v in base.methods.items() if k in keep}, stock_shares=(0.20,),
        extra_return=(0.0, 0.02), tracking_error={20: base.tracking_error[20]},
        sensitivities=tuple(d for d in base.sensitivities if d["id"] == "other_seed"),
    )  # fmt: skip
    few = tuple(p for p in base.portfolios if p.id in {"S50", "P0", "AU10", "R10"})
    return replace(
        STUDY, base=replace(base, portfolios=few), years=(5, 20), main_years=20, rates=(0.04, 0.2),
        verdict_years=(5, 20),
        main_rate=0.2, some=("S50", "P0", "R10"), crash_months=(6,),
        flexibility=(STUDY.flexibility[0], STUDY.flexibility[-1]),
        targets={"amounts": [16000], "years": 5, "pay_in_years": 3}, happened=("P0",),
        starts=STUDY.starts[:1],
    )  # fmt: skip


def _inputs(study: SpendingStudy) -> Any:
    rng = np.random.default_rng(4)
    days = pd.date_range("1999-11-30", "2026-10-31", freq="ME")
    common = rng.standard_normal(len(days))

    def level(vol: float = 0.04) -> pd.Series:
        x = vol * (0.7 * common + 0.7 * rng.standard_normal(len(days)))
        return pd.Series(np.exp(np.cumsum(x)), days)

    histories = {b: SimpleNamespace(series=pd.DataFrame({"level": level()})) for b in study.blocks}
    data = SimpleNamespace(series=lambda i, f: level(0.003 if "CPALEMU" in i else 0.03))
    return SimpleNamespace(histories=histories, data=data, capital_eur=400_000.0)


def test_the_study_runs_from_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:  # fmt: skip
    study = _small()
    a = simulation_module.load_assumptions(study.assumptions)
    draft = replace(
        a, status="draft", cases={k: a.cases[k] for k in ("gap_narrows", "stagflation")}
    )
    monkeypatch.setattr(spending_module, "load_assumptions", lambda _: draft)
    x = _inputs(study)
    with pytest.raises(ValueError, match="freeze"):
        run_spending(study, x, lambda _: None)
    rep = run_spending(study, x, lambda _: None, allow_draft=True)
    t = rep.tables
    main = t["portfolios"][t["portfolios"]["case"] == "gap_narrows"]
    assert len(main) == 2 * 4 * 4 * 2 * 2  # methods, portfolios, rules, rates, horizons
    # The exact largest amount and the simulated payments agree
    p0 = t["largest"].query(
        "portfolio == 'P0' and years == 5 and keep == 0 and case == 'gap_narrows'"
    )
    miss = main.query("portfolio == 'P0' and years == 5 and rule == 'fixed' and rate == 0.2")
    assert (p0["50%"].to_numpy() > 0).all() and miss["miss"].between(0, 1).all()
    # Without a pension the need is missed at least as often
    f = t["flexibility"]
    assert "fixed" not in set(f.loc[f["setting"] == "need_50", "rule"])
    f = f.query("rule == 'percent' and portfolio == 'P0'")
    f = f.pivot(index="method", columns="setting", values="miss")
    assert (f["need_50"] <= f["base"]).all()
    crash = t["crash"].query("rule == 'fixed' and portfolio == 'P0'")
    crash = crash.pivot(index="method", columns="fall", values="miss")
    assert (crash["year 1"] >= crash["none"]).all()
    assert "AU10" in set(t["portfolios"]["portfolio"])
    assert "AU10" not in set(t["largest"]["portfolio"])  # taxed: no closed form
    assert set(t["compare"]["years"]) == set(t["stocks"]["years"]) == {5, 20}
    # The main horizon does not depend on the shorter ones being reported
    both = main.query("rule == 'fixed' and rate == 0.2").merge(
        t["compare"].query("case == 'gap_narrows' and rule == 'fixed'"),
        on=["method", "portfolio", "rule", "years"], suffixes=("", "_c"),
    )  # fmt: skip
    assert len(both) and (both["miss"] == both["miss_c"]).all()
    checks = t["checks"].set_index("check")["result"]
    assert checks.filter(like="never").all() and len(checks.filter(like="never")) > 8
    least = t["lowest_risk"].query("rule == 'percent_floor' and rate == 0.2 and years == 20")
    assert (least["feasible"] == "not feasible under these assumptions").all()
    assert set(t["lowest_risk"]["feasible"]) >= {"yes"}
    s = t["stocks"].query("method == 'fat' and rule == 'fixed' and case == 'gap_narrows'")
    s = s[s["years"] == 20]
    assert s.sort_values("extra_return")["missed_gain"].is_monotonic_increasing
    assert set(t["stocks"].loc[t["stocks"]["case"] == "stagflation", "verdict"]) == {""}
    text = spending_module._markdown(rep, "test")
    assert "Nothing is selected here" in text and "nan" not in text
