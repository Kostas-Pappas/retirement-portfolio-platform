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
from rpp.research.simulation import (
    ALONE,
    CONTROL,
    FAIL,
    OPEN,
    PASS,
    WEAK,
    Run,
    matched,
    with_stocks,
)
from rpp.research.spending import (
    FEASIBLE,
    INFEASIBLE,
    SENSITIVE,
    UNATTAINABLE,
    Book,
    SpendingReport,
    SpendingStudy,
    _average_growth,
    _confirm_portfolios,
    _lowest_risk,
    _monotone,
    _needed,
    _sensitivities,
    judge,
    load_spending,
    run_spending,
)
from rpp.simulation.policies import Charges, Plan, follow
from rpp.simulation.spending import (
    Budget,
    Holdings,
    Outcome,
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
GUARD = Rule("guardrails", "", "guardrails", upper=1.2, lower=0.8, step=0.1)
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
    # The guardrails look at what the portfolio pays: 6 of 108, then 7.2 of 100.8
    o = spend(account(ONE, g, FREE), level, GUARD, Budget(12, 3, 6, 1), 120, 3)
    np.testing.assert_allclose(o.spent[0], [12, 13.2, 14.52])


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


SETTINGS = {"need_50", "narrow", "big_step", "pension"}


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
        STUDY, base=replace(base, portfolios=few), years=(5, 20), main_years=20, rates=(0.05, 0.2),
        verdict_years=(5, 20),
        main_rate=0.05, some=("S50", "P0", "R10"), crash_months=(6,),
        flexibility=tuple(d for d in STUDY.flexibility if d["id"] in SETTINGS),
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

    histories = {
        b: SimpleNamespace(series=pd.DataFrame({"level": level()})) for b in sorted(study.blocks)
    }
    data = SimpleNamespace(series=lambda i, f: level(0.003 if "CPALEMU" in i else 0.03))
    return SimpleNamespace(histories=histories, data=data, capital_eur=400_000.0)


SMALL = _small()
A = simulation_module.load_assumptions(SMALL.assumptions)
DRAFT = replace(A, status="draft", cases={k: A.cases[k] for k in ("gap_narrows", "stagflation")})


@pytest.fixture(scope="module")
def report() -> SpendingReport:
    x = _inputs(SMALL)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(spending_module, "load_assumptions", lambda _: DRAFT)
        with pytest.raises(ValueError, match="freeze"):
            run_spending(SMALL, x, lambda _: None)
        return run_spending(SMALL, x, lambda _: None, allow_draft=True)


def test_the_study_runs_from_end_to_end(report: SpendingReport) -> None:
    rep, t = report, report.tables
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
    both = main.query("rule == 'fixed' and rate == 0.05").merge(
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


# ---- the figures in the tables, each worked out a second time -------------------------------
SPENDING = Budget(20_000, 14_000)  # 5% of 400,000, of which 70% is need
MAIN = {"method": "fat", "case": "gap_narrows"}
LABEL = "20% in 20 companies"
P0 = STUDY.base.plan(CONTROL)
MIX_WITH_SHARES = with_stocks(STUDY.base.plan(CONTROL), 0.2)


@pytest.fixture(scope="module")
def run() -> Run:
    return Run(SMALL.base, DRAFT, _inputs(SMALL))


@pytest.fixture(scope="module")
def paths(run: Run) -> Any:
    """The market paths of the main method in the middle case, as the report used them."""
    return run.setting(SMALL.base.methods["fat"], DRAFT.cases["gap_narrows"])[0]


def _pay(
    s: Any, p: Plan, rule: Rule = FIXED, b: Budget = SPENDING, growth: Any = None,
    tax: Any = None, later: Any = None,
) -> Outcome:  # fmt: skip
    c = Charges(STUDY.base.drag, STUDY.base.trade, tax or {"gold": 0.15}, later)
    level = np.c_[np.ones(len(s.markets.prices)), s.markets.prices.cumprod(1)]
    return spend(account(p, growth or s.growth, c), level, rule, b, 400_000, 20)


def _with_shares(s: Any, extra: float) -> dict[str, Any]:
    gap = np.maximum(0.089 * s.markets.scale[:, None] / np.sqrt(12) * s.noise, -0.9)
    return {**s.growth, "stocks": s.growth["world"] * (1 + gap) * (1 + extra) ** (1 / 12)}


def _only(t: pd.DataFrame, **where: Any) -> Any:
    got = t[np.logical_and.reduce([t[k] == v for k, v in where.items()])]
    assert len(got) == 1
    return got.iloc[0]


def _missed(o: Outcome, years: int = 20) -> Any:
    return o.missed[:, :years].sum(1)


def _miss(o: Outcome, years: int = 20) -> float:
    return float((_missed(o, years) > 0).mean())


def _gaps(a: Outcome, b: Outcome, years: int) -> list[float]:
    """Better than ``b``: fewer paths with a miss, fewer euros missed, more in a bad case."""
    return [_miss(b, years) - _miss(a, years), _missed(b, years).mean() - _missed(a, years).mean(),
            np.percentile(a.wealth[:, years], 5)
            - np.percentile(b.wealth[:, years], 5)]  # fmt: skip


GAPS = ["miss_gain", "missed_gain", "end_p5_gain"]


def test_the_summary_by_hand() -> None:
    rng = np.random.default_rng(8)
    n, years = 100, 6
    spent = rng.choice([100.0, 99.5, 90.0, 60.0], (n, years + 2))
    spent[:10] = 100.0
    missed = np.where(spent == 60, rng.uniform(1, 10, spent.shape), 0.0)
    wealth = rng.uniform(0, 1500, (n, years + 3))
    got = outcome_summary(Outcome(wealth, spent, missed), years, Budget(100, 70), 1000)
    s, m = pd.DataFrame(spent[:, :years]), pd.DataFrame(missed[:, :years])
    end = pd.Series(wealth[:, years])
    lost = m.sum(axis=1)
    cut = s < 99  # half a percent less is no cut
    longest = cut.apply(lambda r: max(len(x) for x in "".join("x " [not c] for c in r).split(" ")),
                        axis=1)  # fmt: skip
    first = [min(k + 1 for k in range(years) if m.loc[i, k] > 0) for i in m.index if lost[i] > 0]
    want = {
        "miss": (lost > 0).mean(), "missed_eur": lost.mean(),
        "missed_eur_if_missed": lost[lost > 0].mean(),
        "missed_eur_worst5": lost.nlargest(5).mean(), "first_miss_p50": np.median(first),
        "below_start": cut.any(axis=1).mean(), "years_below_start": cut.to_numpy().mean(),
        "cut_need_paid": (s == 90).any(axis=1).mean(),
        "years_cut_need_paid": (s == 90).to_numpy().mean(),
        "years_missed": (s == 60).to_numpy().mean(),
        "longest_below_start_p50": longest.median(),
        "longest_below_start_p90": longest.quantile(0.9),
        "spent_p50": s.mean(axis=1).median(), "spent_p5": s.mean(axis=1).quantile(0.05),
        "lowest_year_p50": s.min(axis=1).median(), "lowest_year_p5": s.min(axis=1).quantile(0.05),
        "end_p50": end.median(), "end_p5": end.quantile(0.05),
        "end_worst5": end.nsmallest(5).mean(),
        "kept_all": (end >= 1000).mean(), "kept_half": (end >= 500).mean(),
    }  # fmt: skip
    assert got == pytest.approx(want)


def test_the_rows_of_the_main_tables(report: SpendingReport, paths: Any) -> None:
    s, t, base = paths, report.tables, STUDY.base
    p0, half = base.plan(CONTROL), base.plan("S50")
    rm = matched(SMALL.base, DRAFT, 0.2, 0.089)
    for rule in (FIXED, GUARD):
        was, now, risk = (_pay(s, p, rule) for p in (p0, half, rm))
        for years in (5, 20):
            at = {**MAIN, "rule": rule.id, "years": years}
            row = _only(t["compare"], portfolio="S50", **at)
            assert row["miss"] == _miss(now, years)
            assert list(row[GAPS]) == pytest.approx(_gaps(now, was, years))
            worst = np.sort(_missed(was, years))[-20:].mean()  # 5% of 400 paths
            assert row["worst5_p0"] == pytest.approx(worst)
            ends = [np.percentile(o.wealth[:, years], 5) for o in (now, was)]
            assert row["end_p5"] == pytest.approx(ends[0])
            assert row["end_p5_binds"] == (max(ends) > 0)
            for extra in (0.0, 0.02):
                own = _pay(s, MIX_WITH_SHARES, rule, growth=_with_shares(s, extra))
                row = _only(t["stocks"], extra_return=extra, **at)
                assert list(row[GAPS]) == pytest.approx(_gaps(own, was, years))
                against = _gaps(own, risk, years)
                got = [row["miss_gain_rm"], row["end_p5_gain_rm"]]
                assert got == pytest.approx([against[0], against[2]])
    assert 0 < _miss(_pay(s, p0)) < 1


def test_equal_risk_is_that_of_the_number_of_companies(run: Run, paths: Any) -> None:
    errors = {10: 0.2, 20: 0.089}
    study = replace(SMALL, base=replace(SMALL.base, tracking_error=errors, extra_return=(0.0,)))
    rows: dict[str, list[Any]] = {"stocks": []}
    case = DRAFT.cases["gap_narrows"]
    spending_module._stocks(Book(study, run, paths), {}, rows, "fat", case)
    t = pd.DataFrame(rows["stocks"])
    gaps = []
    for n, e in errors.items():
        row = _only(t, companies=n, rule="fixed", years=5)
        risk = _pay(paths, matched(study.base, DRAFT, 0.2, e))
        end = np.percentile(risk.wealth[:, 5], 5)
        assert row["end_p5"] - row["end_p5_gain_rm"] == pytest.approx(end)
        assert row["miss"] + row["miss_gain_rm"] == pytest.approx(_miss(risk, 5))
        gaps.append(end)
    assert gaps[0] != pytest.approx(gaps[1])


def test_the_intervals_by_hand() -> None:
    rng = np.random.default_rng(9)
    a, b = (Outcome(rng.uniform(0, 900 + k, (60, 4)), np.zeros((60, 3)),
                    np.maximum(rng.normal(0, 5 + k, (60, 3)), 0)) for k in (0, 200))  # fmt: skip
    picks = rng.integers(0, 60, (40, 60))
    got = paired_outcomes(a, b, 2, picks)
    drawn = np.array([
        _gaps(*(Outcome(o.wealth[p], o.spent[p], o.missed[p]) for o in (a, b)), 2) for p in picks
    ])  # fmt: skip
    for i, name in enumerate(GAPS):
        low, high = np.percentile(drawn[:, i], (5, 95))
        want = [_gaps(a, b, 2)[i], low, high]
        assert [got[name], got[f"{name}_low"], got[f"{name}_high"]] == pytest.approx(want)


def test_the_verdicts_are_those_of_the_rows(report: SpendingReport) -> None:
    t = report.tables
    c = t["compare"]
    p0 = t["portfolios"].query("portfolio == 'P0' and rate == 0.05")
    p0 = p0.set_index(["method", "case", "rule", "years"])["miss"]
    for _, row in c.iterrows():
        want = judge(row, p0[row["method"], row["case"], row["rule"], row["years"]], 0.02)
        same = {WEAK: PASS}.get(row["verdict"], row["verdict"])
        assert same == want
        assert row["clear"] == (row["verdict"] == PASS and row["miss_gain_low"] >= 0.02)
    assert {PASS, FAIL} <= set(c["verdict"]) and c["clear"].any()
    # The third condition binds as soon as one of the two has something left in a bad case.
    both = [c["end_p5"], c["end_p5"] - c["end_p5_gain"]]
    np.testing.assert_array_equal(c["end_p5_binds"], np.maximum(*both) > 1e-6)
    assert ((np.minimum(*both) < 1e-6) & c["end_p5_binds"]).any()


def test_the_tax_table(report: SpendingReport, paths: Any) -> None:
    s, base = paths, STUDY.base
    funds = ("world", "emerging", "bonds_eur", "bonds_us_hedged", "cash")
    denied = dict.fromkeys(funds, 0.15) | {"gold": 0.15}
    art5b = dict.fromkeys((*funds, "stocks", "gold"), 0.07)
    for tax, rates, later in (("TAX-CUSTOM", {"gold": 0.15}, None),
                              ("TAX-UCITS-DENIED", denied, None),
                              ("TAX-ART5B", art5b, (180, {"gold": 0.15}))):  # fmt: skip
        was = _pay(s, base.plan(CONTROL), tax=rates, later=later)
        for name, plan, g in (("S50", base.plan("S50"), None),
                              (LABEL, MIX_WITH_SHARES, _with_shares(s, 0.0))):  # fmt: skip
            now = _pay(s, plan, growth=g, tax=rates, later=later)
            row = _only(report.tables["taxes"], tax=tax, portfolio=name, rule="fixed")
            assert row["end_p50"] == pytest.approx(np.median(now.wealth[:, 20]))
            assert list(row[GAPS]) == pytest.approx(_gaps(now, was, 20))


def test_the_settings_of_the_rules(report: SpendingReport, paths: Any) -> None:
    s, t, p0 = paths, report.tables["flexibility"], STUDY.base.plan(CONTROL)
    assert set(t["setting"]) == {"base", *SETTINGS}
    for setting, rule, b in (
        ("base", GUARD, SPENDING), ("need_50", GUARD, Budget(20_000, 10_000)),
        ("narrow", replace(GUARD, upper=1.1, lower=0.9), SPENDING),
        ("big_step", replace(GUARD, step=0.2), SPENDING),
        ("pension", GUARD, Budget(20_000, 14_000, 4_000, 10)),
        ("pension", FIXED, Budget(20_000, 14_000, 4_000, 10)),
    ):  # fmt: skip
        o = _pay(s, p0, rule, b)
        row = _only(t, setting=setting, portfolio=CONTROL, rule=rule.id, **MAIN)
        assert row["miss"] == _miss(o)
        assert row["spent_p50"] == pytest.approx(np.median(o.spent.mean(1)))
        assert row["end_p50"] == pytest.approx(np.median(o.wealth[:, 20]))


def test_the_largest_amounts(report: SpendingReport, paths: Any) -> None:
    s, t, p0 = paths, report.tables, STUDY.base.plan(CONTROL)
    for years, keep in ((5, 0.0), (20, 0.0), (20, 0.5)):
        row = _only(t["largest"], portfolio=CONTROL, years=years, keep=keep, **MAIN)
        for c in (0.95, 0.9, 0.75, 0.5):
            # The amount just lasts, or keeps its part, on this share of the paths.
            amount = row[f"{c:.0%}"]
            for part, fine in ((0.998, True), (1.002, False)):
                o = _pay(s, p0, FIXED, Budget(amount * part, amount * part))
                ok = (_missed(o, years) == 0) & (o.wealth[:, years] >= keep * 400_000)
                assert (ok.mean() >= c) == fine

    # Rules without a formula: found by trying.
    for rule in (FIXED, GUARD):
        for c in (0.95, 0.9):
            row = _only(t["search"], portfolio=CONTROL, rule=rule.id, chance=c, **MAIN)
            assert row["rate"] == pytest.approx(row["start"] / 400_000)
            o = _pay(s, p0, rule, Budget(row["start"], 0.7 * row["start"]))
            assert row["miss"] == _miss(o) and _miss(o) <= 1 - c
            more = row["start"] * 1.02
            assert _miss(_pay(s, p0, rule, Budget(more, 0.7 * more))) > 1 - c


def test_the_order_of_returns(report: SpendingReport, paths: Any) -> None:
    s, t, p0 = paths, report.tables, STUDY.base.plan(CONTROL)
    # One euro left alone, in euros of today.
    left = _pay(s, p0, FIXED, Budget(0, 0)).wealth / 400_000
    early = pd.Series(left[:, 10] ** 0.1 - 1)
    bad = {r.id: _missed(_pay(s, p0, r)) > 0 for r in (FIXED, GUARD)}
    rank = early.rank().to_numpy()
    for fifth in range(1, 6):
        at = (rank > 80 * (fifth - 1)) & (rank <= 80 * fifth)  # 400 paths
        row = _only(t["first_decade"], fifth=fifth, **MAIN)
        assert row["first_ten_low"] == pytest.approx(early[at].min())
        assert row["first_ten_high"] == pytest.approx(early[at].max())
        for k, x in bad.items():
            assert row[f"miss_{k}"] == pytest.approx(x[at].mean())
    worst, best = (_only(t["first_decade"], fifth=k, **MAIN)["miss_fixed"] for k in (1, 5))
    assert worst > best

    c = Charges(STUDY.base.drag, STUDY.base.trade, {})
    level = np.c_[np.ones(400), s.markets.prices.cumprod(1)]
    amounts = largest_spending(path_prices(p0, s.growth, c, level), 400_000, 0, 20)
    for fifth in range(1, 6):
        of = amounts[(rank > 80 * (fifth - 1)) & (rank <= 80 * fifth)]
        row = _only(t["first_decade"], fifth=fifth, **MAIN)
        want = np.percentile(of, (10, 50))
        assert list(row[["largest_p10", "largest_p50"]]) == pytest.approx(want)
    most = np.log(amounts)
    row = _only(t["order"], **MAIN)
    for name, a, b in (("whole_time", 0, 20), ("years_1_10", 0, 10), ("years_11_20", 10, 20)):
        change = np.log(left[:, b] / left[:, a])
        assert row[name] == pytest.approx(np.corrcoef(most, change)[0, 1] ** 2)
    total = left[:, 20] ** (1 / 20) - 1
    assert row["return_low"] <= np.median(total) <= row["return_high"]
    inside = ((total >= row["return_low"] - 1e-12) & (total <= row["return_high"] + 1e-12)).sum()
    assert inside == 40  # a tenth of the paths
    of = amounts[(total >= row["return_low"] - 1e-12) & (total <= row["return_high"] + 1e-12)]
    got = list(row[["largest_p5", "largest_p50", "largest_p95"]])
    assert got == pytest.approx(np.percentile(of, (5, 50, 95)))

    # Shares lose 40% in the seventh month, and nothing else does.
    hurt = {k: v.copy() for k, v in s.growth.items()}
    for k in ("us", "developed", "emerging", "world"):
        hurt[k][:, 6] *= 0.6
    for rule in (FIXED, GUARD):
        for name, g in (("none", s.growth), ("year 1", hurt)):
            row = _only(t["crash"], fall=name, portfolio=CONTROL, rule=rule.id, **MAIN)
            o = _pay(s, p0, rule, growth=g)
            assert row["miss"] == _miss(o)
            assert row["end_p50"] == pytest.approx(np.median(o.wealth[:, 20]))


def test_the_target_calculator(report: SpendingReport, paths: Any) -> None:
    """Here a larger amount and 5% more a year than on the paths, so that waiting matters."""
    s, p0 = replace(paths, growth={k: g * 1.05 ** (1 / 12) for k, g in paths.growth.items()}), P0
    study = replace(SMALL, targets={"amounts": [90_000], "years": 5, "pay_in_years": 3})
    rows: dict[str, list[Any]] = {"targets": []}
    run = SimpleNamespace(study=SMALL.base)
    book = Book(study, run, s)  # type: ignore[arg-type]
    spending_module._targets(book, dict(MAIN), rows)
    row = _only(pd.DataFrame(rows["targets"]), portfolio=CONTROL)

    level = np.c_[np.ones(400), s.markets.prices.cumprod(1)]
    value = _pay(s, p0, FIXED, Budget(0, 0)).wealth  # nothing paid out, euros of today
    c = Charges(STUDY.base.drag, STUDY.base.trade, {})
    real = follow(p0, s.growth, c) / level
    cost = sum(p0.start[k] * STUDY.base.trade[k] for k in p0.start)
    # Capital needed at the start of year d for five years of payments, in euros of then.
    need = {d: 90_000 / 12 * sum(real[:, 12 * d] / real[:, 12 * d + t] for t in range(60))
            / (1 - cost) for d in range(16)}  # fmt: skip
    for c_ in (0.95, 0.9):
        n = f"{c_:.0%}"
        ready = [d for d in need if (value[:, d] >= need[d] - 1e-6).mean() >= c_ - 1e-9]
        assert row[f"start_after_{n}"] == min(ready) and min(ready) > 0
        now = np.maximum(need[0] - 400_000, 0)
        assert row[f"missing_today_{n}"] == pytest.approx(np.percentile(now, 100 * c_))
        # Paid in at the start of each month for three years, it closes the gap of year 3.
        grown = sum(real[:, 36] / real[:, t] for t in range(36)) / 12 * (1 - cost)
        pay = np.maximum(need[3] - value[:, 3], 0) / grown
        assert row[f"pay_in_{n}"] == pytest.approx(np.percentile(pay, 100 * c_), rel=5e-3)
    # Payments up to the last year of the paths: only today is a possible start.
    whole = replace(SMALL, targets={"amounts": [1_000], "years": 20, "pay_in_years": 1})
    rows = {"targets": []}
    spending_module._targets(Book(whole, run, s), {}, rows)  # type: ignore[arg-type]
    assert {r["start_after_95%"] for r in rows["targets"]} == {0}
    # The report has the amount of the study file, which five years never exhaust.
    row = _only(report.tables["targets"], portfolio=CONTROL, **MAIN)
    assert row["amount"] == 16_000 and row["start_after_95%"] == 0 == row["missing_today_95%"]


def test_what_would_have_happened(report: SpendingReport) -> None:
    run = Run(SMALL.base, DRAFT, _inputs(SMALL))
    past = run.past.loc["2000-01":]
    years = len(past) // 12
    p0 = STUDY.base.plan(CONTROL)
    cost = sum(p0.start[k] * STUDY.base.trade[k] for k in p0.start)
    g = {k: np.exp(past[k].to_numpy(float))[None, : 12 * years] for k in p0.start}
    free = Charges(dict.fromkeys(p0.start, 0.0), STUDY.base.trade, {})
    value, level = follow(p0, g, free)[0], np.r_[1, np.exp(past["inflation"]).cumprod()]
    money, missed, left, paid = 400_000.0, 0.0, [], np.zeros(12 * years)
    for t in range(12 * years):
        left += [money / level[t]] if t % 12 == 0 else []
        got = min(20_000 / 12 * level[t], money * (1 - cost))
        paid[t] = got / level[t]
        missed += max(14_000 / 12 - got / level[t], 0)
        money = (money - got / (1 - cost)) * value[t + 1] / value[t]
    row = _only(report.tables["as_happened"], portfolio=CONTROL, rule="fixed")
    assert row["years"] == years and row["start"] == "2000-01"
    assert row["end"] == pytest.approx(money / level[12 * years], abs=0.01)
    assert row["missed_eur"] == pytest.approx(missed, abs=0.01)
    spent = paid.reshape(years, 12).sum(1)
    assert spent.min() < 14_000 < spent.max()  # the money runs out here
    assert row["spent"] == pytest.approx(spent.mean(), abs=0.01)
    assert row["lowest_year"] == pytest.approx(spent.min(), abs=0.01)
    lowest = min(*left, money / level[12 * years])
    assert row["lowest_wealth"] == pytest.approx(lowest, abs=0.01)


def test_the_portfolio_with_the_smallest_shortfall() -> None:
    base = STUDY.base
    at = {"case": base.middle_case, "rule": "fixed", "rate": 0.04}
    main, second = {"method": base.main_method}, {"method": base.second_method}

    def port(years: int, *of: tuple[str, float, float, float]) -> list[dict[str, Any]]:
        return [{**at, "years": years, "portfolio": p, "miss": m, "missed_eur_worst5": e,
                 "end_worst5": w} for p, m, e, w in of]  # fmt: skip

    # Year 20: x misses least euros but too often; y and z tie in euros and misses, z leaves more.
    # Year 25: only y would do, but not on other paths. Year 30: nothing does.
    rows = (port(20, ("x", 0.12, 1, 9), ("y", 0.04, 5, 2), ("z", 0.04, 5, 3), ("w", 0.03, 8, 9))
            + port(25, ("x", 0.2, 1, 9), ("y", 0.09, 5, 2))
            + port(30, ("x", 0.2, 1, 9), ("y", 0.3, 5, 2)))  # fmt: skip
    port_ = pd.DataFrame([r | main for r in rows] + [r | second | {"miss": 0.05} for r in rows])
    other = pd.DataFrame([r | {"miss": 0.11 if r["years"] == 25 else 0.02} for r in rows])
    largest = pd.DataFrame([
        {**at, **m, "years": y, "keep": keep, "portfolio": p, "95%": a * f, "90%": 2 * a * f}
        for y in (20, 25, 30) for keep, f in ((0.0, 1), (0.5, 100)) for p, a in (("x", 7), ("y", 9))
        for m, a in ((main, a), (second, 50 * a), (main | {"case": "z"}, 60 * a))
    ])  # fmt: skip
    got = _lowest_risk(STUDY, port_, other, largest).set_index(["years", "chance"])
    want = [FEASIBLE, FEASIBLE, INFEASIBLE, SENSITIVE, INFEASIBLE, INFEASIBLE]
    assert got["feasible"].tolist() == want
    assert got["portfolio"].tolist() == ["z", "z", "", "y", "", ""]
    assert got.loc[(20, 0.95), "meeting"] == 3
    assert got.loc[(30, 0.90), "miss"] == 0.2
    assert got["largest_amount"].tolist() == [9, 18] * 3


def test_the_needed_return_is_read_from_the_right_line() -> None:
    d = pd.DataFrame({
        "method": "fat", "rule": "fixed", "years": 30, "case": "c", "stock_share": 0.2,
        "companies": 20, "extra_return": [0.0, 0.01, 0.02, 0.03],
        "miss_gain": [-0.01, 0.01, 0.03, 0.05], "miss_gain_low": [-0.02, 0.0, 0.01, 0.03],
        "verdict": [FAIL, WEAK, ALONE, PASS],
    })  # fmt: skip
    other = d.assign(method="bootstrap", miss_gain=0.0, verdict=PASS)
    got = _needed(STUDY, pd.concat([d, other])).iloc[0]
    assert got["miss_equal"] == pytest.approx(0.005)
    assert got["miss_hurdle"] == pytest.approx(0.015)
    assert got["miss_hurdle_low"] == pytest.approx(0.025)
    assert got["lowest_tested_pass"] == 0.02
    never = _needed(STUDY, d.assign(miss_gain=-1.0, verdict=FAIL)).iloc[0]
    assert never[["miss_equal", "miss_hurdle", "lowest_tested_pass"]].isna().all()


def test_the_sensitivities_use_their_paths_and_their_tracking_error(paths: Any) -> None:
    seen: list[Any] = []

    class Paths:
        capital, growth, markets = 400_000.0, paths.growth, paths.markets

        def stocks(self, extra: float, error: float) -> Any:
            seen.append((extra, round(error / 0.089, 3)))
            return paths.growth["world"]

    study = replace(SMALL, base=replace(SMALL.base, sensitivities=STUDY.base.sensitivities[:2]))
    run: Any = SimpleNamespace(
        sensitivity=lambda d: (Paths(), float(d.get("tracking_error", 1.0))),
        picks=np.zeros((2, 5), int), study=study.base, pool=SimpleNamespace(map=map))  # fmt: skip
    rows: dict[str, list[Any]] = {"sensitivities": [], "other_paths": []}
    _sensitivities(study, run, rows, lambda _: None)
    # The first call of each pair makes the side tables' own shares, which are left out here.
    assert [d["id"] for d in study.base.sensitivities] == ["certain", "wide_gap"]
    assert seen[1] == (0.0, 1.0) and seen[3] == (0.0, 1.2) and len(seen) == 4
    assert not rows["other_paths"]


def test_the_checks_fail_when_they_should() -> None:
    found: list[tuple[str, bool]] = []

    def check(where: str, name: str, value: float, least: float, most: float) -> None:
        found.append((name, least <= value <= most))

    run: Any = SimpleNamespace(check=check, a=A)
    at = {"method": "fat", "case": "c", "portfolio": "x"}

    def port(rule: str, *miss: float) -> pd.DataFrame:
        """Misses for (rate, years) = (3%, 20), (3%, 30), (4%, 20), (4%, 30)."""
        grid = [(r, y) for r in (0.03, 0.04) for y in (20, 30)]
        return pd.DataFrame([{**at, "rule": rule, "rate": r, "years": y, "miss": m}
                             for (r, y), m in zip(grid, miss, strict=True)])  # fmt: skip

    def most(*amount: float) -> pd.DataFrame:
        return pd.DataFrame([{**at, "years": y, "keep": 0.0, "95%": a, "90%": a, "75%": a, "50%": a}
                             for y, a in zip((20, 30), amount, strict=True)])  # fmt: skip

    fine = port("fixed", 0.1, 0.2, 0.2, 0.3)
    for table_, amounts, want in (
        (fine, most(9, 8), [True, True, True]),
        (port("fixed", 0.2, 0.1, 0.3, 0.4), most(9, 8), [False, True, True]),
        (port("fixed", 0.2, 0.3, 0.199, 0.4), most(9, 8), [True, False, True]),
        (port("guardrails", 0.2, 0.3, 0.199, 0.4), most(9, 8), [True, True, True]),
        (port("guardrails", 0.2, 0.3, 0.197, 0.4), most(9, 8), [True, False, True]),
        (fine, most(8, 9), [True, True, False]),
    ):  # fmt: skip
        found.clear()
        _monotone(STUDY, run, table_, amounts)
        assert [ok for _, ok in found] == want

    case = A.cases["gap_narrows"]
    growth = {k: np.full((2, 240), np.exp(np.log1p(v) / 12)) for k, v in case.first.items()}
    for k, off in (("us", 0.0), ("us", 0.01), ("cash", -0.01)):
        found.clear()
        moved = {**growth, k: growth[k] * np.exp(off / 12)}
        known: Any = SimpleNamespace(growth=moved)
        _average_growth(STUDY, run, STUDY.base.methods["bootstrap"], case, known)
        assert len(found) == len(A.assets) + 1
        assert [n.split(":")[0] for n, ok in found if not ok] == ([k] if off else [])
