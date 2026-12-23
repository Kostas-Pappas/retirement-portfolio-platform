"""Step 5.7a: paired bootstrap, the rules of the study, and a small study on synthetic data."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_backtest import _inputs

from rpp.backtest.policy import period
from rpp.backtest.report import Window
from rpp.portfolio.definitions import Check, RebalanceRule
from rpp.research.bootstrap import Interval, Paired, Verdict, block_indices, compare
from rpp.research.study import (
    CANDIDATE,
    Study,
    decide,
    less_risk,
    load_study,
    run_study,
    study_kind,
    write_study,
)
from rpp.storage.runs import RunStore
from rpp.universe.etf.registry import load_blocks

REPO = Path(__file__).parents[1]
PLAN = REPO / "config/research/step-5.7a.yaml"
MONTHS = pd.period_range("2005-01", periods=240, freq="M")
SETTINGS = {"capital": 400_000.0, "years": 20, "draws": 2000, "block": 12.0, "level": 0.9,
            "seed": 1}  # fmt: skip


def _series(values: np.ndarray) -> pd.Series:
    return pd.Series(values, index=MONTHS)


def _noise(seed: int, sd: float = 0.03) -> np.ndarray:
    return np.asarray(np.random.default_rng(seed).normal(0.004, sd, 240))


def test_check_periods_can_start_in_another_month() -> None:
    late = RebalanceRule(Check.QUARTERLY, offset_months=1)
    seen = [period(late, date(2025, m, 1)) for m in range(1, 13)]
    changes = [m for m in range(2, 13) if seen[m - 1] != seen[m - 2]]
    assert changes == [2, 5, 8, 11]
    assert period(RebalanceRule(Check.NONE), date(2025, 1, 1)) is None
    with pytest.raises(ValueError, match="offset"):
        RebalanceRule(Check.QUARTERLY, offset_months=3)


def test_blocks_are_runs_of_months_with_the_right_length() -> None:
    i = block_indices(240, 500, 12, seed=3)
    assert i.shape == (500, 240)
    assert i.min() >= 0 and i.max() < 240
    breaks = (np.diff(i, axis=1) % 240 != 1).mean()
    assert breaks == pytest.approx(1 / 12, abs=0.005)
    assert np.array_equal(i, block_indices(240, 500, 12, seed=3))


def test_year_20_figures_by_hand() -> None:
    # 240 months with a mean log return of 0.5% against 0.4%, and the same swings of 2%.
    swing = np.tile([0.02, -0.02], 120)
    a, b = _series(np.expm1(0.005 + swing)), _series(np.expm1(0.004 + swing))
    p = compare(a, b, **SETTINGS)  # type: ignore[arg-type]
    up, base = 400_000 * np.exp(1.2), 400_000 * np.exp(0.96)
    assert p.growth.point == pytest.approx(0.012)
    assert p.volatility.point == pytest.approx(0.0, abs=1e-12)
    assert p.median_eur.point == pytest.approx(up - base)
    low = np.exp(-1.6448536 * swing.std(ddof=1) * np.sqrt(240))
    assert p.p5_eur.point == pytest.approx((up - base) * low)
    # The swings are the same in both, so they cancel out of the difference in growth.
    assert p.growth.high - p.growth.low < 1e-12
    assert p.verdict(20_000) is Verdict.PASS


def test_unrelated_noise_gives_a_wide_interval_and_no_pass() -> None:
    p = compare(_series(_noise(3)), _series(_noise(4)), **SETTINGS)  # type: ignore[arg-type]
    assert p.growth.low < 0 < p.growth.high
    assert p.verdict(20_000) is not Verdict.PASS
    same = compare(_series(_noise(1)), _series(_noise(1)), **SETTINGS)  # type: ignore[arg-type]
    assert same.median_eur == Interval(0.0, 0.0, 0.0)
    assert same.verdict(20_000) is Verdict.FAIL  # no gain is not a gain of EUR 20,000
    with pytest.raises(ValueError, match="same months"):
        compare(_series(_noise(1)), _series(_noise(2)).iloc[1:], **SETTINGS)  # type: ignore[arg-type]


def test_interval_covers_the_truth_about_as_often_as_it_says() -> None:
    # True growth difference 0; independent months, 90% interval, 200 histories.
    hit = 0
    for k in range(200):
        rng = np.random.default_rng(100 + k)
        shared = rng.normal(0.004, 0.03, 240)
        a = _series(np.expm1(shared + rng.normal(0, 0.01, 240)))
        b = _series(np.expm1(shared + rng.normal(0, 0.01, 240)))
        p = compare(a, b, **{**SETTINGS, "draws": 400, "block": 6.0})  # type: ignore[arg-type]
        hit += p.growth.low <= 0 <= p.growth.high
    assert 0.82 <= hit / 200 <= 0.95


@pytest.mark.parametrize(
    ("median", "p5", "want"),
    [
        ((30e3, 5e3, 60e3), (10e3, 1e3, 20e3), Verdict.PASS),
        ((19e3, 5e3, 60e3), (10e3, 1e3, 20e3), Verdict.FAIL),  # under the hurdle
        ((30e3, 5e3, 60e3), (-9e3, -20e3, -1e3), Verdict.FAIL),  # worse bad outcome
        ((30e3, -5e3, 60e3), (10e3, 1e3, 20e3), Verdict.INCONCLUSIVE),
        ((30e3, 5e3, 60e3), (10e3, -1e3, 20e3), Verdict.INCONCLUSIVE),  # not "no worse"
    ],
)
def test_verdicts(median: tuple[float, ...], p5: tuple[float, ...], want: Verdict) -> None:
    zero = Interval(0, 0, 0)
    assert Paired(zero, zero, Interval(*median), Interval(*p5)).verdict(20_000) is want


def test_decision_needs_both_periods() -> None:
    def rows(first: str, gains: tuple[float, float]) -> pd.DataFrame:
        return pd.DataFrame({"window": ["a", "b"], "verdict": [first, "fail"],
                             "d_median_eur": gains, "d_volatility_high": [-0.01, -0.01],
                             "d_max_drawdown": [0.02, 0.01]})  # fmt: skip

    assert decide(rows("pass", (3e4, 1e3)), "a", "b") == CANDIDATE
    assert decide(rows("pass", (3e4, -1e3)), "a", "b") == "period-dependent: control stays"
    assert decide(rows("inconclusive", (3e4, 1e3)), "a", "b") == "control stays"
    assert less_risk(rows("fail", (0, 0)))
    assert not less_risk(rows("fail", (0, 0)).assign(d_max_drawdown=[0.02, -0.01]))


def test_study_file_matches_the_universe_and_refuses_mistakes() -> None:
    s = load_study(PLAN)
    assert s.blocks <= {b.id for b in load_blocks(REPO / "config/universe/etf-blocks.yaml")}
    p = s.portfolio("x", s.control_bonds, "quarterly")
    assert p.weights == pytest.approx(
        {"EQ_GLOBAL": 0.64, "EQ_EMERGING": 0.08, "FI_EUR_GOVT": 0.20, "FI_UST_EURH": 0.08}
    )
    half = s.portfolio("x", s.share_bonds(0.5), "quarterly").weights
    assert half["EQ_GLOBAL"] == pytest.approx(0.5 * 64 / 72)
    assert half["FI_EUR_GOVT"] == pytest.approx(0.5 * 20 / 28)
    assert set(s.portfolio("x", s.share_bonds(0.0), "none").weights) == set(s.equity)
    with pytest.raises(ValueError, match="bond share"):
        replace(s, control_bonds={"FI_EUR_GOVT": 0.30})
    with pytest.raises(ValueError, match="unknown rebalancing"):
        replace(s, cash_flow_rules=["weekly"])


def _small() -> Study:
    s = load_study(PLAN)
    return replace(
        s, equity={"A": 5, "C": 3}, control_bonds={"B": 0.2}, bond_shares=[0.0, 0.2, 0.4],
        bond_mixes=[replace(s.bond_mixes[0], id="SAME", bonds={"B": 0.2})],
        rules={k: s.rules[k] for k in ("none", "quarterly", "5 points")},
        cash_flow_rules=["none", "quarterly"], horizon_years=20,
        bootstrap=replace(s.bootstrap, draws=200),
        windows=[Window("primary", "later", date(2021, 1, 4)),
                 Window("extended", "all", date(2020, 1, 2))],
    )  # fmt: skip


def test_small_study_runs_is_logged_and_published(writer: tuple[RunStore, object]) -> None:
    x = _inputs()
    rep = run_study(_small(), x, "ctx")
    t = rep.tables
    assert set(t["bond_shares"]["window"]) == {"primary", "extended"}
    # A mix equal to the control has no difference at all, so it cannot replace it.
    same = t["bond_mixes"][t["bond_mixes"]["mix"] == "SAME"]
    assert (same["d_median_eur"] == 0).all() and (same["verdict"] == "fail").all()
    # Every setting is run once, whatever number of tables it is in, and has its own id.
    log = t["trials"]
    assert log["trial"].is_unique
    control = log[(log["check"] == "quarterly") & (log["offset_months"] == 0)
                  & (log["scenario"] == "TAX-BASE") & (log["monthly_eur"] == 0)
                  & (log["weights"].map(lambda w: json.loads(w).get("B")) == 0.2)]  # fmt: skip
    assert len(control) == 2
    for part in ("control", "bond share", "bond mix", "rebalancing", "month offset"):
        assert part in control.iloc[0]["used_in"]
    again = run_study(_small(), x, "ctx").tables["trials"]
    pd.testing.assert_frame_equal(log, again)
    assert not set(log["trial"]) & set(run_study(_small(), x, "other").tables["trials"]["trial"])
    # Never rebalancing drifts further from the targets than doing so every quarter.
    r = t["rebalancing"].set_index(["window", "rule"])
    assert r.loc[("extended", "none"), "drift_max"] > r.loc[("extended", "quarterly"), "drift_mean"]
    assert r.loc[("extended", "none"), "rebalances"] == 0
    assert len(t["month_offsets"]) == 2 * 3
    store, _ = writer
    with store.begin("study") as run:
        md = write_study(rep, run, "synthetic")
        folder = run.publish({})
    assert (folder / "tables/trials.csv").is_file()
    assert "Outcome under the rules fixed beforehand" in md


def test_study_kind_is_named_or_recognised(tmp_path: Path) -> None:
    for name, kind in (("a", "mixes"), ("b", "methods"), ("c-methods", "methods"),
                       ("c-overlays", "overlays")):  # fmt: skip
        assert study_kind(REPO / f"config/research/step-5.7{name}.yaml") == kind
    f = tmp_path / "x.yaml"
    f.write_text("kind: overlays\n")
    assert study_kind(f) == "overlays"
    f.write_text("kind: other\n")
    with pytest.raises(ValueError, match="unknown kind"):
        study_kind(f)
