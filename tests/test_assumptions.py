"""Capital-market assumptions: the conversions and the checks on the file (step 5.10)."""

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from rpp.simulation.assumptions import (
    average_return,
    check_correlation,
    dollar_volatility,
    load_assumptions,
    log_volatility,
    to_dollars,
    to_eur,
)

FILE = Path(__file__).parents[1] / "config/assumptions/capital-markets.yaml"
A = load_assumptions(FILE)
MIDDLE = A.cases["gap_narrows"]
P0 = {
    "us": 0.4608,
    "developed": 0.1792,
    "emerging": 0.08,
    "bonds_eur": 0.2,
    "bonds_us_hedged": 0.08,
}


def test_average_return_against_a_large_sample() -> None:
    """In simulated MONTHS: 17% is the monthly volatility times the square root of 12."""
    rng = np.random.default_rng(1)
    s = log_volatility(0.055, 0.17)
    r = np.exp(np.log(1.055) / 12 + s / np.sqrt(12) * rng.standard_normal((200_000, 12)))
    assert r.std() * np.sqrt(12) == pytest.approx(0.17, abs=5e-4)
    year = r.prod(1) - 1
    assert year.mean() == pytest.approx(average_return(0.055, 0.17), abs=1e-3)
    assert np.median(year) == pytest.approx(0.055, abs=1e-3)
    assert average_return(0.055, 0.17) == pytest.approx(0.0702, abs=1e-4)


def test_currency_goes_there_and_back() -> None:
    assert to_eur(to_dollars(0.055, 0.01), 0.01) == pytest.approx(0.055)
    assert to_dollars(0.055, 0.01) == pytest.approx(0.06555)


def test_dollar_volatility_gives_back_the_volatility_in_eur() -> None:
    s = dollar_volatility(0.17, 0.09, 0.3)
    assert np.sqrt(s**2 - 2 * 0.3 * s * 0.09 + 0.09**2) == pytest.approx(0.17)
    with pytest.raises(ValueError, match="no dollar volatility"):
        dollar_volatility(0.05, 0.09, 0.3)


def test_decided_volatilities_come_out_in_eur() -> None:
    sd = dict(zip(A.order, np.sqrt(np.diag(A.covariance_eur())), strict=True))
    for k in A.assets:
        assert sd[k] == pytest.approx(A.volatility[k])
    assert np.min(np.linalg.eigvalsh(A.correlation_eur())) > 0


def test_world_volatility_follows_from_the_regions() -> None:
    c = A.correlation_eur()[0, 1]
    want = np.sqrt((0.72 * 0.17) ** 2 + (0.28 * 0.165) ** 2 + 2 * 0.72 * 0.28 * 0.17 * 0.165 * c)
    assert A.mix_volatility(A.world()) == pytest.approx(want)
    assert 0.16 < want < 0.163


def test_compound_return_of_a_mix_against_a_simulation() -> None:
    """Monthly rebalanced mix of lognormal assets: the middle path earns what the formula says."""
    rng = np.random.default_rng(2)
    keys = list(P0)
    cov = A.covariance_eur()[: len(keys), : len(keys)]
    s = np.sqrt(np.diag(cov))
    chol = np.linalg.cholesky(cov / np.outer(s, s))
    logs = np.array([np.log(1 + MIDDLE.first[k]) / 12 for k in keys])
    sm = np.array([log_volatility(0.0, x) / np.sqrt(12) for x in s])
    r = np.exp(logs + (rng.standard_normal((4000, 120, len(keys))) @ chol.T) * sm) - 1
    growth = np.log1p(r @ np.array([P0[k] for k in keys])).sum(1) / 10
    assert np.exp(growth.mean()) - 1 == pytest.approx(A.mix_return(P0, MIDDLE.first), abs=0.001)


def test_inflation_averages_what_was_decided() -> None:
    path = A.inflation_path(MIDDLE, 240)
    want = yaml.safe_load(FILE.read_text(encoding="utf-8"))["inflation"]["first_decade_mean"]
    assert path[:120].mean() == pytest.approx(want, abs=0.001)
    assert path[120:].mean() == pytest.approx(0.02, abs=1e-4)


def test_the_way_from_the_first_years_to_the_long_run() -> None:
    assert (A.first_years, A.long_run_from) == (10, 15)
    x = A.schedule(0.02, 0.07, 240)
    np.testing.assert_allclose(x[:120], 0.02)
    np.testing.assert_allclose(x[180:], 0.07)
    np.testing.assert_allclose(np.diff(x[120:180]), 0.05 / 60)  # a straight line
    assert x[120] == pytest.approx(0.02 + 0.05 / 120)


def test_the_gap_of_inflation_halves() -> None:
    a = replace(A, inflation_now=0.06, inflation_anchor=0.02, inflation_half_life=24)
    path = a.inflation_path(replace(MIDDLE, inflation=0.03), 240)
    want = {24: 0.045, 48: 0.0375, 72: 0.03375, 240: 0.02 + 0.03 / 2**10}
    for month, rate in want.items():
        assert path[month - 1] == pytest.approx(rate)


def test_every_case_is_complete_and_valid() -> None:
    assert [k for k, c in A.cases.items() if c.regional] == ["us_leads", "gap_narrows", "reversal"]
    assert len(A.cases) == 7
    for c in A.cases.values():
        assert {*c.first} == {*c.long_run} == {*A.assets, "cash"}
        check_correlation(c.correlation)


def test_contradicting_correlations_and_parts_are_refused(tmp_path: Path) -> None:
    bad = A.correlation.copy()
    bad[0, 1] = bad[1, 0] = -0.9
    with pytest.raises(ValueError, match="contradict"):
        replace(A, correlation=bad)
    text = FILE.read_text(encoding="utf-8").replace("valuation: -1.1", "valuation: -2.1")
    f = tmp_path / "x.yaml"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="parts add up"):
        load_assumptions(f)


def test_sources_convert_as_stated() -> None:
    d = yaml.safe_load((FILE.parent / "capital-markets-sources.yaml").read_text(encoding="utf-8"))
    rise = (1.21 / 1.133) ** (1 / 12.5) - 1
    usd = [e for e in d["entries"] if e["by"] == "jpmorgan" and e["currency"] == "USD"]
    assert len(usd) == 5
    for e in usd:
        assert to_eur(float(e["original"].split("%")[0]) / 100, rise) == pytest.approx(
            e["eur"], abs=6e-4
        )
    for e in (e for e in d["entries"] if "average" in str(e["original"])):
        g, m, s = (float(x) for x in re.findall(r"(\d+\.\d+)%", e["original"]))
        assert g + s**2 / 200 == pytest.approx(m, abs=0.17)
