from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rpp.universe.etf.overlap import exposures, flagged_pairs, overlap_matrix
from rpp.universe.etf.registry import load_blocks
from rpp.universe.etf.scoring import Scorer, tracking_difference
from rpp.universe.proxies.splice import Adjustment, estimate_tracking, joins, splice

REPO = Path(__file__).resolve().parents[1]


def test_repo_universe_config_loads() -> None:
    blocks = load_blocks(REPO / "config/universe/etf-blocks.yaml")
    ids = {b.id for b in blocks}
    assert {"EQ_GLOBAL", "FI_EUR_GOVT", "RA_GOLD"} <= ids
    p0 = next(b for b in blocks if b.id == "EQ_GLOBAL")
    assert p0.ucits[0].isin == "IE00B4L5Y983"  # the P0 fund (M2-02)
    # Frozen: EUNL whatever the score says, MSCI World Net before it, no URTH (M2-02, D5-10).
    assert p0.implementation == p0.ucits[0].listing == "EUNL GY Equity"
    assert p0.index and p0.index.id == "NDDUWI Index" and p0.us_etf is None


def test_registry_rejects_bad_config(tmp_path: Path) -> None:
    bad = tmp_path / "b.yaml"
    bad.write_text(
        "blocks:\n"
        "  - {id: A, group: equity, index: {id: X}, ucits: [{isin: IE00B4L5Y983}]}\n"
        "  - {id: B, group: equity, index: {id: Y}, ucits: [{isin: IE00B4L5Y983}]}\n"
    )
    with pytest.raises(ValueError, match="in both"):
        load_blocks(bad)
    bad.write_text(
        "blocks:\n"
        "  - {id: A, group: equity, index: {id: X}, implementation: Z GY Equity,\n"
        "     ucits: [{isin: IE00B4L5Y983, listing: E GY Equity}]}\n"
    )
    with pytest.raises(ValueError, match="not one of its candidates"):
        load_blocks(bad)
    bad.write_text(
        "blocks:\n"
        "  - {id: A, group: equity, index: {id: X},\n"
        "     ucits: [{isin: IE00B4L5Y983, listing: E GY Equity, cleared: ['16/03/2020']}]}\n"
    )
    with pytest.raises(ValueError, match="cleared flag"):
        load_blocks(bad)
    bad.write_text(
        "blocks:\n"
        "  - {id: A, group: equity, index: {id: X},\n"
        "     ucits: [{isin: IE00B4L5Y983, listing: E GY Equity, cleared: [2020-03-16]}]}\n"
    )
    assert load_blocks(bad)[0].ucits[0].cleared == ("2020-03-16",)
    bad.write_text(
        "blocks:\n"
        "  - {id: A, group: equity, index: {id: X}, index_te_budget: 4,\n"
        "     ucits: [{isin: IE00B4L5Y983, listing: E GY Equity}]}\n"
    )
    with pytest.raises(ValueError, match="not a yearly fraction"):
        load_blocks(bad)


# ---- scoring -------------------------------------------------------------------------------
def _cands() -> pd.DataFrame:
    base = {"block": "EQ", "ucits": True, "kid": True, "history_years": 10.0}
    return pd.DataFrame(
        [
            {**base, "isin": "A", "tracking_difference_3y": -0.0010, "spread_bps": 2.0,
             "aum_eur": 90e9, "withholding_drag": 0.0020, "ter": 0.0020, "accumulating": 1},
            {**base, "isin": "B", "tracking_difference_3y": -0.0030, "spread_bps": 4.0,
             "aum_eur": 5e9, "withholding_drag": 0.0020, "ter": 0.0012, "accumulating": 1},
            {**base, "isin": "C", "tracking_difference_3y": -0.0020, "spread_bps": 3.0,
             "aum_eur": 1e9, "withholding_drag": 0.0020, "ter": 0.0019, "accumulating": 0},
            {**base, "isin": "D", "tracking_difference_3y": 0.0, "spread_bps": 1.0,
             "aum_eur": 0.2e9, "withholding_drag": 0.0, "ter": 0.0010, "accumulating": 1},
        ]
    )  # fmt: skip


def test_score_matches_hand_calculation_and_filters_explain_failures() -> None:
    out = Scorer().score(_cands()).set_index("isin")
    assert not out.loc["D", "eligible"] and "AUM 200m < 500m" in out.loc["D", "fail_reasons"]
    # A: td best (1), spread best (1), aum best (1), wht equal (1), ter worst (0), acc 1
    assert out.loc["A", "score"] == pytest.approx(0.35 + 0.20 + 0.15 + 0.15 + 0 + 0.05)
    # B: td 0, spread 0, aum (5-1)/(90-1), wht 1, ter best 1, acc 1
    assert out.loc["B", "score"] == pytest.approx(0.15 * 4 / 89 + 0.15 + 0.10 + 0.05)
    # C: td 0.5, spread 0.5, aum 0, wht 1, ter (20-19)/(20-12), acc 0
    assert out.loc["C", "score"] == pytest.approx(0.175 + 0.10 + 0.15 + 0.10 * 1 / 8)
    assert list(out.sort_values("rank").index[:3]) == ["A", "C", "B"]
    assert np.isnan(out.loc["D", "rank"])


def test_score_weights_are_editable_and_validated() -> None:
    out = Scorer(weights={"ter": 1.0}).score(_cands()).set_index("isin")
    assert out.loc["B", "rank"] == 1
    with pytest.raises(ValueError, match="unknown"):
        Scorer(weights={"alpha": 1.0})


def test_tracking_difference_annualised() -> None:
    d = pd.bdate_range("2020-01-01", "2024-01-01")
    t = np.arange(len(d)) / 261.0
    index = pd.Series(100 * 1.07**t, index=d)
    fund = pd.Series(100 * (1.07 * 0.998) ** t, index=d)
    assert tracking_difference(fund, index) == pytest.approx(1.07 * 0.998 - 1.07, abs=2e-4)
    assert np.isnan(tracking_difference(fund.iloc[-300:], index.iloc[-300:]))


# ---- overlap -------------------------------------------------------------------------------
HOLD = pd.DataFrame(
    [
        ("F1", "AAPL", 0.5), ("F1", "MSFT", 0.3), ("F1", "SAP", 0.2),
        ("F2", "AAPL", 0.2), ("F2", "MSFT", 0.2), ("F2", "TM", 0.6),
        ("F3", "AAPL", 0.55), ("F3", "MSFT", 0.25), ("F3", "SAP", 0.2),
    ],
    columns=["fund", "security", "weight"],
)  # fmt: skip


def test_overlap_by_weight_and_names_against_hand_values() -> None:
    w = overlap_matrix(HOLD, by="weight")
    assert w.loc["F1", "F2"] == pytest.approx(0.2 + 0.2)
    assert w.loc["F1", "F3"] == pytest.approx(0.5 + 0.25 + 0.2)
    assert (w.values.diagonal() == 1).all() and (w == w.T).all().all()
    n = overlap_matrix(HOLD, by="names")
    assert n.loc["F1", "F2"] == pytest.approx(2 / 3)
    f = flagged_pairs(w)
    assert list(zip(f["fund_a"], f["fund_b"], strict=True)) == [("F1", "F3")]


def test_overlap_renormalises_and_exposures() -> None:
    h = HOLD.copy()
    h.loc[h["fund"] == "F3", "weight"] *= 2  # percent-style weights summing to 2
    assert overlap_matrix(h).loc["F1", "F3"] == pytest.approx(0.95)
    attrs = pd.DataFrame({"security": ["AAPL", "MSFT", "SAP"], "country": ["US", "US", "DE"]})
    e = exposures(HOLD, attrs, "country")
    assert e.loc["F1", "US"] == pytest.approx(0.8) and e.loc["F2", "UNKNOWN"] == pytest.approx(0.6)


# ---- splicing ------------------------------------------------------------------------------
def _levels(start: str, end: str, growth: float) -> pd.Series:
    d = pd.bdate_range(start, end)
    days = (d - d[0]).days.to_numpy()
    return pd.Series(100 * (1 + growth) ** (days / 365.25), index=d)


def test_splice_uses_best_layer_each_day_and_chains_without_jumps() -> None:
    index = _levels("2005-01-03", "2012-12-31", 0.06)
    us = _levels("2008-01-01", "2012-12-31", 0.05) * 3.7  # different level, same dates
    ucits = _levels("2010-01-01", "2012-12-31", 0.04) * 55.0
    out = splice({"index": index, "us_etf": us, "ucits": ucits})
    j = joins(out)
    assert list(j["to"]) == ["us_etf", "ucits"]
    assert j.index[0] == pd.Timestamp("2008-01-02")  # first day with two US ETF levels
    assert out["layer"].isna().sum() == 0
    # the level is a chain of returns: no jump at a join despite different price levels
    jump = out["level"].pct_change()
    assert jump.abs().max() < 0.001
    # on a UCITS day the return equals the UCITS return exactly
    d = pd.Timestamp("2011-06-15")
    assert out.loc[d, "ret"] == pytest.approx(ucits.pct_change()[d])


def test_splice_adjustment_is_an_exact_annual_drag() -> None:
    index = _levels("2005-01-03", "2009-12-31", 0.06)
    ucits = _levels("2009-01-01", "2010-12-31", 0.058)
    adj = {"index": Adjustment(ter_diff=0.0012, tracking=0.0005, withholding=0.0003)}
    out = splice({"index": index, "ucits": ucits}, adj)
    pre = out[out["layer"] == "index"]
    span = (pre.index[-1] - pre.index[0]).days / 365.25
    growth = (pre["level"].iloc[-1] / pre["level"].iloc[0]) ** (1 / span)
    assert growth == pytest.approx(1.06 * (1 - 0.002), rel=1e-9)


def test_estimate_tracking_recovers_the_drag() -> None:
    index = _levels("2005-01-03", "2014-12-31", 0.06)
    fund = _levels("2009-09-25", "2014-12-31", (1.06 * 0.9975) - 1)
    d = estimate_tracking(index, fund)
    assert d == pytest.approx(0.0025, abs=1e-6)
    out = splice({"index": index, "ucits": fund}, {"index": Adjustment(tracking=d)})
    pre = out[out["layer"] == "index"]
    span = (pre.index[-1] - pre.index[0]).days / 365.25
    g = (pre["level"].iloc[-1] / pre["level"].iloc[0]) ** (1 / span)
    assert g == pytest.approx(1.06 * 0.9975, rel=1e-6)


def test_splice_refuses_gaps_and_bad_inputs() -> None:
    index = _levels("2005-01-03", "2005-03-31", 0.06)
    ucits = _levels("2005-06-01", "2005-12-30", 0.06)
    with pytest.raises(ValueError, match="no layer has a return"):
        splice({"index": index, "ucits": ucits})
    with pytest.raises(ValueError, match="target"):
        splice({"ucits": ucits}, {"ucits": Adjustment(tracking=0.1)})
    with pytest.raises(ValueError, match="unknown layers"):
        splice({"etf": ucits})


def test_etf_universe_spec_is_generated_from_the_block_list() -> None:
    import importlib.util
    from datetime import date

    from rpp.data.bquant.downloader import DownloadSpec, build_queries
    from rpp.universe.etf.registry import load_blocks, load_extras
    from rpp.universe.etf.spec import universe_spec, universe_spec_text, year_ends

    root = Path(__file__).resolve().parents[1]
    tool = importlib.util.spec_from_file_location("mk", root / "tools/make_etf_universe_spec.py")
    assert tool and tool.loader
    mk = importlib.util.module_from_spec(tool)
    tool.loader.exec_module(mk)
    blocks = load_blocks(root / "config/universe/etf-blocks.yaml")
    spec = universe_spec(
        blocks,
        name="etf-universe",
        start=date(1999, 12, 1),
        holdings_dates=year_ends(date(2015, 1, 1), date(2025, 12, 31)),
        extras=(extras := load_extras(root / "config/universe/etf-blocks.yaml")),
    )
    committed = (root / "config/bquant/etf-universe.yaml").read_text(encoding="utf-8")
    assert universe_spec_text(spec, mk.HEADER) == committed, "rerun tools/make_etf_universe_spec.py"
    ds = DownloadSpec.from_yaml_text(committed)
    by_id = {s["id"]: s for s in ds.securities}
    for b in blocks:
        for c in b.ucits:
            assert by_id[c.listing or ""]["expected_isin"] == c.isin
    assert {"FEDL01 Index", "LT09TRUU Index", "MIMUEMRN Index", "MIMUJPNN Index"} <= set(by_id)
    assert not by_id["FEDL01 Index"]["required"]  # ticker not yet seen in BQuant: warn only
    assert by_id["ESTRON Index"]["role"] == "rate"  # common cash role wins over the proxy role
    assert ds.holdings and len(ds.holdings["funds"]) == sum(len(b.ucits) for b in blocks)
    assert all(len(q["ids"]) <= 10 for q in build_queries(ds))
    # Watch list and research (D5-16): downloaded, never required, in no block.
    assert extras and not any(by_id[x.id]["required"] for x in extras)
    assert not {x.id for x in extras} & {c.listing for b in blocks for c in b.ucits}


def test_splice_follows_each_layers_own_calendar_after_handover() -> None:
    # The index trades on a day the UCITS listing is closed (e.g. a Xetra holiday): that day must
    # not be counted on top of the UCITS return that spans it.
    index = _levels("2010-01-04", "2010-12-31", 0.10)
    ucits = _levels("2010-06-01", "2010-12-31", 0.03).drop(pd.Timestamp("2010-10-04"))
    out = splice({"index": index, "ucits": ucits})
    after = out[out.index > pd.Timestamp("2010-06-01")]
    assert pd.Timestamp("2010-10-04") not in out.index and (after["layer"] == "ucits").all()
    growth = out["level"].iloc[-1] / out.loc[pd.Timestamp("2010-06-01"), "level"]
    assert growth == pytest.approx(ucits.iloc[-1] / ucits.iloc[0], rel=1e-12)
    # a UCITS series older than the index simply wins from its start
    old = splice({"index": index, "ucits": _levels("2009-01-01", "2010-12-31", 0.03)})
    assert set(old["layer"]) == {"ucits"}
    # UCITS older than the US ETF but younger than the index: index -> UCITS, US ETF unused
    mix = splice(
        {"index": index, "us_etf": _levels("2010-09-01", "2010-12-31", 0.0), "ucits": ucits}
    )
    assert list(joins(mix)["to"]) == ["ucits"]


def test_extras_need_an_isin_to_be_watched_and_a_known_role(tmp_path: Path) -> None:
    from rpp.universe.etf.registry import load_extras

    f = tmp_path / "b.yaml"
    f.write_text('watch:\n  - {id: "X GY Equity", group: g}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="needs its ISIN"):
        load_extras(f)
    f.write_text('research:\n  - {id: "X Index", group: g, role: rate}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="role must be"):
        load_extras(f)
