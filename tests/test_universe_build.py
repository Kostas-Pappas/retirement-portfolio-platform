"""Step 5.4a candidate metrics, scores and overlap on a small hand-made market."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rpp.universe.etf.build import (
    UniverseData,
    candidate_metrics,
    holdings_overlap,
    score_candidates,
)
from rpp.universe.etf.registry import Block, Candidate, Layer

DAYS = pd.bdate_range("2020-01-01", "2025-12-31")
AS_OF = pd.Timestamp("2025-12-31")


def _px(
    sid: str, fld: str, values: np.ndarray | float, ccy: str | None, days: pd.DatetimeIndex = DAYS
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": sid,
            "field": fld,
            "value_date": days,
            "value": np.broadcast_to(values, len(days)),
            "currency": ccy,
        }
    )


def _data(holdings: pd.DataFrame | None = None) -> UniverseData:
    t = np.arange(len(DAYS)) / 252.0
    idx_usd = 100 * np.exp(0.08 * t)  # index in USD
    fx = 1.10 * np.exp(0.01 * t)  # EURUSD: USD per EUR, so the index earns 7%/y in EUR
    fund_a = 50 * np.exp(0.068 * t)  # EUR fund lagging the EUR index by ~0.2%/y
    prices = pd.concat(
        [
            _px("IDX Index", "px_last", idx_usd, None),
            _px("EURUSD Curncy", "px_last", fx, "USD"),
            _px("A GY Equity", "px_last", fund_a, "EUR"),
            _px("A GY Equity", "tot_return_index_gross_dvds", fund_a, "EUR"),
            _px("A GY Equity", "px_bid", fund_a * 0.9995, "EUR"),
            _px("A GY Equity", "px_ask", fund_a * 1.0005, "EUR"),
            _px("A GY Equity", "fund_total_assets", 2e9, "EUR"),
            # B: two years of history only, quoted in USD, AUM in JPY
            _px("B LN Equity", "px_last", 10.0, "USD", DAYS[-500:]),
            _px("B LN Equity", "tot_return_index_gross_dvds", 10.0, "USD", DAYS[-500:]),
            _px("B LN Equity", "fund_total_assets", 1e12, "JPY", DAYS[-500:]),
        ]
    )
    ref = pd.DataFrame(
        [
            ("IDX Index", "crncy", "USD"),
            ("A GY Equity", "fund_expense_ratio", "0.2"),
            ("A GY Equity", "fund_euro_direct_ucits", "Yes"),
            ("B LN Equity", "fund_expense_ratio", "0.1"),
            ("B LN Equity", "fund_euro_direct_ucits", "Yes"),
        ],
        columns=["id", "field", "value"],
    )
    divs = pd.DataFrame({"id": ["B LN Equity"], "ex_date": [pd.Timestamp("2025-06-02")]})
    return UniverseData(prices, ref, divs, holdings if holdings is not None else pd.DataFrame())


BLOCK = Block(
    id="EQ", group="equity", label="", index=Layer("IDX Index"), us_etf=None,
    ucits=(Candidate("IE0000000001", "A GY Equity"), Candidate("IE0000000002", "B LN Equity")),
)  # fmt: skip


def test_metrics_convert_to_eur_and_follow_the_stated_conventions() -> None:
    m = candidate_metrics([BLOCK], _data(), AS_OF).set_index("listing")
    a, b = m.loc["A GY Equity"], m.loc["B LN Equity"]
    # A: 6.8% vs the index's 7% in EUR (8% USD less 1% EUR appreciation, continuously compounded)
    expected = np.exp(0.068) - np.exp(0.07)
    assert a["tracking_difference_3y"] == pytest.approx(expected, abs=2e-4)
    assert a["ter"] == pytest.approx(0.002) and a["aum_eur"] == 2e9 and a["accumulating"] == 1.0
    assert a["spread_bps"] == pytest.approx(10.0, rel=1e-6) and a["ucits"] and a["kid"]
    assert a["history_years"] == pytest.approx(6.0, abs=0.01)
    # B: under 3 years with the index, JPY AUM not converted, a dividend in the last 3 years
    assert np.isnan(b["tracking_difference_3y"]) and np.isnan(b["aum_eur"])
    assert b["accumulating"] == 0.0 and "JPY" in b["notes"] and "under 3y" in b["notes"]


def test_scores_rank_eligible_funds_and_explain_failures() -> None:
    s = score_candidates([BLOCK], _data(), AS_OF).set_index("listing")
    assert s.loc["A GY Equity", "eligible"] and s.loc["A GY Equity", "rank"] == 1
    reasons = s.loc["B LN Equity", "fail_reasons"]
    assert reasons == "AUM unknown; history 1.9y < 3y"


def test_index_layer_currency_overrides_bloomberg() -> None:
    blk = Block(
        id="G", group="real_assets", label="", index=Layer("IDX Index", currency="XAU"),
        us_etf=None, ucits=(Candidate("IE0000000001", "A GY Equity"),),
    )  # fmt: skip
    m = candidate_metrics([blk], _data(), AS_OF)
    assert "index currency XAU not convertible" in m.loc[0, "notes"]


def test_overlap_uses_latest_snapshot_with_usable_weights() -> None:
    def snap(fund: str, d: str, w: list[float]) -> pd.DataFrame:
        secs = ["X US Equity", "Y US Equity", "EUR Curncy"]
        return pd.DataFrame(
            {"fund": fund, "as_of_date": pd.Timestamp(d), "security": secs, "weight": w}
        )

    h = pd.concat(
        [
            snap("A GY Equity", "2024-12-31", [0.5, 0.4, 0.1]),
            snap("B LN Equity", "2024-12-31", [0.2, 0.8, 0.0]),
            snap("A GY Equity", "2025-12-31", [0.6, 0.3, 0.1]),
            snap("B LN Equity", "2025-12-31", [0.0, 0.0, 0.0]),  # weights missing (seen for XMJP)
        ]
    )
    m, d = holdings_overlap(_data(h), ["A GY Equity", "B LN Equity"], AS_OF)
    assert d == pd.Timestamp("2024-12-31")
    # cash line dropped, weights renormalised: A = (5/9, 4/9), B = (0.2, 0.8)
    assert m.loc["A GY Equity", "B LN Equity"] == pytest.approx(0.2 + 4 / 9)
